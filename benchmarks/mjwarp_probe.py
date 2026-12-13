"""One-world, headless MuJoCo Warp contact and grip audit. Never falls back to native MuJoCo.

Install in a separate venv. Invoke from the repository root with:
  python -m benchmarks.mjwarp_probe --device cpu --case gate
  python -m benchmarks.mjwarp_probe --device cuda:0 --case all
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp

from cylinder_mechanical import CylinderRig
from cylinder_thermal import CylinderConfig, CylinderThermal
from mechanical import _ramp

NCON = 32
D0 = .040
DELTA_UM = (0., 5., 12., 24., 48., 0.)
CASES = {"marginal_fixed": (115., False), "marginal_shrink": (115., True),
         "strong_fixed": (500., False), "strong_shrink": (500., True)}


def build(over_um, *, aligned=False):
    return CylinderRig(overtravel_m=over_um*1e-6, friction=.18,
                       tilt_rad=0. if aligned else math.radians(.17),
                       offset_m=0. if aligned else .0002)


def gate_pose(rig):
    m, d = rig.model, rig.data
    for joint in ("jaw_left", "jaw_right"):
        d.qpos[m.joint(joint).qposadr[0]] = .0120025
    d.qpos[m.joint("lift_z").qposadr[0]] = .040
    d.qpos[m.joint("billet_free").qposadr[0]+2] = .060
    d.ctrl[m.actuator("lift_cmd").id] = .040
    for actuator in ("close_left", "close_right"):
        d.ctrl[m.actuator(actuator).id] = .012115
    d.qvel[:] = 0.
    mj.mj_forward(m, d)


class WarpRig:
    """Keep the same device model and data, including the free-body state."""

    def __init__(self, over_um=115., *, aligned=False):
        native = build(over_um, aligned=aligned)
        if aligned:
            gate_pose(native)
        host = native.model
        self.model = mjw.put_model(host)
        self.data = mjw.put_data(host, native.data, nworld=1, nconmax=NCON, njmax=128)
        self.c = host.geom("billet_cylinder").id
        self.b = host.body("billet").id
        self.mass_kg = native.mass_kg
        self.half_len = float(host.geom_size[self.c, 1])
        self.idx = wp.array(np.arange(NCON, dtype=np.int32), dtype=wp.int32)
        self.force = wp.zeros(NCON, dtype=wp.spatial_vector)
        self.pairs = native._pairs
        self.act = native._drive
        self.free = native._free
        self.lift = native._lift
        self.jaws = native._jaws
        self.dt = float(host.opt.timestep)
        self.closure = native.closure_m
        self.ctrl = np.zeros((1, host.nu), dtype=np.float32)
        self.corrections = 0
        self.ticks = 0

    def resize(self, diameter):
        """Set radius, recompute principal inertia at constant mass and refresh bounds.

        All arrays here describe one world. The cylinder's local geom Z axis is
        the principal symmetry axis; its local AABB is [r,r,half_length].
        3.12 set_const does not propagate primitive bounds. Correct both fields
        explicitly if the installed implementation leaves either stale.
        """
        if not .90*D0 <= diameter <= D0+1.e-12:
            raise ValueError("diameter outside probe range")
        m, d, cid = self.model, self.data, self.c
        radius = diameter / 2
        length = 2*self.half_len
        rbound = math.hypot(radius, self.half_len)
        half = np.array([radius, radius, self.half_len], np.float32)
        size = m.geom_size.numpy().copy()
        size[0, cid, 0] = radius
        m.geom_size.assign(size)
        inertia = m.body_inertia.numpy().copy()
        trans = self.mass_kg * (3*radius**2 + length**2)/12
        inertia[0, self.b] = (trans, trans, self.mass_kg*radius**2/2)
        m.body_inertia.assign(inertia)
        mjw.set_const(m, d)
        aabb, rb = m.geom_aabb.numpy().copy(), m.geom_rbound.numpy().copy()
        # Detect staleness below a single float32 ULP on the radius.
        updated = bool(np.array_equal(aabb[0, cid, 1], half)
                       and abs(float(rb[0, cid]) - rbound) < 1.e-8)
        if not updated:
            aabb[0, cid, 0] = 0.
            aabb[0, cid, 1] = half
            rb[0, cid] = rbound
            m.geom_aabb.assign(aabb)
            m.geom_rbound.assign(rb)
            self.corrections += 1
        return updated

    def check(self):
        n = int(self.data.nacon.numpy()[0])
        if not 0 <= n <= NCON or (hasattr(self.data, "overflow") and self.data.overflow.numpy().any()):
            raise RuntimeError("MJWarp contact budget or integration failure")
        return n

    def loads(self):
        m, d = self.model, self.data
        mjw.contact_force(m, d, self.idx, False, self.force)
        n = self.check()
        pairs = d.contact.geom.numpy()[:n]
        forces = self.force.numpy()[:n, 0]
        pos = d.contact.pos.numpy()[:n]
        if not np.isfinite(forces).all():
            raise FloatingPointError("non-finite contact force")
        load = np.zeros(3)
        moment = np.zeros((2, 3))
        center = d.xpos.numpy()[0, self.b]
        for j, raw in enumerate(pairs):
            k = self.pairs.get(tuple(raw))
            if k is not None:
                f = max(0., float(forces[j]))
                load[k] += f
                if k < 2:
                    moment[k] += f*(pos[j]-center)
        # MuJoCo Warp body quaternions, like MuJoCo's, use wxyz.
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.xquat.numpy()[0, self.b].astype(float))
        local = moment @ rot.reshape(3,3)
        angles = tuple(math.atan2(local[i,2],local[i,0]) % math.tau
                       if load[i] else math.pi*(1-i) for i in range(2))
        return load, angles

    def step(self, *, closure_cmd_m=None, lift_cmd_m=None):
        if closure_cmd_m is not None and not -.002 <= closure_cmd_m <= .017:
            raise ValueError("jaw command outside allowed range")
        if lift_cmd_m is not None and not 0. <= lift_cmd_m <= .12:
            raise ValueError("lift command outside allowed range")
        t = self.ticks * self.dt
        self.ctrl[0,self.act["lift_cmd"]] = .080*_ramp(t,1.,1.8) if lift_cmd_m is None else lift_cmd_m
        for side in ("close_left", "close_right"):
            self.ctrl[0,self.act[side]] = self.closure * _ramp(t,.2,.8) if closure_cmd_m is None else closure_cmd_m
        self.data.ctrl.assign(self.ctrl)
        mjw.step(self.model,self.data)
        self.ticks += 1
        return self.loads()


def gate():
    """Keep centre and jaw poses identical. The 5 µm sample is exact tangency."""
    host = build(115., aligned=True)
    rig = WarpRig(aligned=True)
    m, d, c = rig.model, rig.data, rig.c
    original = d.qpos.numpy().copy()
    rows = []
    for um in DELTA_UM:
        diameter = D0-um*1e-6
        host._resize(diameter)
        gate_pose(host)
        native = [float(x.dist) for x in host.data.contact if host._pairs.get((x.geom1,x.geom2)) in (0,1)]
        updated = rig.resize(diameter)
        mjw.forward(m,d)
        n = rig.check()
        pairs = d.contact.geom.numpy()[:n]
        dist = d.contact.dist.numpy()[:n]
        gap = [float(dist[j]) for j,pair in enumerate(pairs) if rig.pairs.get(tuple(pair)) in (0,1)]
        load, _ = rig.loads()
        aabb = m.geom_aabb.numpy()[0,c]
        rb = float(m.geom_rbound.numpy()[0,c])
        size = float(m.geom_size.numpy()[0,c,0])
        np.testing.assert_array_equal(d.qpos.numpy(), original)
        np.testing.assert_allclose(aabb.reshape(6), host.model.geom_aabb[c], atol=5e-9, rtol=0.)
        np.testing.assert_allclose(rb, host.model.geom_rbound[c], atol=1e-8, rtol=0.)
        np.testing.assert_allclose(m.body_inertia.numpy()[0,rig.b],host.model.body_inertia[rig.b],rtol=2.e-6)
        rows.append(dict(diameter_shrink_um=um, jaw_gap_mm=39.995,
                         radius_mm=1000*size, aabb_half_mm=(aabb[1].astype(float)*1000).tolist(),
                         rbound_mm=1000*rb, bounds_valid_before_manual_fix=updated,
                         native_contacts=len(native), native_min_gap_um=min(native)*1e6 if native else None,
                         warp_contacts=len(gap), warp_min_gap_um=min(gap)*1e6 if gap else None,
                         warp_left_n=float(load[0]), warp_right_n=float(load[1])))
    passed = (all(rows[i]["warp_contacts"]>0 and rows[i]["warp_min_gap_um"]<0 for i in (0,-1))
              and all(not x["warp_contacts"] for x in rows[2:5]))
    return dict(rows=rows, bounds_corrections=rig.corrections, contact_gate_passed=passed)


def run_one(case, seconds, output, *, use_warp):
    """One-way or two-way run. The native comparator uses this venv's engine."""
    over_um, feedback = CASES[case]
    cfg = CylinderConfig()
    thermal = CylinderThermal(cfg)
    backend = "mjwarp" if use_warp else "native"
    if use_warp:
        rig = WarpRig(over_um)
        mjw.forward(rig.model,rig.data)
    else:
        rig = build(over_um)
    nblocks = round(seconds/.02)
    durations, samples = [], []
    lifted = False
    peak = 0.
    first_drop = None
    min_slip = math.inf
    max_contact = 0.
    for i in range(nblocks):
        t0 = time.perf_counter()
        diameter = thermal.state.diameter_m if feedback else cfg.diameter_m
        if use_warp and i and feedback:
            rig.resize(diameter)
        forces = np.zeros(2)
        for _ in range(20):
            if use_warp:
                load, angles = rig.step()
                left,right,support = map(float,load)
                q = rig.data.qpos.numpy()[0]
                if not np.isfinite(q).all():
                    raise FloatingPointError("non-finite MJWarp pose")
                z = float(q[rig.free+2])
                y = float(q[rig.free+1])
                lift = float(q[rig.lift])
                gap = .064-float(q[rig.jaws[0]])-float(q[rig.jaws[1]])
                clock = rig.ticks*rig.dt
            else:
                g = rig.step(diameter)
                left,right,support = g.left_N,g.right_N,g.support_N
                z,y,lift,gap,clock = g.z_m,g.y_m,g.lift_m,g.gap_m,g.time_s
                angles = g.angles_rad
            forces += (left,right)
            peak = max(peak,z)
            max_contact = max(max_contact,min(left,right))
            slip = lift+D0/2-z
            if (lift>=.045 and z>=.062 and min(left,right)>0
                    and support < .25*cfg.mass_kg*9.81):
                lifted = True
            if lifted:
                min_slip = min(min_slip,slip)
                if first_drop is None and slip-min_slip>=.020:
                    first_drop = clock
        th = thermal.step(20*rig.dt,*(forces/20),angles_rad=angles)
        if use_warp:
            radius = float(rig.model.geom_size.numpy()[0,rig.c,0])
            aabb = float(rig.model.geom_aabb.numpy()[0,rig.c,1,0])
        else:
            geom = rig.model.geom("billet_cylinder")
            radius = float(geom.size[0])
            aabb = float(rig.model.geom_aabb[geom.id, 3])
        if max(abs(radius-diameter/2),abs(aabb-diameter/2)) > 5.e-9:
            raise AssertionError("diameter did not reach collision model and bounds")
        samples.append(dict(t_s=clock,height_mm=z*1000,axial_mm=y*1000,
                            left_n=left,right_n=right,support_n=support,
                            lift_mm=lift*1000,slip_mm=slip*1000,grip_gap_mm=gap*1000,
                            temp_c=th.mean_c,diam_requested_mm=1000*th.diameter_m,
                            diam_collider_mm=2000*radius,aabb_half_x_mm=1000*aabb,
                            energy_error_j=th.energy_error_j))
        durations.append(time.perf_counter()-t0)
    with (output/f"{backend}_{case}.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=samples[0])
        w.writeheader()
        w.writerows(samples)
    runtime = sum(durations)
    return dict(backend=backend,case=case,overtravel_um=over_um,thermal_feedback=feedback,
                friction=.18,simulation_s=.02*nblocks,runtime_s=runtime,
                speed_ratio=.02*nblocks/runtime,
                interval_ms=dict(p50=float(np.percentile(durations,50))*1000,
                                 p95=float(np.percentile(durations,95))*1000,
                                 over_20ms=sum(t>.020 for t in durations),total=nblocks),
                lifted=lifted,peak_z_mm=peak*1000,first_20mm_relative_slip_s=first_drop,
                peak_bilateral_n=max_contact,final=samples[-1],
                bounds_corrections=rig.corrections if use_warp else 0)


def simulate(case,seconds,output):
    return {key:run_one(case,seconds,output,use_warp=warp)
            for key,warp in (("native",False),("mjwarp",True))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", help="cpu or cuda:0; no fallback")
    p.add_argument("--case", choices=("gate","all",*CASES), default="gate")
    p.add_argument("--seconds", type=float, default=2.1)
    p.add_argument("--output", type=Path, default=Path("runs/mjwarp"))
    a = p.parse_args()
    if not .02 <= a.seconds <= 600:
        p.error("duration must be 0.02–600 s")
    if os.environ.get("WARP_CACHE_PATH"):
        wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    wp.init()
    versions = dict(warp=wp.__version__, mujoco=mj.__version__, mujoco_warp=mjw.__version__,
                    devices=[str(x) for x in wp.get_devices()], requested_device=a.device)
    a.output.mkdir(exist_ok=True,parents=True)
    result = dict(versions=versions)
    if a.device not in versions["devices"]:
        result.update(status="device_unavailable", reason="No device substitution performed")
    else:
        wp.set_device(a.device)
        result.update(status="executed", gate=gate())
        if a.case != "gate":
            names = CASES if a.case=="all" else [a.case]
            result["runs"] = [simulate(case,a.seconds,a.output) for case in names]
    payload = json.dumps(result,indent=2,allow_nan=False)
    (a.output/"summary.json").write_text(payload+"\n")
    print(payload)
    if result["status"]!="executed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
