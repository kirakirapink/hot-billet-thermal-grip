"""Warp: analytical sphere--box contacts sampled along a horizontal cylinder."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp

from cylinder_mechanical import _MODEL
from cylinder_thermal import CylinderConfig, CylinderThermal
from mechanical import _ramp

D0, LENGTH, PAD = .040, .100, .040
MASS = 2700*math.pi*(D0/2)**2*LENGTH


def make_model(*, positions=2, diameter=D0, offset=.0002, skew=math.radians(.17),
               ratio=100., timeconst=.004, pad=PAD, friction=.18):
    """The original finite cylinder remains the floor collider and mass carrier.
    A row of massless spheres contacts the jaws only, sampling the same radius
    at fixed axial locations. It is an approximation, not a cylinder-box pair.
    """
    root = ET.parse(_MODEL).getroot()
    opt = root.find("option")
    opt.set("impratio",str(ratio))
    body = root.find(".//body[@name='billet']")
    body.set("pos",f"{offset} 0 {D0/2}")
    body.set("quat",f"{math.cos(skew/2)} 0 0 {-math.sin(skew/2)}")
    cylinder = body.find("geom[@name='billet_cylinder']")
    cylinder.set("size",f"{diameter/2} {LENGTH/2}")
    cylinder.set("mass",str(MASS))
    contacts = root.find("contact")
    for side in ("left","right"):
        root.find(f".//geom[@name='pad_{side}']").set("size",f".004 {pad/2} .015")
    if positions:
        # Two axial Gauss locations reproduce the second moment of a uniform
        # line load. Contact reactions are independently solved, not prescribed.
        locations = np.polynomial.legendre.leggauss(positions)[0]*pad/2
        for i,y in enumerate(locations):
            ET.SubElement(body, "geom",name=f"sample_{i}",type="sphere",
                          pos=f"0 {y} 0",size=str(diameter/2),density="0",
                          rgba="0 0 0 0",contype="0",conaffinity="0")
        for side in ("left","right"):
            pair = contacts.find(f"pair[@name='{side}_contact']")
            contacts.remove(pair)
            for i in range(positions):
                p = copy.deepcopy(pair)
                p.set("name",f"{side}_{i}")
                p.set("geom2",f"sample_{i}")
                p.set("friction",f"{friction} {friction} 0 0 0")
                p.set("solref",f"{timeconst} 1")
                contacts.append(p)
    m = mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    np.testing.assert_allclose(m.body("billet").mass[0], MASS, rtol=1.e-10)
    return m


CASES = ("fixed", "shrink", "rescue")
DT = .001
BLOCK = 20
MAX_CONTACT = 12


class LineBatch:
    """Three independent worlds; no integration reset during radius updates."""

    def __init__(self, *, pad=PAD, aligned=False, worlds=len(CASES)):
        host = make_model(pad=pad, **({"skew":0., "offset":0.} if aligned else {}))
        self.host = host
        hd = mj.MjData(host)
        mj.mj_forward(host,hd)
        self.n = n = worlds
        fields = ("geom_size","geom_aabb","geom_rbound","body_inertia",
                  "body_invweight0","dof_invweight0","actuator_acc0")
        self.m = m = mjw.put_model(host,batch_sizes={f:n for f in fields})
        if hasattr(m, "stat"):  # 3.12 exposes a per-model normalization statistic
            m.stat.meaninertia = wp.array(np.repeat(m.stat.meaninertia.numpy()[:1],n),dtype=wp.float32)
        self.d = mjw.put_data(host,hd,nworld=n,nconmax=MAX_CONTACT,njmax=48)
        self.c = host.geom("billet_cylinder").id
        self.b = host.body("billet").id
        self.sample = [host.geom(f"sample_{i}").id for i in range(2)]
        self.pads = [host.geom("pad_"+s).id for s in ("left","right")]
        self.table = host.geom("platen").id
        self.pad = pad
        self.free = int(host.joint("billet_free").qposadr[0])
        self.jaws = [int(host.joint("jaw_"+s).qposadr[0]) for s in ("left","right")]
        self.lift = int(host.joint("lift_z").qposadr[0])
        self.closure = [host.actuator("close_"+s).id for s in ("left","right")]
        self.up = host.actuator("lift_cmd").id
        self.reach = host.actuator("reach_cmd").id
        self.ctrl = np.zeros((n,host.nu), np.float32)
        self.ids = wp.array(np.arange(n*MAX_CONTACT,dtype=np.int32),dtype=wp.int32)
        self.wrench = wp.zeros(n*MAX_CONTACT,dtype=wp.spatial_vector)
        self.diameters = np.full(n,D0)
        self.i = 0
        mjw.forward(m,self.d)

    def resize(self, diameters):
        """Update both collision representations and all their bounds before solving."""
        if not np.all((diameters >= .9*D0) & (diameters <= D0+1.e-12)):
            raise ValueError("diameter outside the cooling-only range")
        m = self.m
        size = m.geom_size.numpy().copy()
        aabb = m.geom_aabb.numpy().copy()
        rb = m.geom_rbound.numpy().copy()
        inertia = m.body_inertia.numpy().copy()
        r = diameters/2
        size[:,self.c,0] = r
        aabb[:,self.c,1,:2] = r[:,None]
        rb[:,self.c] = np.hypot(r,LENGTH/2)
        for cid in self.sample:
            size[:,cid,0] = r
            aabb[:,cid,1,:] = r[:,None]
            rb[:,cid] = r
        inertia[:,self.b,:2] = (MASS*(3*r*r+LENGTH**2)/12)[:,None]
        inertia[:,self.b,2] = MASS*r*r/2
        m.geom_size.assign(size)
        m.geom_aabb.assign(aabb)
        m.geom_rbound.assign(rb)
        m.body_inertia.assign(inertia)
        mjw.set_const(m,self.d)
        actual = m.geom_size.numpy()[:,[self.c,*self.sample],0]
        boxes = m.geom_aabb.numpy()[:,[self.c,*self.sample],1,0]
        if (np.max(np.abs(actual-r[:,None])) > 3e-9 or
                np.max(np.abs(boxes-r[:,None])) > 3e-9 or
                np.max(np.abs(m.geom_rbound.numpy()-rb)) > 1.e-7):
            raise RuntimeError("collision size or bounds not updated")
        self.diameters = 2.*actual[:,0].astype(float)

    def contacts(self):
        d = self.d
        mjw.contact_force(self.m,d,self.ids,False,self.wrench)
        n = int(d.nacon.numpy()[0])
        if n>MAX_CONTACT*self.n or d.overflow.numpy().any():
            raise RuntimeError("MJWarp contact allocation or dynamics overflow")
        forces = self.wrench.numpy()[:n,0]
        if not np.isfinite(forces).all():
            raise FloatingPointError("nonfinite force")
        pairs = d.contact.geom.numpy()[:n]
        worlds = d.contact.worldid.numpy()[:n]
        points = d.contact.pos.numpy()[:n]
        loads = np.zeros((self.n,3))
        moments = np.zeros((self.n,2,3))
        center = d.xpos.numpy()[:,self.b]
        for j, (a,b) in enumerate(pairs):
            w, force = worlds[j], max(0., float(forces[j]))
            if a==self.table or b==self.table:
                loads[w,2] += force
                continue
            side = 0 if a==self.pads[0] or b==self.pads[0] else 1
            loads[w,side] += force
            moments[w,side] += force*(points[j]-center[w])
        return loads,moments

    def step(self, closure, lift, reach=0.):
        """Apply one per-jaw target and one vertical command per world in metres."""
        if not (np.all((closure >= -.002) & (closure <= .017)) and 0 <= lift <= .12 and -.080 <= reach <= .020):
            raise ValueError("actuator target outside travel")
        self.ctrl[:,self.closure] = closure[:,None]
        self.ctrl[:,self.up] = lift
        self.ctrl[:,self.reach] = reach
        self.d.ctrl.assign(self.ctrl)
        mjw.step(self.m,self.d)
        self.i += 1
        return self.contacts()


def run(output, seconds, factor=1, pad=PAD, rescue_um=160.):
    cfg = CylinderConfig(overlap_m=pad)
    thermal = [CylinderThermal(cfg) for _ in CASES]
    rig = LineBatch(pad=pad)
    count = round(seconds/(BLOCK*DT))
    rows = [[] for case in CASES]
    event = [dict(lifted=False,first_1mm_s=None,first_20mm_s=None,landed_s=None) for _ in CASES]
    best = np.full(len(CASES),np.inf)
    rot = np.empty(9)
    timing = []
    triggered = None
    for block in range(count):
        tic = time.perf_counter()
        if block:
            rig.resize(np.array([D0,thermal[1].state.diameter_m,thermal[2].state.diameter_m]))
        # Rescue is a command intervention, not a weld or a change to friction.
        if triggered is None and (D0-rig.diameters[2]) >= 15e-6:
            triggered = rig.i*DT
        summed = np.zeros((len(CASES),3))
        for _ in range(BLOCK):
            t = rig.i*DT
            cmd = np.full(len(CASES),.012115*_ramp(t,.2,.8))
            if triggered is not None:
                cmd[2] += (rescue_um-115.)*1e-6*_ramp(t,triggered,triggered+.040)
            loads, moments = rig.step(cmd,.080*_ramp(t,1.,1.8))
            summed += loads
            q = rig.d.qpos.numpy().astype(float)
            if not np.isfinite(q).all():
                raise FloatingPointError("invalid pose")
            z = q[:,rig.free+2]
            lift = q[:,rig.lift]
            slip = D0/2 + lift - z
            for j,e in enumerate(event):
                if z[j]>.062 and lift[j]>.045 and min(loads[j,:2])>0 and loads[j,2]<.25*MASS*9.81:
                    e["lifted"]=True
                if e["lifted"]:
                    best[j] = min(slip[j],best[j])
                    for mm in (1,20):
                        key = f"first_{mm}mm_s"
                        if e[key] is None and slip[j]-best[j]>=mm*.001:
                            e[key] = rig.i*DT
                            e[f"diam_loss_at_{mm}mm_um"] = (D0-rig.diameters[j])*1.e6
                    if e["first_20mm_s"] and not e["landed_s"] and z[j]<.021 and loads[j,2]>.75*MASS*9.81:
                        e["landed_s"] = rig.i*DT
        means = summed/BLOCK
        quats = rig.d.xquat.numpy()[:,rig.b].astype(float)
        for j,case in enumerate(CASES):
            mj.mju_quat2Mat(rot,quats[j])
            local = moments[j] @ rot.reshape(3,3)
            angles = tuple(math.atan2(local[k,2],local[k,0]) % math.tau
                           if loads[j,k] > 0 else math.pi*(1-k) for k in range(2))
            # The axial thermal approximation is valid only within pad coverage.
            y = q[j,rig.free+1]
            halfspan = .5*LENGTH*abs(rot[4])
            overlap = max(0.,min(.5*pad,y+halfspan)-max(-.5*pad,y-halfspan))
            iterations = factor if block*BLOCK*DT >= 2. else 1
            for _ in range(iterations):
                s = thermal[j].step(BLOCK*DT,*means[j,:2],angles_rad=angles,overlap_m=(overlap,overlap))
            rows[j].append(dict(t_s=rig.i*DT,thermal_s=s.time_s,case=case,
                   closure_um=(cmd[j]-.012)*1e6,temperature_c=s.mean_c,
                   thermal_shrink_um=1000.*s.shrink_mm,collider_shrink_um=(D0-rig.diameters[j])*1e6,
                   height_mm=z[j]*1000,axial_mm=y*1000,slip_mm=slip[j]*1000,
                   gap_mm=1000*(.064-sum(q[j,rig.jaws])),left_n=means[j,0],right_n=means[j,1],
                   support_n=means[j,2],friction_margin_n=.18*sum(means[j,:2])-MASS*9.81,
                   angle_left_rad=angles[0],angle_right_rad=angles[1],
                   left_contact_w=s.heat_w[0],right_contact_w=s.heat_w[1],
                   energy_error_j=s.energy_error_j))
        timing.append(time.perf_counter()-tic)
        if (block+1)%50==0:
            print(f"t={rig.i*DT:.1f}, T-clock={s.time_s:.2f}, z(mm)={np.round(z*1000,3)}, "
                  f"ΔD(µm)={np.round(1e6*(D0-rig.diameters),3)}, F(N)={np.round(means[:,0],3)}",flush=True)
    results=[]
    output.mkdir(exist_ok=True,parents=True)
    for j,case in enumerate(CASES):
        with (output/(case+".csv")).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[j][0])
            writer.writeheader()
            writer.writerows(rows[j])
        results.append(dict(case=case,**event[j],final=rows[j][-1],
                       max_energy_error_j=max(abs(x["energy_error_j"]) for x in rows[j])))
    result = dict(backend="mjwarp",version=mjw.__version__,warp=wp.__version__,mujoco=mj.__version__,
                  device=str(wp.get_device()),timestep_s=DT,control_interval_s=BLOCK*DT,
                  thermal_factor_after_2s=factor,worlds=3,positions=2,pad_mm=1000*pad,
                  fixed_overtravel_um=115.,rescue_target_um=rescue_um,rescue_trigger_s=triggered,
                  wall_s=sum(timing),batch_interval_p95_ms=1000*float(np.percentile(timing,95)),
                  results=results)
    payload=json.dumps(result,indent=2,allow_nan=False)
    (output/"summary.json").write_text(payload+"\n")
    print(payload)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seconds",type=float,default=50.)
    p.add_argument("--thermal-factor",type=int,default=1,help="After 2 s only. A factor above one is NOT physical time.")
    p.add_argument("--pad-mm",type=float,default=40.)
    p.add_argument("--output",type=Path,default=Path("runs/mjwarp_line"))
    a=p.parse_args()
    if not (0.02<=a.seconds<=600 and 1<=a.thermal_factor<=100 and 5<=a.pad_mm<=40):
        p.error("seconds [0.02,600], thermal factor [1,100], pad [5,40] mm")
    if os.environ.get("WARP_CACHE_PATH"):
        wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    wp.init()
    if a.device not in [str(d) for d in wp.get_devices()]:
        p.error("requested device unavailable; no fallback")
    wp.set_device(a.device)
    run(a.output,a.seconds,a.thermal_factor,a.pad_mm*.001)


if __name__=="__main__":
    main()
