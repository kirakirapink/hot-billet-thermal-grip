"""Standalone pinned Newton VBD transport experiment (no viewer, no Isaac).

Run from the repository root using Python 3.12:
    python -m pip install newton==1.6.1 warp-lang==1.17.0
    python -m benchmarks.newton_dynamic --output runs/newton_dynamic

The native control can fail gravity support. In the hybrid cases Newton
solves the deformable nodes, contacts and friction; an explicit coarse
translation solve enforces linear momentum. Jaw poses are control INPUTS.
No pose, lift, release, or temperature trajectory is applied to the billet.
The temperature solution advances once every 20 ms from solver loads,
except in explicitly accelerated sensitivity cases (128 thermal steps per
mechanics block from t=2.1 s). The thermal and mechanical clocks then differ.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import time

import newton as nt
import numpy as np
import warp as wp

from benchmarks.newton_probe import mesh, R, E, NU, MU
from cylinder_thermal import CylinderConfig, CylinderThermal

CASES = ("native", "hold", "open", "cold", "fixed", "half_dt",
         "accelerated", "accelerated_fixed", "accelerated_half_dt")
G = np.array([0., 0., -9.81])
BLOCK_S = .02
SECTORS, AXIAL = 16, 6


def ramp(t, a, b):
    u = min(1., max(0., (t-a)/(b-a)))
    return u*u*(3-2*u)


class DynamicTrial:
    """Use advance() with open/close and lift targets (metres per jaw)."""

    def __init__(self, case):
        if case not in CASES:
            raise ValueError(case)
        self.project = case != 'native'
        self.thermal_feedback = case not in ('fixed', 'accelerated_fixed')
        self.accelerated = case.startswith('accelerated')
        self.nsteps = 40 if case.endswith('half_dt') else 20
        self.dt = BLOCK_S/self.nsteps
        self.cfg = CylinderConfig(jaw_initial_c=25. if case == 'cold' else 500.)
        self.thermal = CylinderThermal(self.cfg)
        builder = nt.ModelBuilder(gravity=tuple(G.tolist()))
        # Three co-linear nodes per pad face. 30 kN/m per point approximates
        # 90 kN/m combined pad compliance only when all three touch.
        mat = nt.ModelBuilder.ShapeConfig(density=7800., mu=MU, ke=30000., kd=20.,
                                          margin=0., gap=0.)
        for sign in (-1, 1):
            tf = wp.transform(wp.vec3(sign*(R+.004+.012), 0., R), wp.quat_identity())
            jaw = builder.add_body(xform=tf, is_kinematic=True)
            builder.add_shape_box(jaw, hx=.004, hy=.020, hz=.015, cfg=mat)
        floor = wp.transform(wp.vec3(0., 0., -.005), wp.quat_identity())
        builder.add_shape_box(-1, xform=floor, hx=.25, hy=.15, hz=.005, cfg=mat)

        self.nodes, tets = mesh(SECTORS, AXIAL)
        v = self.nodes[tets]
        volume = np.linalg.det(v[:, 1:]-v[:, :1]).sum()/6.
        # The inscribed polygon misses some volume. Normalize the nodal mass
        # to the common cylinder mass rather than using it as an easier lift.
        builder.add_soft_mesh(
            pos=wp.vec3(.0002, 0., R+.000001),
            rot=wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), -math.radians(.17)),
            vel=wp.vec3(0.), scale=1., vertices=self.nodes.tolist(),
            indices=tets.ravel().tolist(), density=self.cfg.mass_kg/volume,
            k_mu=E/(2*(1+NU)), k_lambda=E*NU/((1+NU)*(1-2*NU)),
            k_damp=0., tri_ke=0., tri_ka=0., tri_kd=0.,
            add_surface_mesh_edges=False, particle_radius=1e-6)
        builder.color()
        self.model = m = builder.finalize()
        m.soft_contact_mu, m.soft_contact_ke, m.soft_contact_kd = MU, 30000., 20.
        self.iterations = 4 if self.project else 8
        self.solver = nt.solvers.SolverVBD(
            m, iterations=self.iterations, friction_epsilon=.001,
            particle_enable_tile_solve=False, rigid_compliant_alm=True,
            integrate_with_external_rigid_solver=True)
        self.ctrl = m.control()
        self.s, self.out = m.state(), m.state()
        self.pipe = nt.CollisionPipeline(m, soft_contact_gap=.0002)
        self.contacts = self.pipe.contacts()
        nt.eval_fk(m, m.joint_q, m.joint_qd, self.s)
        self.jaws = self.s.body_q.numpy().copy()
        self.rest = m.tet_poses.numpy().copy()
        self.mass = m.particle_mass.numpy().astype(float)
        self.half_g = (-.5*self.mass[:, None]*G).astype(np.float32)
        self.tick = 0
        self.closure, self.lift = 0., 0.
        self.peak_correction_m = 0.
        self.mid = (AXIAL//2)*(SECTORS+1)+1
        if abs(self.mass.sum()-self.cfg.mass_kg) > 1e-6:
            raise RuntimeError('unexpected mass')

    def _loads(self):
        # Pinned 1.6.1 SolverVBD gathers each particle's external contact
        # force (final iteration) separately from internal tet elasticity.
        # No self contact, springs or auxiliary constraints in this model.
        # Reject multi-shape particles: their aggregate cannot be separated.
        f = np.zeros((3, 3))
        local = np.zeros((2, 2))
        nc = int(self.contacts.soft_contact_count.numpy()[0])
        if nc:
            ip = self.contacts.soft_contact_indices.numpy()[:nc, 0]
            shape = self.contacts.soft_contact_shape.numpy()[:nc]
            if len(np.unique(ip)) != nc or np.any(ip < 0):
                raise RuntimeError('expected one particle-shape interaction per particle')
            fp = self.solver.particle_forces.numpy()[ip]
            n = self.contacts.soft_contact_normal.numpy()[:nc]
            normal = np.maximum(0., np.sum(fp*n, axis=1))
            np.add.at(f, shape, fp)
            jaw = shape < 2
            np.add.at(local, shape[jaw], self.nodes[ip[jaw]][:, [0, 2]]*normal[jaw, None])
            loads = np.bincount(shape, weights=normal, minlength=3)
        else:
            loads = np.zeros(3)
        return f, loads, local

    def _step(self, closure, lift):
        s, out = self.s, self.out
        half_gap = R+.012-closure
        self.jaws[:, 0] = [-half_gap-.004, half_gap+.004]
        self.jaws[:, 2] = R+lift
        # External-rigid mode: input and output rigid poses define jaw
        # velocity. Only the two jaw bodies are commanded, not the nodes.
        out.body_q.assign(self.jaws)
        s.clear_forces()
        if self.project:
            old = np.average(s.particle_q.numpy().astype(float), axis=0, weights=self.mass)
            v0 = np.average(s.particle_qd.numpy().astype(float), axis=0, weights=self.mass)
            # Sample contact at x + dt*v + .5*g*dt^2 instead of a whole
            # gravity kick. The full kick is applied exactly once below.
            s.particle_f.assign(self.half_g)
        self.pipe.collide(s, self.contacts)
        self.solver.step(s, out, self.ctrl, self.contacts, self.dt)
        f, loads, local = self._loads()
        if self.project:
            x = out.particle_q.numpy().astype(float)
            v = out.particle_qd.numpy().astype(float)
            v1 = v0 + self.dt*(G+f.sum(axis=0)/self.mass.sum())
            goal = old + .5*self.dt*(v0+v1)
            correction = goal - np.average(x, axis=0, weights=self.mass)
            self.peak_correction_m = max(self.peak_correction_m, float(np.linalg.norm(correction)))
            # Translational mode only. No target pose, angle, local displacement
            # or local strain is imposed. This is NOT unmodified Newton.
            x += correction
            v += v1 - np.average(v, axis=0, weights=self.mass)
            out.particle_q.assign(x.astype(np.float32))
            out.particle_qd.assign(v.astype(np.float32))
        self.s, self.out = out, s
        self.tick += 1
        return f, loads, local

    def advance(self, closure_m, lift_m):
        """Move to this interval's target linearly over 20 ms."""
        if not (0 <= closure_m <= .013 and 0 <= lift_m <= .12):
            raise ValueError('command outside the fixture envelope')
        scale = self.thermal.state.scale if self.thermal_feedback else 1.
        self.model.tet_poses.assign((self.rest/scale).astype(np.float32))
        forces = np.zeros((3, 3))
        loads = np.zeros(3)
        loc = np.zeros((2, 2))
        for i in range(self.nsteps):
            a = (i+1)/self.nsteps
            f, normal, local = self._step(self.closure+(closure_m-self.closure)*a,
                                         self.lift+(lift_m-self.lift)*a)
            forces += f/self.nsteps
            loads += normal/self.nsteps
            loc += local
        self.closure, self.lift = closure_m, lift_m
        angles = tuple(math.atan2(z, x) if x or z else fallback
                       for (x, z), fallback in zip(loc, (math.pi, 0.)))
        # Diagnostic only, not a prediction of elapsed time. Each thermal
        # solve keeps its original step, freezing the block-average loading.
        count = 128 if self.accelerated and self.tick*self.dt > 2.1 else 1
        for _ in range(count):
            state = self.thermal.step(BLOCK_S, *loads[:2], angles_rad=angles)
        xyz = self.s.particle_q.numpy().astype(float)
        if not np.isfinite(xyz).all():
            raise ArithmeticError('nonfinite node positions')
        center = np.average(xyz, axis=0, weights=self.mass)
        # 3D distance between material endpoints, not a global AABB.
        d = np.linalg.norm(xyz[self.mid]-xyz[self.mid+SECTORS//2])
        return dict(t_s=self.tick*self.dt, thermal_t_s=state.time_s, center_x_mm=center[0]*1e3,
                    center_y_mm=center[1]*1e3, center_z_mm=center[2]*1e3,
                    lift_mm=lift_m*1000, gap_mm=64.-closure_m*2000.,
                    left_n=loads[0], right_n=loads[1], support_n=forces[2, 2],
                    jaw_vertical_n=forces[0, 2]+forces[1, 2],
                    temperature_c=state.mean_c, jaw_left_c=state.jaw_c[0],
                    jaw_right_c=state.jaw_c[1], into_jaws_j=sum(state.contact_energy_j),
                    predicted_loss_um=1e3*state.shrink_mm, applied_rest_loss_um=2e6*R*(1.-scale),
                    measured_mid_diameter_loss_um=1e6*(2*R-d),
                    thermal_balance_error_j=state.energy_error_j)


def run(case, seconds, folder):
    sim = DynamicTrial(case)
    rows, ms = [], []
    failure = None
    for i in range(round(seconds/BLOCK_S)):
        t = (i+1)*BLOCK_S
        closure = .012115*ramp(t, .2, .8)
        if case in ('open', 'half_dt'):
            closure -= .002*ramp(t, 2.1, 2.15)
        h = .080*ramp(t, 1., 1.8)
        t0 = time.perf_counter()
        r = sim.advance(closure, h)
        ms.append((time.perf_counter()-t0)*1000)
        rows.append(r)
        if r['center_z_mm'] < 0. or r['center_z_mm'] > 250.:
            failure = 'center outside fixture; no physically admissible gravity support'
            break
    with (folder/f'{case}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    last = rows[-1]
    held = [r for r in rows if r['center_z_mm']>90 and r['left_n']>0 and r['right_n']>0
            and r['support_n']<.1]
    return dict(case=case, status='invalid' if failure else 'completed', failure=failure,
                translation_projection=sim.project, strains_updated=sim.thermal_feedback,
                thermal_steps_after_2p1s=128 if sim.accelerated else 1,
                dt_s=sim.dt, iterations=sim.iterations, mass_kg=sim.mass.sum(),
                max_translation_correction_um=sim.peak_correction_m*1e6,
                first_held_s=held[0]['t_s'] if held else None,
                peak_z_mm=max(r['center_z_mm'] for r in rows),
                held_at_end=bool(held and held[-1] is last),
                returned_to_table=bool(held and last['center_z_mm']<22 and last['support_n']>1),
                max_abs_energy_error_j=max(abs(r['thermal_balance_error_j']) for r in rows),
                wall_s=sum(ms)*.001, block_p95_ms=float(np.percentile(ms, 95)),
                last=last)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/newton_dynamic'))
    p.add_argument('--seconds', type=float, default=3.)
    p.add_argument('--case', choices=[*CASES, 'all'], default='all')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if not .02 <= a.seconds <= 90.:
        p.error('seconds must be in [0.02, 90]')
    wp.init()
    wp.set_device(a.device)
    a.output.mkdir(exist_ok=True, parents=True)
    report = dict(newton=nt.__version__, warp=wp.__version__, device=str(wp.get_device()),
                  python=platform.python_version(), runs=[])
    for case in CASES if a.case=='all' else [a.case]:
        result = run(case, a.seconds, a.output)
        report['runs'].append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
        (a.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')

