"""Prescribed isotropic thermal strain -> VBD/XPBD tet motion -> soft collision.

python -m benchmarks.newton_tet_gate --output runs/tet_gate.json
Fixed 39.995 mm jaw gap, gravity off. No visual geometry or commanded
particle displacements. This is a solver/contact diagnostic, not a pickup.
"""
import argparse
import json
from pathlib import Path

import newton as nt
import numpy as np
import warp as wp

from benchmarks.newton_probe import R, RHO, E, NU, DT, MU, mesh, solver_for


def check(backend, feedback):
    b = nt.ModelBuilder(gravity=(0., 0., 0.))
    cfg = nt.ModelBuilder.ShapeConfig(density=7800., mu=MU, ke=2e6, kd=.001,
                                      margin=0., gap=0.)
    for sign in (-1, 1):
        tf = wp.transform(wp.vec3(sign*(R+.004-2.5e-6), 0., 0.), wp.quat_identity())
        body = b.add_body(xform=tf, is_kinematic=True)
        b.add_shape_box(body, hx=.004, hy=.020, hz=.015, cfg=cfg)
    nodes, tets = mesh()
    b.add_soft_mesh(pos=wp.vec3(0.), rot=wp.quat_identity(), vel=wp.vec3(0.),
                    scale=1., vertices=nodes.tolist(), indices=tets.ravel().tolist(),
                    density=RHO, k_mu=E/(2*(1+NU)), k_lambda=E*NU/((1+NU)*(1-2*NU)),
                    k_damp=0., particle_radius=1e-6, tri_ke=0., tri_ka=0.,
                    tri_kd=0., add_surface_mesh_edges=False)
    if backend == "vbd":
        b.color()
    m = b.finalize()
    m.soft_contact_mu = MU
    m.soft_contact_ke = 2e6
    m.soft_contact_kd = .001
    solver = solver_for(backend, m, 8, .1)
    ctrl = m.control()
    s, out = m.state(), m.state()
    pipe = nt.CollisionPipeline(m, soft_contact_gap=0.)
    contacts = pipe.contacts()
    nt.eval_fk(m, m.joint_q, m.joint_qd, s)
    jaws = s.body_q.numpy().copy()
    ref = m.tet_poses.numpy().copy()
    deformations = []
    for target in [0., 12., 24., 0.]:
        scale = 1-target*1e-6/(2*R)
        m.tet_poses.assign((ref/scale).astype(np.float32))
        for i in range(20):
            s.clear_forces()
            pipe.collide(s, contacts)
            solver.step(s, out, ctrl, contacts if feedback else None, DT)
            s, out = out, s
        pipe.collide(s, contacts)
        count = int(contacts.soft_contact_count.numpy()[0])
        xyz = s.particle_q.numpy().astype(float)
        if not np.isfinite(xyz).all():
            raise ArithmeticError('Nonfinite deformable state')
        jaw_motion = float(np.max(abs(jaws-s.body_q.numpy())))
        deformations.append(dict(target_diameter_loss_um=target,
            x_loss_um=float((2*R-np.ptp(xyz[:, 0]))*1e6),
            center_x_um=float(.5*(xyz[:, 0].max()+xyz[:, 0].min())*1e6),
            contact_count=count,
            max_jaw_pose_delta=jaw_motion))
    counts = [r['contact_count'] for r in deformations]
    return dict(backend=backend, contacts_fed_to_solver=feedback,
                gap_mm=39.995, particle_radius_um=1., dt_s=DT,
                iterations=8, frame_steps=20, soft_body_relaxation=.1 if backend=='xpbd' else None,
                frames=deformations,
                contact_switch_ok=(counts[0]>0 and counts[1]==counts[2]==0 and counts[3]>0),
                jaws_fixed=max(f['max_jaw_pose_delta'] for f in deformations)<1e-8)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('runs/tet_gate.json'))
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    wp.init()
    wp.set_device(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = dict(newton=nt.__version__, warp=wp.__version__, device=str(wp.get_device()), checks=[])
    for name in ['vbd', 'xpbd']:
        for feedback in [False, True]:
            result = check(name, feedback)
            print(json.dumps(result, allow_nan=False), flush=True)
            data['checks'].append(result)
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')

