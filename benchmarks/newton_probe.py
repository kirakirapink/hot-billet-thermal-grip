"""Newton CPU/CUDA numerical checks, not a thermally coupled grasp.

From the repository root, use a separate Python 3.12 environment, then:
  python -m pip install newton==1.6.1 warp-lang==1.17.0
  python -m benchmarks.newton_probe --device cpu --output runs/newton.json

The 20-step free cylinder and rigid-jaw tests are independent. One changes
stress-free tetrahedral rest frames (not particle positions); the other
changes rigid collision radii at fixed mass/inertia, not a render mesh.
Both use short imposed changes, not the full pickup, thermal map, or Isaac.
An executed case can fail a numerical check: inspect the per-case flags.
"""
import argparse, json, math, time, traceback, platform
from pathlib import Path
import numpy as np
import newton as nt
import warp as wp

R, L, RHO, MU, DT, OVER = .020, .100, 2700., .18, .001, 115e-6
E, NU = 20.2e9, .42

def mesh(n=16, nz=4):
    # Stacked triangular prisms. Each shared side follows the same diagonal.
    nodes, tets = [], []
    for y in np.linspace(-L/2, L/2, nz+1):
        nodes.append((0., y, 0.))
        for a in np.arange(n)*math.tau/n:
            nodes.append((R*math.cos(a), y, R*math.sin(a)))
    nodes = np.array(nodes, dtype=np.float64)
    stride = n+1
    for j in range(nz):
        for i in range(n):
            a,b,c = sorted([j*stride, j*stride+1+i,j*stride+1+(i+1)%n])
            d,e,f = a+stride,b+stride,c+stride
            for ids in [[a,b,c,f],[a,b,e,f],[a,d,e,f]]:
                if np.linalg.det(nodes[ids[1:]]-nodes[ids[0]]) < 0:
                    ids[1],ids[2] = ids[2],ids[1]
                tets.append(ids)
    return nodes, np.asarray(tets,np.int32)

def solver_for(name,model,iters,relaxation=.9):
    if name=='vbd':
        kwargs={'rigid_compliant_alm': True} if nt.__version__.startswith('1.6.') else {}
        return nt.solvers.SolverVBD(model,iterations=iters,particle_enable_tile_solve=False,**kwargs)
    if name=='xpbd':
        return nt.solvers.SolverXPBD(model,iterations=iters,soft_body_relaxation=relaxation)
    return nt.solvers.SolverFeatherstone(model)

def soft(name, nsteps, iters, relaxation=.9):
    b=nt.ModelBuilder(gravity=(0.,0.,0.))
    nodes,tets=mesh()
    shear=E/(2*(1+NU))
    lam=E*NU/((1+NU)*(1-2*NU))
    b.add_soft_mesh(pos=wp.vec3(0.),rot=wp.quat_identity(),vel=wp.vec3(0.),scale=1.,
        vertices=nodes.tolist(),indices=tets.ravel().tolist(),density=RHO,
        k_mu=shear,k_lambda=lam,k_damp=0.,particle_radius=1e-6,
        tri_ke=0.,tri_ka=0.,tri_kd=0.,add_surface_mesh_edges=False)
    if name=='vbd': b.color()
    m=b.finalize()
    control=m.control()
    base=m.tet_poses.numpy().copy()
    data={}
    for shrink in (0.,1.,12.,24.):
        s,o=m.state(),m.state()
        # Dm^{-1} under uniform isotropic stress-free strain. No position writes.
        scale=1-shrink*1e-6/(2*R)
        m.tet_poses.assign((base/scale).astype(np.float32))
        solver=solver_for(name,m,iters,relaxation)
        x0=s.particle_q.numpy().copy()
        assert np.allclose(x0,nodes,rtol=0,atol=2e-9)
        start=time.perf_counter()
        for step in range(nsteps):
            s.clear_forces()
            solver.step(s,o,control,None,DT)
            s,o=o,s
        wp.synchronize()
        elapsed=time.perf_counter()-start
        x=s.particle_q.numpy().astype(float)
        if not np.isfinite(x).all():
            raise ArithmeticError('non-finite positions')
        diam=np.ptp(x[:,0]); d0=np.ptp(x0[:,0].astype(float))
        z=np.ptp(x[:,2]); z0=np.ptp(x0[:,2].astype(float))
        err=x-scale*x0.astype(float)
        dx,dz=float((d0-diam)*1e6),float((z0-z)*1e6)
        dy=float((np.ptp(x0[:,1].astype(float))-np.ptp(x[:,1]))*1e6)
        data[str(int(shrink))]=dict(dX_um=dx,dZ_um=dz,dY_um=dy,
            target_axial_um=shrink*L/(2*R),xyz_max_error_um=float(np.max(abs(err))*1e6),
            within_1um_diameters=max(abs(dx-shrink),abs(dz-shrink))<=1.,
            elapsed_including_possible_jit_s=elapsed)
    return dict(backend=name,mode='free_tetrahedra',vertices=len(nodes),tets=len(tets),
                density_kg_m3=RHO,mass_kg=float(m.particle_mass.numpy().sum()),
                young_pa=E,poisson=NU,iterations=iters,steps=nsteps,dt_s=DT,
                relaxation=relaxation if name=='xpbd' else None,
                all_diameters_within_1um=all(v['within_1um_diameters'] for v in data.values()),
                measurements=data)

def rigid(name,nsteps,iters,substeps=1):
    """Stationary prismatic jaws, prepositioned cylinder, no prescribed pose weld."""
    b=nt.ModelBuilder(gravity=(0.,0.,-9.81))
    cfg=nt.ModelBuilder.ShapeConfig(density=RHO,mu=MU,ke=2e6,kd=100.,margin=0.,gap=0.)
    for sign in (-1,1):
        tf=wp.transform(wp.vec3(sign*(R+.004-2.5e-6),0.,0.),wp.quat_identity())
        body=b.add_link(xform=tf,mass=.39,inertia=wp.mat33(.00033,0.,0.,0.,.00030,0.,0.,0.,.000086),
                        lock_inertia=True)
        kw={'target_pos' if nt.__version__.startswith('1.6.') else 'target_q':OVER-2.5e-6}
        j=b.add_joint_prismatic(parent=-1,child=body,parent_xform=tf,axis=wp.vec3(float(-sign),0.,0.),
                                target_ke=90000.,target_kd=380.,**kw)
        b.add_articulation([j])
        b.add_shape_box(body,hx=.004,hy=.020,hz=.015,cfg=cfg)
    billet=b.add_body()
    pose=wp.transform(wp.vec3(0.),wp.quat_from_axis_angle(wp.vec3(1.,0.,0.),math.pi/2))
    cylinder=b.add_shape_cylinder(billet,xform=pose,radius=R,half_height=L/2,cfg=cfg)
    if name=='vbd': b.color()
    m=b.finalize()
    ctrl=m.control()
    pipe=nt.CollisionPipeline(m)
    contacts=pipe.contacts()
    scales=m.shape_scale.numpy().copy()
    def radius(dr):
        shape=scales.copy()
        shape[cylinder,0]=R-dr*1e-6/2
        m.shape_scale.assign(shape)
    s=m.state()
    nt.eval_fk(m,m.joint_q,m.joint_qd,s)
    # Same poses; the jaw gap is D0-5 um. Recompute physical collision pairs.
    counts=[]
    gate=(0.,5.,12.,24.,48.,0.)
    for dr in gate:
        radius(dr)
        pipe.collide(s,contacts)
        counts.append(int(contacts.rigid_contact_count.numpy()[0]))
    samples={}
    for dr in (0.,12.):
        radius(dr)
        solver=solver_for(name,m,iters)
        s=m.state(); o=m.state()
        nt.eval_fk(m,m.joint_q,m.joint_qd,s)
        init=s.body_q.numpy().copy().astype(float)
        start=time.perf_counter()
        for _ in range(nsteps*substeps):
            s.clear_forces()
            pipe.collide(s,contacts)
            solver.step(s,o,ctrl,contacts,DT/substeps)
            s,o=o,s
        wp.synchronize()
        q=s.body_q.numpy().copy().astype(float)
        if not np.isfinite(q).all():
            raise ArithmeticError('nonfinite body positions')
        samples[str(int(dr))]=dict(elapsed_including_possible_jit_s=time.perf_counter()-start,
                z_loss_mm=1e3*(init[billet,2]-q[billet,2]),
                gap_mm=1e3*(q[1,0]-q[0,0]-.008),
                contacts_before_last_step=int(contacts.rigid_contact_count.numpy()[0]))
    return dict(backend=name,mode='rigid_jaws',steps=nsteps*substeps,dt_s=DT/substeps,overtravel_um=OVER*1e6,
                iterations=None if name=='featherstone' else iters,friction=MU,
                initial_gap_um=(init[1,0]-init[0,0]-.008)*1e6,
                gate_shrink_um=gate,contacts=counts,bracket_ok=bool(counts[0]>0 and not any(counts[2:5]) and counts[-1]==counts[0]),
                cylinder_mass_kg=float(m.body_mass.numpy()[billet]),measurements=samples)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--steps',type=int,default=20,help='number of 1 ms intervals')
    p.add_argument('--iterations',type=int,default=8)
    p.add_argument('--output',type=Path,default=Path('newton-output.json'))
    p.add_argument('--modes',nargs='+',choices=['soft','rigid'],default=['soft','rigid'])
    p.add_argument('--solvers',nargs='+',choices=['vbd','xpbd','featherstone'],
                   default=['vbd','xpbd','featherstone'])
    a=p.parse_args()
    if not 0<a.steps or not 0<a.iterations:
        p.error("steps and iterations must be positive")
    wp.init()
    wp.set_device(a.device)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(newton=nt.__version__,warp=wp.__version__,numpy=np.__version__,
                python=platform.python_version(),device=str(wp.get_device()),
                cuda_devices=wp.get_cuda_device_count(),hot_diameter_m=2*R,
                length_m=L,solves_thermal_field=False,runs=[])
    for mode in a.modes:
        for name in a.solvers:
            if mode=='soft' and name=='featherstone':
                continue  # reduced-coordinate rigid solver, not a tet backend
            variants=([.9,.1] if name=='xpbd' else [.9]) if mode=='soft' else [1,8]
            for variant in variants:
                try:
                    print('Starting',mode,name,variant,flush=True)
                    run={'soft':soft,'rigid':rigid}[mode](name,a.steps,a.iterations,variant)
                    run['status']='executed'
                except Exception as e:
                    traceback.print_exc()
                    run=dict(mode=mode,backend=name,variant=variant,status='error',message=str(e))
                print(json.dumps(run,allow_nan=False),flush=True)
                report['runs'].append(run)
                a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if any(r['status']=='error' for r in report['runs']):
        raise SystemExit(1)

if __name__=='__main__':
    main()

