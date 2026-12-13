"""Isaac Sim 6.2 capability checks; never evidence for a complete billet grasp.

With Isaac's python.sh or python.bat: --mode physx or --mode newton
Without Kit: --mode wheel --wheel FILE, or --mode usd-vbd
Always inspect status and scope, not just whether a JSON file exists.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import warnings
import zipfile

WHEEL_SHA256 = "4754ce429f61c9ac99b9bddfa272efe7abae575f3a3701c5ce1f6fb88b6beee3"
EDGE_M = .04
SCALE = 1 - 30e-6 * 10
STEPS = 125
DT = .001


def inventory():
    pkgs = {}
    for package in ("isaacsim", "isaacsim-kernel", "isaacsim-extscache-physics", "usd-core",
                    "newton", "warp-lang", "newton-usd-schemas"):
        try:
            pkgs[package] = md.version(package)
        except md.PackageNotFoundError:
            pkgs[package] = None
    card = None
    if shutil.which("nvidia-smi"):
        try:
            query = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                    "--format=csv,noheader"], text=True, capture_output=True, timeout=8)
            card = query.stdout.strip().splitlines() if query.returncode == 0 else query.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            card = str(exc)
    return dict(os=platform.system(), machine=platform.machine(), python=platform.python_version(),
                packages=pkgs, isaacsim_module=importlib.util.find_spec("isaacsim") is not None,
                nvidia_smi=card, linux_gpu_device_files=sorted(p.name for p in Path("/dev").glob("nvidia*")))


def wheel_check(path):
    with path.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    if sha != WHEEL_SHA256:
        raise ValueError("Expected NVIDIA isaacsim-extscache-physics 6.2.0.0 Linux x86_64 wheel")
    with zipfile.ZipFile(path) as z:
        name, = [s for s in z.namelist() if s.endswith("/omni/physics/tensors/api.py")]
        classes = ast.parse(z.read(name)).body
        result = dict(scope="Static source inspection only; no imported or running Kit.",
                      sha256=sha, source=name)
        for c in classes:
            if isinstance(c, ast.ClassDef) and c.name in ("DeformableMaterialView", "DeformableBodyView"):
                result[c.name] = [f.name for f in c.body if isinstance(f, ast.FunctionDef)
                                  and (f.name.startswith("set_") or f.name.startswith("get_rest_"))]
        if "get_rest_nodal_positions" not in result["DeformableBodyView"]:
            raise RuntimeError("Expected rest getter absent")
        result["rest_setters"] = [n for n in result["DeformableBodyView"] if n.startswith("set_rest")]
        return result


def geometry(stage, physx=False):
    from pxr import UsdGeom, UsdPhysics
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    tet = UsdGeom.TetMesh.Define(stage, "/World/Tet")
    p = [(0., 0., 0.), (EDGE_M, 0., 0.), (0., EDGE_M, 0.), (0., 0., EDGE_M)]
    tet.CreatePointsAttr().Set(p)
    tet.CreateTetVertexIndicesAttr().Set([(0, 1, 2, 3)])
    tet.CreateSurfaceFaceVertexIndicesAttr().Set([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])
    if physx:
        tri = UsdGeom.Mesh.Define(stage, "/World/Surface")
        tri.CreatePointsAttr().Set([(x+.1, y, z) for x, y, z in p[:3]])
        tri.CreateFaceVertexCountsAttr().Set([3])
        tri.CreateFaceVertexIndicesAttr().Set([0, 1, 2])
        for obj, kind, attr, indices in [
            (tet, "Volume", "restTetVtxIndices", [(0, 1, 2, 3)]),
            (tri, "Surface", "restTriVtxIndices", [(0, 1, 2)]),
        ]:
            prim = obj.GetPrim()
            for api in ("OmniPhysicsDeformableBodyAPI", "OmniPhysics"+kind+"DeformableSimAPI"):
                prim.ApplyAPI(api)
                if not prim.HasAPI(api):
                    raise RuntimeError("Not registered: "+api)
            if not UsdPhysics.CollisionAPI.Apply(prim):
                raise RuntimeError("Collider unavailable")
            if not prim.GetAttribute("omniphysics:restShapePoints").Set(obj.GetPointsAttr().Get()):
                raise RuntimeError("Cannot author rest shape")
            if not prim.GetAttribute("omniphysics:"+attr).Set(indices):
                raise RuntimeError("Cannot author rest topology")
    return tet


def update_test(model, read_state, step):
    """Change inverse rest matrix, not x. Compare free edge lengths on the same live model."""
    import numpy as np
    import warp as wp
    if model.tet_count != 1 or model.particle_count != 4:
        raise RuntimeError("TetMesh was not imported as one simulation tetrahedron")
    def lengths():
        wp.synchronize()
        q = read_state().particle_q.numpy().astype(float)
        if not np.isfinite(q).all():
            raise RuntimeError("Non-finite positions")
        return np.linalg.norm(q[1:] - q[0], axis=1)
    base = model.tet_poses.numpy().copy()
    d0 = lengths()
    for _ in range(STEPS):
        step()
    d1 = lengths()
    model.tet_poses.assign((base/SCALE).astype(np.float32))
    d2 = lengths()
    for _ in range(STEPS):
        step()
    d3 = lengths()
    return dict(steps_per_phase=STEPS, dt_s=DT, reference_edges_m=d0.tolist(),
                baseline_drift_um=((d0-d1)*1e6).tolist(), immediate_jump_um=((d1-d2)*1e6).tolist(),
                target_um=((1-SCALE)*d0*1e6).tolist(), observed_um=((d1-d3)*1e6).tolist(),
                note="Direct model.tet_poses assignment, not USDA/PhysX rest updates, no contact or thermal PDE.")


def usd_vbd():
    import newton
    import warp as wp
    from newton.usd import SchemaResolverNewton, SchemaResolverPhysx
    from pxr import Usd
    if (newton.__version__, wp.__version__) != ("1.6.1", "1.17.0"):
        raise RuntimeError("Use newton==1.6.1 and warp-lang==1.17.0")
    wp.init()
    wp.set_device("cpu")
    stage = Usd.Stage.CreateInMemory()
    geometry(stage)
    builder = newton.ModelBuilder(gravity=(0., 0., 0.))
    builder.default_tet_density = 2700.
    E, nu = 20.2e9, .42
    builder.default_tet_k_mu = E/(2*(1+nu))
    builder.default_tet_k_lambda = E*nu/((1+nu)*(1-2*nu))
    newton.solvers.SolverVBD.register_custom_attributes(builder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        builder.add_usd(source=stage, only_load_enabled_rigid_bodies=True,
                        force_position_velocity_actuation=True,
                        schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx()])
    builder.color()
    model = builder.finalize("cpu")
    solver = newton.solvers.SolverVBD(model, iterations=20, particle_enable_tile_solve=False)
    state, tmp = model.state(), model.state()
    control = model.control()
    def step():
        nonlocal state, tmp
        state.clear_forces()
        solver.step(state, tmp, control, None, DT)
        state, tmp = tmp, state
    return dict(scope="Standalone CPU Newton USD -> VBD, NOT Isaac Sim/Kit or PhysX.",
                usd_version=Usd.GetVersion(), solver=type(solver).__name__,
                warnings=[str(w.message) for w in caught], results=update_test(model, lambda: state, step))


def kit(mode):
    from isaacsim import SimulationApp
    extra = ["--/exts/isaacsim.core.simulation_manager/default_engine="+mode]
    if mode == "newton":
        extra += ["--enable", "isaacsim.physics.newton", "--enable", "isaacsim.physics.newton.tensors"]
    app = SimulationApp({"headless": True, "extra_args": extra})
    try:
        import omni.usd
        from isaacsim.core.version import get_version
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import UsdPhysics
        v = get_version()[0]
        if not v.startswith("6.2.0"):
            raise RuntimeError("Expected Isaac 6.2.0; observed "+v)
        omni.usd.get_context().new_stage()
        app.update()
        if SimulationManager.get_active_physics_engine() != mode:
            SimulationManager.switch_physics_engine(mode)
        if SimulationManager.get_active_physics_engine() != mode:
            raise RuntimeError("Engine not active: "+mode)
        stage = omni.usd.get_context().get_stage()
        geometry(stage, physx=mode=="physx")
        if mode == "physx":
            from omni.physics.tensors.api import DeformableBodyView
            UsdPhysics.Scene.Define(stage, "/World/Scene")
            return dict(scope="Kit PhysX schema authoring + tensor API inspection only, no dynamics.",
                        isaac=v, body_view=[m for m in dir(DeformableBodyView)
                                           if m.startswith(("get_rest_", "set_"))],
                        mesh_schemas={p:stage.GetPrimAtPath(p).GetAppliedSchemas()
                                      for p in ("/World/Tet", "/World/Surface")})
        from isaacsim.core.simulation_manager.impl.vbd_scene import NewtonVbdScene
        import isaacsim.physics.newton as ext
        scene = NewtonVbdScene("/World/Scene")
        scene.set_gravity((0., 0., -9.81))
        scene.set_enabled_gravity(False)
        scene.set_dt(DT)
        ext.configure_newton(ext.NewtonConfig(use_cuda_graph=False, time_step_app=False,
                                              solver_cfg=ext.VBDSolverConfig(particle_enable_tile_solve=False)))
        ext.acquire_physics_interface().force_load_physics_from_usd("cpu")
        ns = ext.acquire_stage()
        if not ns.initialized or type(ns.solver).__name__ != "SolverVBD":
            raise RuntimeError("Newton VBD initialization did not succeed")
        return dict(scope="Isaac-hosted Newton VBD, free USD tetrahedron, default material.",
                    isaac=v, results=update_test(ns.model, lambda: ns.state_0, lambda: ns.step_sim(DT)))
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["physx","newton","wheel","usd-vbd"], default="physx")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode=="wheel" and not args.wheel:
        parser.error("--mode wheel requires --wheel FILE")
    env = inventory()
    report = dict(mode=args.mode, env=env, status="not_run")
    sys.argv = sys.argv[:1]
    try:
        if args.mode=="wheel":
            report.update(wheel_check(args.wheel))
        elif args.mode=="usd-vbd":
            report.update(usd_vbd())
        elif not env['isaacsim_module']:
            raise ModuleNotFoundError("Isaac Sim missing; launch with Isaac Sim 6.2 python.sh/python.bat")
        else:
            report.update(kit(args.mode))
        report.update(status="completed")
    except Exception as exc:
        report.update(status="blocked" if isinstance(exc, ImportError) else "failed",
                      reason=type(exc).__name__+": "+str(exc))
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result+"\n",encoding="utf-8")
    print(result)
    return 0 if report["status"]=="completed" else 2


if __name__=="__main__":
    raise SystemExit(main())
