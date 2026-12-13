"""Isaac 6.2 standalone PhysX collider gate; requires a working Kit installation.

This proposes a target test, not a claim of successful runtime resize. A free
horizontal cylinder settles on an immovable floor. Only cylinder radius is
authored; a successful update is measured in the physics tensor, not the USD
radius or the rendered geometry. No stop/reset between radius changes.
"""
import argparse
import json
from pathlib import Path



def probe(device):
    import numpy as np
    from isaacsim import SimulationApp

    app = SimulationApp({"headless":True})
    try:
        import omni.usd
        from isaacsim.core.simulation_manager import PhysxScene, SimulationManager as SM
        from isaacsim.core.version import get_version
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        version = get_version()[0]
        if not version.startswith("6.2.0"):
            raise RuntimeError("Expected Isaac Sim 6.2.0; found "+version)
        context = omni.usd.get_context()
        context.new_stage()
        app.update()
        if SM.get_active_physics_engine() != "physx":
            SM.switch_physics_engine("physx")
        if SM.get_active_physics_engine() != "physx":
            raise RuntimeError("PhysX was not activated")
        stage = context.get_stage()
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.Xform.Define(stage, "/World")
        scene = PhysxScene("/World/Scene")
        scene.set_gravity((0.,0.,-9.81))
        floor = UsdGeom.Cube.Define(stage,"/World/Floor")
        floor.CreateSizeAttr(1.)
        floor.AddTranslateOp().Set(Gf.Vec3d(0.,0.,-.010))
        floor.AddScaleOp().Set(Gf.Vec3d(.5,.5,.020))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        floor_shape=PhysxSchema.PhysxCollisionAPI.Apply(floor.GetPrim())
        floor_shape.CreateRestOffsetAttr(0.)
        floor_shape.CreateContactOffsetAttr(.0005)
        billet = UsdGeom.Cylinder.Define(stage,"/World/Billet")
        billet.CreateAxisAttr(UsdGeom.Tokens.y)
        billet.CreateHeightAttr(.10)
        radius = billet.CreateRadiusAttr(.020)
        billet.AddTranslateOp().Set(Gf.Vec3d(0.,0.,.023))
        prim = billet.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.339292)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
        shape = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        shape.CreateRestOffsetAttr(0.)
        shape.CreateContactOffsetAttr(.0005)
        # 6.2's setup_simulation sets dt/device, but does not create a tensor view.
        # Initialize once only. Do not restart physics on subsequent size edits.
        app.update()
        SM.setup_simulation(dt=.001,device=device)
        SM.initialize_physics()
        view = SM.get_physics_simulation_view()
        if view is None:
            raise RuntimeError("No physics view was created")
        body = view.create_rigid_body_view("/World/Billet")

        if body.count != 1:
            raise RuntimeError("Expected exactly one free cylinder")
        actual_device=str(SM.get_device())
        if (device=="cpu") != (actual_device=="cpu"):
            raise RuntimeError(f"Requested {device}, got {actual_device}")
        def get_z():
            if not body.check():
                raise RuntimeError("Radius update invalidated the rigid body view")
            x = body.get_transforms()
            return float(x.numpy()[0,2] if hasattr(x,"numpy") else x[0,2])

        result = []
        for diam_change_um in (0.,600.,0.,24.,12.,0.):
            requested=.020 - diam_change_um*.5e-6
            if not radius.Set(requested) or abs(float(radius.Get())-requested)>1e-10:
                raise RuntimeError("USD radius authoring failed")
            # Flush notification without authoring a pose or rebuilding the stage.
            app.update()
            SM.step(steps=800)
            track = []
            for _ in range(5):
                SM.step(steps=20)
                track.append(get_z())
            result.append(dict(shrink_um=diam_change_um,stage_radius_m=float(radius.Get()),physics_center_m=float(np.median(track)),
                               measurement_range_um=1e6*(max(track)-min(track))))
        initial = result[0]["physics_center_m"]
        for row in result:
            row["measured_radius_loss_um"] = 1e6*(initial-row["physics_center_m"])
        baseline = abs(initial-.020)<50e-6
        coarse = abs(result[1]["measured_radius_loss_um"]-300.) <= 50.
        settled = all(row["measurement_range_um"]<=2. for row in result)
        recovered = max(abs(result[i]["measured_radius_loss_um"]) for i in (2,5)) <= 2.
        micro = all(abs(result[i]["measured_radius_loss_um"]-result[i]["shrink_um"]*.5)<=2.
                    for i in (3,4))
        return dict(status="executed",engine="physx",device=actual_device,version=version,baseline=baseline,
                    scope="single freely supported rigid cylinder; no pads or heat",
                    coarse_resize=coarse,settled=settled,recovered=recovered,micrometre_gate=micro,
                    passed=all((baseline,coarse,settled,recovered,micro)),rows=result)
    finally:
        app.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    import sys
    sys.argv=sys.argv[:1]  # do not forward script-specific arguments to Kit
    try:
        r = probe(a.device)
    except (ImportError, SystemExit) as e:
        reason=str(e)
        if "EULA" in reason:
            reason="Kit did not start: NVIDIA Omniverse EULA not accepted."
        r = dict(status="blocked",device=a.device,reason=reason)
    except Exception as e:
        r = dict(status="failed",device=a.device,reason=type(e).__name__+": "+str(e))
    print(json.dumps(r,indent=2,allow_nan=False))
    if a.output is not None:
        a.output.parent.mkdir(exist_ok=True,parents=True)
        a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    return 0 if r.get("passed") else 2


if __name__=="__main__":
    raise SystemExit(main())

