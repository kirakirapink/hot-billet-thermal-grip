"""CPU ovphysx: scale only a collider child, read the parent from physics.

A child scale edit can cause PhysX to recreate the collider. Views must not be
cached across the edit; every measurement below uses a new read session. The
stage and dynamic parent are never explicitly detached/restarted during a track.
This tests an external size command, not heat transfer or elastic strain.
"""
from __future__ import annotations
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import numpy as np
import ovstage
from ovphysx import PhysX, set_global_config
from ovphysx.population import physics_population_descs
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
from ovphysx.types import GlobalConfigKey, SimObjectType

from ovphysx_rigid_gate import SCENE, grade, read_xyz

PARENT="/World/Billet"
CHILD=PARENT+"/Body"
# Match the radius gate's floor and gravity; separate dynamic and geometry prims.
USD=SCENE[:SCENE.index('    def Cylinder')] + """
    def Xform "Billet" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0,0,0.023)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 0.339292
        float physxRigidBody:sleepThreshold = 0
        def Cylinder "Body" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI"]
        )
        {
            uniform token axis = "Y"
            double radius = 0.020
            double height = 0.100
            double3 xformOp:scale = (1,1,1)
            uniform token[] xformOpOrder = ["xformOp:scale"]
            float physxCollision:restOffset = 0
            float physxCollision:contactOffset = 0.0005
        }
    }
}
"""


def state(physx):
    fields=["position","orientation","linearVelocity","angularVelocity"]
    output={}
    for k in fields:
        with physx.read_sync(SimObjectType.RIGID_BODY,[k]) as result:
            for group in result.groups:
                if list(result.dictionary.get_path_strings(group.prim_list))==[PARENT]:
                    output[k]=np.asarray(group.tensors[0].numpy(),dtype=np.float64).ravel().copy()
    if set(output)!=set(fields):
        raise RuntimeError("No unique parent state")
    return output


def continuity(before,after):
    diff={k:float(np.linalg.norm(before[k]-after[k])) for k in before}
    diff["orientation"]=min(diff["orientation"],float(np.linalg.norm(
        before["orientation"]+after["orientation"])))
    return dict(position_jump_um=1e6*diff["position"],orientation_quat_jump=diff["orientation"],
                velocity_jump_m_s=diff["linearVelocity"],omega_jump_rad_s=diff["angularVelocity"])


def change_child(stage,physx,ordinal,scale,authored_z):
    # OVStage's authored parent world matrix is unmodified and not updated
    # from physics. Change only the child's radial scale in that frame.
    with ovstage.PathDictionary(stage) as paths:
        ids=paths.create_path_list_from_strings([CHILD])
        try:
            with stage.query_from_path_list(ids) as q:
                for attr,z in [("omni:xform",0.),("omni:fabric:worldMatrix",authored_z)]:
                    matrix=np.diag([scale,1.,scale,1.])
                    matrix[3,2]=z
                    tensor=ovstage.make_dltensor(
                        matrix,dtype=ovstage.DLDataType(ovstage.DLDataTypeCode.kDLFloat,64,16),
                        shape=[1],ndim=1)
                    stage.write_attribute(q,attr,ordinal,tensor,is_array=False).wait()
                stage.advance_write_floor(ordinal=ordinal).wait()
                physx.wait_task(physx.update_from_ovstage(ordinal,ordinal))
                with stage.read_attributes(q,[paths.intern_token("omni:xform")],
                                           ovstage.OrdinalRange.latest(ordinal)) as result:
                    result.wait()
                    for group in result.groups():
                        try:
                            actual=np.asarray(group.columns[0].array(0)).reshape(4,4).copy()
                        finally:
                            stage.release_group(group)
                        if not np.allclose(actual,np.diag([scale,1.,scale,1.]),rtol=0,atol=1e-10):
                            raise ArithmeticError("Unexpected child local transform")
                        return float(actual[0,0])
        finally:
            paths.destroy_path_list(ids)
    raise RuntimeError("Child readback missing")


def run(dt,moving):
    height=.250 if moving else .023
    usd=USD.replace("(0,0,0.023)",f"(0,0,{height})")
    if moving:
        usd=usd.replace("float physics:mass", """vector3f physics:velocity = (0.03,0.04,-0.1)
        vector3f physics:angularVelocity = (0,35,0)
        float physics:mass""")
    stage=ovstage.Stage("moving" if moving else "support")
    physx=PhysX()
    try:
        ovstage.population.open_usd_from_string_with_desc(
            stage,usd,ordinal=1,time=ovstage.population.DEFAULT_TIME,
            descs=physics_population_descs(rendering=True))
        stage.advance_write_floor(ordinal=1).wait()
        physx.wait_task(physx.attach_ovstage(stage,read_ordinal=1))
        rows=[]
        for i,delta in enumerate((0.,600.,0.,24.,12.,0.)):
            if moving:
                for _ in range(round(.02/dt)):
                    physx.step_sync(dt)
            before=state(physx)
            scale=change_child(stage,physx,i+1,1-delta/40000.,height) if i else 1.
            after=state(physx)
            row=dict(shrink_um=delta,radial_scale=scale,scaled_radius_m=.020*scale,
                     z_before_edit_m=float(before["position"][2]),z_after_edit_m=float(after["position"][2]),
                     **continuity(before,after))
            if moving:
                physx.step_sync(dt)
                next_state=state(physx)
                row.update(velocity_before_m_s=before["linearVelocity"].tolist(),
                           omega_before_rad_s=before["angularVelocity"].tolist(),
                           next_step_vertical_velocity_m_s=float(next_state["linearVelocity"][2]),
                           free_fall_velocity_error_m_s=float(abs(next_state["linearVelocity"][2]
                                                                -before["linearVelocity"][2]+9.81*dt)))
            else:
                for _ in range(round(.8/dt)):
                    physx.step_sync(dt)
                samples=[]
                for _ in range(5):
                    for _ in range(round(.02/dt)):
                        physx.step_sync(dt)
                    samples.append(read_xyz(physx))
                xyz=np.asarray(samples)
                row.update(physics_center_m=float(np.median(xyz[:,2])),
                           measurement_range_um=float(1e6*np.ptp(xyz[:,2])),
                           xy_end_mm=(xyz[-1,:2]*1000).tolist())
            rows.append(row)
    finally:
        if physx.is_stage_attached(stage):
            physx.wait_task(physx.detach_ovstage())
        stage.destroy()
        physx.destroy()
    return rows


def probe(dt):
    set_global_config(GlobalConfigKey.CPU_ONLY,True)
    ovstage.population.register_usd_schemas([str(p) for p in physx_schema_paths()])
    support=grade(run(dt,False))
    moving=run(dt,True)
    all_rows=support["rows"]+moving
    preserved=all(r["position_jump_um"]<.01 and r["velocity_jump_m_s"]<1e-6
                  and r["omega_jump_rad_s"]<1e-6 and r["orientation_quat_jump"]<1e-6 for r in all_rows)
    continues=all(r["free_fall_velocity_error_m_s"]<1e-5 and
                  np.linalg.norm(r["omega_before_rad_s"])>.1 for r in moving)
    return dict(status="executed",scope="Standalone ovphysx CPU; NOT Isaac Sim. Shape recreation, not thermal deformation.",
                versions={k:version(k) for k in ("ovphysx","ovstage","physx-usd-schemas","warp-lang","numpy")},
                dt_s=dt,stage_attachments_per_track=1,parent=PARENT,child=CHILD,
                support=support,moving=moving,continuous_at_edit=preserved,continued_free_fall=continues,
                passed=bool(support["passed"] and preserved and continues))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt",type=float,choices=[.001,.0005],default=.001)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=probe(args.dt)
    data=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(data+"\n")
    print(data)
    raise SystemExit(0 if report["passed"] else 2)
