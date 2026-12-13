"""Standalone ovphysx CPU test, NOT Isaac Sim. One live track and independent fresh-stage positive controls."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import numpy as np
import ovstage
from ovphysx import PhysX, set_global_config
from ovphysx.types import GlobalConfigKey, SimObjectType
from ovphysx.population import physics_population_descs
from ovphysx.samples.python_samples.schema_support import physx_schema_paths


SCENE = """#usda 1.0
(
    metersPerUnit = 1
    kilogramsPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def PhysicsScene "Scene" (
        prepend apiSchemas = ["PhysxSceneAPI"]
    )
    {
        vector3f physics:gravityDirection = (0,0,-1)
        float physics:gravityMagnitude = 9.81
        bool physxScene:enableGPUDynamics = false
        uint physxScene:timeStepsPerSecond = 1000
    }
    def Cube "Floor" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI"]
    )
    {
        double size = 1
        double3 xformOp:translate = (0,0,-0.010)
        double3 xformOp:scale = (0.5,0.5,0.020)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        float physxCollision:restOffset = 0
        float physxCollision:contactOffset = 0.0005
    }
    def Cylinder "Billet" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI", "PhysxCollisionAPI"]
    )
    {
        uniform token axis = "Y"
        double radius = 0.020
        double height = 0.100
        double3 xformOp:translate = (0,0,0.023)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 0.339292
        float physxRigidBody:sleepThreshold = 0
        float physxCollision:restOffset = 0
        float physxCollision:contactOffset = 0.0005
    }
}
"""


def read_xyz(physx):
    with physx.read_sync(SimObjectType.RIGID_BODY, ["position"]) as result:
        for g in result.groups:
            paths = result.dictionary.get_path_strings(g.prim_list)
            for path, xyz in zip(paths, g.tensors[0].numpy()):
                if path == "/World/Billet":
                    return np.asarray(xyz,dtype=np.float64).copy()
    raise RuntimeError("The physics tensor did not contain /World/Billet")


def edit_radius(stage, physx, ordinal, radius):
    with ovstage.PathDictionary(stage) as paths:
        path_list = paths.create_path_list_from_strings(["/World/Billet"])
        query = stage.query_from_path_list(path_list)
        try:
            data = np.array([radius],dtype=np.float64)
            tensor = ovstage.make_dltensor(
                data,dtype=ovstage.DLDataType(ovstage.DLDataTypeCode.kDLFloat,64,1),
                shape=[1],ndim=1)
            stage.write_attribute(query,"radius",ordinal,tensor,is_array=False).wait()
        finally:
            stage.release_query(query).wait()
            paths.destroy_path_list(path_list)
    stage.advance_write_floor(ordinal=ordinal).wait()
    physx.wait_task(physx.update_from_ovstage(ordinal,ordinal))


def get_radius(stage, ordinal):
    with ovstage.PathDictionary(stage) as paths:
        ids=paths.create_path_list_from_strings(["/World/Billet"])
        try:
            with stage.query_from_path_list(ids) as q:
                attr=paths.intern_token("radius")
                with stage.read_attributes(q,[attr],ovstage.OrdinalRange.latest(ordinal)) as result:
                    result.wait()
                    for group in result.groups():
                        try:
                            return float(np.asarray(group.columns[0].array(0)).reshape(-1)[0])
                        finally:
                            stage.release_group(group)
        finally:
            paths.destroy_path_list(ids)
    raise RuntimeError("radius readback missing")


def edit_offset(physx,offset):
    # One free rigid body; support is a static collider. No translation is prescribed.
    with physx.write_sync(SimObjectType.RIGID_BODY,"restOffset") as session:
        for group in session.groups:
            if group.tensors:
                group.tensors[0].fill_(offset)
                session.commit_sync(group)
    with physx.read_sync(SimObjectType.RIGID_BODY,["restOffset"]) as data:
        values=[float(g.tensors[0].numpy().reshape(-1)[0]) for g in data.groups if g.tensors]
        if len(values)!=1 or abs(values[0]-offset)>1e-10:
            raise RuntimeError("Physical rest offset did not match the requested value")
        return values[0]


def run(shape,dt,series,method="radius"):
    stage=ovstage.Stage("live-radius")
    physx=PhysX()
    try:
        ovstage.population.open_usd_from_string_with_desc(
            stage,SCENE.replace('def Cylinder ', 'def '+shape+' ').replace(
                'double radius = 0.020','double radius = '+repr(.020-series[0]*.5e-6)),ordinal=1,
            time=ovstage.population.DEFAULT_TIME,descs=physics_population_descs(rendering=True))
        stage.advance_write_floor(ordinal=1).wait()
        physx.wait_task(physx.attach_ovstage(stage,read_ordinal=1))
        rows=[]
        for index,delta in enumerate(series):
            offset=0.
            if index and method=="radius":
                edit_radius(stage,physx,index+1,.020-delta*.5e-6)
            elif index and method=="rest-offset":
                offset=edit_offset(physx,-delta*.5e-6)
            actual=get_radius(stage,index+1 if method=="radius" else 1)
            expected=.020-delta*.5e-6 if method=="radius" else .020
            if abs(actual-expected)>1e-10:
                raise ArithmeticError("radius readback mismatch")
            start=read_xyz(physx)
            for _ in range(round(.8/dt)):
                physx.step_sync(dt)
            samples=[]
            for _ in range(5):
                for _ in range(round(.02/dt)):
                    physx.step_sync(dt)
                samples.append(read_xyz(physx))
            xyz=np.asarray(samples)
            if xyz.shape!=(5,3) or not np.isfinite(xyz).all():
                raise ArithmeticError("Invalid physics pose")
            row=dict(shrink_um=delta,stage_radius_m=actual,physics_center_m=float(np.median(xyz[:,2])),
                     measurement_range_um=float(1e6*np.ptp(xyz[:,2])),
                     pre_step_z_m=float(start[2]),xy_end_mm=(xyz[-1,:2]*1000).tolist())
            if method=="rest-offset": row["rest_offset_m"]=offset
            rows.append(row)
    finally:
        if physx.is_stage_attached(stage):
            physx.wait_task(physx.detach_ovstage())
        stage.destroy()
        physx.destroy()
    return rows


def grade(rows):
    initial=rows[0]["physics_center_m"]
    for row in rows:
        row["measured_radius_loss_um"] = 1e6*(initial-row["physics_center_m"])
    coarse=abs(rows[1]["measured_radius_loss_um"]-300.)<=50.
    recovered=max(abs(rows[i]["measured_radius_loss_um"]) for i in (2,5))<=2.
    settled=all(r["measurement_range_um"]<=2. for r in rows)
    micro=all(abs(rows[i]["measured_radius_loss_um"]-.5*rows[i]["shrink_um"])<=2. for i in (3,4))
    baseline=abs(initial-.020)<50e-6
    return dict(baseline=baseline,coarse_resize=coarse,recovered=recovered,settled=settled,
                micrometre_gate=micro,passed=all((baseline,coarse,recovered,settled,micro)),rows=rows)


def probe(shape="Cylinder",dt=.001,method="radius"):
    set_global_config(GlobalConfigKey.CPU_ONLY,True)
    ovstage.population.register_usd_schemas([str(p) for p in physx_schema_paths()])
    series=(0.,600.,0.,24.,12.,0.)
    live=grade(run(shape,dt,series,method))
    fresh=grade([run(shape,dt,[d])[0] for d in series])
    return dict(status="executed",scope="standalone ovphysx, NOT Isaac Sim; one rigid shape on support; no jaws, heat or free strain",
                versions={k:version(k) for k in ("ovphysx","ovstage","physx-usd-schemas","warp-lang","numpy")},
                device="cpu",shape=shape,dt=dt,method=method,live=live,fresh=fresh,passed=live["passed"] and fresh["passed"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    p.add_argument("--shape",choices=["Cylinder","Sphere","Capsule"],default="Cylinder")
    p.add_argument("--dt",choices=[.001,.0005],type=float,default=.001)
    p.add_argument("--method",choices=["radius","rest-offset"],default="radius",
                   help="rest-offset shifts contact equilibrium without changing physical radius (proxy only)")
    args=p.parse_args()
    report=probe(args.shape,args.dt,args.method)
    data=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(data+"\n")
    print(data)
    return 0 if report["passed"] else 2


if __name__=="__main__":
    raise SystemExit(main())
