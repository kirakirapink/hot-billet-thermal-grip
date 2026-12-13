"""Standalone OvPhysX CPU: contact-sensor evidence for the separate static-pad gate."""
from __future__ import annotations
import argparse
import json
from importlib.metadata import version
from pathlib import Path

from ovphysx.types import ContactSelection, SimObjectType, GlobalConfigKey
from ovphysx import PhysX, set_global_config
from ovphysx.population import physics_population_descs
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
import ovstage

from ovphysx_child_gate import state, continuity, change_child
from ovphysx_pad_gate import scene, GAP, Z, MU

MASS=.339292
FILTERS=["/World/Left","/World/Right","/World/Floor"]


def forces(physx):
    sensors=[ContactSelection("/World/Billet",FILTERS)]
    terms=[]
    for attr in ("normalContactForceMatrix","frictionContactForceMatrix"):
        with physx.read_sync(SimObjectType.CONTACT_SENSOR,[attr],contacts=sensors) as result:
            if len(result.groups)!=1:
                raise RuntimeError("Expected one dynamic sensor")
            arr=result.groups[0].tensors[0].numpy().reshape(3,3).copy()
            terms.append(arr)
    normals,friction=terms
    return dict(left_N=float(normals[0,0]),right_N=float(-normals[1,0]),
                friction_z_N=float(friction[:2,2].sum()),floor_N=float(normals[2,2]))


def run(dt,delta):
    stage=ovstage.Stage(f"contact_{int(delta)}")
    physx=PhysX()
    try:
        usd=scene(dt).replace('"PhysxRigidBodyAPI"]','"PhysxRigidBodyAPI", "PhysxContactReportAPI"]')
        usd=usd.replace('float physics:mass','float physxContactReport:threshold = 0\n        float physics:mass')
        usd=usd.replace('bool physxScene:enableGPUDynamics','bool physxScene:disableSleeping = 1\n        bool physxScene:enableGPUDynamics')
        ovstage.population.open_usd_from_string_with_desc(
            stage,usd,ordinal=1,time=ovstage.population.DEFAULT_TIME,
            descs=physics_population_descs(rendering=True))
        stage.advance_write_floor(ordinal=1).wait()
        physx.wait_task(physx.attach_ovstage(stage,read_ordinal=1))
        rows=[]
        step=0
        for time in (.05,.10,.15,.20,.21,.25,.30,.35,.40,.50,.60):
            while step<round(time/dt):
                physx.step_sync(dt)
                step+=1
            s=state(physx)
            rows.append(dict(t_s=step*dt,z_mm=float(1000*s["position"][2]),**forces(physx)))
            if time==.20:
                if delta:
                    scale=change_child(stage,physx,2,1-delta/40000.,Z)
                else:
                    scale=1.
                at_edit=continuity(s,state(physx))
        return dict(shrink_um=delta,scale=scale,at_edit=at_edit,rows=rows)
    finally:
        if physx.is_stage_attached(stage):
            physx.wait_task(physx.detach_ovstage())
        stage.destroy()
        physx.destroy()


def probe(dt):
    set_global_config(GlobalConfigKey.CPU_ONLY,True)
    ovstage.population.register_usd_schemas([str(p) for p in physx_schema_paths()])
    results=[run(dt,delta) for delta in (0.,1.,24.)]
    return dict(scope="Standalone ovphysx CPU. Prepositioned rigid cylinder; fixed pads. Not Isaac Sim or thermal simulation.",
                versions={k:version(k) for k in ("ovphysx","ovstage","physx-usd-schemas","warp-lang","numpy")},
                dt_s=dt,gap_mm=GAP*1000,friction_authored=MU,edit_time_s=.20,weight_N=MASS*9.81,
                tracks=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt",type=float,choices=[.001,.0005,.0002,.0001],default=.001)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=probe(args.dt)
    data=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(data+"\n")
    print(data)
