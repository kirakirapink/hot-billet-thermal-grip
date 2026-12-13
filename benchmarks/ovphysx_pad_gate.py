"""Standalone CPU OvPhysX: preloaded fixed jaws. Not a robot/thermal or Kit test."""
from __future__ import annotations
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import ovstage
from ovphysx import PhysX, set_global_config
from ovphysx.population import physics_population_descs
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
from ovphysx.types import GlobalConfigKey
from ovphysx_child_gate import USD, state, continuity, change_child

GAP=.039995
Z=.100
MU=.18


def scene(dt):
    usd=USD.replace("(0,0,0.023)",f"(0,0,{Z})")
    usd=usd.replace("timeStepsPerSecond = 1000",f"timeStepsPerSecond = {round(1/dt)}")
    usd=usd.replace('["PhysicsCollisionAPI", "PhysxCollisionAPI"]',
                    '["PhysicsCollisionAPI", "PhysxCollisionAPI", "MaterialBindingAPI"]')
    usd=usd.replace('float physxCollision:restOffset',
                    'rel material:binding:physics = </World/Mat>\n        float physxCollision:restOffset')
    usd=usd.rstrip()[:-1]+f"""
    def Material "Mat" (prepend apiSchemas = ["PhysicsMaterialAPI"])
    {{
        float physics:staticFriction = {MU}
        float physics:dynamicFriction = {MU}
        float physics:restitution = 0
    }}
    """
    for side,direction in [("Left",-1),("Right",1)]:
        x=direction*(GAP*.5+.004)
        usd+=f"""
    def Cube "{side}" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        double size = 1
        double3 xformOp:translate = ({x},0,{Z})
        double3 xformOp:scale = (0.008,0.040,0.030)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        rel material:binding:physics = </World/Mat>
        float physxCollision:restOffset = 0
        float physxCollision:contactOffset = 0.0005
    }}
        """
    return usd+"\n}\n"


def run(dt,delta):
    stage=ovstage.Stage(f"pad_{int(delta)}")
    physx=PhysX()
    try:
        ovstage.population.open_usd_from_string_with_desc(
            stage,scene(dt),ordinal=1,time=ovstage.population.DEFAULT_TIME,
            descs=physics_population_descs(rendering=True))
        stage.advance_write_floor(ordinal=1).wait()
        physx.wait_task(physx.attach_ovstage(stage,read_ordinal=1))
        rows=[]
        step=0
        for time in (0.,.01,.05,.10,.15,.20,.21,.25,.30,.35,.40,.50,.60):
            while step<round(time/dt):
                physx.step_sync(dt)
                step+=1
            s=state(physx)
            rows.append(dict(t_s=step*dt,position_mm=(s["position"]*1000).tolist(),
                             velocity_m_s=s["linearVelocity"].tolist(),
                             orientation=s["orientation"].tolist()))
            if time==.20:
                if delta:
                    scale=change_child(stage,physx,2,1-delta/40000.,Z)
                else:
                    scale=1.
                at_edit=continuity(s,state(physx))
        z=[r["position_mm"][2] for r in rows]
        pre=max(abs(v-100) for v in z[:6])<.5
        held=max(abs(v-100) for v in z)<.5
        landed=all(abs(v-(20-delta*.0005))<.2 for v in z[-3:])
        return dict(shrink_um=delta,scale=scale,preheld=pre,held=held,settled_at_floor=landed,
                    drops_after_edit=pre and landed,at_edit=at_edit,rows=rows)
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
                dt_s=dt,gap_mm=GAP*1000,friction_authored=MU,edit_time_s=.20,
                passed=(results[0]["held"] and results[1]["held"] and results[2]["drops_after_edit"]),tracks=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt",type=float,choices=[.001,.0005,.0002,.0001,.00005],default=.001)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=probe(args.dt)
    data=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(data+"\n")
    print(data)
    raise SystemExit(0 if report["passed"] else 2)
