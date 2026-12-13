"""Render two live-simulation checkpoints without reading replay data (Pillow optional)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from benchmarks.live_mujoco import LiveTrial, _temperature_palette
from mechanical import _ramp


def snapshot(t, trial, model, d, render):
    s=trial.thermal.state
    geom=model.geom("billet_cylinder").id
    d.qpos[:]=trial.rig.data.qpos
    model.geom_size[geom,0]=trial.g.actual_width_m/2
    model.geom_rgba[geom,:3]=_temperature_palette(s.mean_c)
    mujoco.mj_forward(model,d)
    render.update_scene(d,camera="overview")
    rgb=render.render().copy()
    # Same color scale as the 3D billet; show actual material angles as a heat strip.
    out=Image.new("RGB",(rgb.shape[1],rgb.shape[0]+125),(19,28,39))
    out.paste(Image.fromarray(rgb),(0,0))
    draw=ImageDraw.Draw(out)
    x1,x2=24,out.width-24
    y=rgb.shape[0]
    normal=(trial.g.left_N,trial.g.right_N)
    draw.text((x1,y+9),f"{t:.2f} s   Center z: {1000*trial.g.z_m:.2f} mm   Normal: L {normal[0]:.2f} / R {normal[1]:.2f} N",fill="#ffffff")
    draw.text((x1,y+31),f"Surface sectors (material +X through +Z)   Mean {s.mean_c:.2f} C   Collision D {1000*trial.g.actual_width_m:.5f} mm",fill="#d7e1ef")
    n=len(s.surface_profile_c)
    for i,color in enumerate((_temperature_palette(s.surface_profile_c)*255).astype(np.uint8)):
        draw.rectangle((x1+int((x2-x1)*i/n),y+51,x1+int((x2-x1)*(i+1)/n),y+68),fill=tuple(color))
    for i,color in enumerate((_temperature_palette(np.linspace(25,500,x2-x1))*255).astype(np.uint8)):
        draw.line((x1+i,y+79,x1+i,y+94),fill=tuple(color))
    marker=x1+min(x2-x1-1,max(0,round((x2-x1)*(s.mean_c-25)/475)))
    draw.line((marker,y+77,marker,y+97),fill="white",width=2)
    draw.text((x1,y+100),"25 C",fill="#d7e1ef")
    draw.text((x2-36,y+100),"500 C",fill="#d7e1ef")
    probe=trial.sample()
    probe["frame_stddev"]=float(rgb.std())
    return out,probe


def capture(out, render_stride=0):
    out.mkdir(exist_ok=True,parents=True)
    trial=LiveTrial(jaw_initial_c=25.)
    trial.closure=trial.lift=trial.reach=0.
    display=mujoco.MjSpec.from_file("assets/cylinder_grip.xml").compile()
    data=mujoco.MjData(display)
    stamps={}
    shots=[]
    sim_ms, frame_ms = [], []
    wall_start=perf_counter()
    with mujoco.Renderer(display,height=384,width=640) as render:
        for i in range(325):
            t=i*.02
            before=(trial.closure,trial.lift,trial.reach)
            trial.closure=.012500*_ramp(t,.2,.8)*(1-_ramp(t,5.,5.20))
            trial.lift=.080*_ramp(t,1.,1.8)
            trial.reach=-.020*_ramp(t,2.5,4.5)
            started=perf_counter()
            trial.advance(ramp_from=before)
            sim_ms.append(1000*(perf_counter()-started))
            if render_stride and (i+1)%render_stride==0:
                started=perf_counter()
                # Same graphics path, apart from Pillow annotations, on every scheduled frame.
                cid=display.geom("billet_cylinder").id
                data.qpos[:]=trial.rig.data.qpos
                display.geom_size[cid,0]=trial.g.actual_width_m/2
                display.geom_rgba[cid,:3]=_temperature_palette(trial.thermal.state.mean_c)
                mujoco.mj_forward(display,data)
                render.update_scene(data,camera="overview")
                render.render()
                frame_ms.append(1000*(perf_counter()-started))
            if i in (249,324):
                name="held" if i==249 else "released"
                pic,row=snapshot(trial.g.time_s,trial,display,data,render)
                shots.append(pic)
                stamps[name]=row
    wall_s=perf_counter()-wall_start
    assert stamps["held"]["height_mm"]>80 and stamps["held"]["left_n"]>5
    assert stamps["released"]["height_mm"]<25 and stamps["released"]["left_n"]<.1
    assert min(r["frame_stddev"] for r in stamps.values())>5
    sheet=Image.new("RGB",(shots[0].width*2,shots[0].height))
    for i,pic in enumerate(shots):
        sheet.paste(pic,(i*pic.width,0))
    sheet.save(out/"live_capture.png")
    with (out/"live_capture.json").open("w") as f:
        json.dump(dict(checkpoints=stamps, timing=dict(render_stride=render_stride,wall_s=wall_s,
            simulated_s=6.5, realtime_factor=6.5/wall_s,
            physics_p95_ms=float(np.percentile(sim_ms,95)),
            draw_p95_ms=float(np.percentile(frame_ms,95)) if frame_ms else None,
            drawn_frames=len(frame_ms),frame_size=[640,384])),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/live_capture"))
    p.add_argument("--render-stride",type=int,default=0)
    a=p.parse_args()
    if a.render_stride < 0:
        p.error("render stride must be non-negative")
    capture(a.output,a.render_stride)
