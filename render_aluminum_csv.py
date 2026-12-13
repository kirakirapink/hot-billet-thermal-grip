"""Replay aluminum cylinder positions and circumferential temperatures from CSV."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

from matplotlib import colormaps, get_data_path
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cylinder_mechanical import CylinderRig

W,H=1280,720
WW,HH=610,446
BG="#111923"
INK="#eef4f4"
SUB="#b6c9d9"
CM=colormaps["inferno"]
FONT=Path(get_data_path())/"fonts"/"ttf"/"DejaVuSans.ttf"
FONTS={s:ImageFont.truetype(str(FONT),s) for s in (14,16,18,20,24,29,35)}


def text(d,x,y,t,size=18,fill=INK,anchor=None):
    d.text((x,y),t,font=FONTS[size],fill=fill,anchor=anchor)


def cm(t,lo,hi,alpha=False):
    c=CM(max(0.,min(1.,(t-lo)/(hi-lo))))
    return c if alpha else tuple(round(255*x) for x in c[:3])


def rows(path):
    with path.open() as f:
        reader=csv.DictReader(f)
        fields=[x for x in reader.fieldnames if x.startswith("surface_") and x.endswith("_c")]
        result=[]
        for row in reader:
            rec={k:float(v) for k,v in row.items() if k!="qpos"}
            rec["pose"]=json.loads(row["qpos"])
            rec["surface"]=tuple(rec.pop(k) for k in fields)
            result.append(rec)
        if not result or len(fields)<8: raise ValueError("missing recorded circumferential surface temperatures")
        return result


def apply(rig,renderer,rec,lo,hi,length):
    data=rig.data
    data.qpos[:]=rec["pose"]
    data.qvel[:]=0
    mujoco.mj_forward(rig.model,data)
    pos=data.body("billet").xpos.copy()
    rot=data.body("billet").xmat.reshape(3,3).copy()
    renderer.update_scene(data,camera="overview")
    scene=renderer.scene
    core=rig.model.geom("billet_cylinder").id
    for g in scene.geoms[:scene.ngeom]:
        if g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid==core:
            g.rgba[:]=cm(rec["temperature_mean_c"],lo,hi,True)
            g.size[0]=rec["mechanical_diameter_mm"]/2000
    r=rec["mechanical_diameter_mm"]/2000
    n=len(rec["surface"])
    # Side wall only. Draw one narrow tangent strip per solver sector. No
    # invented axial gradient: the cross-sectional model is uniform axially.
    for j,temp in enumerate(rec["surface"]):
        theta=math.tau*j/n
        c,s=math.cos(theta),math.sin(theta)
        radial=np.array([c,0,s])
        basis=np.array([[c,0,-s],[0,1,0],[s,0,c]])
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("too many display geoms")
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                           np.array([.00009,length/2*.993,r*math.tan(math.pi/n)*1.003]),
                           pos+rot@((r+.00004)*radial),(rot@basis).reshape(-1),
                           np.array(cm(temp,lo,hi,True),dtype=np.float32))
        scene.geoms[scene.ngeom].category=mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom+=1
    return Image.fromarray(renderer.render())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("--output",type=Path,default=Path("runs/aluminum/replay.mp4"))
    p.add_argument("--temp-min",type=float,help="Set a fixed lower colorbar limit (defaults to measured range)")
    p.add_argument("--tail-s",type=float,default=0.8,help="Seconds to show after first detected fall; trace remains complete")
    p.add_argument("--frame-step",type=int,default=40,help="Use every Nth CSV sample except near release")
    args=p.parse_args()
    if args.frame_step<1 or not 0 <= args.tail_s <= 10: p.error("positive frame step and tail between 0–10 s required")
    info=json.loads((args.runs/"summary.json").read_text())
    cases=("marginal_fixed","marginal_shrink")
    a,b=[rows(args.runs/f"{c}.csv") for c in cases]
    if len(a)!=len(b) or any(abs(x["t_s"]-y["t_s"])>1e-6 for x,y in zip(a,b)):
        raise ValueError("traces need matching timestamps")
    params=info["config"]; d0=params["diameter_m"]; length=params["length_m"]
    thermrun=next(z for z in info["runs"] if z["case"]==cases[1])
    drop=thermrun["drop"]["time_s"] if thermrun["drop"] else math.inf
    if math.isfinite(drop):
        end=next((i+1 for i,z in enumerate(a) if z["t_s"]>=drop+args.tail_s),len(a))
        a,b=a[:end],b[:end]
    hi=params["initial_c"]
    low=args.temp_min if args.temp_min is not None else min(hi-10,10*math.floor(min(min(z["surface"]) for rec in (a,b) for z in rec)/10))
    if not low<hi: raise ValueError("temperature scale must increase")
    rig=CylinderRig(diameter_m=d0,length_m=length)
    fps=25
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
         "-video_size",f"{W}x{H}","-framerate",str(fps),"-i","-","-an","-c:v","libx264",
         "-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(args.output)]
    names=("A  /  Fixed diameter","B  /  Diameter shrinks with temperature")
    selected = [i for i in range(len(a)) if i%args.frame_step==0 or i==len(a)-1
                or (math.isfinite(drop) and abs(a[i]["t_s"]-drop)<.70)]
    with mujoco.Renderer(rig.model,width=WW,height=HH) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for i in selected:
            rowa,rowb=a[i],b[i]
            im=Image.new("RGB",(W,H),BG)
            for rec,x in ((rowa,20),(rowb,650)):
                im.paste(apply(rig,renderer,rec,low,hi,length),(x,111))
            draw=ImageDraw.Draw(im)
            t=rowa["t_s"]
            text(draw,20,17,"Aluminum billet  /  same jaws, different diameter feedback",35)
            text(draw,1258,70,f"{t:5.1f} s",29,anchor="rm")
            for rec,name,x in zip((rowa,rowb),names,(20,650)):
                text(draw,x,80,name,24)
                text(draw,x,568,f"Diameter {rec['mechanical_diameter_mm']:.3f} mm    center height {rec['billet_z_mm']:.1f} mm",16)
                text(draw,x,593,f"Grip L/R {rec['left_n']:.1f} / {rec['right_n']:.1f} N     friction margin {rec['margin_n']:+.2f} N",16)
                status=("ON SUPPORT" if rec["table_n"]>1 else "HELD")
                if x==650 and t>=drop:
                    status="DROPPED" if rec["table_n"]>1 else "FALLING"
                text(draw,x+WW-12,123,status,18,fill="#ffb5a2" if status in ("FALLING","DROPPED") else INK,anchor="ra")
            text(draw,20,636,"3D surface temperatures from CSV",20)
            text(draw,20,667,"Circumferential field, uniform along axis in this model",14,SUB)
            for j in range(515):
                x=737+j
                c=cm(low+(hi-low)*j/514,low,hi)
                draw.line((x,639,x,658),fill=c)
            for j in range(5):
                f=j/4
                text(draw,737+514*f,674,f"{low+(hi-low)*f:.0f}",14,SUB,anchor="ma")
            text(draw,706,645,"°C",16,SUB)
            ff.stdin.write(im.tobytes())
            if i==len(a)-1:
                im.save(args.output.with_suffix(".png"))
                for _ in range(fps*2):
                    ff.stdin.write(im.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("FFmpeg failed")


if __name__=="__main__":
    main()
