"""Render a synchronized schematic replay of the committed 1 Hz MJWarp data.

No re-simulation: z, force, diameter, and temperature come from the CSV.
The vertical path is linearly interpolated; the recorded impact time is shown
separately. The axial/lateral pose and micron-scale diameter are not drawn.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

W,H = 768,292
FPS = 9
BG,INK,MUTED = "#f0f4f8","#18354d","#4b6276"
BLUE, ORANGE, RED, GREEN = "#477da5","#f1883e","#b0343f","#256a55"
FONT = {
    False: "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    True: "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
}


def text(d,xy,s,size=14,bold=False,color=INK,anchor=None):
    p=Path(FONT[bold])
    d.text(xy,s,font=ImageFont.truetype(str(p),size) if p.exists() else ImageFont.load_default(size),fill=color,anchor=anchor)


def load(path,version):
    out={}
    with gzip.open(path,"rt",newline="") as f:
        for row in csv.DictReader(f):
            if row["version"]==version:
                kind=row["case"]
                out.setdefault(kind,[]).append({k:float(v) for k,v in row.items() if k not in ("version","case")})
    for data in out.values():
        data.sort(key=lambda line:line["t_s"])
    if set(out)!={"fixed","shrink","rescue"} or any(len(d)!=50 for d in out.values()):
        raise ValueError("expected three complete 1 Hz traces of the selected version")
    return out


def interp(rows,t):
    i=bisect.bisect_right([r["t_s"] for r in rows],t)
    a,b=rows[max(0,i-1)],rows[min(i,len(rows)-1)]
    f=(t-a["t_s"])/(b["t_s"]-a["t_s"]) if b is not a else 0.
    return {k:a[k]+f*(b[k]-a[k]) for k in a}


def draw(t,data,slip,impact,version):
    im=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(im)
    text(d,(14,12),f"MuJoCo Warp {version} / CPU",20,True)
    text(d,(W-14,16),f"SIM {t:05.2f} s",17,True,anchor="ra")
    text(d,(14,42),"SCHEMATIC REPLAY  |  same visual scale  |  1 Hz measurements, interpolated",12,False,MUTED)
    for i,(name,caption) in enumerate((("fixed","Fixed diameter"),("shrink","Cooling shrinkage"),("rescue","Shrink + re-tighten"))):
        r=interp(data[name],t)
        x=12+i*250
        d.rounded_rectangle((x,64,x+244,265),radius=10,fill="white",outline="#cedae5")
        text(d,(x+12,72),caption,15,True)
        status="ON FLOOR" if name=="shrink" and r["height_mm"]<21 else "HELD" if name!="shrink" or t<slip else "SLIPPING"
        col=RED if status!="HELD" else GREEN
        text(d,(x+232,97),status,11,True,col,anchor="ra")
        # Each panel draws a frontal cross-section. The jaws are stationary in
        # this selected interval; measured z is exactly the plotted quantity.
        scale=1.03
        py=lambda z: round(233-z*scale)
        for z in (20,60,100):
            y=py(z)
            d.line((x+47,y,x+225,y),fill="#e0e8ef")
            text(d,(x+10,y-6),str(z),10,False,MUTED)
        text(d,(x+7,109),"mm",10,False,MUTED)
        y=py(100)
        cx=x+133
        d.rectangle((cx-27,y-17,cx-21,y+17),fill=BLUE)
        d.rectangle((cx+21,y-17,cx+27,y+17),fill=BLUE)
        d.line((cx-27,y-20,cx+27,y-20),fill=BLUE,width=5)
        ground=py(0)
        d.rectangle((x+48,ground,x+226,ground+3),fill="#647e92")
        cy=py(r["height_mm"])
        d.ellipse((cx-20,cy-20,cx+20,cy+20),fill=ORANGE,outline="#af5321",width=2)
        d.line((cx-5,cy,cx+5,cy),fill="#733a25",width=1)
        text(d,(x+12,243),f"z {r['height_mm']:6.2f} mm  |  D loss {r['collider_shrink_um']:5.1f} um",11,True)
    text(d,(14,273),f"End of hold, shown faster than real time. Measured landing: {impact:.3f} s.",11,False,MUTED)
    return im


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,default=Path("results/advanced/mjwarp_real_1hz.csv.gz"))
    p.add_argument("--summary",type=Path,default=Path("results/advanced/mjwarp_isaac_real.json"))
    p.add_argument("--output",type=Path,default=Path("media"))
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    summary=json.loads(a.summary.read_text())
    version=summary["version"]
    event=next(row for row in summary["results"] if row["case"]=="shrink")
    slip,impact=event["first_1mm_s"],event["landed_s"]
    data=load(a.csv,version)
    times=[36+i*.2 for i in range(71)]+[50.]*8
    frames=[draw(t,data,slip,impact,version) for t in times]
    assert interp(data["shrink"],37)["height_mm"]>90
    assert interp(data["shrink"],50)["height_mm"]<25
    assert all(interp(data[k],50)["height_mm"]>90 for k in ("fixed","rescue"))
    frames[42].save(a.output/"warp_compare_still.png",optimize=True)
    frames[0].save(a.output/"warp_compare.gif",save_all=True,append_images=frames[1:],duration=110,loop=0,optimize=True)
    if shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as directory:
            for i,img in enumerate(frames):
                img.save(Path(directory)/f"{i:04d}.png")
            subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-framerate",str(FPS),
                            "-i",str(Path(directory)/"%04d.png"),"-c:v","libx264","-crf","31",
                            "-pix_fmt","yuv420p","-movflags","+faststart",str(a.output/"warp_compare.mp4")],check=True)


if __name__=="__main__":
    main()
