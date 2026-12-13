"""Render a side-by-side 3D replay of synchronized 20 ms CPU observations.

From repo root (MuJoCo 3.3.7, Pillow, NumPy and FFmpeg with libx264):
    python simulate_aluminum.py --seconds 90 --output runs/aluminum
    MUJOCO_GL=egl python benchmarks/render_cpu_dashboard.py runs/aluminum

The argument can also be a zip containing the four files directly. Each frame
is a recorded pose, not an interpolated trajectory. Changes in playback speed
are shown in the header. The 20 mm event comes from the 1 ms solver summary.
The derived labels require this benchmark, not arbitrary user traces.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import io
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 768, 292, 10
VW, VH = 239, 146
BG, INK, MUTED = "#f0f4f8", "#18354d", "#4b6276"
RED, GREEN = "#b0343f", "#256a55"
CASES = ("marginal_fixed", "marginal_shrink", "stable")
TITLES = ("Fixed diameter", "Cooling shrinkage", "Stronger from start")


@lru_cache(maxsize=None)
def font(px, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, px)
    except OSError:
        return ImageFont.load_default(px)


def label(draw, x, y, value, px=12, bold=False, color=INK, anchor="la"):
    draw.text((x, y), value, anchor=anchor, font=font(px, bold), fill=color)


def load(source):
    def read(name):
        if source.is_dir():
            return (source / name).read_text()
        with zipfile.ZipFile(source) as z:
            return z.read(name).decode()

    config = json.loads(read("summary.json"))
    reports = {r["case"]: r for r in config["runs"]}
    traces = []
    for k, case in enumerate(CASES):
        report = reports[case]
        if (abs(report["closure_overtravel_um"] - (500 if k==2 else 115)) > .01
                or report["feedback"] != (k!=0) or report["dropped"] != (k==1)
                or not report["lifted"]):
            raise ValueError("expected the original fixed, shrink and high-preload traces")
        trace = []
        for row in csv.DictReader(io.StringIO(read(case + ".csv"))):
            item = {name: float(row[name]) for name in (
                "t_s", "billet_z_mm", "mechanical_diameter_mm", "temperature_mean_c",
                "table_n", "left_n", "right_n")}
            item["pose"] = json.loads(row["qpos"])
            if abs(item["pose"][6]*1000 - item["billet_z_mm"]) > 1.e-6:
                raise ValueError("pose does not match billet height")
            trace.append(item)
        traces.append(trace)
    seconds = np.array([[r["t_s"] for r in a] for a in traces])
    if (not np.allclose(seconds, seconds[0], atol=1.e-8, rtol=0)
            or not np.all(np.diff(seconds[0])>0) or seconds[0,-1] < 50.-1.e-8):
        raise ValueError("three synchronized traces of at least 50 s required")
    clip = reports["marginal_shrink"]
    drop = clip["drop"]["time_s"]
    if not 4 < drop < 49:
        raise ValueError("this dashboard expects a drop inside the hold interval")
    return traces, seconds[0], clip["first_slip"]["time_s"], drop


def timeline(seconds, drop):
    # Use actual samples even for slow motion. The 1st entry is at 1 ms.
    focus = round(drop * 5)/5 - .2
    for start, end, step in ((0,2,.1), (2,36,2.), (36,focus,.2),
                             (focus,focus+.6,.02), (focus+.6,50,.4)):
        for t in np.arange(start,end-1.e-8,step):
            index = int(np.argmin(np.abs(seconds-t)))
            if abs(seconds[index]-t) > .0011:
                raise ValueError("expected 20 ms source samples")
            yield index, f"{step*FPS:g}×"
    final = int(np.argmin(np.abs(seconds-50.)))
    for _ in range(FPS):
        yield final, "PAUSE"


def build(xml):
    tree = ET.parse(xml)
    asset = ET.SubElement(tree.getroot(), "asset")
    ET.SubElement(asset,"texture",type="skybox",builtin="gradient",rgb1=".13 .24 .33",
                  rgb2=".06 .10 .15",width="128",height="768")
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    model.vis.global_.fovy = 36
    model.vis.quality.shadowsize = 1024
    model.vis.headlight.ambient[:] = [.37]*3
    model.vis.headlight.diffuse[:] = [.62]*3
    camera = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model,camera)
    camera.azimuth, camera.elevation, camera.distance = 117., -12., .32
    camera.lookat[:] = [.005,0.,.061]
    return model, mj.MjData(model), camera


def apply(model, data, cam, renderer, row):
    data.qpos[:] = row["pose"]
    data.qvel[:] = 0
    mj.mj_forward(model,data)
    renderer.update_scene(data,camera=cam)
    core = model.geom("billet_cylinder").id
    # Pseudocolor tracks measured mean temperature (not an emissive material).
    level = np.clip((row["temperature_mean_c"]-475.)/25,0.,1.)
    for g in renderer.scene.geoms[:renderer.scene.ngeom]:
        if g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid == core:
            g.rgba[:] = [1.,.31+.30*level,.10,1.]
            g.size[0] = row["mechanical_diameter_mm"]/2000
            break
    else:
        raise RuntimeError("no visible cylinder")
    return Image.fromarray(renderer.render())


def draw_frame(model, data, cam, renderer, traces, i, speed, slip, drop):
    im = Image.new("RGB", (W,H), BG)
    d = ImageDraw.Draw(im)
    t = traces[0][i]["t_s"]
    label(d,14,10,f"MuJoCo {mj.__version__} / CPU",20,True)
    label(d,W-14,13,f"{speed}    SIM {t:.2f} s",17,True,anchor="ra")
    label(d,14,41,"3D REPLAY  |  same camera  |  jaw travel past contact, per side  |  variable playback speed",12,False,MUTED)
    for k, rows in enumerate(traces):
        row = rows[i]
        x = 12+250*k
        d.rounded_rectangle((x,64,x+244,265),radius=9,fill="white",outline="#ccdbe9")
        label(d,x+10,70,TITLES[k],15,True)
        if k==1 and t>=slip:
            state = "LANDED" if t>=drop and row["table_n"]>1 else "SLIPPING"
            color = RED
        elif t>1.8:
            state, color = "HELD", GREEN
        elif row["billet_z_mm"]>20.1:
            state, color = "LIFT", MUTED
        elif min(row["left_n"],row["right_n"])>0:
            state, color = "GRIP", MUTED
        else:
            state, color = "CLOSE", MUTED
        label(d,x+10,90,"500 µm" if k==2 else "115 µm",11,True,MUTED)
        label(d,x+233,90,state,11,True,color,"ra")
        im.paste(apply(model,data,cam,renderer,row),(x+3,105))
        loss = 1000*(40.-row["mechanical_diameter_mm"])
        label(d,x+10,251,f'z {row["billet_z_mm"]:.1f} mm  |  D loss {loss:.1f} µm',11,True)
    label(d,14,272,f"20 mm descent: {drop:.3f} s   |   Al Ø40 × 100 mm",11,False,MUTED)
    label(d,485,272,"Mean temperature",11,False,MUTED,"ra")
    label(d,545,272,"475 °C",11,True,MUTED,"ra")
    for q in range(130):
        d.line((553+q,274,553+q,283),fill=(255,round(79+76*q/129),25))
    label(d,692,272,"500 °C",11,True,MUTED)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces",type=Path)
    p.add_argument("--out",type=Path,default=Path("media/cpu_compare"))
    p.add_argument("--xml",type=Path,default=Path("assets/cylinder_grip.xml"))
    p.add_argument("--proof",action="store_true",help="write sample contact sheet only")
    a = p.parse_args()
    traces, seconds, slip, drop = load(a.traces)
    out = a.out
    out.parent.mkdir(exist_ok=True,parents=True)
    model,data,cam = build(a.xml)
    schedule = list(timeline(seconds,drop))
    movie = out.with_suffix(".mp4")
    with mj.Renderer(model,height=VH,width=VW) as renderer:
        def frame(i,speed):
            return draw_frame(model,data,cam,renderer,traces,i,speed,slip,drop)
        if a.proof:
            im = Image.new("RGB",(W,H*3))
            for j,t in enumerate((0.,2.,50.)):
                i,speed = min(schedule,key=lambda entry:abs(seconds[entry[0]]-t))
                im.paste(frame(i,speed),(0,j*H))
            im.save(out.with_suffix(".proof.png"))
            return
        command = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
                   "-video_size",f"{W}x{H}","-framerate",str(FPS),"-i","-","-an","-c:v","libx264",
                   "-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
        frames = []
        with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
            for i,speed in schedule:
                im = frame(i,speed)
                frames.append(im)
                ff.stdin.write(im.tobytes())
            ff.stdin.close()
            if ff.wait() != 0:
                raise RuntimeError("video encoding failed")
        im.save(out.with_name(out.name+"_still.png"))
    # Encode the GIF directly from RGB; re-decoding H.264 adds static noise.
    sample = Image.new("RGB",(W,H*6))
    for j,idx in enumerate(np.linspace(0,len(frames)-1,6,dtype=int)):
        sample.paste(frames[idx],(0,H*j))
    palette = sample.quantize(colors=112)
    quantized = [frame.quantize(palette=palette,dither=Image.Dither.NONE) for frame in frames]
    quantized[0].save(out.with_suffix(".gif"),save_all=True,append_images=quantized[1:],
                      optimize=True,loop=0,duration=1000//FPS,disposal=1)
    print(f"{len(schedule)} frames, {len(schedule)/FPS:g} s, event {drop:.3f} s")


if __name__ == "__main__":
    main()
