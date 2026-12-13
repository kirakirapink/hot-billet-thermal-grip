"""Render computed temperatures beside the 3D MuJoCo grip; requires FFmpeg."""
import argparse
from dataclasses import replace
from math import isfinite
from pathlib import Path
import subprocess

from matplotlib import colormaps, get_data_path
import mujoco
from PIL import Image, ImageDraw, ImageFont

from simulate import CASES, run
from thermal import ThermalConfig


W, H, MW, MH = 1280, 720, 696, 520
FPS, SAMPLE_S = 20, 0.1  # 2x real time; simulation timestamps are shown
BG = "#111921"
PANEL = "#19252f"
INK = "#edf3f8"
SUB = "#b2c5d5"
LINE = "#8296a5"
ACCENT = "#fbd396"
CMAP = colormaps["inferno"]
FONTS = {
    (size, bold): ImageFont.truetype(str(Path(get_data_path()) / 'fonts' / 'ttf' / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')), size=size)
    for size in (14, 15, 17, 19, 22, 25, 29, 37)
    for bold in (False, True)
}


def tint(t, low, high):
    rgb = CMAP(max(0., min(1., (t-low)/(high-low))))[:3]
    return tuple(round(c*255) for c in rgb)


def label(draw, x, y, txt, size=19, fill=INK, bold=False, anchor=None):
    font = FONTS[size, bold]
    draw.text((x, y), txt, font=font, fill=fill, anchor=anchor,
              stroke_width=0)


def thermal_panel(im, cfg, s, low, high):
    d = ImageDraw.Draw(im)
    tx, ty = 730, 109
    label(d, tx, ty, "Through-width temperature", 25)
    label(d, tx, ty+38, "Two-lane section through the jaws  /  not a 3D field", 17, SUB)
    # 20 mm square patches on the 40 mm billet height; the model lumps the
    # surrounding column, which is drawn above/below as one symmetric region.
    x0, x1, y0, y1 = 814, 1078, 221, 445
    mid = (y0+y1)/2
    h = (y1-y0)*cfg.area_m2**.5/cfg.height_m
    ya, yb = round(mid-h/2), round(mid+h/2)
    cells = len(s.patch_profile_c)
    for i, (patch, outside) in enumerate(zip(s.patch_profile_c, s.outer_profile_c)):
        x = round(x0+(x1-x0)*i/cells)
        xr = round(x0+(x1-x0)*(i+1)/cells)-1
        d.rectangle((x,y0,xr,y1), fill=tint(outside,low,high))
        d.rectangle((x,ya,xr,yb), fill=tint(patch,low,high))
    d.rectangle((x0,y0,x1,y1), outline=LINE, width=1)
    d.line((x0,ya,x1,ya), fill=LINE)
    d.line((x0,yb,x1,yb), fill=LINE)
    label(d, (x0+x1)//2, y0-15, "Steel billet", 17, SUB, anchor="mb")
    # Marker dots show estimated contact-side surface T and contact-column centre.
    for px, py, val in ((x0,round(mid),s.surface_c[0]),(x1,round(mid),s.surface_c[1]),
                        ((x0+x1)//2,round(mid),s.center_c)):
        d.ellipse((px-5,py-5,px+5,py+5), fill=tint(val,low,high), outline=INK, width=2)
    # A gap is only an open/closed indicator, not drawn to micrometre scale.
    for side, bound, jaw, pressure in zip(("L","R"),(x0,x1),s.jaw_c,s.pressure_pa):
        gap = 0 if pressure > 0 else 12
        rect = (bound-57-gap,ya,bound-gap,yb) if side=="L" else (bound+gap,ya,bound+57+gap,yb)
        d.rounded_rectangle(rect, radius=5, fill=tint(jaw,low,high), outline=LINE, width=2)
        label(d, (rect[0]+rect[2])//2, ya-18, side+" jaw", 15, SUB, anchor="mb")
    bx, by, bar_h = 1180, 211, 244
    for i in range(bar_h):
        y = by+i
        t = high-(high-low)*i/(bar_h-1)
        d.line((bx,y,bx+16,y),fill=tint(t,low,high))
    label(d,bx,by-29,"°C",17,SUB)
    for t in sorted({low,high,*[v for v in (250,500,750,1000) if low+40<v<high-40]}):
        yy=round(by+(high-t)/(high-low)*(bar_h-1))
        d.line((bx+17, yy, bx+23, yy), fill=LINE)
        label(d,bx+27,yy,f"{t:.0f}",14,SUB,anchor="lm")
    label(d,tx,475,"CONTACT FACE",15,SUB)
    label(d,tx+190,475,"CENTER",15,SUB)
    label(d,tx+320,475,"JAW NODE",15,SUB)
    label(d,tx,502,f"{s.surface_c[0]:.1f} / {s.surface_c[1]:.1f} °C",19)
    label(d,tx+190,502,f"{s.center_c:.1f} °C",19)
    label(d,tx+320,502,f"{s.jaw_c[0]:.1f} / {s.jaw_c[1]:.1f} °C",19)
    label(d,tx,545,f"Heat to both jaws  {(sum(s.heat_w)):.0f} W",22,ACCENT)
    label(d,tx,581,f"Cumulative to jaws  {sum(s.contact_energy_j)/1000:.2f} kJ",17,SUB)
    label(d,tx,611,f"Width shrinkage  {1000*s.shrink_mm:.1f} µm  (free estimate)",17,SUB)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--case", choices=CASES, default="nominal")
    p.add_argument("--initial-c", type=float, default=1000)
    p.add_argument("--ambient-c", type=float, default=25)
    p.add_argument("--output", type=Path, default=Path("runs/thermal.mp4"))
    args = p.parse_args()
    if not (isfinite(args.seconds) and .1 <= args.seconds <= 60 and args.initial_c > args.ambient_c):
        p.error("duration must be 0.1–60 s and initial temperature must exceed ambient")
    base = ThermalConfig(initial_c=args.initial_c, ambient_c=args.ambient_c)
    factor = CASES[args.case]
    cfg = replace(base, contact_enabled=(factor != 0),h_ref_w_m2k=base.h_ref_w_m2k*(factor or 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = args.output.with_suffix(".png")
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
           "-video_size",f"{W}x{H}","-framerate",str(FPS),"-i","-",
           "-an","-c:v","libx264","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",str(args.output)]
    renderer, im = None, None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        def frame(rig,s):
            nonlocal renderer, im
            if renderer is None:
                renderer = mujoco.Renderer(rig.model,height=MH,width=MW)
            renderer.update_scene(rig.data,camera="overview")
            shade = tint(s.mean_c,cfg.ambient_c,cfg.initial_c)
            for j in range(renderer.scene.ngeom):
                geom = renderer.scene.geoms[j]
                if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid >= 0:
                    name=mujoco.mj_id2name(rig.model,mujoco.mjtObj.mjOBJ_GEOM,geom.objid) or ""
                    if name in ("billet_core","billet_left","billet_right"):
                        geom.rgba[:3] = [c/255 for c in shade]
            im = Image.new("RGB",(W,H),BG)
            im.paste(Image.fromarray(renderer.render()),(13,108))
            d = ImageDraw.Draw(im)
            label(d,25,25,"Hot billet  /  grip & cooling",37)
            label(d,28,74,"MuJoCo mechanics + finite-volume thermal model",17,SUB)
            label(d,1248,42,f"{s.time_s:4.1f} s",29,anchor="rm")
            label(d,1248,76,args.case.replace("_"," ")+"  |  playback 2x",15,SUB,anchor="rm")
            label(d,26,632,f"3D billet color = volume-average temperature: {s.mean_c:.1f} °C",17,SUB)
            d.line((25,665,1255,665),fill=LINE)
            label(d,25,682,"Fixed temperature scale for the full replay  /  model estimates, not sensor measurements",15,SUB)
            thermal_panel(im,cfg,s,cfg.ambient_c,cfg.initial_c)
            assert encoder.stdin is not None
            encoder.stdin.write(im.tobytes())
        try:
            summary = run(args.seconds,cfg,args.output.parent,args.case,10,
                          on_sample=frame,sample_s=SAMPLE_S)
            if im is not None:
                im.save(snapshot)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg exited with an error")
        finally:
            if renderer is not None:
                renderer.close()
    print(summary)


if __name__ == "__main__":
    main()
