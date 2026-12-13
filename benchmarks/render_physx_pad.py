"""Replay the measured center heights of the three standalone CPU OvPhysX runs.

From the repository root, with Pillow and Noto Sans CJK JP installed:
    python benchmarks/render_physx_pad.py --input results/advanced/physx_pad_1ms.json --out docs/physx_pad --mp4

--out is a filename stem. The optional MP4 also needs ffmpeg with libx264.
This is a projected 2D diagram, not a Kit viewport, force or temperature solver.
The 13 z samples in each track are linearly interpolated for display only.
No trajectories are synthesized from gravity and no micrometre changes are magnified.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

W, H, S = 768, 432, 3
FLOOR = 340
PPMM = 1.70
FPS = 10
BG = "#f5f8fa"
INK = "#172f43"
DIM = "#50677b"
BLUE = "#2268ac"
ORANGE = "#f79434"
HOLD = "#077660"
DROP = "#bb431c"


def validate(report):
    tracks = report["tracks"]
    if not (report["passed"] and report["dt_s"] == .001 and
            abs(report["gap_mm"] - 39.995) < 1e-9 and report["edit_time_s"] == .20
            and [t["shrink_um"] for t in tracks] == [0., 1., 24.]):
        raise ValueError("Expected the 1 ms, 39.995 mm, 0/1/24 µm pad-gate recording")
    times = [r["t_s"] for r in tracks[0]["rows"]]
    if len(times) != 13 or times != sorted(set(times)) or times[0] != 0 or times[-1] != .6:
        raise ValueError("Unexpected sample grid")
    for track in tracks:
        if [r["t_s"] for r in track["rows"]] != times:
            raise ValueError("Cannot align unequal sample grids")
        if abs(track["scale"] - (1 - track["shrink_um"]/40000)) > 1e-9:
            raise ValueError("The applied scale and diameter command differ")
        for row in track["rows"]:
            if not 0 <= row["position_mm"][2] <= 120:
                raise ValueError("Invalid height")
    return times


def height(rows, t):
    for a, b in zip(rows, rows[1:]):
        if a["t_s"] <= t <= b["t_s"]:
            f = (t - a["t_s"]) / (b["t_s"] - a["t_s"])
            return (1-f)*a["position_mm"][2] + f*b["position_mm"][2]
    raise ValueError("Outside measured time range")


@lru_cache(None)
def font(size, bold):
    suffix = "Bold" if bold else "Regular"
    p = Path("/usr/share/fonts/opentype/noto") / f"NotoSansCJK-{suffix}.ttc"
    return ImageFont.truetype(str(p) if p.is_file() else f"NotoSansCJK-{suffix}.ttc", S*size, index=0)


def draw_frame(data, times, t):
    im = Image.new("RGB", (W*S, H*S), BG)
    draw = ImageDraw.Draw(im)

    def coords(*values):
        return tuple(round(x*S) for x in values)

    def text(x, y, value, size=14, color=INK, bold=False, anchor="mm"):
        draw.text(coords(x, y), value, fill=color, font=font(size, bold), anchor=anchor)

    def line(x0, y0, x1, y1, color, width=1):
        draw.line(coords(x0, y0, x1, y1), fill=color, width=round(width*S))

    def box(x0, y0, x1, y1, color, radius=0, border=None):
        draw.rounded_rectangle(coords(x0, y0, x1, y1), radius=radius*S, fill=color, outline=border, width=S)

    def circle(x, y, r, color, border=None, width=1):
        draw.ellipse(coords(x-r, y-r, x+r, y+r), fill=color, outline=border, width=S*width)

    text(15, 18, "OvPhysX CPU", 17, BLUE, True, "lm")
    text(150, 18, "円柱の中心高さ", 17, INK, True, "lm")
    text(330, 18, "爪の間隔 39.995 mm  /  固定", 14, DIM, False, "lm")
    text(W-15, 18, f"t = {t:.2f} s", 18, INK, True, "rm")
    x_at = lambda s: 18 + (W-36)*s/times[-1]
    start = data["edit_time_s"]
    line(18, 42, W-18, 42, "#cedbe5", 3)
    line(18, 42, x_at(t), 42, BLUE, 3)
    for sample in times:
        circle(x_at(sample), 42, 2.7, BLUE if t >= sample else "#93a7b7")
    line(x_at(start), 36, x_at(start), 49, INK, 2)
    circle(x_at(t), 42, 5, BLUE, "white")
    text(15, 56, "0 s", 12, DIM, anchor="lm")
    text(x_at(start), 56, "0.20 s  直径変更の指令", 12, INK, True)
    text(W-15, 56, "0.60 s", 12, DIM, anchor="rm")

    for i, track in enumerate(data["tracks"]):
        cx = 134 + 250*i
        rows = track["rows"]
        z = height(rows, t)
        y = FLOOR - PPMM*z
        changed = t >= start
        delta = track["shrink_um"] if changed else 0.
        diameter = 40. - delta*.001
        mismatch_um = round((diameter-data["gap_mm"])*1000)
        radius = diameter*PPMM/2
        box(cx-120, 71, cx+120, 393, "white", 10, "#dbe5eb")
        text(cx, 88, ["直径そのまま", "直径 −1 µm", "直径 −24 µm"][i], 17, INK, True)
        text(cx, 113, f"D {diameter:.3f} mm", 14, DIM)
        for level in (100, 50, 0):
            yy = FLOOR-level*PPMM
            text(cx-89, yy, str(level), 12, DIM, anchor="rm")
            line(cx-84, yy, cx+100, yy, "#dce6ed")
        text(cx-89, 148, "mm", 11, DIM, anchor="rm")
        # Jaws: XZ cross-section, 8 x 30 mm. Diagonal pattern indicates fixed supports.
        for side in (-1, 1):
            inside = cx+side*data["gap_mm"]*.5*PPMM
            outside = inside+side*8*PPMM
            low, high = sorted((inside, outside))
            top, bottom = FLOOR-115*PPMM, FLOOR-85*PPMM
            box(low, top, high, bottom, BLUE, 1, "#11568d")
            line(inside, top+1, inside, bottom-1, "#113e64", 2)
            for yy in range(round(top+3), round(bottom-3), 7):
                line(outside, yy, outside+side*6, yy+4, "#829fb8", 1)
        tag_color = HOLD if mismatch_um >= 0 else DROP
        text(cx+85, 159, "干渉" if mismatch_um >= 0 else "隙間", 12, tag_color, True)
        text(cx+85, 180, f"{abs(mismatch_um)} µm", 12, tag_color, True)
        if z < 99:
            for y0 in range(171, int(y-radius-4), 8):
                line(cx, y0, cx, y0+4, "#c28854", 1.5)
        circle(cx, y, radius, ORANGE, "#ae5413", 1)
        circle(cx, y, radius-4, None, "#ffbc70")
        line(cx-7, y, cx+7, y, "#713817", 1)
        line(cx, y-7, cx, y+7, "#713817", 1)
        line(cx-82, FLOOR, cx+100, FLOOR, DIM, 2)
        for x in range(cx-73, cx+100, 9):
            line(x, FLOOR+1, x-5, FLOOR+6, "#b4c3cf")
        on_floor = z < diameter/2 + .2
        label = "着地" if on_floor else ("下降" if z < 99.9 else "保持")
        color = HOLD if label == "保持" else DROP
        text(cx-74, 369, label, 16, color, True, "lm")
        text(cx+88, 369, f"{z:.3f} mm", 17, INK, True, "rm")
    text(W/2, 410, "中心高さ13点を線形補間  ·  1/10 倍速  ·  寸法差の強調なし  ·  熱連成なし", 13, DIM)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def render(path, out, make_mp4):
    data = json.loads(path.read_text(encoding="utf-8"))
    times = validate(data)
    frames = [draw_frame(data, times, tick/100) for tick in range(61)]
    out.parent.mkdir(parents=True, exist_ok=True)
    # One palette avoids flicker and enables efficient GIF frame differencing.
    palette_source = Image.new("RGB", (W, H*3))
    for i, idx in enumerate((0, 27, 60)):
        palette_source.paste(frames[idx], (0, H*i))
    palette = palette_source.quantize(colors=96, dither=Image.Dither.NONE)
    colored = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    colored[0].save(out.with_suffix(".gif"), save_all=True, append_images=colored[1:],
                    duration=1000//FPS, loop=0, disposal=1, optimize=True)
    if make_mp4:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                        "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags",
                        "+faststart", str(out.with_suffix(".mp4"))],
                       input=b"".join(frame.tobytes() for frame in frames), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/advanced/physx_pad_1ms.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/physx_pad"))
    parser.add_argument("--mp4", action="store_true")
    args = parser.parse_args()
    render(args.input, args.out, args.mp4)
