"""Render the two measured Newton VBD runs, side by side, with no interpolation.
Run benchmarks.newton_dynamic for accelerated and accelerated_fixed (3 s each).
Pass the resulting CSVs as the first two arguments, then an output GIF.
Only x/z centers, jaw gap and lift are drawn. Nominal circle diameter; actual
midspan diameter change is reported in micrometres, not visually magnified.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 768, 292
BG, INK, MUTED = "#f0f4f8", "#18354d", "#4b6276"
BLUE, ORANGE, RED, GREEN = "#477da5", "#f1883e", "#b0343f", "#256a55"


@lru_cache(None)
def font(size, bold):
    path = Path('/usr/share/fonts/truetype/dejavu') / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size)


def read(path):
    with path.open(newline='') as f:
        data = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if len(data) != 150 or any(abs(r['t_s']-.02*i) > 1e-6 for i, r in enumerate(data, 1)):
        raise ValueError('Expected 3.00 s at 20 ms sampling')
    if not all(math.isfinite(v) for r in data for v in r.values()):
        raise ValueError('Nonfinite sample')
    return data


def frame(rows):
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=14, bold=False, color=INK, anchor='la'):
        d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    a, b = rows
    t, th = a['t_s'], a['thermal_t_s']
    for key in ('t_s', 'thermal_t_s', 'gap_mm', 'lift_mm'):
        if abs(a[key]-b[key]) > 1e-6:
            raise ValueError('Unmatched commands / clocks')
    text(14, 10, 'Newton 1.6.1 / Corrected VBD', 19, True)
    text(754, 12, f'Motion {t:.2f} s    Heat {th:.2f} s', 16, True, INK, 'ra')
    text(14, 39, 'SCHEMATIC REPLAY    /    thermal clock 128× after 2.10 s    /    same jaw commands', 13, False, MUTED)
    for i, (r, label) in enumerate(zip(rows, ['Thermal contraction', 'Frozen rest shape'])):
        x = 12 + i*376
        d.rounded_rectangle((x, 66, x+367, 280), 12, fill='white', outline='#d8e2ea')
        text(x+14, 75, label, 16, True)
        z, lift = r['center_z_mm'], r['lift_mm']
        n = (r['left_n'] + r['right_n'])/2
        if lift > 75 and n == 0:
            status, color = 'RELEASED', RED
        elif lift > 75 and .36*n < .339292*9.81:
            status, color = 'SLIPPING', RED
        elif lift > 75:
            status, color = 'HELD', GREEN
        elif lift > 1:
            status, color = 'LIFT', BLUE
        else:
            status, color = 'CLOSE', BLUE
        text(x+350, 76, status, 14, True, color, 'ra')
        cx, floor, scale = x+88, 261, 1.19
        for h in (20, 60, 100):
            y = round(floor-scale*h)
            d.line((x+16, y, x+163, y), fill='#e5ecf2')
        d.rectangle((x+14, floor, x+164, floor+5), fill='#9aafbf')
        cy = round(floor-scale*(20+lift))
        gap = scale*r['gap_mm']/2
        for sign in (-1, 1):
            edge = round(cx + sign*gap)
            outer = edge + sign*10
            d.rectangle((min(edge,outer), cy-18, max(edge,outer), cy+18), fill=BLUE)
            d.line((outer, cy, cx+sign*61, cy), fill=BLUE, width=7)
        bx, by = round(cx+scale*r['center_x_mm']), round(floor-scale*z)
        d.ellipse((bx-24,by-24,bx+24,by+24), fill=ORANGE, outline='#c96121', width=2)
        d.line((bx-4,by,bx+4,by), fill='#8f441c', width=1)
        d.line((bx,by-4,bx,by+4), fill='#8f441c', width=1)
        metrics = [('Height', f'{z:.1f} mm'), ('Load/jaw', f'{n:.2f} N'),
                   ('Mean T', f"{r['temperature_c']:.1f} °C"),
                   ('Dia. loss', f"{r['measured_mid_diameter_loss_um']:z.1f} µm")]
        for j, (key, val) in enumerate(metrics):
            top = 115 + 38*j
            text(x+180, top, key, 13, color=MUTED)
            text(x+350, top-2, val, 15, True, anchor='ra')
    return im


def render(a, b, out):
    pairs = list(zip(read(a), read(b)))
    # Sample slowly moving approach every 100 ms, slip every 20 ms.
    indices = [0] + list(range(4, 105, 5)) + list(range(106, 123, 2)) + list(range(123, 150))
    images = [frame(pairs[k]) for k in indices]
    # Include states that are not visible at the start.
    samples = Image.new('RGB', (W, H*3))
    for i, im in enumerate((images[0], images[22], images[-1])):
        samples.paste(im, (0, i*H))
    palette = samples.quantize(colors=96, dither=Image.Dither.NONE)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    delay = [130 if k < 105 else 90 for k in indices]
    delay[-1] = 1600
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=delay,
                   disposal=1, loop=0, optimize=True)
    with Image.open(out) as decoded:
        if decoded.n_frames != len(indices):
            raise ValueError('Unexpected number of encoded frames')
    print(f'{out}: {len(images)} frames, {out.stat().st_size} bytes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('accelerated', type=Path)
    p.add_argument('accelerated_fixed', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    render(args.accelerated, args.accelerated_fixed, args.output)

