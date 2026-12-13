"""Generate the static contact-FEM README comparison from recorded solver results.

Python 3.10+; PNG export additionally requires Inkscape and a Japanese font
(e.g. Noto Sans CJK JP). No third-party Python libraries or simulation needed.

python benchmarks/plot_contact_fem.py --input results/advanced --output results/media/contact_fem
"""
import argparse
import csv
import gzip
from html import escape
import json
from pathlib import Path
import subprocess


def make_svg(folder):
    data = json.loads((folder/"contact_fem.json").read_text(encoding="utf-8"))
    threshold = data["defaults"]["threshold_per_jaw_n"]
    onset = next(r["first_capacity_deficit"] for r in data["cases"]
                 if r["case"] == "marginal_shrink")
    crossing = onset["t_s"]
    names = ("marginal_shrink", "marginal_fixed", "rescue")
    runs = {key: [] for key in names}
    gz = folder/"contact_fem.csv.gz"
    handle = gzip.open(gz, "rt") if gz.exists() else (folder/"contact_fem.csv").open()
    with handle as source:
        for row in csv.DictReader(source):
            if row["case"] in runs:
                runs[row["case"]].append((float(row["t_s"]), float(row["normal_n_per_jaw"])))
    cool, fixed, rescue = (runs[k] for k in names)
    if any([t for t, _ in run] != list(range(91)) for run in runs.values()):
        raise ValueError("Expected 1-second samples for the 90-second FEM comparison")
    rise = next(t for t, f in rescue if f > 20)
    if not (cool[int(crossing)][1] >= threshold >= cool[int(crossing)+1][1]):
        raise ValueError("The saved crossing is inconsistent with the thermal trace")

    navy = "#172F46"
    slate = "#4A6175"
    grid = "#D7E1E9"
    orange = "#CB5215"
    blue = "#315F9F"
    teal = "#007765"
    bg = "#FAFBFC"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="412" viewBox="0 0 720 412" role="img" aria-labelledby="title desc">',
        '<title id="title">熱弾性FEM：片爪の法線力の推移</title>',
        f'<desc id="desc">熱収縮を含む静的解析では{crossing:.2f}秒で自重を支える目安の{threshold:.2f} Nを割る。熱ひずみなし、または25秒での増し締めでは90秒まで割らない。落下の計算ではない。</desc>',
        '<defs><clipPath id="zoom"><rect x="51" y="198" width="484" height="148"/></clipPath></defs>',
        '<g font-family="Noto Sans CJK JP,Hiragino Sans,Yu Gothic,sans-serif" font-variant-numeric="tabular-nums">',
        f'<rect width="720" height="412" fill="{bg}"/>',
    ]

    def label(x, y, txt, size=18, color=slate, weight=500, align="start"):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(txt)}</text>')

    def line(x1, y1, x2, y2, color=grid, width=1, dash="none"):
        svg.append(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" fill="none" '
                   f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def dot(x, y, color, radius=4):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" stroke="{bg}" stroke-width="1.6"/>')

    def x(t):
        return 53+480*t/90

    def full(f):
        return 143-86*f/50

    def zoom(f):
        return 345-147*(f-8)/3

    def curve(values, transform, color, width=3.4, dash="none"):
        points = " ".join(f"{x(t):.2f},{transform(f):.2f}" for t, f in values)
        svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="{width}" '
                   f'stroke-linejoin="round" stroke-dasharray="{dash}" fill="none"/>')

    label(18, 31, "熱弾性 FEM   ｜   片爪の法線力 [N]", 21, navy, 700)
    label(700, 30, "静的な参照解（落下動画ではありません）", 16, slate, 500, "end")
    line(18, 43, 701, 43)

    # Both panels share time coordinates; a separate ordinate makes the
    # 8–11 N range legible without implying that the tightening force is small.
    svg.append(f'<rect x="53" y="{zoom(threshold):.2f}" width="480" height="{345-zoom(threshold):.2f}" fill="#FBEDE4"/>')
    for t in (0, 15, 30, 45, 60, 75, 90):
        line(x(t), 57, x(t), 143)
        line(x(t), 198, x(t), 345)
        label(x(t), 370, str(t), 17, align="middle")
    for level in (0, 25, 50):
        line(53, full(level), 533, full(level))
        label(42, full(level)+6, str(level), 17, align="end")
    for level in (8, 9, 10, 11):
        line(53, zoom(level), 533, zoom(level))
        label(42, zoom(level)+6, str(level), 17, align="end")

    # Before tightening, rescue and cooling are identical. Draw the command
    # step vertically at its actual application time, not one second early.
    curve(fixed, full, blue, 2.7, "7 4")
    curve(cool, full, orange, 2.8)
    curve([cool[int(rise)]]+rescue[int(rise):], full, teal, 3.8)
    dot(x(rise), full(rescue[int(rise)][1]), teal, 4.5)
    label(x(rise)+13, 102, f"{rise:g}秒で増し締め", 18, teal, 700)
    dot(533, full(rescue[-1][1]), teal)
    label(555, 76, "増し締め後", 18, teal, 700)
    label(555, 101, f"{rescue[-1][1]:.2f} N", 22, teal, 700)
    label(555, 139, "各値は90秒時点", 16)

    label(53, 178, "8–11 N を拡大", 17, navy, 700)
    label(533, 178, f"自重を支える目安  mg / (2μ)   ·   μ = {data['defaults']['mu']:g}", 15, slate, 500, "end")
    line(53, zoom(threshold), 533, zoom(threshold), slate, 2, "5 5")
    svg.append('<g clip-path="url(#zoom)">')
    # At t=0 the jaws are open; do not connect a synthetic ramp into the inset.
    curve(fixed[1:], zoom, blue, 3.3, "10 5")
    curve(cool[1:], zoom, orange, 4)
    svg.append('</g>')
    dot(533, zoom(fixed[-1][1]), blue)
    dot(533, zoom(cool[-1][1]), orange)
    dot(x(crossing), zoom(threshold), orange, 6.2)
    line(x(crossing)-5, zoom(threshold)+4, x(crossing)-22, 303, orange, 1.5)
    line(x(crossing)-22, 303, 180, 303, orange, 1.5)
    label(65, 312, f"{crossing:.2f} 秒", 22, orange, 700)
    label(65, 334, "支持の目安を下回る", 16, navy, 500)
    for y, text, value, color in [
            (219, "熱ひずみなし", fixed[-1][1], blue),
            (274, "支持の目安", threshold, slate),
            (329, "熱収縮あり", cool[-1][1], orange)]:
        label(555, y, text, 17, color, 700)
        label(555, y+23, f"{value:.2f} N", 21, color, 700)
    label(293, 399, "経過時間 [秒]", 17, navy, 500, "middle")
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/advanced"))
    parser.add_argument("--output", type=Path, default=Path("results/media/contact_fem"))
    parser.add_argument("--svg-only", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    svg, png = args.output.with_suffix(".svg"), args.output.with_suffix(".png")
    svg.write_text(make_svg(args.input), encoding="utf-8")
    if not args.svg_only:
        subprocess.run(["inkscape", str(svg), "--export-filename="+str(png), "--export-width=720"], check=True)


if __name__ == "__main__":
    main()
