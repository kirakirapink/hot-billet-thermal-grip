"""Compare four cases and show forces and temperatures in the nominal run."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

LABELS = {
    "open_thermal": ("Contact heat off", "#6c757d", "--"),
    "high_resistance": ("Higher resistance", "#2575a6", "-."),
    "nominal": ("Nominal", "#dd7714", "-"),
    "low_resistance": ("Lower resistance", "#ad284b", ":"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="?", default=Path("runs"))
    args = p.parse_args()
    traces = {}
    for case in LABELS:
        with (args.runs / (case+".csv")).open() as f:
            traces[case] = [{k: float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    force, avg, temps, shrink = axs.flat
    for case, rows in traces.items():
        label, color, line = LABELS[case]
        sec = [r["t_s"] for r in rows]
        avg.plot(sec, [r["mean_c"] for r in rows], line, color=color, label=label)
        shrink.plot(sec, [1000*r["shrink_mm"] for r in rows], line, color=color, label=label)
    rows = traces["nominal"]
    sec = [r["t_s"] for r in rows]
    cols = list(zip(*[(r["left_n"], r["right_n"]) for r in rows]))
    force.plot(sec, cols[0], color="#00838f", label="Left jaw")
    force.plot(sec, cols[1], "--", color="#5b4562", label="Right jaw")
    ax2 = force.twinx()
    ax2.plot(sec, [r["billet_z_mm"]-rows[0]["billet_z_mm"] for r in rows],
             color="#888888", alpha=.55, label="Billet lift")
    ax2.set_ylabel("Lift [mm]", color="#666666")
    force.legend(loc="center right")
    for key, lab, c in [("center_c","Billet center","#ad284b"),
                        ("surface_left_c","Billet contact face","#dd7714"),
                        ("jaw_left_c","Jaw node","#2575a6")]:
        temps.plot(sec, [r[key] for r in rows], color=c, label=lab)
    for ax, title, y in [(force,"Grip and lift / nominal","Contact normal force [N]"),
                         (avg,"Bulk cooling / sensitivity","Mean billet temperature [°C]"),
                         (temps,"Interface and bulk / nominal","Temperature [°C]"),
                         (shrink,"Width contraction / sensitivity","Relative to hot width [µm]")]:
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel(y)
        ax.grid(alpha=.2)
    avg.legend(fontsize=8)
    temps.legend(fontsize=8)
    fig.suptitle("Hot steel billet: thermal contact changes cooling and contraction", fontsize=15)
    fig.savefig(args.runs / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
