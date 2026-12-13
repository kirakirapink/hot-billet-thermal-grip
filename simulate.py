"""Run the gripper + thermal experiment, optionally with the MuJoCo viewer."""
import argparse
from dataclasses import asdict, replace
import csv
import json
from math import isfinite
from pathlib import Path
import platform
import time

import mujoco

from mechanical import GripRig, PAD_AREA_M2
from thermal import ThermalConfig, ThermalModel


CASES = {
    "open_thermal": 0.0,
    "high_resistance": 0.25,
    "nominal": 1.0,
    "low_resistance": 4.0,
}


def run(seconds, cfg, out, case, stride, view=False, geometric_feedback=True,
        on_sample=None, sample_s=0.05):
    if cfg.area_m2 > PAD_AREA_M2:
        raise ValueError("effective contact area exceeds the jaw pad area")
    if geometric_feedback and max(cfg.ambient_c, cfg.jaw_start_c) > cfg.initial_c:
        raise ValueError("this geometry feedback only supports cooling below the hot reference")
    rig = GripRig(width_m=cfg.width_m, height_m=cfg.height_m, length_m=cfg.length_m,
                  density_kg_m3=cfg.mass_kg/(cfg.width_m*cfg.height_m*cfg.length_m))
    model = ThermalModel(cfg)
    s = model.state
    n = round(seconds / rig.dt)
    if n < 1:
        raise ValueError("duration shorter than the mechanical step")
    trace_every = max(1, round(sample_s / rig.dt))
    rows = []
    energy_in_jaws = [0.0, 0.0]
    max_error = 0.0
    peak_bilateral = 0.0
    viewer = None
    if view:
        import mujoco.viewer as mjviewer
        viewer = mjviewer.launch_passive(rig.model, rig.data)

    impulses = [0.0, 0.0]
    elapsed = 0.0
    previous = time.monotonic()
    finished = False
    try:
        if on_sample:
            on_sample(rig, s)
        for i in range(n):
            if viewer and not viewer.is_running():
                break
            g = rig.step(s.width_m if geometric_feedback else cfg.width_m)
            impulses[0] += g.left_N * rig.dt
            impulses[1] += g.right_N * rig.dt
            elapsed += rig.dt
            peak_bilateral = max(peak_bilateral, min(g.left_N, g.right_N))
            k = i + 1
            if k % stride == 0 or k == n:
                s = model.step(elapsed, impulses[0] / elapsed, impulses[1] / elapsed)
                for j in range(2):
                    energy_in_jaws[j] += s.heat_w[j] * elapsed
                max_error = max(max_error, abs(s.energy_error_j))
                impulses = [0.0, 0.0]
                elapsed = 0.0
            if k == 1 or k % trace_every == 0 or k == n:
                rows.append(dict(t_s=g.time_s, left_n=g.left_N, right_n=g.right_N,
                                 gap_mm=1000*g.gap_m, billet_z_mm=1000*g.z_m,
                                 mechanical_face_width_mm=1000*g.actual_width_m,
                                 table_support_n=g.support_N,
                                 width_mm=1000*s.width_m, shrink_mm=s.shrink_mm,
                                 mean_c=s.mean_c, center_c=s.center_c,
                                 patch_free_shrink_mm=s.patch_shrink_mm,
                                 pressure_left_mpa=s.pressure_pa[0]/1e6, pressure_right_mpa=s.pressure_pa[1]/1e6,
                                 h_left_w_m2k=s.conductance_w_m2k[0], h_right_w_m2k=s.conductance_w_m2k[1],
                                 surface_left_c=s.surface_c[0], surface_right_c=s.surface_c[1],
                                 jaw_left_c=s.jaw_c[0], jaw_right_c=s.jaw_c[1],
                                 r_left_k_w=s.resistance_k_w[0], r_right_k_w=s.resistance_k_w[1],
                                 q_left_w=s.heat_w[0], q_right_w=s.heat_w[1]))
                if on_sample and (k % trace_every == 0 or k == n):
                    on_sample(rig, s)
            if viewer and (k % 15 == 0):
                viewer.sync()
                deadline = previous + rig.dt * 15
                time.sleep(max(0.0, deadline - time.monotonic()))
                previous = time.monotonic()
        else:
            finished = True
    finally:
        if viewer:
            viewer.close()
    if not rows:
        raise RuntimeError("no simulation steps were recorded")
    out.mkdir(parents=True, exist_ok=True)
    with (out / (case + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(case=case, finished=finished, simulated_s=rows[-1]["t_s"],
                mean_c=round(s.mean_c,5), center_c=round(s.center_c,5),
                mean_shrink_um=round(s.shrink_mm*1000,5),
                final_width_mm=round(s.width_m*1000,6),
                patch_free_shrink_um=round(s.patch_shrink_mm*1000,5),
                surface_c=[round(t,3) for t in s.surface_c],
                jaw_c=[round(t,3) for t in s.jaw_c],
                interface_resistance_k_w=[round(v,6) if isfinite(v) else None for v in s.resistance_k_w],
                heat_into_jaws_j=[round(q,4) for q in energy_in_jaws],
                peak_bilateral_n=round(peak_bilateral,5),
                final_min_grip_n=round(min(rows[-1]["left_n"],rows[-1]["right_n"]),5),
                lift_mm=round(rows[-1]["billet_z_mm"]-rows[0]["billet_z_mm"],5),
                max_energy_error_j=round(max_error,9))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--case", choices=["all", *CASES], default="all")
    p.add_argument("--thermal-stride", type=int, default=10)
    p.add_argument("--initial-c", type=float, default=1000.0)
    p.add_argument("--ambient-c", type=float, default=25.0)
    p.add_argument("--patch-area-mm2", type=float, default=400.0)
    p.add_argument("--view", action="store_true")
    p.add_argument("--no-feedback", action="store_true", help="Run thermal model without updating mechanical effective width")
    args = p.parse_args()
    if not isfinite(args.seconds) or args.seconds <= 0 or args.thermal_stride < 1:
        p.error("duration and thermal stride must be positive")
    if not 0 < args.patch_area_mm2 <= PAD_AREA_M2*1e6:
        p.error("effective patch area must fit the jaw pad")
    if not args.no_feedback and args.ambient_c > args.initial_c:
        p.error("the geometry feedback mode models cooling only")
    if args.view and args.case == "all":
        p.error("--view requires a single case, e.g. --case nominal")
    cfg = ThermalConfig(initial_c=args.initial_c, ambient_c=args.ambient_c,
                        area_m2=args.patch_area_mm2/1e6)
    cases = CASES if args.case == "all" else [args.case]
    summary = []
    for name in cases:
        factor = CASES[name]
        experiment = replace(cfg, contact_enabled=(factor != 0),
                             h_ref_w_m2k=cfg.h_ref_w_m2k*(factor or 1))
        summary.append(run(args.seconds, experiment, args.output, name,
                           args.thermal_stride, args.view, not args.no_feedback))
    result = dict(mujoco=mujoco.__version__, platform=platform.platform(),
                  python=platform.python_version(), geometric_feedback=not args.no_feedback,
                  thermal_stride=args.thermal_stride, nominal_thermal_parameters=asdict(cfg), runs=summary)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    (args.output/"summary.json").write_text(payload+"\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
