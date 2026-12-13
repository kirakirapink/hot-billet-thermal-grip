"""Compare a cooling aluminum cylinder gripped with fixed vs changing diameter."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

from cylinder_mechanical import CylinderRig
from cylinder_thermal import CylinderConfig, CylinderThermal


CASES = ("stable", "marginal_fixed", "marginal_shrink")
G = 9.81


def run_case(cfg, seconds, out, *, case, friction, overtravel, offset, tilt,
             thermal_stride=20, sample_s=.02, write_csv=True):
    if case not in CASES:
        raise ValueError(f"unknown case {case}")
    if seconds <= .01 or sample_s <= 0 or thermal_stride < 1:
        raise ValueError("positive run and sampling times required")
    # Include thermal cooling in both marginal runs. Only feed its diameter
    # change to the contact solver in the shrink case.
    feedback = case != "marginal_fixed"
    rig = CylinderRig(diameter_m=cfg.diameter_m, length_m=cfg.length_m,
                      friction=friction, overtravel_m=overtravel,
                      offset_m=offset, tilt_rad=tilt)
    therm = CylinderThermal(cfg)
    state = therm.state
    mass = 2700.0 * math.pi * (cfg.diameter_m/2)**2 * cfg.length_m
    n = round(seconds/rig.dt)
    samples_every = max(thermal_stride, round(sample_s/(rig.dt*thermal_stride))*thermal_stride)
    rows = []
    peak_z = -math.inf
    peak_held_z = -math.inf
    lifted = False
    dropped_at = None
    slip_at = None
    postlift_min_margin = None
    energy_resid = 0.
    last_t = 0.
    accum_left = accum_right = elapsed = 0.
    last = None
    for i in range(1, n+1):
        g = rig.step(state.diameter_m if feedback else cfg.diameter_m)
        last = g
        accum_left += g.left_N*rig.dt
        accum_right += g.right_N*rig.dt
        elapsed += rig.dt
        if i % thermal_stride == 0 or i == n:
            state = therm.step(elapsed,accum_left/elapsed,accum_right/elapsed,
                               angles_rad=g.angles_rad)
            accum_left = accum_right = elapsed = 0.
            energy_resid = max(energy_resid,abs(state.energy_error_j))
        peak_z=max(peak_z,g.z_m)
        safe_lift = (g.time_s >= 1.3 and g.lift_m >= .045
                     and g.z_m >= cfg.diameter_m/2 + .042 and g.support_N < .25*mass*G
                     and g.left_N > 0 and g.right_N > 0)
        lifted |= safe_lift
        if lifted:
            peak_held_z=max(peak_held_z,g.z_m)
        margin = friction*(g.left_N+g.right_N) - mass*G
        if lifted and dropped_at is None:
            postlift_min_margin = margin if postlift_min_margin is None else min(margin,postlift_min_margin)
            if slip_at is None and peak_held_z-g.z_m >= .001:
                slip_at = dict(time_s=g.time_s,diameter_shrink_um=1000*state.shrink_mm,margin_n=margin,
                               left_n=g.left_N,right_n=g.right_N)
            if peak_held_z-g.z_m >= .020:
                dropped_at = dict(time_s=g.time_s,diameter_shrink_um=1000*state.shrink_mm,margin_n=margin)
        if i == 1 or i % samples_every == 0 or i == n:
            last_t = g.time_s
            if write_csv:
                row = dict(t_s=g.time_s,left_n=g.left_N,right_n=g.right_N,
                           margin_n=margin,gap_mm=1000*g.gap_m,table_n=g.support_N,
                           billet_z_mm=1000*g.z_m,slip_mm=1000*g.slip_m,
                           roll_deg=math.degrees(g.roll_rad),tilt_deg=math.degrees(g.tilt_rad),
                           diameter_mm=1000*state.diameter_m,
                           mechanical_diameter_mm=1000*g.actual_width_m,
                           shrink_um=1000*state.shrink_mm,
                           temperature_mean_c=state.mean_c,temperature_center_c=state.center_c,
                           face_left_c=state.surface_c[0],face_right_c=state.surface_c[1],
                           jaw_left_c=state.jaw_c[0],jaw_right_c=state.jaw_c[1],
                           jaw_left_w=state.heat_w[0],jaw_right_w=state.heat_w[1],
                           contact_left_mm2=1e6*state.area_m2[0],contact_right_mm2=1e6*state.area_m2[1],
                           energy_error_j=state.energy_error_j,
                           jaw_left_angle_rad=g.angles_rad[0],jaw_right_angle_rad=g.angles_rad[1],
                           qpos=json.dumps(rig.data.qpos.tolist(),separators=(",",":")))
                for j,t in enumerate(state.surface_profile_c):
                    row[f"surface_{j:02d}_c"]=float(t)
                rows.append(row)
    if write_csv:
        out.mkdir(parents=True,exist_ok=True)
        with (out/f"{case}.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader();w.writerows(rows)
    return dict(case=case,friction=friction,closure_overtravel_um=1e6*overtravel,
                offset_mm=offset*1000,tilt_deg=math.degrees(tilt),feedback=feedback,
                duration_s=last_t,lifted=lifted,dropped=bool(dropped_at),
                first_slip=slip_at,drop=dropped_at,max_billet_z_mm=1000*peak_z,
                final_billet_z_mm=1000*last.z_m,final_support_n=last.support_N,
                landed_after_drop=bool(dropped_at and last.support_N>0.75*mass*G and abs(last.z_m-cfg.diameter_m/2)<.008),
                final_grip_n=[last.left_N,last.right_N],weight_n=mass*G,
                min_friction_margin_after_lift_n=postlift_min_margin,
                mean_c=state.mean_c,center_c=state.center_c,
                final_diameter_shrink_um=1000*state.shrink_mm,
                contact_energy_j=list(state.contact_energy_j),
                max_energy_error_j=energy_resid)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds",type=float,default=120.)
    p.add_argument("--mu",type=float,default=.18)
    p.add_argument("--initial-c",type=float,default=500.)
    p.add_argument("--jaw-initial-c",type=float,default=None,help="Default: initial billet surface temperature")
    p.add_argument("--overtravel-um",type=float,default=115.)
    p.add_argument("--offset-mm",type=float,default=.20)
    p.add_argument("--tilt-deg",type=float,default=.17)
    p.add_argument("--output",type=Path,default=Path("runs/aluminum"))
    p.add_argument("--thermal-stride",type=int,default=20)
    p.add_argument("--no-csv",action="store_true")
    p.add_argument("--case",choices=("all",*CASES),default="all")
    args=p.parse_args()
    if not 0 < args.seconds <= 600 or args.mu < 0 or args.thermal_stride < 1:
        p.error("seconds 0–600; friction non-negative; thermal stride positive")
    if not 25 <= args.initial_c < 582:
        p.error("assumed solid 6061 model only; initial billet temperature must be in [25, 582) °C")
    if args.jaw_initial_c is not None and args.jaw_initial_c>args.initial_c:
        p.error("jaw start cannot exceed billet start in this cooling-only geometry model")
    cfg=CylinderConfig(initial_c=args.initial_c,ambient_c=25.,jaw_initial_c=args.jaw_initial_c)
    wanted=CASES if args.case=="all" else [args.case]
    runs=[]
    for case in wanted:
        runs.append(run_case(cfg,args.seconds,args.output,case=case,friction=args.mu,
                             overtravel=(500. if case=="stable" else args.overtravel_um)*1e-6,
                             offset=args.offset_mm*1e-3,tilt=math.radians(args.tilt_deg),
                             thermal_stride=args.thermal_stride,write_csv=not args.no_csv))
    info={"config":asdict(cfg),"runs":runs,"sample_s":.02,"thermal_stride":args.thermal_stride}
    args.output.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)
    (args.output/"summary.json").write_text(payload+"\n",encoding="utf-8")
    print(payload)


if __name__=="__main__":
    main()
