"""Online thermal/contact benchmark. Run from repo root with python -m benchmarks.live_mujoco."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import platform
import time

import mujoco
import numpy as np

from cylinder_mechanical import CylinderRig
from cylinder_thermal import CylinderConfig, CylinderThermal

BUILTIN = {
    "marginal_fixed": (40., False, ()),
    "marginal_shrink": (40., True, ()),
    "rescue": (40., True, ((25., .012500, None),)),
    "release_early": (40., True, ((5., .011500, None),)),
    "lift_early": (40., True, ((.8, None, .080),)),
    "short_pad": (10., True, ()),
}


class LiveTrial:
    def __init__(self, *, pad_mm=40., feedback=True, jaw_initial_c=None):
        self.cfg = CylinderConfig(overlap_m=pad_mm * .001, jaw_initial_c=jaw_initial_c)
        self.thermal = CylinderThermal(self.cfg)
        self.rig = CylinderRig(overtravel_m=.000115, tilt_rad=math.radians(.17),
                               pad_length_m=pad_mm * .001)
        self.feedback = feedback
        self.closure = self.lift = self.reach = None
        self.overlaps = (self.cfg.overlap_m,self.cfg.overlap_m)
        self.best_held_slip = None
        self.lifted = False
        self.slip = self.drop = None
        self.g = None

    def advance(self, *, ramp_from=None):
        """Advance 20 ms; optional interpolation starts at the previous numeric command."""
        nsteps = 20
        g = self.g
        t = self.thermal.state
        pair_loads = np.zeros(2)
        overlap_loads = np.zeros(2)
        targets = (self.closure,self.lift,self.reach)
        for i in range(nsteps):
            if ramp_from is None:
                closure,lift,reach = targets
            else:
                f = (i+1)/nsteps
                closure,lift,reach = (x+f*(y-x) for x,y in zip(ramp_from,targets))
            g = self.rig.step(t.diameter_m if self.feedback else self.cfg.diameter_m,
                              closure_cmd_m=closure,lift_cmd_m=lift,reach_cmd_m=reach)
            load = np.array((g.left_N,g.right_N))
            pair_loads += load
            if self.reach is not None:
                # World-Y projected extents: approximate footprint for near-aligned flat jaws.
                align = abs(math.cos(g.tilt_rad)*math.cos(g.pitch_rad))
                body_half = .5*(self.cfg.length_m*align+g.actual_width_m*math.sqrt(max(0.,1-align**2)))
                pad_half = self.cfg.overlap_m/2
                overlap = max(0., min(g.y_m+body_half,g.reach_m+pad_half)
                                  - max(g.y_m-body_half,g.reach_m-pad_half))
                overlap_loads += load*overlap
            if (g.lift_m >= .045 and g.z_m >= .062 and g.left_N > 0 and g.right_N > 0
                and g.support_N < .25 * self.cfg.mass_kg * 9.81):
                self.lifted = True
            if self.lifted:
                # Hand-relative so intentional vertical hand movement is not itself slip.
                self.best_held_slip = (g.slip_m if self.best_held_slip is None
                                       else min(self.best_held_slip, g.slip_m))
                event = dict(t_s=g.time_s,
                             collision_shrink_um=1e6*(self.cfg.diameter_m-g.actual_width_m))
                if self.slip is None and g.slip_m - self.best_held_slip >= .001:
                    self.slip = event
                if self.drop is None and g.slip_m - self.best_held_slip >= .020:
                    self.drop = event
        self.g = g
        overlaps = None
        if self.reach is not None:
            self.overlaps = tuple(np.divide(overlap_loads,pair_loads,out=np.zeros(2),where=pair_loads>0))
            overlaps = self.overlaps
        return self.thermal.step(nsteps*self.rig.dt, *(pair_loads/nsteps),
                                 angles_rad=g.angles_rad,overlap_m=overlaps)

    def sample(self):
        g, th, rig = self.g, self.thermal.state, self.rig
        cid = rig.model.geom("billet_cylinder").id
        return dict(t_s=g.time_s, command_gap_mm=None if self.closure is None else 64-2000*self.closure,
                    command_lift_mm=None if self.lift is None else 1000*self.lift,
                    command_reach_mm=None if self.reach is None else 1000*self.reach,
                    hand_axial_mm=1000*g.reach_m, billet_axial_mm=1000*g.y_m,
                    overlap_left_mm=1000*self.overlaps[0], overlap_right_mm=1000*self.overlaps[1],
                    contact_left_j=float(th.contact_energy_j[0]), contact_right_j=float(th.contact_energy_j[1]),
                    temp_c=th.mean_c, diam_requested_mm=1000*th.diameter_m,
                    diam_collider_mm=2000*float(rig.model.geom_size[cid, 0]),
                    grip_gap_mm=1000*g.gap_m, left_n=g.left_N, right_n=g.right_N,
                    support_n=g.support_N, height_mm=1000*g.z_m, slip_mm=1000*g.slip_m,
                    energy_error_j=th.energy_error_j)


def simulate(case, seconds, output):
    pad_mm, feedback, events = BUILTIN[case]
    trial = LiveTrial(pad_mm=pad_mm, feedback=feedback)
    nblocks = round(seconds/.02)
    durations, rows, applied = [], [], []
    j = 0
    for i in range(nblocks):
        wall = time.perf_counter()
        while j < len(events) and i*.02 + 1e-10 >= events[j][0]:
            scheduled, c, l = events[j]
            if c is not None:
                trial.closure = c
            if l is not None:
                trial.lift = l
            applied.append(dict(scheduled_s=scheduled, applied_t_s=i*.02,
                                closure_m=trial.closure, lift_m=trial.lift))
            j += 1
        trial.advance()
        rows.append(trial.sample())
        durations.append(time.perf_counter()-wall)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        with (output/f"{case}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    row = rows[-1]
    sim_time = nblocks*.02
    return dict(backend="mujoco-cpu", backend_version=mujoco.__version__,
                platform=f"{platform.system()} {platform.machine()}", case=case,
                pad_length_mm=pad_mm, thermal_feedback=feedback, events=applied,
                simulation_s=sim_time, runtime_s=sum(durations), speed_ratio=sim_time/sum(durations),
                interval_ms={"p50":1000*float(np.percentile(durations,50)),
                             "p95":1000*float(np.percentile(durations,95)),
                             "p99":1000*float(np.percentile(durations,99)),
                             "max":1000*max(durations),
                             "over_20ms":sum(t>.02 for t in durations)},
                lifted=trial.lifted, first_1mm_descent=trial.slip, first_20mm_descent=trial.drop,
                max_energy_error_j=max(abs(r["energy_error_j"]) for r in rows), final=row)


def _temperature_palette(temperatures):
    t = np.clip((np.asarray(temperatures)-25.)/475.,0.,1.)
    return np.stack((.25+.75*t,.35-.22*t,.72-.66*t),axis=-1)


def viewer(pad_mm):
    from mujoco import viewer as mv
    q = SimpleQueue()
    trial = LiveTrial(pad_mm=pad_mm)
    trial.closure = trial.lift = trial.reach = 0.
    desired = (0.,0.,0.)
    # Stable display handles; actual physics updates the compiled collider independently.
    display_model = trial.rig.model
    display_data = mujoco.MjData(display_model)
    geom = display_model.geom("billet_cylinder").id
    print("A/D = open/close 25 µm per jaw; W/S = lift/lower 5 mm; G = grasp 115 µm; "
          "Q/E = retract/extend 5 mm; O = open; P = pause. Open the terminal for live temperature and loads.", flush=True)
    with mv.launch_passive(display_model, display_data, key_callback=q.put,
                           show_left_ui=False,show_right_ui=False) as view:
        with view.lock():
            view.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            view.cam.fixedcamid = display_model.camera("overview").id
        paused = False
        frame = 0
        while view.is_running():
            start = time.perf_counter()
            while True:
                try:
                    k = q.get_nowait()
                except Empty:
                    break
                c, l, r = desired
                if k == ord("P"):
                    paused = not paused
                elif k == ord("A"):
                    c -= .000025
                elif k == ord("D"):
                    c += .000025
                elif k == ord("G"):
                    c = .012115
                elif k == ord("O"):
                    c = 0.
                elif k == ord("W"):
                    l += .005
                elif k == ord("S"):
                    l -= .005
                elif k == ord("Q"):
                    r -= .005
                elif k == ord("E"):
                    r += .005
                desired = max(0., min(c,.017)), max(0., min(l,.12)), max(-.080,min(r,.020))
            if not paused:
                before = (trial.closure,trial.lift,trial.reach)
                # Keep keyboard targets responsive without issuing 5 mm physics jumps.
                bounds = (.00065,.00065,.00055)  # displacement per 20 ms GUI update
                trial.closure,trial.lift,trial.reach = (x+max(-ds,min(y-x,ds))
                                                      for x,y,ds in zip(before,desired,bounds))
                th = trial.advance(ramp_from=before)
                with view.lock():
                    display_model.geom_size[geom,0] = trial.g.actual_width_m/2
                    display_model.geom_rgba[geom,:3] = _temperature_palette(th.mean_c)
                    display_data.qpos[:] = trial.rig.data.qpos
                    mujoco.mj_forward(display_model, display_data)
                view.sync()
                if frame % 25 == 0:
                    r = trial.sample()
                    print(f'{r["t_s"]:6.2f}s  {r["temp_c"]:6.2f}C  collider={r["diam_collider_mm"]:.5f}mm'
                          f'  jaws={r["left_n"]:.2f}/{r["right_n"]:.2f}N  z={r["height_mm"]:.2f}mm  lift={trial.g.lift_m*1000:.2f}mm  reach={r["hand_axial_mm"]:.2f}mm',flush=True)
                frame += 1
            time.sleep(max(0., .02-(time.perf_counter()-start)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=("all", *BUILTIN), default="all")
    p.add_argument("--seconds", type=float, default=90.)
    p.add_argument("--output", type=Path, default=Path("runs/live_mujoco"))
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--pad-mm", choices=(10.,40.), type=float, default=40.)
    a = p.parse_args()
    if a.viewer:
        viewer(a.pad_mm)
        return
    if not .02 <= a.seconds <= 600:
        p.error("--seconds must be between 0.02 and 600")
    data = [simulate(c,a.seconds,a.output) for c in (BUILTIN if a.case=="all" else (a.case,))]
    (a.output/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))


if __name__ == "__main__":
    main()

