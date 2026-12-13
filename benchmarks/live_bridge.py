"""JSON Lines process for an external UI (e.g. Isaac Kit). No CSV replay or socket."""
from __future__ import annotations

import json
import math
import sys

from benchmarks.live_mujoco import LiveTrial


def state(trial):
    m, d = trial.rig.model, trial.rig.data
    free = m.joint("billet_free").qposadr[0]
    jp = {name: float(d.qpos[m.joint(name).qposadr[0]])
          for name in ("lift_z","reach_y","jaw_left","jaw_right")}
    return dict(closure_goal_m=trial.closure, lift_goal_m=trial.lift, reach_goal_m=trial.reach,
                billet_xyz_m=list(d.qpos[free:free+3]),
                billet_quat_wxyz=list(d.qpos[free+3:free+7]),
                joints_m=jp, thermal_surface_c=trial.thermal.state.surface_profile_c.tolist(),
                contact_material_angles_rad=trial.g.angles_rad, **trial.sample())


def main():
    trial = None
    interpolation = "hold"
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if not isinstance(req,dict):
                raise ValueError("request must be a JSON object")
            op = req.get("op")
            if op == "reset":
                pad = float(req.get("pad_mm",40.))
                if pad not in (10.,40.):
                    raise ValueError("pad_mm must be 10 or 40")
                jaw_c=req.get("jaw_start_c")
                if jaw_c is not None:
                    jaw_c=float(jaw_c)
                    if not 25. <= jaw_c <= 500.:
                        raise ValueError("jaw_start_c must be in [25,500]")
                mode = req.get("interpolation","hold")
                if mode not in ("hold","linear"):
                    raise ValueError("interpolation must be hold or linear")
                trial = LiveTrial(pad_mm=pad,jaw_initial_c=jaw_c)
                interpolation = mode
                trial.closure = trial.lift = trial.reach = 0.
                result = dict(t_s=0.,pad_mm=pad,dt_s=.02,interpolation=interpolation)
            elif op == "step":
                if trial is None:
                    raise ValueError("reset first")
                c = float(req.get("closure_m",trial.closure))
                h = float(req.get("lift_m",trial.lift))
                r = float(req.get("reach_m",trial.reach))
                if not (-.080 <= r <= .020 and math.isfinite(c) and 0. <= c <= .017 and
                        math.isfinite(h) and 0. <= h <= .12):
                    raise ValueError("closure_m in [0,.017], lift_m in [0,.12], reach_m in [-.08,.02]")
                before = (trial.closure,trial.lift,trial.reach)
                trial.closure,trial.lift,trial.reach = c,h,r
                trial.advance(ramp_from=before if interpolation=="linear" else None)
                result = state(trial)
            elif op == "quit":
                print(json.dumps({"ok": True}), flush=True)
                return
            else:
                raise ValueError("op must be reset, step or quit")
            print(json.dumps({"ok": True, **result}, allow_nan=False),flush=True)
        except (ValueError,TypeError,OverflowError) as error:
            print(json.dumps({"ok": False,"error": str(error)}),flush=True)


if __name__ == "__main__":
    main()

