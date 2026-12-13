"""Check the micron contact gate, JSONL entry point and optional three-world result."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco_warp as mjw
import numpy as np
import warp as wp

from benchmarks.mjwarp_line import D0, LineBatch
from mechanical import _ramp


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def check_contact_gate():
    """Fixed poses with 39.995 mm jaw clearance: sweep size, never move jaws."""
    rig = LineBatch(aligned=True)
    q = rig.d.qpos.numpy().copy()
    q[:, rig.jaws] = .0120025
    q[:, rig.lift] = .040
    q[:, rig.free + 2] = .060
    rig.d.qpos.assign(q)
    rig.ctrl[:, rig.up] = .040
    rig.ctrl[:, rig.closure] = .012115
    rig.d.ctrl.assign(rig.ctrl)
    records = []
    for schedule in ([0, 12, 48], [24, 0, 24], [48, 12, 0], [0, 0, 0]):
        loss = np.array(schedule)
        rig.resize(D0 - loss * 1.e-6)
        mjw.forward(rig.m, rig.d)
        force, _ = rig.contacts()
        np.testing.assert_array_equal(q, rig.d.qpos.numpy())
        n = int(rig.d.nacon.numpy()[0])
        ids = rig.d.contact.worldid.numpy()[:n]
        count = np.bincount(ids, minlength=rig.n)
        np.testing.assert_array_equal(count, (loss == 0) * 4)
        np.testing.assert_array_equal(force[:, 2], 0.)
        np.testing.assert_array_equal(force[:, :2] > 0., np.repeat((loss == 0)[:, None], 2, axis=1))
        gap = rig.d.contact.dist.numpy()[:n].astype(float)
        np.testing.assert_allclose(gap * 1.e6, -2.5, atol=.025)
        records.append(dict(diameter_loss_um=schedule, contacts=count.tolist(),
                            loads_n=force.tolist(), gaps_um=(gap*1.e6).tolist()))
    return records


def send(bridge, data, ok=True):
    bridge.stdin.write(json.dumps(data) + "\n")
    bridge.stdin.flush()
    line = bridge.stdout.readline()
    if not line:
        raise RuntimeError("no response from the bridge")
    answer = json.loads(line)
    require(answer["ok"] is ok, answer)
    return answer


def check_bridge(device):
    """Exercise the actual executable: open, grip, lift, translate, release, land."""
    cmd = [sys.executable, "-m", "benchmarks.mjwarp_line_bridge", "--device", device]
    snapshots = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as bridge:
        try:
            send(bridge, dict(op="step"), False)
            send(bridge, dict(op="reset", pad_mm=40, interpolation="linear"))
            send(bridge, dict(op="step", reach_m=.500), False)
            for i in range(200):
                t = (i+1)*.02
                goal = .0125*_ramp(t, .2, .8) - .0015*_ramp(t, 3.4, 3.5)
                h = .08*_ramp(t, 1., 1.8)
                y = -.038*_ramp(t, 2., 3.2)
                state = send(bridge, dict(op="step", closure_m=goal, lift_m=h, reach_m=y))
                require(abs(state["t_s"]-t)<1.e-10, "clock mismatch")
                if i in (49, 99, 159, 169, 184, 199):
                    snapshots.append({k:state[k] for k in (
                        "t_s", "left_n", "right_n", "support_n", "height_mm",
                        "hand_axial_mm", "billet_axial_mm", "overlap_left_mm",
                        "overlap_right_mm", "temp_c", "diam_collider_mm",
                        "contact_left_j", "contact_right_j", "energy_error_j")})
            send(bridge, dict(op="quit"))
        except BaseException:
            bridge.kill()
            raise
    require(bridge.returncode == 0, "bridge exited abnormally")
    lift, move, land = snapshots[1], snapshots[2], snapshots[-1]
    require(lift["height_mm"]>95 and move["height_mm"]>95, "not lifted")
    require(move["billet_axial_mm"]<-35 and
            abs(move["hand_axial_mm"]-move["billet_axial_mm"])<1, "axial slip")
    require(land["height_mm"]<21 and land["support_n"]>3, "not supported by floor")
    require(land["left_n"]==0 and land["right_n"]==0, "still held by jaws")
    require(land["diam_collider_mm"]<lift["diam_collider_mm"], "collider not cooling")
    return snapshots


def check_summary(path, device):
    report = json.loads(path.read_text())
    require(report["version"] == mjw.__version__ and report["device"] == device, "wrong backend")
    rows = {r["case"]:r for r in report["results"]}
    require(all(r["lifted"] for r in rows.values()), "initial grip failed")
    for case in ("fixed", "rescue"):
        row = rows[case]
        require(row["first_1mm_s"] is None and row["final"]["height_mm"]>95, case)
    drop = rows["shrink"]
    require(drop["landed_s"] is not None and drop["final"]["support_n"]>3, "no landing")
    require(2.<drop["first_1mm_s"]<drop["first_20mm_s"]<drop["landed_s"], "event order")
    require(0.<report["rescue_trigger_s"]<drop["first_1mm_s"], "late intervention")
    require(abs(rows["fixed"]["final"]["collider_shrink_um"])<.01, "fixed size changed")
    require(drop["diam_loss_at_1mm_um"]>10., "no shrink before slip")
    require(max(r["max_energy_error_j"] for r in rows.values())<1.e-5, "thermal residual")
    return dict(thermal_factor_after_2s=report["thermal_factor_after_2s"],
                duration_s=drop["final"]["t_s"], landed_s=drop["landed_s"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs/mjwarp_line/checks.json"))
    p.add_argument("--summary", type=Path, action="append", default=[])
    p.add_argument("--gate-only", action="store_true")
    a = p.parse_args()
    if os.environ.get("WARP_CACHE_PATH"):
        wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    wp.init()
    if a.device not in [str(d) for d in wp.get_devices()]:
        p.error("requested device unavailable; no fallback")
    wp.set_device(a.device)
    report = dict(backend="mjwarp", version=mjw.__version__, warp=wp.__version__,
                  device=a.device, gate_gap_mm=39.995, gate=check_contact_gate(),
                  summaries=[check_summary(path, a.device) for path in a.summary])
    if not a.gate_only:
        report["bridge"] = check_bridge(a.device)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"PASS {a.output}")


if __name__ == "__main__":
    main()
