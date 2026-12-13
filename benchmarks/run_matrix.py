"""Run all locally available comparison levels without hiding skipped backends."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/matrix"))
    p.add_argument("--seconds", type=float, default=90., help="MuJoCo CPU trial length")
    p.add_argument("--mjwarp-python", help="Separate Python with MuJoCo Warp installed")
    p.add_argument("--newton-python", help="Separate Python with Newton installed")
    p.add_argument("--device", default="cpu", help="Device for both Warp probes; no fallback")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    root = Path(__file__).resolve().parents[1]
    all_results = {}
    jobs = (
        ("mujoco_online",sys.executable,["-m","benchmarks.live_mujoco","--seconds",str(a.seconds),"--output",str(out/"mujoco")]),
        ("mujoco_contact_gate",sys.executable,["-m","benchmarks.cpu_contact_gate"]),
        ("thermoelastic_reference",sys.executable,["-m","benchmarks.thermoelastic_reference",
                                                  "--output",str(out/"fem.json")]),
        ("mjwarp",a.mjwarp_python,["-m","benchmarks.mjwarp_probe","--device",a.device,
                                  "--case","all","--output",str(out/"mjwarp")]),
        ("newton",a.newton_python,["-m","benchmarks.newton_probe","--device",a.device,
                                  "--modes","soft","rigid","--output",str(out/"newton.json")]),
        ("newton_tet_contact",a.newton_python,["-m","benchmarks.newton_tet_gate","--device",a.device,
                                              "--output",str(out/"newton_tet_contact.json")]),
    )
    for name, exe, args in jobs:
        if exe is None:
            all_results[name] = {"status":"skipped", "reason":"no optional interpreter supplied"}
            continue
        command = [str(Path(exe).absolute()),*args]
        log_path = out/f"{name}.log"
        start = time.perf_counter()
        try:
            with log_path.open("w",encoding="utf8") as f:
                result = subprocess.run(command,cwd=root,stdout=f,stderr=subprocess.STDOUT)
            all_results[name] = dict(status="executed" if result.returncode==0 else "nonzero_exit",
                                     returncode=result.returncode, wall_s=time.perf_counter()-start,
                                     log=log_path.name)
        except OSError as e:
            all_results[name] = {"status":"could_not_start","reason":str(e)}
    # Passing the entry point is not the same as passing a physical criterion.
    all_results["isaac_kit"] = {"status":"separate_runtime", "document":"docs/isaac-sim-6.2.md"}
    (out/"index.json").write_text(json.dumps(all_results,indent=2)+"\n")
    print(json.dumps(all_results,indent=2))
    if any(x["status"] in ("nonzero_exit","could_not_start") for x in all_results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
