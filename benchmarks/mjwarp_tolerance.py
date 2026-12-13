"""Fixed-D tolerance diagnostic. This deliberately bypasses MJWarp's FP32 import floor."""
import argparse
import json
import math
import os
from pathlib import Path

import mujoco as mj
import mujoco_warp as mjw
import warp as wp

from benchmarks.mjwarp_probe import WarpRig, build


def run(warp, tol):
    rig = WarpRig(115.) if warp else build(115.)
    m = rig.model
    if warp:
        original = float(m.opt.tolerance.numpy()[0])
        if tol is not None:
            m.opt.tolerance.fill_(tol)
        actual = float(m.opt.tolerance.numpy()[0])
        mjw.forward(m,rig.data)
    else:
        original = float(m.opt.tolerance)
        if tol is not None:
            m.opt.tolerance = tol
        actual = float(m.opt.tolerance)
    peak = 0.
    max_iter = saturated = 0
    for _ in range(2100):
        if warp:
            forces,_ = rig.step()
            left,right,table = map(float,forces)
            z = float(rig.data.qpos.numpy()[0,rig.free+2])
            it = int(rig.data.solver_niter.numpy()[0])
        else:
            g = rig.step()
            z,left,right,table = g.z_m,g.left_N,g.right_N,g.support_N
            it = int(rig.data.solver_niter.max())
        if not math.isfinite(z):
            raise FloatingPointError("invalid height")
        max_iter = max(max_iter,it)
        saturated += int(it >= 80)
        peak = max(peak,z)
    return dict(backend="mjwarp" if warp else "native", imported_tolerance=original,
                override=tol, effective_tolerance=actual, final_z_mm=1000*z,peak_z_mm=1000*peak,
                left_n=left,right_n=right,table_n=table,max_solver_iterations=max_iter,
                at_least_80_iterations=saturated)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",type=Path,default=Path("runs/mjwarp/tolerance.json"))
    p.add_argument("--warp-tolerance",type=float,default=1.e-10)
    p.add_argument("--include-default",action="store_true")
    a = p.parse_args()
    if os.environ.get("WARP_CACHE_PATH"):
        wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    wp.init()
    if a.device not in [str(d) for d in wp.get_devices()]:
        p.error(f"unavailable device: {a.device}")
    wp.set_device(a.device)
    result = dict(warp_version=wp.__version__,mjwarp_version=mjw.__version__,
                  native_version=mj.__version__,device=a.device,
                  settings=dict(fixed_diameter_mm=40.,overtravel_um=115.,friction=.18,duration_s=2.1),
                  runs=[])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tests = [(False,None),(False,1.e-6),(True,a.warp_tolerance)]
    if a.include_default:
        tests.append((True,None))
    for which,tol in tests:
        row = run(which,tol)
        print(row,flush=True)
        result["runs"].append(row)
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
