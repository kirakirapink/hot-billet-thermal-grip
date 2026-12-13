"""Isolate solver tolerance from backend: fixed diameter, identical 115 µm grip."""
import json
import math

import mujoco

from cylinder_mechanical import CylinderRig


def run(tolerance):
    rig = CylinderRig(overtravel_m=.000115, tilt_rad=math.radians(.17))
    rig.model.opt.tolerance = tolerance
    greatest_height = 0.
    for _ in range(2100):
        g = rig.step()
        greatest_height=max(greatest_height,g.z_m)
    return dict(tolerance=tolerance, z_mm=1000*g.z_m, peak_z_mm=1000*greatest_height,
                left_n=g.left_N, right_n=g.right_N)


if __name__=="__main__":
    print(json.dumps(dict(backend="native-mujoco", version=mujoco.__version__,
                          fixture="115 µm overtravel each jaw, fixed diameter",
                          measurements=[run(t) for t in (1e-10,1e-6)]),indent=2))
