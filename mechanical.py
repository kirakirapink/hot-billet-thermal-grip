"""MuJoCo Cartesian gripper and a free billet with two moving contact faces.

All distances are metres and all forces are newtons. Thermal contraction is
prescribed at the two face slides, not at the jaw drives. Neither a weld nor
a position command ever drives the billet's six floating coordinates.
"""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


PAD_AREA_M2 = 0.030 * 0.040  # one pad, not the effective thermal patch
_CLEARANCE = 0.012  # initial open space on each side
_MODEL = Path(__file__).resolve().parent / "assets" / "grip.xml"


@dataclass(frozen=True)
class GripState:
    time_s: float
    left_N: float
    right_N: float
    gap_m: float
    z_m: float
    x_m: float
    y_m: float
    width_m: float  # free thermal width requested
    actual_width_m: float  # after inertia and finite stiffness of face slides
    support_N: float


def _ramp(t, start, end):
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u*u*(3.0 - 2.0*u)


def _compile(w, length, height, density):
    xml = ET.parse(_MODEL).getroot()

    def set_vec(tag, name, attr, *values):
        item = xml.find(f".//{tag}[@name='{name}']")
        item.set(attr, " ".join(map(str, values)))
        return item

    for body in ("lift", "billet"):
        set_vec("body", body, "pos", 0, 0, height/2)
    core = set_vec("geom", "billet_core", "size", 0.4*w, length/2, height/2)
    core.set("density", str(density))
    for side, sign in (("left", -1), ("right", 1)):
        set_vec("body", "finger_"+side, "pos", sign*(w/2 + _CLEARANCE + 0.005), 0, 0)
        set_vec("body", "skin_"+side, "pos", sign*0.45*w, 0, 0)
        face = set_vec("geom", "billet_"+side, "size", 0.05*w, length/2, height/2)
        face.set("density", str(density))
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class GripRig:
    """Position-controlled pinch, dwell and lift. Negative overtravel leaves a gap."""

    def __init__(self, width_m=0.040, length_m=0.100, height_m=0.040,
                 density_kg_m3=7800.0, *, overtravel_m=0.001, lift_m=0.080):
        if not (0.025 <= width_m <= 0.060 and 0.040 <= length_m <= 0.200
                and 0.032 <= height_m <= 0.065):
            raise ValueError("billet outside the example gripper's working envelope")
        if not (isfinite(density_kg_m3) and density_kg_m3 > 0):
            raise ValueError("density must be positive and finite")
        if not (-_CLEARANCE <= overtravel_m <= 0.005 and 0 <= lift_m <= 0.120):
            raise ValueError("jaw or lift command outside travel")
        self.hot_width_m = self.width_m = width_m
        self.lift_m = lift_m
        self.closure_m = _CLEARANCE + overtravel_m
        self.model = m = _compile(width_m, length_m, height_m, density_kg_m3)
        self.data = mujoco.MjData(m)
        self.dt = m.opt.timestep
        self._wrench = np.empty(6)
        self._free = int(m.joint("billet_free").qposadr[0])
        self._jaws = [int(m.joint("jaw_"+s).qposadr[0]) for s in ("left", "right")]
        self._faces = [int(m.joint("skin_"+s+"_x").qposadr[0]) for s in ("left", "right")]
        self._drive = {m.actuator(i).name: i for i in range(m.nu)}
        self._pairs = {}
        for index, names in enumerate((("pad_left", "billet_left"),
                                       ("pad_right", "billet_right"),
                                       ("platen", "billet_core"))):
            a, b = (m.geom(name).id for name in names)
            self._pairs[a, b] = self._pairs[b, a] = index
        mujoco.mj_forward(m, self.data)

    def step(self, width_m=None):
        """Advance one interval; return interval forces and end-of-step positions.

        The width command is held until replaced. Face motion is inward only
        relative to the as-built hot geometry, and cannot exceed face thickness.
        """
        if width_m is not None:
            if not 0.90*self.hot_width_m <= width_m <= self.hot_width_m + 1e-12:
                raise ValueError("expected free width between 90% and 100% of hot width")
            self.width_m = min(self.hot_width_m, width_m)
        d, m, ids = self.data, self.model, self._drive
        d.ctrl[ids["lift_cmd"]] = self.lift_m * _ramp(d.time, 1.0, 1.8)
        d.ctrl[ids["close_left"]] = d.ctrl[ids["close_right"]] = (
            self.closure_m * _ramp(d.time, 0.2, 0.8))
        d.ctrl[ids["skin_cmd_left"]] = d.ctrl[ids["skin_cmd_right"]] = (
            0.5 * (self.hot_width_m - self.width_m))
        mujoco.mj_step(m, d)
        # Sum normal force once per manifold point, not the friction components.
        loads = [0.0, 0.0, 0.0]
        for i, contact in enumerate(d.contact):
            k = self._pairs.get((contact.geom1, contact.geom2))
            if k is not None:
                mujoco.mj_contactForce(m, d, i, self._wrench)
                loads[k] += max(0.0, float(self._wrench[0]))
        q = d.qpos
        gap = self.hot_width_m + 2*_CLEARANCE - q[self._jaws[0]] - q[self._jaws[1]]
        actual = self.hot_width_m - q[self._faces[0]] - q[self._faces[1]]
        x, y, z = q[self._free:self._free+3]
        return GripState(d.time, loads[0], loads[1], float(gap), float(z),
                         float(x), float(y), self.width_m, float(actual), loads[2])


if __name__ == "__main__":
    rig = GripRig()
    for j in range(round(3 / rig.dt)):
        state = rig.step()
        if (j + 1) % 200 == 0:
            print(f"{state.time_s:4.1f}s  left={state.left_N:7.2f}N  "
                  f"right={state.right_N:7.2f}N  gap={1000*state.gap_m:7.3f}mm  "
                  f"z={1000*state.z_m:7.3f}mm  table={state.support_N:6.2f}N")
