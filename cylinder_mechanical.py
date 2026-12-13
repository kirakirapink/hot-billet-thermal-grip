"""A free, horizontal aluminium cylinder gripped by smooth parallel steel pads.

Local +Y runs along the billet. Angles on its surface increase from material
+X towards +Z. The gripper control never reads the thermal diameter: feedback
acts on the physical collision shape, with constant mass and updated inertia.
"""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin
from pathlib import Path

import mujoco
import numpy as np

from mechanical import _ramp


_MODEL = Path(__file__).resolve().parent / "assets" / "cylinder_grip.xml"
_CLEARANCE = 0.012
_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
PAD_LENGTH_M = 0.040
PAD_HEIGHT_M = 0.030
JAW_STIFFNESS_N_M = 90_000.0


@dataclass(frozen=True)
class CylinderState:
    time_s: float
    left_N: float
    right_N: float
    gap_m: float
    z_m: float
    x_m: float
    y_m: float
    width_m: float
    actual_width_m: float
    support_N: float
    lift_m: float
    slip_m: float  # downward displacement of billet centre relative to hand
    roll_rad: float  # unwrapped rotation of +X towards +Z
    tilt_rad: float  # axis skew in horizontal XY, +Y towards +X
    angles_rad: tuple[float, float]  # left and right, in material coordinates
    pitch_rad: float  # axis elevation above horizontal
    reach_m: float = 0.0  # carriage translation parallel to nominal billet axis

    @property
    def diameter_m(self):
        return self.actual_width_m


class CylinderRig:
    """Two position-controlled jaws and a free cylinder, Newton + multi-CCD.

    Initial offset is along X. Tilt is an in-plane skew about the vertical;
    the length axis starts horizontal to avoid initial ground interpenetration.
    The three explicit contact pairs each use two equal sliding coefficients
    (condim=3). There is no independent torsional or rolling resistance.
    """

    def __init__(self, diameter_m=0.040, length_m=0.100, density_kg_m3=2700.0,
                 *, friction=0.18, overtravel_m=0.0005, offset_m=0.0002,
                 tilt_rad=0.003, lift_m=0.080, timestep_s=0.001, pad_length_m=PAD_LENGTH_M):
        if not (0.032 <= diameter_m <= 0.060 and 0.050 <= length_m <= 0.200):
            raise ValueError("cylinder outside the example gripper's working envelope")
        if not (isfinite(density_kg_m3) and density_kg_m3 > 0 and 0 <= friction <= 2):
            raise ValueError("expected positive finite density and friction in [0,2]")
        if not (-_CLEARANCE <= overtravel_m <= 0.005 and 0 <= lift_m <= 0.120):
            raise ValueError("jaw or lift command outside travel")
        if not (abs(offset_m) <= .005 and abs(tilt_rad) <= .10 and .0001 <= timestep_s <= .001):
            raise ValueError("expected offset <=5 mm, skew <=0.1 rad and timestep 0.1–1 ms")
        if not 0.005 <= pad_length_m <= min(length_m, 0.060):
            raise ValueError("pad axial length outside the rig envelope")
        self.hot_diameter_m = self.diameter_m = diameter_m
        self.mass_kg = density_kg_m3 * pi * (diameter_m / 2)**2 * length_m
        self.friction = friction
        self.lift_m = lift_m
        self.closure_m = _CLEARANCE + overtravel_m
        self._roll = 0.0

        s = self._spec = mujoco.MjSpec.from_file(str(_MODEL))
        s.option.timestep = timestep_s
        radius = diameter_m / 2
        s.body("lift").pos[2] = radius
        s.body("billet").pos[:] = (offset_m, 0, radius)
        s.body("billet").quat[:] = (cos(tilt_rad/2), 0, 0, -sin(tilt_rad/2))
        for side, sign in (("left", -1), ("right", 1)):
            s.body("finger_"+side).pos[0] = sign * (radius + _CLEARANCE + .005)
            s.geom("pad_"+side).size[1] = pad_length_m/2
        for pair in s.pairs:
            if pair.name in ("left_contact", "right_contact"):
                pair.friction[:2] = friction
        self._cylinder = s.geom("billet_cylinder")
        self._cylinder.size[:2] = (radius, length_m/2)
        self._cylinder.mass = self.mass_kg
        mark = s.geom("roll_index")
        mark.pos[:2] = (.4*radius, -length_m/2 - .0001)
        mark.size[0] = .4*radius

        self.model = m = s.compile()
        self.data = mujoco.MjData(m)
        self.dt = m.opt.timestep
        self._integration = np.empty(mujoco.mj_stateSize(m, _STATE))
        self._wrench = np.empty(6)
        self._free = int(m.joint("billet_free").qposadr[0])
        self._lift = int(m.joint("lift_z").qposadr[0])
        self._reach = int(m.joint("reach_y").qposadr[0])
        self._jaws = [int(m.joint("jaw_"+side).qposadr[0]) for side in ("left","right")]
        self._body = m.body("billet").id
        self._drive = {m.actuator(i).name: i for i in range(m.nu)}
        self._pairs = {}
        cylinder = m.geom("billet_cylinder").id
        for k, name in enumerate(("pad_left", "pad_right", "platen")):
            obj = m.geom(name).id
            self._pairs[obj, cylinder] = self._pairs[cylinder, obj] = k
        mujoco.mj_forward(m, self.data)

    def _resize(self, diameter_m):
        """Rebuild all bounds and mass properties only on a new thermal sample.

        Integration state includes time, qpos, qvel, actuator state, external
        inputs and solver warm start. Topology and ordering are unchanged.
        As model/data objects are replaced, access them through the rig anew.
        """
        if not .90*self.hot_diameter_m <= diameter_m <= self.hot_diameter_m + 1e-12:
            raise ValueError("diameter must be between 90% and 100% of hot diameter")
        diameter_m = min(diameter_m, self.hot_diameter_m)
        if diameter_m == self.diameter_m:
            return
        mujoco.mj_getState(self.model, self.data, self._integration, _STATE)
        self._cylinder.size[0] = diameter_m / 2
        m = self._spec.compile()
        d = mujoco.MjData(m)
        mujoco.mj_setState(m, d, self._integration, _STATE)
        self.model, self.data = m, d
        self.diameter_m = diameter_m

    def step(self, diameter_m=None, *, closure_cmd_m=None, lift_cmd_m=None, reach_cmd_m=None):
        """One interval; optional live inputs are actuator position targets."""
        if closure_cmd_m is not None and not -.002 <= closure_cmd_m <= .017:
            raise ValueError("closure command outside travel")
        if lift_cmd_m is not None and not 0 <= lift_cmd_m <= .120:
            raise ValueError("lift command outside travel")
        if reach_cmd_m is not None and not -.080 <= reach_cmd_m <= .020:
            raise ValueError("reach command outside travel")
        if diameter_m is not None and diameter_m != self.diameter_m:
            self._resize(diameter_m)
        m, d, ids = self.model, self.data, self._drive
        d.ctrl[ids["lift_cmd"]] = (self.lift_m * _ramp(d.time, 1.0, 1.8)
                                  if lift_cmd_m is None else lift_cmd_m)
        if reach_cmd_m is not None:
            d.ctrl[ids["reach_cmd"]] = reach_cmd_m
        d.ctrl[ids["close_left"]] = d.ctrl[ids["close_right"]] = (
            self.closure_m * _ramp(d.time, 0.2, 0.8)
            if closure_cmd_m is None else closure_cmd_m)
        mujoco.mj_step(m, d)

        loads = [0.0, 0.0, 0.0]
        # Centroid of contact points weighted by the compressive normal load.
        # Transform world contact radii into the material frame before atan2.
        moments = np.zeros((2, 3))
        center = d.xpos[self._body]
        R = d.xmat[self._body].reshape(3, 3)
        for i, c in enumerate(d.contact):
            k = self._pairs.get((c.geom1, c.geom2))
            if k is None:
                continue
            mujoco.mj_contactForce(m, d, i, self._wrench)
            f = max(0.0, float(self._wrench[0]))
            loads[k] += f
            if k < 2:
                moments[k] += f * (c.pos - center)
        local = moments @ R
        angles = tuple(atan2(local[i, 2], local[i, 0]) % (2*pi)
                       if loads[i] > 0 else (pi if i == 0 else 0.0) for i in (0, 1))

        q = d.qpos
        gap = self.hot_diameter_m + 2*_CLEARANCE - q[self._jaws[0]] - q[self._jaws[1]]
        x, y, z, w, a, b, c = q[self._free:self._free+7]
        # Use the updated freejoint quaternion, not the pre-integration xmat.
        roll = atan2(2*(a*c - w*b), 1 - 2*(a*a + b*b))
        self._roll += (roll - self._roll + pi) % (2*pi) - pi
        yx, yy, yz = 2*(a*b - w*c), 1 - 2*(a*a + c*c), 2*(b*c + w*a)
        lift = float(q[self._lift])
        slip = lift + self.hot_diameter_m/2 - float(z)
        return CylinderState(
            d.time, loads[0], loads[1], float(gap), float(z), float(x), float(y),
            self.diameter_m, self.diameter_m, loads[2], lift, slip, self._roll,
            atan2(yx, yy), angles, atan2(yz, hypot(yx, yy)), float(q[self._reach]),
        )


if __name__ == "__main__":
    rig = CylinderRig()
    for j in range(round(3 / rig.dt)):
        state = rig.step()
        if (j + 1) % 200 == 0:
            print(f"{state.time_s:4.1f}s  left={state.left_N:7.2f}N  "
                  f"right={state.right_N:7.2f}N  gap={1000*state.gap_m:7.3f}mm  "
                  f"z={1000*state.z_m:7.3f}mm  slip={1000*state.slip_m:7.3f}mm  "
                  f"roll={state.roll_rad*180/pi:7.2f}deg")


