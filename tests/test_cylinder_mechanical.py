"""Controls for the free cylinder, independent of any thermal assumptions."""
import math
import unittest

import mujoco
import numpy as np

from cylinder_mechanical import CylinderRig


def advance(rig, seconds):
    for _ in range(round(seconds / rig.dt)):
        g = rig.step()
    return g


def prescribe_contraction(rig):
    # Accelerated mechanical stimulus, not a cooling rate prediction.
    # Reduce D by 50 micrometres over 2 s in 20 ms samples and then hold.
    for i in range(1, 101):
        d = rig.hot_diameter_m - i * 0.5e-6
        for _ in range(round(.020 / rig.dt)):
            rig.step(d)
    return advance(rig, .5)


class CylinderMechanicalTests(unittest.TestCase):
    def test_native_shape_rebuild_conserves_mass_and_integration_state(self):
        r = CylinderRig()
        self.assertEqual(r.model.neq, 0)
        self.assertEqual(r.model.joint("billet_free").type[0], mujoco.mjtJoint.mjJNT_FREE)
        self.assertEqual(r.model.geom("billet_cylinder").type[0], mujoco.mjtGeom.mjGEOM_CYLINDER)
        for name in ("left_contact", "right_contact"):
            pair = r.model.pair(name)
            self.assertEqual(pair.dim[0], 3)
            np.testing.assert_allclose(pair.friction[:2], [.18, .18])

        advance(r, .5)
        t = r.data.time
        pos = r.data.qpos.copy()
        vel = r.data.qvel.copy()
        r._resize(.03995)
        self.assertEqual(r.data.time, t)
        np.testing.assert_array_equal(r.data.qpos, pos)
        np.testing.assert_array_equal(r.data.qvel, vel)
        radius = .03995 / 2
        geom = r.model.geom("billet_cylinder")
        self.assertAlmostEqual(geom.size[0], radius)
        self.assertAlmostEqual(geom.rbound[0], math.hypot(radius, .05))
        body = r.model.body("billet")
        mass = math.pi * .020**2 * .100 * 2700
        self.assertAlmostEqual(body.mass[0], mass)
        transverse = mass * (3*radius**2 + .100**2) / 12
        np.testing.assert_allclose(sorted(body.inertia),
                                   [.5 * mass * radius**2, transverse, transverse])
        for d in (-.04, float("nan"), .041):
            with self.assertRaises(ValueError):
                r.step(d)
        self.assertEqual(r.data.time, t)

    def test_offset_skew_roll_and_normal_grip(self):
        r = CylinderRig(offset_m=.0002, tilt_rad=.003)
        before = advance(r, .6)
        self.assertAlmostEqual(before.x_m, .0002, delta=2e-6)
        self.assertAlmostEqual(before.tilt_rad, .003, delta=1e-5)
        self.assertAlmostEqual(before.roll_rad, 0., delta=1e-4)
        self.assertAlmostEqual(before.support_N, r.mass_kg * 9.81, delta=.01)
        held = advance(r, 1.4)
        self.assertGreater(held.z_m, .095)
        self.assertGreater(min(held.left_N, held.right_N), 35.)
        self.assertLess(abs(held.x_m), .00005)
        self.assertLess(abs(held.tilt_rad), .001)
        self.assertGreater(abs(held.roll_rad), .001)
        # A rotating material mark moves past the stationary jaw pair.
        for angle, world_angle in zip(held.angles_rad, (math.pi, 0.)):
            delta = math.remainder(angle + held.roll_rad - world_angle, 2*math.pi)
            self.assertAlmostEqual(delta, 0., delta=.02)
        cool = prescribe_contraction(r)
        self.assertGreater(cool.z_m, .095)
        self.assertEqual(cool.support_N, 0.)
        self.assertLess(cool.left_N, held.left_N - 1.0)

    def test_identical_weak_grip_drops_only_with_diameter_loss(self):
        fixed = CylinderRig(overtravel_m=115e-6)
        ref = advance(fixed, 4.5)
        self.assertGreater(ref.z_m, .095)
        self.assertEqual(ref.support_N, 0.)
        self.assertGreater(fixed.friction*(ref.left_N + ref.right_N), fixed.mass_kg*9.81)

        shrinking = CylinderRig(overtravel_m=115e-6)
        lifted = advance(shrinking, 2.0)
        self.assertGreater(lifted.z_m, .095)
        down = prescribe_contraction(shrinking)
        self.assertGreater(down.lift_m, .075)
        self.assertGreater(down.slip_m, .075)
        self.assertAlmostEqual(down.z_m, down.diameter_m/2, delta=.0002)
        self.assertAlmostEqual(down.support_N, shrinking.mass_kg*9.81, delta=.05)
        self.assertEqual((down.left_N, down.right_N), (0., 0.))

    def test_zero_grip_friction_cannot_lift(self):
        r = CylinderRig(friction=0.)
        before = advance(r, .95)
        self.assertGreater(min(before.left_N, before.right_N), 30.)
        after = advance(r, 1.05)
        self.assertLess(after.z_m, .021)
        self.assertAlmostEqual(after.support_N, r.mass_kg*9.81, delta=.05)


if __name__ == "__main__":
    unittest.main()
