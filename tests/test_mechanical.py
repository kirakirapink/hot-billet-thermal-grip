"""Mechanical controls independent of the heat model."""
import unittest

import mujoco

from mechanical import GripRig, PAD_AREA_M2


def advance(rig, seconds):
    for _ in range(round(seconds / rig.dt)):
        g = rig.step()
    return g


class MechanicalTests(unittest.TestCase):
    def test_free_body_and_loaded_lift(self):
        r = GripRig()
        m = r.model
        self.assertEqual(m.neq, 0, "no weld or other equality constraints")
        self.assertEqual(m.joint("billet_free").type[0], mujoco.mjtJoint.mjJNT_FREE)
        self.assertAlmostEqual(m.body("billet").subtreemass[0], 1.248)
        dy, dz = m.geom("pad_left").size[1:]
        self.assertAlmostEqual(4 * dy * dz, PAD_AREA_M2)

        held = advance(r, 2.0)
        self.assertGreater(held.z_m, 0.095)
        self.assertAlmostEqual(held.support_N, 0.0, places=5)
        self.assertGreater(min(held.left_N, held.right_N), 50)
        self.assertAlmostEqual(held.left_N, held.right_N, delta=0.1)

        # The jaw targets do not change; a smooth free-width contraction
        # should reduce the steady reaction as the jaws follow the faces.
        n = round(1.0 / r.dt)
        for i in range(1, n + 1):
            u = i / n
            r.step(r.hot_width_m - 50e-6 * u*u*(3 - 2*u))
        cool = advance(r, 0.2)
        self.assertAlmostEqual(cool.width_m, r.hot_width_m - 50e-6)
        self.assertAlmostEqual(held.actual_width_m - cool.actual_width_m, 50e-6, delta=2e-6)
        self.assertLess(cool.gap_m, held.gap_m)
        self.assertGreater(held.left_N - cool.left_N, 1.0)
        self.assertGreater(held.right_N - cool.right_N, 1.0)
        self.assertGreater(cool.z_m, 0.095)

    def test_no_contact_no_lift(self):
        r = GripRig(overtravel_m=-0.002)
        g = advance(r, 2.0)
        self.assertAlmostEqual(g.gap_m, 0.044, delta=1e-5)
        self.assertEqual((g.left_N, g.right_N), (0.0, 0.0))
        self.assertAlmostEqual(g.z_m, 0.020, delta=1e-5)
        self.assertAlmostEqual(g.support_N, 1.248 * 9.81, delta=0.05)

    def test_without_friction_normal_load_alone_cannot_lift(self):
        r = GripRig()
        for name in ("pad_left", "pad_right", "billet_left", "billet_right"):
            r.model.geom(name).friction[0] = 0.0
        before = advance(r, 0.95)
        self.assertGreater(min(before.left_N, before.right_N), 50)
        after = advance(r, 1.05)
        self.assertAlmostEqual(after.z_m, 0.020, delta=1e-5)
        self.assertAlmostEqual(after.support_N, 1.248 * 9.81, delta=0.05)

    def test_invalid_width_is_rejected_before_advancing(self):
        r = GripRig()
        for width in (float("nan"), 0.0, 0.050):
            with self.assertRaises(ValueError):
                r.step(width)
        self.assertEqual(r.data.time, 0.0)


if __name__ == "__main__":
    unittest.main()
