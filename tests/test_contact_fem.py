"""Optional SciPy tests; the core MuJoCo environment need not install SciPy."""
from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("scipy"), "optional contact FEM benchmark requires scipy")
class ContactFEMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import contact_fem as fem
        cls.fem = fem
        cls.model = fem.Solid(8)
        cls.jaw = fem.JawContact(cls.model)
        cls.zero = np.zeros(cls.model.shape)

    def test_unilateral_rigid_gate_and_series_spring_analytical_limit(self):
        report = self.fem.verify(self.jaw)
        gate = report["rigid_gate"]
        np.testing.assert_allclose([s["loaded_x_um"] for s in gate], [5., 12., 24., 5.])
        self.assertLess(gate[0]["loaded_z_um"], 0.)  # lateral Poisson bulge
        self.assertEqual(gate[1]["force_n"], 0.)
        self.assertAlmostEqual(gate[0]["force_n"], gate[3]["force_n"])
        for probe in report["series"]:
            self.assertAlmostEqual(probe["force_n"], probe["series_prediction_n"])
            self.assertGreater(probe["strain_energy_j"], 0.)

    def test_thermal_opening_does_not_pull(self):
        _, f, gap = self.jaw.equilibrium(self.zero-20., 11e-6)
        np.testing.assert_array_equal(f, 0.)
        np.testing.assert_allclose(gap, 1e-6, atol=1e-13)

    def test_partial_contact_active_set_and_full_fem_recovery(self):
        # Symmetric quadrupole: varying thermal deformation along the axis.
        # The same jaw can touch at the edge and be open at midspan.
        nr, ns = self.model.shape
        dt = -20. - 15*((np.arange(nr)+.5)/nr)[:, None]**2 * np.cos(4*np.pi*np.arange(ns)/ns)
        d = 16.17e-6
        _, f, gap = self.jaw.equilibrium(dt, d)
        self.assertGreater(f[-1], 0.)
        self.assertEqual(f[0], 0.)
        self.assertGreater(gap[0], 0.)
        self.assertGreaterEqual(min(gap), -1e-12)
        self.assertLess(np.abs(f)@np.abs(gap), 1e-12)
        check, u = self.jaw.recover(dt, d)
        self.assertLess(check["max_condensation_error_m"], 1e-12)
        self.assertLess(check["equilibrium_relative_inf"], 1e-9)
        np.testing.assert_allclose(self.jaw.W@u.ravel() + sum(f)/self.jaw.k - d, gap, atol=1e-12)

    def test_elastic_response_scales_with_command(self):
        _, f1, _ = self.jaw.equilibrium(self.zero, 115e-6)
        _, f2, _ = self.jaw.equilibrium(self.zero, 230e-6)
        np.testing.assert_allclose(f2, 2*f1, atol=1e-8)
        self.assertLess(sum(f1), self.jaw.k*115e-6)

    def test_thermal_feedback_and_explicit_release(self):
        dynamic, _ = self.fem.trial(self.jaw, "marginal_shrink", seconds=6.)
        fixed, _ = self.fem.trial(self.jaw, "marginal_fixed", seconds=6.)
        release, _ = self.fem.trial(self.jaw, "release_early", seconds=6.)
        self.assertLess(dynamic["final"]["normal_n_per_jaw"], fixed["final"]["normal_n_per_jaw"])
        self.assertGreater(dynamic["final"]["total_heat_into_jaws_j"], 0.)
        self.assertEqual(release["first_normal_contact_loss_s"], 5.)
        self.assertEqual(release["final"]["normal_n_per_jaw"], 0.)

    def test_short_pad_changes_compliance(self):
        small = self.fem.JawContact(self.model, pad_m=.010)
        _, tiny_f, _ = small.equilibrium(self.zero, 115e-6)
        _, f, _ = self.jaw.equilibrium(self.zero, 115e-6)
        self.assertLess(sum(tiny_f), sum(f))


if __name__ == "__main__":
    unittest.main()
