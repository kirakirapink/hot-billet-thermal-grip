"""Numerical checks for the polar thermal model, independent of MuJoCo."""
from dataclasses import replace
from math import exp, inf, pi, sqrt, tau
import unittest

import numpy as np

from cylinder_thermal import CylinderConfig, CylinderThermal


CLOSED = CylinderConfig(convection_w_m2k=0.0, emissivity=0.0, jaw_emissivity=0.0)


def advance(cfg, dt, count, left=20.0, right=20.0, angles=(pi, 0.0)):
    model = CylinderThermal(cfg)
    for _ in range(count):
        model.step(dt, left, right, angles)
    return model.state


class CylinderThermalTests(unittest.TestCase):
    def test_equal_start_no_heat_without_temperature_difference(self):
        m = CylinderThermal(CLOSED)
        self.assertAlmostEqual(m.cfg.mass_kg, 2700 * pi * 0.02**2 * 0.1)
        self.assertEqual(m.state.jaw_c, (500.0, 500.0))
        s = m.step(0.2, 100.0, 300.0)
        self.assertTrue(all(x > 0 for x in s.area_m2))
        self.assertEqual(s.heat_w, (0.0, 0.0))
        self.assertEqual(s.diameter_m, 0.04)
        self.assertEqual(s.energy_error_j, 0.0)
        np.testing.assert_array_equal(s.profile_c, 500.0)

    def test_initial_ambient_loss_side_and_both_ends(self):
        c = CylinderConfig(rings=40)
        s = CylinderThermal(c).step(1e-5, 0.0, 0.0)
        flux = 15 * 475 + 0.30 * 5.670374419e-8 * (773.15**4 - 298.15**4)
        expected = flux * (pi * 0.04 * 0.1 + 2 * pi * 0.02**2)
        billet_power = (s.ambient_energy_j - sum(s.jaw_ambient_energy_j)) / s.time_s
        self.assertAlmostEqual(billet_power / expected, 1.0, delta=0.0001)
        self.assertAlmostEqual(np.ptp(s.surface_profile_c), 0.0)

    def test_projected_curved_and_microscopic_areas(self):
        c = CLOSED
        # 1 N: Hertz branch; 100 N: imposed spreading branch.
        s = CylinderThermal(c).step(0.01, 1.0, 100.0)
        hertz = sqrt(4*1*0.02/(pi * 0.04 * 22e9))
        self.assertAlmostEqual(s.projected_area_m2[0], 2*hertz*0.04, delta=1e-15)
        self.assertAlmostEqual(s.pressure_pa[1], 10e6)
        self.assertAlmostEqual(s.projected_area_m2[1], 100/10e6)
        self.assertLess(s.resistance_k_w[1], s.resistance_k_w[0])
        for i, force in enumerate((1.0, 100.0)):
            self.assertGreater(s.area_m2[i], s.projected_area_m2[i])
            self.assertAlmostEqual(s.arc_width_m[i]*c.overlap_m, s.area_m2[i])
            self.assertLess(s.asperity_area_estimate_m2[i], s.projected_area_m2[i])
            self.assertAlmostEqual(s.asperity_area_estimate_m2[i], force/60e6, delta=1e-15)
            self.assertAlmostEqual(s.resistance_k_w[i] * s.area_m2[i] *
                                   s.conductance_w_m2k[i], 1.0)

    def test_cold_jaw_contact_release_and_interface_resistance(self):
        c = replace(CLOSED, jaw_initial_c=25.0)
        model = CylinderThermal(c)
        a = model.step(0.01, 100.0, 0.0)
        self.assertGreater(a.heat_w[0], 0.0)
        self.assertAlmostEqual(a.heat_w[0]*a.resistance_k_w[0], a.surface_c[0]-a.jaw_c[0])
        self.assertLess(a.surface_c[0], a.surface_c[1])
        self.assertEqual(a.heat_w[1], 0.0)
        self.assertEqual(a.resistance_k_w[1], inf)
        b = model.step(0.01, -1.0, 0.0)
        self.assertEqual(b.jaw_c, a.jaw_c)
        self.assertEqual(b.contact_energy_j, a.contact_energy_j)
        self.assertEqual(b.area_m2, (0.0, 0.0))
        self.assertAlmostEqual(b.mean_c, a.mean_c)
        insulated = advance(replace(c, contact_enabled=False), 0.1, 3)
        self.assertEqual(insulated.mean_c, c.initial_c)
        self.assertEqual(insulated.heat_w, (0.0, 0.0))

    def test_zero_angle_wrap_and_sector_boundary(self):
        c = replace(CLOSED, jaw_initial_c=25.0)
        dtheta = tau / c.sectors
        a = advance(c, 0.02, 1, 0, 80, (pi, -dtheta/2))
        b = advance(c, 0.02, 1, 0, 80, (pi, tau-dtheta/2))
        np.testing.assert_allclose(a.profile_c, b.profile_c, atol=1e-10)
        self.assertAlmostEqual(a.profile_c[-1, 0], a.profile_c[-1, -1])
        self.assertLess(a.profile_c[-1, 0], a.profile_c[-1, 1])

    def test_material_frame_rotational_covariance(self):
        c = replace(CLOSED, jaw_initial_c=25.0, sectors=31)
        delta = 7*tau/c.sectors
        a = advance(c, 0.01, 100, 110, 25)
        b = advance(c, 0.01, 100, 110, 25, (pi+delta, delta))
        np.testing.assert_allclose(np.roll(a.profile_c, 7, axis=1), b.profile_c, atol=1e-9)
        np.testing.assert_allclose(np.roll(a.surface_profile_c, 7), b.surface_profile_c,
                                   atol=1e-9)
        self.assertAlmostEqual(a.mean_c, b.mean_c)
        self.assertAlmostEqual(a.contact_energy_j[0], b.contact_energy_j[0])

    def test_ledger_with_ambient_rotating_and_intermittent_loads(self):
        c = CylinderConfig(jaw_initial_c=200)
        m = CylinderThermal(c)
        for k in range(400):
            angle = k*0.07
            s = m.step(0.02, 40 if k % 11 else 0, 110 if k % 9 else 0, (pi+angle, angle))
            self.assertLess(abs(s.energy_error_j), 1e-6)
        for i in range(2):
            stored = (s.jaw_c[i] - c.jaw_start_c)*c.jaw_capacity_j_k
            self.assertAlmostEqual(stored + s.jaw_ambient_energy_j[i], s.contact_energy_j[i])
        loss = s.ambient_energy_j - sum(s.jaw_ambient_energy_j) + sum(s.contact_energy_j)
        self.assertAlmostEqual(loss, c.mass_kg*c.cp_j_kgk*(c.initial_c - s.mean_c))
        self.assertAlmostEqual(s.shrink_mm, 40*30e-6*(c.initial_c-s.mean_c))
        self.assertAlmostEqual(s.diameter_m, c.diameter_m-s.shrink_mm/1000)

    def test_hot_jaw_can_return_heat(self):
        c = replace(CLOSED, initial_c=200.0, jaw_initial_c=300.0)
        s = advance(c, 0.01, 10)
        self.assertLess(s.heat_w[0], 0.0)
        self.assertGreater(s.mean_c, c.initial_c)
        self.assertGreater(s.diameter_m, c.diameter_m)

    def test_equal_hot_start_is_ambient_dominated(self):
        # The point of this control is attribution, not a calibrated threshold.
        c = CylinderConfig()
        shielded = advance(replace(c, contact_enabled=False), 0.05, 200)
        equal = advance(c, 0.05, 200)
        cold = advance(replace(c, jaw_initial_c=25.0), 0.05, 200)
        self.assertGreater(shielded.shrink_mm, 0.0)
        self.assertGreater(equal.shrink_mm, shielded.shrink_mm)
        self.assertLess(equal.shrink_mm - shielded.shrink_mm, 0.01*equal.shrink_mm)
        self.assertGreater(cold.shrink_mm, equal.shrink_mm)

    def test_closed_equilibrium_from_enthalpy(self):
        c = replace(CLOSED, jaw_initial_c=25.0)
        s = advance(c, 20.0, 1000, 1000, 1000)
        cb, cj = c.mass_kg*c.cp_j_kgk, 2*c.jaw_capacity_j_k
        expected = (cb*c.initial_c + cj*c.jaw_start_c) / (cb+cj)
        np.testing.assert_allclose(s.profile_c, expected, atol=1e-5, rtol=0)
        np.testing.assert_allclose(s.jaw_c, expected, atol=1e-5, rtol=0)
        self.assertLess(abs(s.energy_error_j), 1e-6)

    def test_insulated_disk_analytic_radial_and_angular_modes(self):
        # J_m(z*r/R) cos(m*theta) exp[-a*(z/R)^2*t] for J_m'(z)=0.
        # These modes independently exercise the radial and angular operators.
        for order, z in ((0, 3.8317059702075), (1, 1.8411837813406593)):
            errors = []
            for nr in (8, 16, 32):
                c = replace(CLOSED, rings=nr, sectors=2*nr)
                m = CylinderThermal(c)
                x = z*(np.arange(nr)+0.5)/nr
                term = (x/2)**order
                bessel = term.copy()
                for n in range(1, 21):
                    term *= -x*x/(4*n*(n+order))
                    bessel += term
                initial = bessel[:, None]*np.cos(order*m.angles)
                numerical = initial
                for _ in range(200):
                    numerical = m._diffuse(numerical, 0.0005)
                exact = initial*exp(-215/(2700*1200) * (z/0.02)**2 * 0.1)
                errors.append(np.max(np.abs(numerical-exact)))
            self.assertLess(errors[1], 0.4*errors[0])
            self.assertLess(errors[2], 0.4*errors[1])
            self.assertLess(errors[2], 0.0005)

    def test_time_refinement_at_fixed_mesh(self):
        c = CylinderConfig(jaw_initial_c=25.0)
        a, b, d = [advance(c, dt, round(4/dt), 75, 150) for dt in (0.04, 0.02, 0.01)]
        self.assertLess(abs(d.mean_c-b.mean_c), 0.6*abs(b.mean_c-a.mean_c))
        # No cold-jaw mesh-independence claim: narrow contact bands are
        # subgrid, and their radial half-cell resistance is resolution-dependent.

    def test_invalid_parameters_and_frozen_profiles(self):
        for bad in (dict(rings=1), dict(sectors=3), dict(overlap_m=0.12), dict(diameter_m=0),
                    dict(jaw_initial_c=-274), dict(ambient_c=inf), dict(jaw_emissivity=1.1)):
            with self.subTest(**bad), self.assertRaises(ValueError):
                CylinderConfig(**bad)
        m = CylinderThermal()
        old = m.state
        for args in ((0, 1, 1), (1, inf, 1), (1, 1, 1, (pi, float("nan")))):
            with self.assertRaises(ValueError):
                m.step(*args)
            self.assertIs(m.state, old)
        with self.assertRaises(ValueError):
            m.step(0.1, 1, 1).profile_c[0, 0] = 200.0
        np.testing.assert_array_equal(old.profile_c, 500.0)


if __name__ == "__main__":
    unittest.main()
