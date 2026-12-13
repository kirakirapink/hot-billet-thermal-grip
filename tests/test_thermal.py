"""Independent thermal checks: no MuJoCo, GUI, or third-party test runner."""

from dataclasses import replace
from math import erfc, exp, inf, isinf, sqrt
import unittest

from thermal import ThermalConfig, ThermalModel


INSULATED = ThermalConfig(convection_w_m2k=0.0, emissivity=0.0)


def run_thermal(config, dt, steps, left=100.0, right=100.0):
    model = ThermalModel(config)
    for _ in range(steps):
        model.step(dt, left, right)
    return model.state


class ThermalTests(unittest.TestCase):
    def test_no_ghost_heat_through_open_or_insulated_contact(self):
        for config, loads in [(INSULATED, (-10.0, 0.0)),
                              (replace(INSULATED, contact_enabled=False), (200.0, 50.0))]:
            s = run_thermal(config, 0.25, 10, *loads)
            self.assertEqual(s.resistance_k_w, (inf, inf))
            self.assertEqual(s.heat_w, (0.0, 0.0))
            self.assertEqual(s.jaw_c, (config.ambient_c,) * 2)
            self.assertEqual(s.mean_c, config.initial_c)
            self.assertEqual(s.width_m, config.width_m)
            self.assertEqual(s.energy_error_j, 0.0)

    def test_pressure_law_cap_and_interface_flux(self):
        model = ThermalModel(INSULATED)
        # 400 N over 400 mm² = 1 MPa, yielding h_ref on the left.
        s = model.step(0.05, 400.0, 40_000.0)
        self.assertAlmostEqual(s.pressure_pa[0], 1e6)
        self.assertEqual(s.conductance_w_m2k, (5000.0, 50000.0))
        for i, expected in enumerate((0.5, 0.05)):
            self.assertAlmostEqual(s.resistance_k_w[i], expected)
            self.assertAlmostEqual(s.heat_w[i], (s.surface_c[i] - s.jaw_c[i]) / expected)
        self.assertGreater(s.heat_w[1], s.heat_w[0])
        self.assertLess(s.surface_c[1], s.surface_c[0])
        low = ThermalModel(INSULATED).step(0.05, 100.0, 0.0)
        self.assertAlmostEqual(low.conductance_w_m2k[0], 5000.0 * 0.25**0.65)
        self.assertGreater(low.resistance_k_w[0], s.resistance_k_w[0])

    def test_release_stops_transfer_and_preserves_hot_jaw(self):
        m = ThermalModel()
        a = m.step(0.25, 200.0, 0.0)
        self.assertLess(a.surface_c[0], a.surface_c[1])
        self.assertGreater(a.jaw_c[0], a.jaw_c[1])
        self.assertTrue(isinf(a.resistance_k_w[1]))
        b = m.step(0.25, 0.0, 0.0)
        self.assertEqual(b.heat_w, (0.0, 0.0))
        self.assertEqual(a.jaw_c, b.jaw_c)
        self.assertEqual(a.contact_energy_j, b.contact_energy_j)
        self.assertLess(b.mean_c, a.mean_c)
        self.assertGreater(b.surface_c[0], a.surface_c[0])

    def test_ambient_and_contact_energy_ledger_under_changing_loads(self):
        c = ThermalConfig(cells=22)
        m = ThermalModel(c)
        for i in range(800):
            left = 120.0 if i % 71 < 36 else 0.0
            right = 210.0 if i % 99 < 51 else 0.0
            s = m.step(0.013, left, right)
            self.assertLess(abs(s.energy_error_j), 1e-6)
        self.assertGreater(s.ambient_energy_j, 0.0)
        self.assertAlmostEqual(c.mass_kg * c.cp_j_kgk * (c.initial_c - s.mean_c),
                               sum(s.contact_energy_j) + s.ambient_energy_j, delta=1e-6)
        for temp, energy in zip(s.jaw_c, s.contact_energy_j):
            self.assertAlmostEqual((temp - c.jaw_start_c) * c.jaw_capacity_j_k, energy)

    def test_symmetric_cooling_free_strain_and_spatial_profiles(self):
        c = ThermalConfig()
        s = run_thermal(c, 0.01, 500)
        self.assertAlmostEqual(s.jaw_c[0], s.jaw_c[1])
        self.assertLess(s.surface_c[0], s.patch_profile_c[0])
        self.assertLess(s.patch_profile_c[0], s.outer_profile_c[0])
        self.assertLess(s.patch_profile_c[0], s.center_c)
        self.assertGreater(s.patch_shrink_mm, s.shrink_mm)
        for i, value in enumerate(s.patch_profile_c):
            self.assertAlmostEqual(value, s.patch_profile_c[-1-i])
            # Area weights: patch 400 mm², surrounding region 3600 mm².
            self.assertAlmostEqual(s.profile_c[i], value * 0.1 + 0.9 * s.outer_profile_c[i])
        strain = c.alpha_per_k * (s.mean_c - c.initial_c)
        self.assertAlmostEqual(s.scale, 1.0 + strain)
        self.assertAlmostEqual(s.width_m, c.width_m * (1.0 + strain))
        self.assertAlmostEqual(s.shrink_mm, -1000.0 * c.width_m * strain)

    def test_resistance_controls_shrinkage_without_changing_air_mask(self):
        runs = [run_thermal(ThermalConfig(h_ref_w_m2k=h), 0.02, 200)
                for h in (0, 1250, 5000, 20000)]
        for a, b in zip(runs, runs[1:]):
            self.assertGreater(a.mean_c, b.mean_c)
            self.assertLess(a.jaw_c[0], b.jaw_c[0])
            self.assertLess(a.shrink_mm, b.shrink_mm)
        air = run_thermal(ThermalConfig(), 0.02, 200, 0.0, 0.0)
        self.assertGreater(air.ambient_energy_j, runs[0].ambient_energy_j)

    def test_reverse_heat_transfer_and_isothermal_equilibrium(self):
        c = replace(INSULATED, initial_c=100.0, jaw_initial_c=500.0)
        s = run_thermal(c, 0.01, 100)
        self.assertLess(s.heat_w[0], 0)
        self.assertGreater(s.mean_c, c.initial_c)
        self.assertLess(s.shrink_mm, 0)
        self.assertLess(abs(s.energy_error_j), 1e-6)
        equal = run_thermal(ThermalConfig(initial_c=25.0), 10.0, 10)
        self.assertEqual(equal.heat_w, (0.0, 0.0))
        self.assertEqual(equal.ambient_energy_j, 0.0)
        self.assertEqual(equal.scale, 1.0)

    def test_long_time_closed_system_equilibrium_from_enthalpy(self):
        c = INSULATED
        s = run_thermal(c, 10.0, 500, 400.0, 400.0)
        cb, cj = c.mass_kg * c.cp_j_kgk, 2 * c.jaw_capacity_j_k
        exact = (cb * c.initial_c + cj * c.jaw_start_c) / (cb + cj)
        for temp in (*s.jaw_c, *s.patch_profile_c, *s.outer_profile_c):
            self.assertAlmostEqual(temp, exact, delta=1e-5)
        self.assertLess(abs(s.energy_error_j), 1e-6)

    def test_initial_open_air_flux_against_full_billet_area(self):
        # At small dt the only significant error here is the end half-cell.
        c = ThermalConfig(cells=201)
        s = ThermalModel(c).step(1e-6, 0.0, 0.0)
        area = 2 * (c.width_m*c.height_m + c.width_m*c.length_m + c.height_m*c.length_m)
        radiation = 0.75 * 5.670374419e-8 * (1273.15**4 - 298.15**4)
        exact_w = area * (radiation + 15.0 * 975.0)
        self.assertAlmostEqual(s.ambient_energy_j / s.time_s / exact_w, 1.0, delta=0.0005)

    def test_short_time_against_semi_infinite_robin_solution(self):
        # At t=1 s, sqrt(diffusivity*t) ≈ 2.43 mm << 20 mm half-width.
        # Suppress lateral spreading and approximate an infinite jaw capacity.
        c = replace(INSULATED, cells=101, spreading_length_m=1e6, jaw_capacity_j_k=1e6)
        s = run_thermal(c, 0.001, 1000, 400.0, 400.0)
        diffusivity = 30.0 / (7800.0 * 650.0)
        beta = 5000.0 * sqrt(diffusivity * 1.0) / 30.0
        exact = 25.0 + 975.0 * exp(beta**2) * erfc(beta)
        self.assertAlmostEqual(s.surface_c[0], exact, delta=0.3)
        self.assertAlmostEqual(s.center_c, c.initial_c, delta=0.001)

    def test_time_and_grid_refinement(self):
        c = ThermalConfig()
        time = [run_thermal(c, dt, round(5.0/dt)) for dt in (0.04, 0.02, 0.01)]
        grid = [run_thermal(replace(c, cells=n), 0.01, 500) for n in (11, 21, 41)]
        for a, b, d in (time, grid):
            self.assertLess(abs(b.mean_c - d.mean_c), 0.6 * abs(a.mean_c - b.mean_c))
            self.assertLess(abs(b.surface_c[0] - d.surface_c[0]),
                            0.6 * abs(a.surface_c[0] - b.surface_c[0]))

    def test_invalid_inputs_rejected_before_state_changes(self):
        for kwargs in (dict(mass_kg=0), dict(area_m2=-1.0), dict(area_m2=0.002),
                       dict(initial_c=-273.15), dict(ambient_c=inf), dict(cells=1),
                       dict(emissivity=1.01), dict(k_w_mk=0), dict(pressure_exponent=-1)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                ThermalConfig(**kwargs)
        model = ThermalModel()
        initial = model.state
        for args in ((0.0, 0, 0), (0.1, inf, 0), (0.1, 0, float("nan"))):
            with self.assertRaises(ValueError):
                model.step(*args)
            self.assertIs(model.state, initial)


if __name__ == "__main__":
    unittest.main()
