import unittest

from benchmarks.live_mujoco import LiveTrial
from cylinder_thermal import CylinderConfig, CylinderThermal


class AdvancedControlTest(unittest.TestCase):
    def test_zero_and_short_axial_footprint_affect_only_covered_areas(self):
        def run(length):
            m=CylinderThermal(CylinderConfig(jaw_initial_c=25.))
            return m.step(.02,10.,10.,overlap_m=(length,length))
        full,short,miss=run(.040),run(.010),run(0.)
        self.assertGreater(full.area_m2[0],short.area_m2[0])
        self.assertGreater(full.heat_w[0],short.heat_w[0])
        self.assertEqual(miss.heat_w,(0.,0.))
        self.assertLess(abs(short.energy_error_j),1e-8)
        with self.assertRaises(ValueError):
            run(.041)

    def test_reach_moves_carriage_without_unintended_lift(self):
        trial=LiveTrial()
        trial.closure=trial.lift=trial.reach=0.
        trial.advance()
        trial.reach=-.02
        trial.advance(ramp_from=(0.,0.,0.))
        self.assertLess(trial.g.reach_m,-.001)
        self.assertAlmostEqual(trial.g.lift_m,0.,places=5)
        self.assertAlmostEqual(trial.g.time_s,.04,places=9)

    def test_palette_spans_thermal_limits(self):
        from benchmarks.live_mujoco import _temperature_palette
        lo,hi=_temperature_palette([25.,500.])
        self.assertLess(lo[0],hi[0])
        self.assertGreater(lo[2],hi[2])
