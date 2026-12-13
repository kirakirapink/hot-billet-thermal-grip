import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from simulate import run
from thermal import ThermalConfig


class CoupledTests(unittest.TestCase):
    def test_bilateral_grip_lift_and_thermal_feedback(self):
        cfg = ThermalConfig()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            baseline = run(5, replace(cfg, contact_enabled=False), folder, "baseline", 10)
            normal = run(5, cfg, folder, "nominal", 10)
            fast = run(5, replace(cfg, h_ref_w_m2k=4*cfg.h_ref_w_m2k), folder, "fast", 10)
            frozen = run(5, cfg, folder, "frozen", 10, geometric_feedback=False)
        self.assertGreater(normal["peak_bilateral_n"], 20)
        self.assertGreater(normal["final_min_grip_n"], 10)
        self.assertGreater(normal["lift_mm"], 50)
        self.assertEqual(baseline["heat_into_jaws_j"], [0.0, 0.0])
        self.assertGreater(min(normal["heat_into_jaws_j"]), 0)
        self.assertLess(fast["mean_c"], normal["mean_c"])
        self.assertLess(normal["mean_c"], baseline["mean_c"])
        self.assertGreater(fast["mean_shrink_um"], normal["mean_shrink_um"])
        self.assertGreater(normal["mean_shrink_um"], baseline["mean_shrink_um"])
        self.assertLess(normal["max_energy_error_j"], 1e-5)
        self.assertNotEqual(normal["final_min_grip_n"], frozen["final_min_grip_n"])


if __name__ == "__main__":
    unittest.main()
