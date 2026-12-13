import unittest
import numpy as np

from aluminum_fem import free_disk


class FreeDiskTests(unittest.TestCase):
    def test_uniform_cooling(self):
        r = free_disk(np.full((3, 16), 490.))
        for key in ("mean_law_um", "area_equivalent_um", "x_um", "z_um"):
            self.assertAlmostEqual(r[key], 12., places=8)
        self.assertLess(r["peak_von_mises_mpa"], 1e-8)

    def test_rotating_cold_regions_interchanges_axes(self):
        t = np.full((4, 16), 495.)
        t[-1, [0, 8]] = 465.
        a, b = free_disk(t), free_disk(np.roll(t, 4, axis=1))
        self.assertAlmostEqual(a["area_equivalent_um"], a["mean_law_um"], places=8)
        self.assertGreater(abs(a["x_um"]-a["z_um"]), .1)
        self.assertAlmostEqual(a["x_um"], b["z_um"], places=8)
        self.assertAlmostEqual(a["z_um"], b["x_um"], places=8)
        self.assertGreater(a["peak_von_mises_mpa"], .01)
