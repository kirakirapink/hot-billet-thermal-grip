import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cylinder_thermal import CylinderConfig
from simulate_aluminum import run_case


class TestAluminumTrace(unittest.TestCase):
    def test_both_sides_heat_from_same_initial_temperature(self):
        cfg=CylinderConfig()
        with TemporaryDirectory() as folder:
            out=Path(folder)
            common=dict(friction=.18,overtravel=.0005,offset=.0002,tilt=.003,thermal_stride=20)
            fixed=run_case(cfg,4.,out,case="marginal_fixed",**common)
            shrink=run_case(cfg,4.,out,case="marginal_shrink",**common)
            traces=[]
            for name in ("marginal_fixed","marginal_shrink"):
                with (out/f"{name}.csv").open() as f:
                    traces.append(list(csv.DictReader(f)))
        self.assertTrue(fixed["lifted"] and shrink["lifted"])
        self.assertFalse(fixed["dropped"] or shrink["dropped"])
        self.assertAlmostEqual(fixed["weight_n"],3.328,places=2)
        a,b=traces
        self.assertEqual(float(a[0]["jaw_left_c"]),cfg.initial_c)
        self.assertEqual(float(a[0]["jaw_left_w"]),0)
        self.assertEqual(float(a[-1]["mechanical_diameter_mm"]),40.)
        self.assertLess(float(b[-1]["mechanical_diameter_mm"]),40.)
        self.assertEqual(len([x for x in b[-1] if x.startswith("surface_")]),cfg.sectors)
        self.assertLess(shrink["max_energy_error_j"],1e-6)


if __name__=="__main__":
    unittest.main()
