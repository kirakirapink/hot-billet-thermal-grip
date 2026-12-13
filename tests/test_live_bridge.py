import json
import subprocess
import sys
import unittest


class LiveBridgeTest(unittest.TestCase):
    def test_process_returns_live_state_and_recovers_from_invalid_command(self):
        requests = [{"op":"reset","pad_mm":10.}, {"op":"step","closure_m":0.012115},
                    {"op":"step","lift_m":1.2}, {"op":"step","lift_m":0.004}, {"op":"quit"}]
        p = subprocess.run([sys.executable,"-m","benchmarks.live_bridge"],text=True,
                           input="\n".join(map(json.dumps,requests))+"\n",capture_output=True,
                           check=True,timeout=20)
        start, grip, invalid, lift, end = map(json.loads,p.stdout.splitlines())
        self.assertEqual(start["pad_mm"],10.)
        self.assertFalse(invalid["ok"])
        self.assertEqual(lift["closure_goal_m"],grip["closure_goal_m"])
        self.assertAlmostEqual(lift["t_s"],.04)
        self.assertGreater(lift["billet_xyz_m"][2],grip["billet_xyz_m"][2])
        self.assertLess(lift["diam_collider_mm"],grip["diam_collider_mm"])
        self.assertEqual(len(lift["thermal_surface_c"]),32)
        self.assertTrue(end["ok"])
