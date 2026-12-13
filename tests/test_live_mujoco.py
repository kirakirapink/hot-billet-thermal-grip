import unittest

from benchmarks.live_mujoco import LiveTrial, simulate


class LiveMujocoTest(unittest.TestCase):
    def test_feedback_updates_collider_and_same_thermal_history_before_grip(self):
        fixed, shrinking = LiveTrial(feedback=False), LiveTrial(feedback=True)
        for _ in range(5):
            a, b = fixed.advance(), shrinking.advance()
        self.assertAlmostEqual(a.diameter_m,b.diameter_m)
        self.assertEqual(fixed.sample()["diam_collider_mm"],40.0)
        self.assertLess(shrinking.sample()["diam_collider_mm"],40.0)
        self.assertAlmostEqual(shrinking.sample()["diam_collider_mm"],1000*b.diameter_m,places=4)

    def test_runtime_commands_change_contact_and_motion(self):
        trial = LiveTrial()
        for _ in range(100):
            trial.advance()
        self.assertTrue(trial.lifted)
        before = trial.g.left_N
        trial.closure = .0115
        for _ in range(20):
            trial.advance()
        self.assertGreater(before,1.)
        self.assertLess(trial.g.left_N, .1)
        self.assertIsNotNone(trial.drop)

    def test_pad_case_changes_collider_as_well_as_thermal_length(self):
        trial = LiveTrial(pad_mm=10.)
        self.assertAlmostEqual(trial.rig.model.geom("pad_left").size[1], .005)
        self.assertAlmostEqual(trial.cfg.overlap_m,.010)

    def test_event_activates_during_integration_not_at_reset(self):
        data=simulate("release_early",5.4,None)
        self.assertEqual(data["events"][0]["applied_t_s"],5.)
        self.assertTrue(data["lifted"])
        self.assertIsNotNone(data["first_20mm_descent"])


if __name__ == "__main__":
    unittest.main()
