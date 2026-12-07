import unittest

from evals.gait.gait import gait_metrics

class GaitMetricsTest(unittest.TestCase):
    def test_alternating_touchdowns_and_stride(self):
        contacts = [(False, False), (True, False), (False, True), (True, False)]
        trace = [(index * 0.25, [index, 0, 0, 0], [1, 0, 0, 0], contact)
                 for index, contact in enumerate(contacts)]
        results = gait_metrics(trace)
        self.assertEqual(results["alternating_touchdowns_pct"], 100)
        self.assertEqual(results["mean_step_interval_s"], 0.02)
        self.assertEqual(results["mean_stride_m"], 0.5)
        self.assertEqual(results["foot_1_contact_pct"], 50)
        self.assertEqual(results["motor_at_limit_pct"], 25)
        self.assertEqual(results["hip_1_range_rad"], 3)

    def test_insufficient_touchdowns(self):
        results = gait_metrics([(0, [0] * 4, [0] * 4, [False, False])])
        self.assertIsNone(results["mean_stride_m"])
        self.assertIsNone(results["alternating_touchdowns_pct"])
