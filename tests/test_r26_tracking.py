"""Offline checks for the experimental R26 motor-target governor."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from r26_rollout import (  # noqa: E402
    ACTION_NAMES,
    JOINT_CONTRACT,
    RAD_PER_TICK,
    follow_measured_targets,
    target_limit_diagnostics,
)


class TrackingGovernorTests(unittest.TestCase):
    def setUp(self):
        self.previous = [JOINT_CONTRACT["joints"][name]["reference_angle_rad"]
                         for name in ACTION_NAMES]
        self.measured = dict(zip(ACTION_NAMES, self.previous))
        self.knee = ACTION_NAMES.index("r_knee_roll")

    def test_advancing_goal_slows_before_hard_lag(self):
        self.measured["r_knee_roll"] -= 110 * RAD_PER_TICK
        requested = self.previous.copy()
        requested[self.knee] += 0.08
        limited, details = follow_measured_targets(
            requested, self.previous, self.measured, {}, 0.0
        )
        self.assertGreater(limited[self.knee], self.previous[self.knee])
        self.assertLess(limited[self.knee], requested[self.knee])
        self.assertLessEqual(
            (limited[self.knee] - self.measured["r_knee_roll"]) / RAD_PER_TICK,
            0.60 * 220 + 1e-9,
        )
        self.assertEqual(details["r_knee_roll"]["state"], "slowing")

    def test_retreat_toward_measurement_is_allowed(self):
        self.measured["r_knee_roll"] -= 110 * RAD_PER_TICK
        requested = self.previous.copy()
        requested[self.knee] -= 0.08
        limited, details = follow_measured_targets(
            requested, self.previous, self.measured, {}, 0.0
        )
        self.assertAlmostEqual(limited[self.knee], requested[self.knee])
        self.assertEqual(details["r_knee_roll"]["state"], "following")

    def test_hard_lag_and_stall_abort(self):
        requested = self.previous.copy()
        requested[self.knee] += 0.08
        self.measured["r_knee_roll"] -= 221 * RAD_PER_TICK
        with self.assertRaisesRegex(ValueError, "r_knee_roll.*221"):
            follow_measured_targets(requested, self.previous, self.measured, {}, 0.0)
        self.measured["r_knee_roll"] = self.previous[self.knee] - 110 * RAD_PER_TICK
        memory = {}
        follow_measured_targets(requested, self.previous, self.measured, memory, 0.0)
        with self.assertRaisesRegex(TimeoutError, "r_knee_roll.*no measured progress"):
            follow_measured_targets(requested, self.previous, self.measured, memory, 1.01)

    def test_leg_limit_diagnostic_ignores_unapplied_arm_outputs(self):
        raw = [0.0] * len(ACTION_NAMES)
        raw[0] = 5.0  # The R26 actor's arm outputs never drive arm motors.
        raw[self.knee] = 0.46  # Observed near the previous 0.20 m/s abort.
        diagnostics = target_limit_diagnostics(raw)
        self.assertEqual(diagnostics["raw_action_saturated"], [])
        self.assertEqual(diagnostics["scaled_target_beyond_soft_limit"], [])
        raw[self.knee] = 1.1
        self.assertEqual(target_limit_diagnostics(raw)["raw_action_saturated"],
                         ["r_knee_roll"])


if __name__ == "__main__":
    unittest.main()
