"""Read-only servo audit checks using a fake bus; no hardware is opened."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import r26_servo_audit as audit  # noqa: E402
from r25_rollout import BOARDS, CONTRACT  # noqa: E402


class FakeBus:
    def __init__(self, restricted=False):
        self.restricted = restricted

    def read(self, motor_id, address, size=2):
        if address == 9 and self.restricted and motor_id == 10:
            return 2000
        return {9: 0, 11: 4095, 16: 1000, 33: 0, 40: 0,
                41: 0, 46: 0, 48: 1000, 56: 2048}[address]

    def goals(self, values):
        raise AssertionError("Read-only audit attempted a motor goal write")

    def torque(self, enabled):
        raise AssertionError("Read-only audit attempted a torque write")


class FakeBuses:
    restricted = False

    def __init__(self, ports):
        self.ids = {board: sorted(j["id"] for j in CONTRACT["joints"].values()
                                  if j["board"] == board) for board in BOARDS}
        self.buses = {board: FakeBus(self.restricted and board == "lower_body")
                      for board in BOARDS}

    def verify(self):
        pass

    def close(self):
        pass


class ServoAuditTests(unittest.TestCase):
    def test_full_range_is_reported_without_motor_writes(self):
        FakeBuses.restricted = False
        with patch.object(audit, "Buses", FakeBuses), patch.object(
            audit, "board_ports", return_value={board: "fake" for board in BOARDS}
        ):
            report = audit.audit("unused")
        self.assertTrue(report["read_only"])
        self.assertEqual(len(report["joints"]), 22)
        self.assertTrue(report["all_policy_ranges_within_servo_limits"])

    def test_restrictive_stored_angle_limit_is_reported(self):
        FakeBuses.restricted = True
        with patch.object(audit, "Buses", FakeBuses), patch.object(
            audit, "board_ports", return_value={board: "fake" for board in BOARDS}
        ):
            report = audit.audit("unused")
        self.assertFalse(report["all_policy_ranges_within_servo_limits"])
        knee = next(item for item in report["joints"] if item["joint"] == "r_knee_roll")
        self.assertFalse(knee["policy_range_within_servo_limits"])


if __name__ == "__main__":
    unittest.main()
