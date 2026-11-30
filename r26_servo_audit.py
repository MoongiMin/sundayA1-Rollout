"""Read-only STS3215 register audit for the 22-joint R26 policy.

No torque, goal, mode, PID, EEPROM or other motor register is written.
Register addresses follow the FEETECH STS memory table.
"""

import argparse
import json
from pathlib import Path

from r25_rollout import Buses, CONTRACT, RAD_PER_TICK
from r26_rollout import board_ports, torque_is_off


def policy_tick_bounds(name):
    joint = CONTRACT["joints"][name]
    reference = joint["reference_angle_rad"]
    scale = CONTRACT["action_scales_rad"][name]
    ticks = [round(joint["home_tick"] +
                   (angle - reference) / (joint["sign"] * RAD_PER_TICK))
             for angle in (reference - scale, reference + scale)]
    return min(ticks), max(ticks)


def audit(ports_json):
    buses = Buses(board_ports(ports_json))
    try:
        buses.verify()
        torque_is_off(buses)
        results = []
        for name in CONTRACT["action_joint_names"]:
            joint = CONTRACT["joints"][name]
            board, motor_id = joint["board"], joint["id"]
            bus = buses.buses[board]
            minimum, maximum = bus.read(motor_id, 9), bus.read(motor_id, 11)
            policy_min, policy_max = policy_tick_bounds(name)
            standard_range = minimum < maximum
            entry = {
                "joint": name,
                "board": board,
                "id": motor_id,
                "servo_min_tick": minimum,
                "servo_max_tick": maximum,
                "policy_min_tick": policy_min,
                "policy_max_tick": policy_max,
                "servo_range_mode": "single_turn" if standard_range else
                                    "multi_turn_or_invalid",
                "policy_range_within_servo_limits": (
                    minimum <= policy_min <= policy_max <= maximum
                    if standard_range else None
                ),
                "stored_max_torque_raw": bus.read(motor_id, 16),
                "position_mode": bus.read(motor_id, 33, 1),
                "acceleration_raw": bus.read(motor_id, 41, 1),
                "goal_speed_raw": bus.read(motor_id, 46),
                "active_torque_limit_raw": bus.read(motor_id, 48),
                "present_tick": bus.read(motor_id, 56),
            }
            results.append(entry)
        return {
            "read_only": True,
            "motor_output": False,
            "torque_off_verified_before_reads": True,
            "register_reference": "https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/",
            "note": "Raw speed/torque/acceleration values are reported, never changed; a zero goal-speed register may mean maximum speed.",
            "joints": results,
            "all_policy_ranges_within_servo_limits": all(
                item["policy_range_within_servo_limits"] is True for item in results
            ),
        }
    finally:
        buses.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports-json", default=str(Path.home() / "board_ports.json"))
    parser.add_argument("--output", type=Path,
                        help="Optional JSON output path; prints to stdout when omitted")
    args = parser.parse_args()
    report = audit(args.ports_json)
    encoded = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(encoded)


if __name__ == "__main__":
    main()
