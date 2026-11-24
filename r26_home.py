"""Supervised, bounded return to captured Home; no policy inference or goals."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from r25_rollout import BOARDS, Buses, CONTRACT, joint_radians
from r26_rollout import (
    LSM6DSV16X,
    board_ports,
    load_imu_config,
    near_captured_home,
    torque_is_off,
    validate_contract,
)


def run(args):
    validate_contract()
    if not args.enable_motors or not args.supported_suspended_test:
        raise ValueError("Home return requires explicit motor and suspended-test flags")
    if args.delay < 5 or args.speed_ticks_s <= 0 or args.speed_ticks_s > 80:
        raise ValueError("Require at least 5 seconds delay and speed within (0, 80] tick/s")
    config, rotation = load_imu_config(args.imu_config, motor_output=True)
    ports = board_ports(args.ports_json)
    home = {board: {} for board in BOARDS}
    for joint in CONTRACT["joints"].values():
        home[joint["board"]][joint["id"]] = joint["home_tick"]
    buses = imu = None
    armed = False
    log_path = Path(args.log) if args.log else Path(__file__).resolve().parent / f"r26_home_{time.time_ns()}.jsonl"
    try:
        buses = Buses(ports)
        buses.verify()
        torque_is_off(buses)
        imu = LSM6DSV16X(config, rotation)
        baseline = np.asarray(imu.sample()["gravity"], dtype=float)
        if np.linalg.norm(baseline - np.asarray(config["expected_initial_gravity_body"])) > 0.2:
            raise ValueError("Body gravity differs from verified supported pose")
        initial = buses.read()
        joint_radians(initial)
        largest = max(abs(home[board][mid] - initial[board][mid]) for board in BOARDS for mid in home[board])
        if largest > 750:
            raise ValueError(f"Home offset {largest} ticks exceeds 750-tick limit")
        duration = max(1.0, largest / args.speed_ticks_s)
        steps = math.ceil(duration / 0.02)
        print(f"HOME_PREVIEW: maximum {largest} ticks over {steps * 0.02:.2f}s; no policy commands", flush=True)
        with log_path.open("x", encoding="utf-8") as log:
            log.write(json.dumps({"phase": "start", "motor_output": False, "initial_ticks": initial,
                                  "home_ticks": home, "baseline_gravity": baseline.tolist(),
                                  "speed_limit_ticks_s": args.speed_ticks_s}) + "\n")
            for remaining in range(args.delay, 0, -1):
                print(f"Home motion starts in {remaining}s; Ctrl+C cancels", flush=True)
                time.sleep(1)
            torque_is_off(buses)
            initial = buses.read()
            joint_radians(initial)
            if max(abs(home[board][mid] - initial[board][mid]) for board in BOARDS for mid in home[board]) > 750:
                raise ValueError("Home offset changed during countdown")
            buses.write(initial)
            armed = True
            buses.torque(True)
            started = time.monotonic()
            last_measured = None
            stalled_since = {board: {mid: None for mid in home[board]} for board in BOARDS}
            for step in range(1, steps + 1):
                cycle = time.monotonic()
                fraction = step / steps
                goal = {board: {mid: round(initial[board][mid] +
                                           (home[board][mid] - initial[board][mid]) * fraction)
                                for mid in home[board]} for board in BOARDS}
                buses.write(goal)
                if step % 5 == 0 or step == steps:
                    measured = buses.read()
                    joint_radians(measured)
                    lag = max(abs(measured[board][mid] - goal[board][mid])
                              for board in BOARDS for mid in goal[board])
                    gravity = np.asarray(imu.sample()["gravity"], dtype=float)
                    if np.linalg.norm(gravity - baseline) > 0.25:
                        raise ValueError("Body orientation changed during Home return")
                    if lag > 160:
                        raise ValueError(f"Motor tracking lag {lag} ticks exceeds 160")
                    if last_measured is not None:
                        for board in BOARDS:
                            for mid in home[board]:
                                remaining = abs(goal[board][mid] - measured[board][mid])
                                moved = abs(measured[board][mid] - last_measured[board][mid])
                                if remaining > 30 and moved <= 1:
                                    stalled_since[board][mid] = stalled_since[board][mid] or time.monotonic()
                                    if time.monotonic() - stalled_since[board][mid] > 0.5:
                                        raise ValueError(f"{board} ID {mid} stopped tracking at "
                                                         f"{measured[board][mid]} ticks")
                                else:
                                    stalled_since[board][mid] = None
                    if time.monotonic() - started > duration + 3.0:
                        raise TimeoutError("Home return exceeded time bound")
                    log.write(json.dumps({"phase": "ramp", "step": step, "motor_output": True,
                                          "measured_ticks": measured, "goal_ticks": goal,
                                          "max_lag_ticks": lag, "gravity": gravity.tolist()}) + "\n")
                    log.flush()
                    if step % 50 == 0 or step == steps:
                        print(f"HOME_PROGRESS {step}/{steps}, max lag {lag} ticks", flush=True)
                    last_measured = measured
                time.sleep(max(0.0, 0.02 - (time.monotonic() - cycle)))
            deadline = time.monotonic() + 2.0
            while True:
                measured = buses.read()
                near, largest_offsets = near_captured_home(measured)
                if near:
                    print("HOME_REACHED: all 22 within 65 ticks", flush=True)
                    log.write(json.dumps({"phase": "home_reached", "motor_output": True,
                                          "measured_ticks": measured}) + "\n")
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Home not reached within 2s: {largest_offsets}")
                time.sleep(0.05)
            time.sleep(1.0)
    finally:
        try:
            if buses is not None:
                try:
                    if armed:
                        buses.torque(False)
                        torque_is_off(buses)
                        print("All 22 torques OFF verified", flush=True)
                        settled = buses.read()
                        near, offsets = near_captured_home(settled)
                        print(f"HOME_AFTER_TORQUE_OFF near={near} largest={offsets}", flush=True)
                finally:
                    buses.close()
        finally:
            if imu is not None:
                imu.close()
            print(f"Log: {log_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports-json", default=str(Path.home() / "board_ports.json"))
    parser.add_argument("--imu-config", default="r26_imu.json")
    parser.add_argument("--delay", type=int, default=5)
    parser.add_argument("--speed-ticks-s", type=float, default=80.0)
    parser.add_argument("--log")
    parser.add_argument("--enable-motors", action="store_true")
    parser.add_argument("--supported-suspended-test", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
