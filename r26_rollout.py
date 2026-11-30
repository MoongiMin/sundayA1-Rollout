"""Experimental R26 suspended-bench runner for the LSM6DSV16X IMU.

`status` opens no hardware. `shadow` reads hardware and writes no motor goals.
`run` is deliberately gated for a short, supervised suspended test.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

import numpy as np

from r25_rollout import (
    BOARDS,
    Buses,
    CONTRACT as JOINT_CONTRACT,
    RAD_PER_TICK,
    R25History,
    goal_ticks,
    joint_radians,
    targets,
)


ROOT = Path(__file__).resolve().parent
ACTOR_CONTRACT = json.loads((ROOT / "r26_actor_contract.json").read_text())
SELECTION = json.loads((ROOT / "r26_selected_policy.json").read_text())
ACTION_NAMES = JOINT_CONTRACT["action_joint_names"]
ARM_NAMES = ACTION_NAMES[:10]
LEG_NAMES = ACTION_NAMES[10:]
BOARD_SERIALS = {
    "lower_body": "5B3D042991",
    "left_arm": "5B3D040665",
    "right_arm": "5AE6082486",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_contract():
    if ACTOR_CONTRACT["observation_dim"] != 510 or ACTOR_CONTRACT["action_dim"] != 22:
        raise ValueError("R26 actor dimensions changed")
    if ACTOR_CONTRACT["arm_reference_order"] != ARM_NAMES or len(LEG_NAMES) != 12:
        raise ValueError("R26 action ownership differs from preserved joint mapping")
    if ACTOR_CONTRACT["model_sha256"] != JOINT_CONTRACT["source_model_sha256"]:
        raise ValueError("R26 model differs from the preserved R25 joint mapping")
    if ACTOR_CONTRACT["nominal_sha256"] != JOINT_CONTRACT["source_home_sha256"]:
        raise ValueError("R26 nominal pose differs from the preserved R25 joint mapping")
    if SELECTION["actor_npz_sha256"] != ACTOR_CONTRACT["actor_npz_sha256"]:
        raise ValueError("Selected R26 actor differs from bundled actor contract")
    if SELECTION["hardware_release"] or ACTOR_CONTRACT["hardware_release"]:
        raise ValueError("This runner requires the selected experimental contract")


class Actor:
    def __init__(self):
        path = ROOT / "r26_actor.npz"
        if sha256(path) != ACTOR_CONTRACT["actor_npz_sha256"]:
            raise ValueError("R26 actor SHA256 mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.params = {key: data[key].copy() for key in data.files}
        for key, shape in {
            "mlp_0_weight": (256, 510),
            "mlp_2_weight": (128, 256),
            "mlp_4_weight": (128, 128),
            "mlp_6_weight": (22, 128),
        }.items():
            if self.params[key].shape != shape:
                raise ValueError(f"R26 {key} shape mismatch")

    def __call__(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (510,) or not np.isfinite(x).all():
            raise ValueError("R26 observation must be 510 finite values")
        x = (x - self.params["obs_normalizer__mean"]) / (
            self.params["obs_normalizer__std"] + 0.01
        )
        for index in (0, 2, 4, 6):
            x = x @ self.params[f"mlp_{index}_weight"].T + self.params[f"mlp_{index}_bias"]
            if index != 6:
                x = np.where(x >= 0, x, np.expm1(x))
        if x.shape != (1, 22) or not np.isfinite(x).all():
            raise FloatingPointError("R26 actor produced nonfinite actions")
        return x[0].tolist()


class R26History(R25History):
    """R25 term-major prefix, then five held-arm-reference frames."""

    def period(self):
        old = super().period()
        faster = np.clip((self.command[0] - np.float32(0.15)) / np.float32(0.05), 0, 1)
        return np.float32(old - np.float32(0.15) * faster)

    def push(self, q, dq, imu, previous_action, yaw_relative):
        prefix = super().push(q, dq, imu, previous_action, yaw_relative, body_velocity_x=0.0)
        result = np.concatenate((prefix, np.zeros(50, dtype=np.float32)))
        if result.shape != (510,):
            raise ValueError("R26 term-major history length mismatch")
        return result


def load_imu_config(path, motor_output):
    cfg = json.loads(Path(path).read_text())
    if cfg.get("bus") != 7 or cfg.get("address") != 0x6B:
        raise ValueError("Expected measured LSM6DSV16X bus 7, address 0x6B")
    matrix = np.asarray(cfg.get("sensor_to_body_matrix"), dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("sensor_to_body_matrix must contain nine finite values")
    if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(matrix), 1.0, atol=1e-6
    ):
        raise ValueError("sensor_to_body_matrix must be a proper rotation")
    if motor_output and cfg.get("mount_verified") is not True:
        raise ValueError("Motor output requires a physically verified IMU mount matrix")
    if motor_output:
        expected = np.asarray(cfg.get("expected_initial_gravity_body"), dtype=float)
        if expected.shape != (3,) or not np.isfinite(expected).all() or not np.isclose(
            np.linalg.norm(expected), 1.0, atol=0.05
        ):
            raise ValueError("Motor output requires a measured expected_initial_gravity_body")
    return cfg, matrix


class LSM6DSV16X:
    """Short-test gyro/accelerometer adapter; relative yaw has no magnetic reference."""

    def __init__(self, cfg, matrix):
        self.matrix = matrix
        self.fd = os.open(f"/dev/i2c-{cfg['bus']}", os.O_RDWR)
        self.old_ctrl = None
        try:
            fcntl.ioctl(self.fd, 0x0703, cfg["address"])  # I2C_SLAVE
            if self._read(0x0F)[0] != 0x70:
                raise ValueError("LSM6DSV16X WHO_AM_I mismatch")
            self.old_ctrl = {
                register: self._read(register)[0]
                for register in (0x10, 0x11, 0x15, 0x17)
            }
            # High-performance 120 Hz, +/-2 g and +/-125 dps.
            self._write(0x15, 0x00)
            self._write(0x17, 0x00)
            self._write(0x10, 0x06)
            self._write(0x11, 0x06)
            time.sleep(0.10)
            gyros = []
            for _ in range(30):
                gyro, _ = self._raw_sample()
                gyros.append(gyro)
                time.sleep(0.01)
            samples = np.asarray(gyros)
            if np.max(np.std(samples, axis=0)) > math.radians(3.0):
                raise ValueError("IMU moved during startup gyro-bias measurement")
            self.gyro_bias = np.mean(samples, axis=0)
            self.gravity = None
            self.yaw = 0.0
            self.last_time = None
        except BaseException:
            self.close()
            raise

    def _read(self, register, count=1):
        os.write(self.fd, bytes((register,)))
        data = os.read(self.fd, count)
        if len(data) != count:
            raise OSError("Short IMU I2C read")
        return data

    def _write(self, register, value):
        if os.write(self.fd, bytes((register, value))) != 2:
            raise OSError("Short IMU I2C write")

    def _raw_sample(self):
        deadline = time.monotonic() + 0.04
        while self._read(0x1E)[0] & 0x03 != 0x03:
            if time.monotonic() >= deadline:
                raise TimeoutError("Fresh gyro and accelerometer samples unavailable")
            time.sleep(0.002)
        gx, gy, gz, ax, ay, az = struct.unpack("<hhhhhh", self._read(0x22, 12))
        gyro = np.asarray((gx, gy, gz), dtype=float) * math.radians(0.004375)
        acceleration_g = np.asarray((ax, ay, az), dtype=float) * 0.000061
        return gyro, acceleration_g

    def sample(self):
        now = time.monotonic()
        gyro_sensor, accel_sensor = self._raw_sample()
        gyro = self.matrix @ (gyro_sensor - self.gyro_bias)
        accel = self.matrix @ accel_sensor
        norm = float(np.linalg.norm(accel))
        if not 0.5 <= norm <= 1.5:
            raise ValueError(f"IMU acceleration norm {norm:.3f} g outside suspended test range")
        projected = -accel / norm
        if self.gravity is None:
            self.gravity = projected
        else:
            dt = max(0.0, min(0.1, now - self.last_time))
            alpha = 1 - math.exp(-dt / 0.08)
            self.gravity = (1 - alpha) * self.gravity + alpha * projected
            self.gravity /= np.linalg.norm(self.gravity)
            self.yaw += float(gyro[2]) * dt
        self.last_time = now
        if not np.isfinite(gyro).all() or not np.isfinite(self.gravity).all():
            raise ValueError("Nonfinite IMU observation")
        return {
            "angular_velocity": gyro.tolist(),
            "gravity": self.gravity.tolist(),
            "yaw": self.yaw,
            "acceleration_norm_g": norm,
            "monotonic_ns": time.monotonic_ns(),
        }

    def close(self):
        if self.fd is not None:
            try:
                if self.old_ctrl is not None:
                    self._write(0x10, self.old_ctrl[0x10])
                    self._write(0x11, self.old_ctrl[0x11])
                    self._write(0x15, self.old_ctrl[0x15])
                    self._write(0x17, self.old_ctrl[0x17])
            finally:
                os.close(self.fd)
                self.fd = None


def board_ports(path):
    data = json.loads(Path(path).read_text())
    ports = {}
    for board in BOARDS:
        item = data[board]
        serial = BOARD_SERIALS[board]
        port = Path(item["stable_port"])
        if item["serial"] != serial or serial not in port.name or not port.exists():
            raise ValueError(f"{board}: stable USB serial port unavailable or mismatched")
        ports[board] = str(port)
    return ports


def torque_is_off(buses):
    active = [
        (board, mid)
        for board in BOARDS
        for mid in buses.ids[board]
        if buses.buses[board].read(mid, 40, 1) != 0
    ]
    if active:
        raise ValueError(f"Motor torque already ON: {active}")


def near_captured_home(ticks, tolerance=65):
    offsets = {
        name: abs(ticks[j["board"]][j["id"]] - j["home_tick"])
        for name, j in JOINT_CONTRACT["joints"].items()
    }
    return max(offsets.values()) <= tolerance, sorted(
        offsets.items(), key=lambda row: row[1], reverse=True
    )[:5]


def shaped_targets(raw, previous):
    clipped, desired = targets(raw, previous)
    for index, name in enumerate(ARM_NAMES):
        desired[index] = JOINT_CONTRACT["joints"][name]["reference_angle_rad"]
    return clipped, desired


def target_limit_diagnostics(raw):
    """Report whether the policy requested saturation or a soft-limit target."""
    clipped = np.clip(np.asarray(raw, dtype=float), -1.0, 1.0)
    saturated = []
    beyond_soft = []
    for index, name in enumerate(ACTION_NAMES):
        if name not in LEG_NAMES:
            continue  # The ten raw arm actions are retained in history but never actuated.
        joint = JOINT_CONTRACT["joints"][name]
        lo, hi = JOINT_CONTRACT["soft_joint_limits_rad"][name]
        scaled = joint["reference_angle_rad"] + clipped[index] * JOINT_CONTRACT["action_scales_rad"][name]
        if abs(raw[index]) >= 1.0:
            saturated.append(name)
        if scaled < lo or scaled > hi:
            beyond_soft.append(name)
    return {"raw_action_saturated": saturated, "scaled_target_beyond_soft_limit": beyond_soft}


def follow_measured_targets(requested, previous, measured, memory, now, hard_ticks=220):
    """Moon's lag-aware target governor adapted to the 22-joint R26 contract."""
    hard = hard_ticks * RAD_PER_TICK
    slow, hold = 0.25 * hard, 0.60 * hard
    limited, details = [], {}
    for name, target, old in zip(ACTION_NAMES, requested, previous):
        actual = measured[name]
        if not all(math.isfinite(value) for value in (target, old, actual)):
            raise ValueError(f"{name}: nonfinite tracking input")
        error = old - actual
        gap = abs(error)
        if gap > hard:
            raise ValueError(f"{name}: measured lag {gap / RAD_PER_TICK:.1f} ticks exceeds {hard_ticks}")
        delta = target - old
        advancing = delta * error > 0
        scale = max(0.0, min(1.0, (hold - gap) / (hold - slow))) if advancing else 1.0
        candidate = old + delta * scale
        if advancing:
            candidate = old + math.copysign(min(abs(candidate - old), max(0.0, hold - gap)), delta)
        if gap >= slow:
            entry = memory.get(name)
            direction = 1 if error > 0 else -1
            if entry is None or entry["direction"] != direction:
                entry = {"time": now, "position": actual, "direction": direction}
                memory[name] = entry
            if (actual - entry["position"]) * direction >= 0.005:
                entry.update(time=now, position=actual)
            elif now - entry["time"] >= 1.0:
                raise TimeoutError(f"{name}: no measured progress toward held target for 1s")
        else:
            memory.pop(name, None)
        details[name] = {"state": "waiting" if advancing and scale == 0 else
                         "slowing" if scale < 1 else "following",
                         "lag_ticks": gap / RAD_PER_TICK, "advance_scale": scale}
        limited.append(candidate)
    return limited, details


def run(args):
    validate_contract()
    actor = Actor()
    if args.mode == "status":
        print(json.dumps({
            "selected_checkpoint": SELECTION["checkpoint"],
            "actor_shape": [510, 22],
            "hardware_release": False,
            "motor_output": False,
            "adaptive_tracking_available": True,
            "body_velocity_source": "suspended fixed-base assumption for live modes",
        }, indent=2))
        return
    if not 0 < args.seconds <= 10 or not 0 <= args.delay <= 60:
        raise ValueError("seconds must be (0,10] and delay must be 0..60")
    if args.forward_speed not in (0.06, 0.12, 0.20):
        raise ValueError("forward speed must be one of 0.06, 0.12, 0.20 m/s")
    motor_output = args.mode == "run"
    if not args.suspended_fixed_base:
        raise ValueError("Live R26 modes require the suspended fixed-base assumption")
    if motor_output and not (
        args.enable_motors and args.supported_suspended_test and args.acknowledge_experimental
        and args.accept_captured_home and args.delay >= 5
    ):
        raise ValueError("Motor test requires all explicit safety flags and delay >= 5 s")
    imu_cfg, matrix = load_imu_config(args.imu_config, motor_output)
    ports = board_ports(args.ports_json)
    buses = imu = None
    armed = False
    log_path = Path(args.log) if args.log else ROOT / f"r26_{args.mode}_{time.time_ns()}.jsonl"
    try:
        buses = Buses(ports)
        buses.verify()
        torque_is_off(buses)
        imu = LSM6DSV16X(imu_cfg, matrix)
        first_imu = imu.sample()
        initial_gravity = np.asarray(first_imu["gravity"])
        if motor_output and np.linalg.norm(
            initial_gravity - np.asarray(imu_cfg["expected_initial_gravity_body"])
        ) > 0.2:
            raise ValueError("Initial body gravity differs from the verified suspended pose")
        initial = buses.read()
        joint_radians(initial)
        if motor_output:
            near, largest = near_captured_home(initial)
            if not near:
                raise ValueError(f"Not within 65 ticks of captured Home: {largest}")
        with log_path.open("x", encoding="utf-8") as log:
            log.write(json.dumps({
                "mode": args.mode,
                "motor_output": motor_output,
                "actor_sha256": ACTOR_CONTRACT["actor_npz_sha256"],
                "imu_config": str(args.imu_config),
                "mount_verified": imu_cfg.get("mount_verified"),
                "sensor_to_body_matrix_used": imu.matrix.tolist(),
                "initial_gravity_body": first_imu["gravity"],
                "body_velocity_source": "suspended fixed-base zero assumption",
                "arm_references_rad": [0.0] * 10,
                "requested_command": args.command,
                "requested_forward_speed_m_s": args.forward_speed if args.command == "forward" else 0.0,
                "adaptive_tracking": motor_output and args.adaptive_tracking,
            }) + "\n")
            for remaining in range(args.delay, 0, -1):
                print(f"Starts in {remaining}s; Ctrl+C cancels", flush=True)
                time.sleep(1)
            if motor_output:
                initial = buses.read()
                near, largest = near_captured_home(initial)
                if not near:
                    raise ValueError(f"Home changed during countdown: {largest}")
                buses.write(initial)  # Current goals while torque remains OFF.
                armed = True
                buses.torque(True)
            history = R26History()
            history.command[:] = 0
            requested = (args.forward_speed, 0, 0) if args.command == "forward" else (0, 0, 0)
            history.advance_command(requested)
            filtered = [JOINT_CONTRACT["joints"][n]["reference_angle_rad"] for n in ACTION_NAMES]
            previous_action = [0.0] * 22
            previous_q = previous_time = None
            previous_goals = None
            tracking_memory = {}
            start = time.monotonic()
            steps = 0
            while time.monotonic() - start < args.seconds:
                cycle = time.monotonic()
                ticks = buses.read()
                tracking_lag = None
                if motor_output and previous_goals is not None:
                    tracking_lag, lag_board, lag_id = max(
                        (abs(ticks[board][mid] - previous_goals[board][mid]), board, mid)
                        for board in BOARDS for mid in previous_goals[board]
                    )
                    if tracking_lag > 220:
                        raise ValueError(f"{lag_board} ID {lag_id} tracking lag "
                                         f"{tracking_lag} ticks exceeds 220")
                now = time.monotonic()
                q = joint_radians(ticks)
                sample = imu.sample()
                if motor_output and np.linalg.norm(
                    np.asarray(sample["gravity"]) - initial_gravity
                ) > 0.35:
                    raise ValueError("Suspended body orientation changed beyond test bound")
                if previous_q is None:
                    previous_q, previous_time = q, now
                    continue
                dt = now - previous_time
                if dt <= 0 or dt > 0.1:
                    raise TimeoutError(f"Observation interval {dt:.3f}s outside bound")
                dq = {name: (q[name] - previous_q[name]) / dt for name in q}
                observation = history.push(q, dq, sample, previous_action, sample["yaw"])
                raw = actor(observation)
                clipped, desired = shaped_targets(raw, filtered)
                requested_goals = goal_ticks(desired)
                tracking_detail = {}
                if motor_output and args.adaptive_tracking:
                    desired, tracking_detail = follow_measured_targets(
                        desired, filtered, q, tracking_memory, time.monotonic()
                    )
                goals = goal_ticks(desired)
                if motor_output:
                    buses.write(goals)
                    previous_goals = goals
                log.write(json.dumps({
                    "t": now - start,
                    "motor_output": motor_output,
                    "measured_ticks": ticks,
                    "imu": sample,
                    "observation_dim": len(observation),
                    "raw_action": raw,
                    "target_limit_diagnostics": target_limit_diagnostics(raw),
                    "requested_goal_ticks": requested_goals,
                    "candidate_goal_ticks": goals,
                    "tracking_governor": tracking_detail,
                    "tracking_lag_ticks": tracking_lag,
                    "command": history.command.tolist(),
                    "gait_phase": float(history.gait_phase),
                    "motion_gate": float(history.gate),
                    "cycle_s": time.monotonic() - cycle,
                }) + "\n")
                steps += 1
                previous_q, previous_time = q, now
                filtered, previous_action = desired, clipped
                history.advance_command(requested)
                time.sleep(max(0.0, 0.02 - (time.monotonic() - cycle)))
            print(f"R26_{args.mode.upper()}_COMPLETE steps={steps} motor_output={motor_output}")
            print(f"Log: {log_path}")
    finally:
        try:
            if buses is not None:
                try:
                    if armed:
                        buses.torque(False)
                        torque_is_off(buses)
                        print("All 22 motor torques OFF verified", flush=True)
                finally:
                    buses.close()
        finally:
            if imu is not None:
                imu.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("status", "shadow", "run"))
    parser.add_argument("--ports-json", default=str(Path.home() / "board_ports.json"))
    parser.add_argument("--imu-config", default="r26_imu.json")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--delay", type=int, default=5)
    parser.add_argument("--command", choices=("stop", "forward"), default="stop")
    parser.add_argument("--forward-speed", type=float, default=0.06,
                        help="Forward command in m/s: 0.06, 0.12, or 0.20")
    parser.add_argument("--adaptive-tracking", action="store_true",
                        help="Slow targets when encoders lag, using Moon's bounded tracking rule")
    parser.add_argument("--log")
    parser.add_argument("--suspended-fixed-base", action="store_true")
    parser.add_argument("--enable-motors", action="store_true")
    parser.add_argument("--supported-suspended-test", action="store_true")
    parser.add_argument("--acknowledge-experimental", action="store_true")
    parser.add_argument("--accept-captured-home", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
