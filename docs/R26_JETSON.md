# Experimental R26 Jetson runner

`r26_rollout.py` packages the Week7 selected Round 4 checkpoint600 actor. Its
source is `Auspr7ng/mars-weekly-progress/Progress/Week7`, selection manifest
`config/selected_policy.json`. The actor and manifest are copied unchanged as
`r26_actor.npz`, `r26_actor_contract.json` and `r26_selected_policy.json`.
Their hashes are checked before the runner opens hardware.

This is a **suspended fixed-base bench experiment**, not a hardware release or
walking release. The Week7 selection explicitly has `hardware_release=false`.
The policy has 510 actor inputs and 22 raw outputs; only 12 leg outputs become
policy motor targets. Ten arm targets remain at the captured reference pose.
All 22 raw outputs remain in the previous-action observation history. The last
50 observation values are five term-major frames of ten zero arm-reference
offsets. The older R25 runner and BNO055 driver cannot load this actor.

## IMU and velocity assumptions

The LSM6DSV16X was detected on Jetson I²C bus 7 at address `0x6B`. The new
adapter reads 120 Hz raw acceleration and angular rate, subtracts a stationary
startup gyro bias, rotates both vectors with `sensor_to_body_matrix`, filters
the acceleration direction to approximate projected gravity, and integrates
relative yaw from the gyro. It does not use the chip's SFLP FIFO. This estimate
has no magnetic yaw reference and its gravity direction can be distorted by
body acceleration. The example identity matrix is **unverified** and cannot
enable motors until the installed module passes a supervised axis check.
The suspended robot may lean forward; shadow records its actual gravity vector
without interpreting a nonzero pitch as an IMU fault.
After a physical IMU rotation on November 24, forward tilt increased sensor X
and robot-left tilt increased sensor Y. The restored supported pose measured
projected gravity `[0.1683, -0.0217, -0.9855]`. The ignored, robot-specific
`r26_imu.json` records the verified identity sensor-to-body rotation and this
baseline. Reverify it whenever the IMU mounting or support pose changes. The
earlier X/Y-swap hypothesis was retired; the historical BNO055 mounting matrix
does not apply to this new installation.

The body-linear-velocity observation is `[0,0,0]` only while the robot's base
is held stationary by the support. This is a stated test assumption, not an
IMU measurement or a walking velocity estimator. The test is invalid if the
base can translate.

## Prepared commands

Run from this repository with the same Python environment used by the R25
runner. Copy `r26_imu.example.json` to ignored `r26_imu.json` and set the
measured sensor-to-body rotation. Keep `mount_verified=false` until an axis
check has been completed. The existing `~/board_ports.json` supplies stable
USB serial paths for all three boards.

```bash
python r26_rollout.py status
python r26_rollout.py shadow --imu-config r26_imu.json \
  --suspended-fixed-base --seconds 2 --delay 5 --command stop
```

`status` opens no hardware. `shadow` reads the IMU and all 22 encoders, checks
that torque is OFF, computes R26 actor observations and candidate targets, and
sends no motor goals. It writes a JSONL log. The shadow command should be the
first live test after the operator confirms the test plan.

Shadow cannot distinguish a tilted robot from a rotated IMU mount by static
gravity alone. The installed module passed a supervised forward and left tilt
check after it was rotated; a later remount needs a new check. Motor output
additionally requires a unit
`expected_initial_gravity_body` vector measured in the verified supported pose;
startup checks it within 0.2 vector units and stops if the pose changes by
more than 0.35 during the run.

Motor output is implemented as a separate, explicitly gated `run` mode for a
later supervised test. It requires the physically verified mount matrix, all
22 measured positions within 65 ticks of the captured Home, torque initially
OFF, a five-second countdown, and the explicit command flags below.
On November 24, a supervised `r26_home.py` attempt moved the 22 joints toward
the captured Home at at most 80 encoder ticks/s. Left shoulder pitch
(`left_arm` ID 2) initially stopped at 2171 ticks against a 2045-tick target;
all other joints reached the 65-tick Home tolerance. After the user checked
there was no physical obstruction, a second attempt at 40 ticks/s reached
Home on all 22 joints. They remained within 65 ticks after torque was turned
OFF. The two attempt logs are on Jetson as
`r26_home_1795552872349498062.jsonl` and
`r26_home_1795553049091678134.jsonl`. A subsequent two-second read-only R26
shadow completed 100 policy cycles with stable gravity, no motor output, and
all 22 joints still near Home; its Jetson log is
`r26_shadow_1795553075132264749.jsonl`.

After operator approval, a two-second R26 `stop` motor test completed 100
cycles and confirmed all 22 torques OFF afterward. Its maximum gravity-vector
change was 0.052, median computation cycle 5.37 ms, and log is
`r26_run_1795553147208878333.jsonl`. The joints were then returned to Home
at 40 ticks/s. With a separate user request for a small forward test, a
two-second suspended `forward` test ramped its command to 0.06 m/s over the
first six policy cycles. It completed 100 cycles with maximum gravity-vector
change 0.060, median computation cycle 5.38 ms, and confirmed all 22 torques
OFF. Its log is `r26_run_1795553233740890286.jsonl`. A final 40-tick/s Home
return succeeded and all 22 joints remained within 65 ticks after torque OFF;
its log is `r26_home_1795553263729159728.jsonl`. The base was suspended, so
these tests demonstrate motor commands and tracking, not actual forward travel
or balance on the ground. The forward log's largest instantaneous leg
goal-to-encoder gap was 110 ticks; no foot-clearance sensor or external video
was recorded. The two-second suspended test does not reproduce the twelve-
second, floor-contact evaluation that measured the selected policy's foot lift.
The first motor test should use `stop` for at most two seconds, with the robot
securely suspended and a reachable power cutoff. It sends current positions
before turning torque ON, then runs the policy and attempts torque OFF in
`finally`. Communication loss can prevent torque-off confirmation.

```bash
python r26_rollout.py run --imu-config r26_imu.json \
  --suspended-fixed-base --seconds 2 --delay 5 --command stop \
  --supported-suspended-test --enable-motors \
  --acknowledge-experimental --accept-captured-home
```

`--command forward` defaults to `0.06 m/s`; `--forward-speed` explicitly selects
`0.06`, `0.12`, or `0.20 m/s`. Motor mode aborts if a measured joint trails its
previous commanded goal by more than 220 encoder ticks. The runner
does not estimate body speed, validate physical Home alignment, or prove
ground-contact stability. The R25 contract's joint IDs, signs, captured Home,
action scales and soft limits are reused because the selected R26 actor's
model and nominal hashes match them.

After the two-second forward test, a six-second suspended `0.06 m/s` test
completed 299 cycles, then the robot was returned to Home with all 22 torques
OFF. Its Jetson log is `r26_run_1795553529583447966.jsonl`. A subsequent
`0.20 m/s` attempt failed while enabling one arm motor, before policy output;
all torques were confirmed OFF and read-only checks then passed. One bounded
retry reached 0.20 m/s, but stopped at 4.5 seconds when the right knee's
goal-to-encoder lag exceeded 220 ticks. The logged target reversed repeatedly
by roughly 250 ticks over 0.3 seconds, with the measured knee following later.
This is a tracking-limit observation, not proof of a blocked joint. Its log is
`r26_run_1795553687789032362.jsonl`. The final low-speed Home return succeeded;
all 22 joints remained within 65 ticks after torque OFF. No further 0.20 m/s
motor test should be inferred as validated from these attempts.

## November 29 offline tracking change

Moon's published `r25_rollout.py` applies the same action clipping, 0.30 target
filter, per-joint 4 rad/s slew and model soft limits used in R26 training. Its
separate `rollout.py` contains an optional `follow_measured_targets` governor.
The R26 runner now offers `--adaptive-tracking`, adapting that rule to all 22
measured joints: advancing goals slow after 55 ticks of lag, stop advancing at
132 ticks, and still abort above 220 ticks or after one second without useful
measured progress. Retreat toward the measured position remains allowed. The
option is **off by default** until a supervised experiment is approved. The
runner logs raw action saturation, requested targets outside soft limits,
ungoverned versus governed goals, gait phase and tracking state.

All 12 leg action ranges are contained within the model soft limits, even at
raw action magnitude 1. The right knee raw action near the earlier 0.20 m/s
abort was about 0.46; its goal changed direction faster than its measured
encoder could follow. Widening angle limits does not address that observation.
The governor aims to keep motor goals closer to actual positions; it does not
guarantee 45 mm foot clearance or 0.20 m/s walking. No motor test has been run
with this new option. Use `--adaptive-tracking` only after the next lab test is
separately confirmed by the operator.

The published Moon runtime writes motor goal position and torque enable, but
does not write the servo's stored min/max angle, maximum torque, goal speed,
acceleration or PID registers. The actual device register values remain
unknown until read from the robot. FEETECH's
[STS memory table](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/)
documents those addresses. After the Jetson reconnects, the read-only audit
below will report each servo's stored angle range and whether it covers every
target reachable from the R26 action scale. It requires all torque to be OFF
and never writes a motor register.

```bash
python r26_servo_audit.py --output r26_servo_audit.json
```

This offline code change and audit script have not been uploaded to Jetson or
run on real hardware. The next motor experiment still requires operator
confirmation and a review of the audit and current supported pose.
