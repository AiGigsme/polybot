# Polybot — Blueprint for a Standalone Rust Robotics Platform

**Status: v0.1.0, built and verified on this machine (no robot attached).**
**Repository:** [github.com/AiGigsme/polybot](https://github.com/AiGigsme/polybot) (private; its own repo — the workspace-root Forge repo gitignores this sibling project).
**Inspiration:** the Open Duck Mini / Microduck workflow NVIDIA showcased —
train a locomotion policy in a GPU simulator on a desktop, export it, run it
at a strict fixed rate on a small onboard computer (Jetson Orin Nano 8GB),
driving smart serial servos with an IMU for balance. polybot generalizes that
workflow into a hardware-agnostic Rust platform: any URDF-described body
(biped, quadruped, wheeled, arm) plugs into the same runtime.

> Honesty note up front: everything marked ✅ below is implemented *and
> tested in this repo* (`cargo test`, 52 tests). 🛠️ means code exists but
> needs a hardware bench to verify. ⏳ means deliberately deferred with a
> specified integration point. The simulator in this crate is a
> first-order-actuator + planar-pitch plant for proving the loop — it is
> **not** a rigid-body physics engine; real walking physics lives in
> MuJoCo/Isaac Lab on the training side (Layer 2).

---

## 1. Design principles

1. **The body is data.** A robot is a URDF file. Joint count, limits,
   masses and sensor inventory are read at startup; policy dimensions are
   derived, never hand-coded per robot.
2. **Train big, run small.** Learning happens offline on a GPU (PPO in
   Isaac Lab/MuJoCo). The onboard program only runs inference — locomotion
   policies are tiny MLPs (<1 ms), so a Jetson-class CPU/GPU idles at control
   rate and keeps headroom for vision/LLM workloads.
3. **One contract, two runtimes.** Training and inference share observation
   contract v1 (§3). The identical network runs as pure-Rust MLP on a laptop
   (CI, bring-up) and as ONNX Runtime on the Jetson — proven numerically
   identical to <3×10⁻⁹ (see §9).
4. **Safety is not the policy's job.** A watchdog clamps every command to
   URDF limits, rate-limits steps, and latches a trip (hold-position) on tilt,
   over-speed, over-temperature, stale sensors, NaN output, or e-stop.
   The policy can be wrong; the watchdog cannot be bypassed.
5. **Deterministic ticks.** One control tick is clock-free pure logic;
   wall-clock scheduling (deadline-based, overrun-counted) wraps it.
   Testable in CI, identical behaviour in sim and on hardware.
6. **Sim-to-real is measured, not hoped.** Actuator delay/lag/backlash are
   identified by a calibration sweep (`polybot calibrate`) and fed back
   into the simulator and into training domain randomization.

## 2. The five layers

```
┌─────────────────────────────────────────────────────────────────┐
│ L2 TRAINING (desktop GPU, Python — external)                    │
│   Isaac Lab / MuJoCo env built FROM the contract (§3).          │
│   PPO + domain randomization -> export ONNX (+ JSON mirror)     │
└───────────────┬─────────────────────────────────────────────────┘
                │  .onnx  (and .json weights for laptop/CI)
┌───────────────▼─────────────────────────────────────────────────┐
│ L4 RUNTIME (Jetson Orin Nano 8GB or any laptop, Rust)           │
│   ControlLoop @50-100Hz: estimator -> obs -> policy -> watchdog │
│   -> HAL.  Deadline scheduling, overrun accounting, telemetry.  │
└──────┬──────────────────────────────────┬───────────────────────┘
       │ reads SensorFrame                │ writes JointCommand
┌──────▼──────────────────────┐  ┌────────▼──────────────────────┐
│ L1 BLUEPRINT                │  │ L3 HAL DRIVERS (Rust)         │
│ URDF/MJCF -> RobotSpec      │  │ Feetech STS3215/Dynamixel     │
│ joints, limits, IMU, masses │  │ serial · CAN (ODrive) · I2C/  │
│ -> obs/act dims (automatic) │  │ SPI IMU · mock · simulator    │
└─────────────────────────────┘  └───────────────────────────────┘
        L5 MIDDLEWARE: JSONL telemetry today; Zenoh pub/sub seam
        (TelemetrySink trait) for cameras/gamepad/remote logging.
```

| Layer | Role | Tech in this repo | Status |
|---|---|---|---|
| 1 Blueprint | Robot description → dims | URDF parser (full), MJCF subset parser, `RobotSpec`, `polybot inspect/validate/spec` | ✅ tested (3 bundled robots) |
| 2 Training | Learn balance/walking | Contract export (`spec.json`), reference env spec + randomization table in `training/README.md`, policy generators | ✅ contract + stubs; ⏳ actual PPO training is external (needs GPU rig) |
| 3 HAL | Talk to hardware | `Hal` trait; Mock ✅; SimHal ✅; Feetech/Dynamixel encoders ✅ (pure, byte-tested), serial transport 🛠️ compiles (`--features serial`), not bench-verified; CAN ODrive encoders ✅, SocketCAN transport 🛠️ Linux/Jetson-only, aarch64 cross-compile-checked, bench-pending | mixed, see §7 |
| 4 Runtime | Run policy at fixed rate | `ControlLoop` (deadline scheduler), Madgwick estimator, watchdog, Heuristic/Zero/MLP policies ✅, ONNX policy ✅ compiles + runs + equivalence-tested (`--features onnx`) | ✅ tested |
| 5 Middleware | Telemetry/comms | JSONL flight recorder ✅; `TelemetrySink` trait is the Zenoh seam | ✅ JSONL; ⏳ Zenoh impl |
| — World sim | Basic mobility + arm + vision + chat sandbox | 2D `WorldHal`: rolling/walking modes, 2-link arm IK + gripper grasp, vision detections + ASCII view, chat control (rules + optional local LLM), training-mode imitation learning | ✅ tested (`tests/sim_world.rs`); see §8b |

## 3. The contract (training ⇄ runtime)

`polybot spec robots/biped_duck.urdf` emits the document training must
match. Joint order = URDF document order (controllable joints only; fixed
joints get no policy dimension). **Contract v1:**

```
obs[0..n)       q            joint positions (rad)
obs[n..2n)      qd           joint velocities (rad/s)
obs[2n..3n)     q_norm       (q - neutral)/range  (0 for continuous joints)
obs[3n..3n+3)   accel_xyz    IMU accelerometer, m/s², body frame
obs[3n+3..3n+6) gyro_xyz     rad/s, body frame
obs[3n+6..3n+10) quat_wxyz   Madgwick estimate, body->world, world z up
obs[3n+10..4n+10) prev_action  last (post-watchdog) command sent
obs[4n+10..4n+13) cmd        operator command vx, vy, yaw_rate
obs_dim = 4n + 13        act_dim = n  (absolute position targets, rad)
```

Policy outputs are **deviations from neutral** scaled by `output_scale`;
both runtimes add neutral back. Quaternion convention is wxyz everywhere —
the #1 source of silent sim-to-real bugs, so it is stated in code, in the
contract JSON, and in every test fixture.

Bundled robots (original teaching designs, joint counts auto-derived):

| robot | file | n | obs_dim | notes |
|---|---|---|---|---|
| biped_duck | `robots/biped_duck.urdf` | 6 | 37 | 2×(hip,knee,ankle), 1.32 kg |
| quadruped | `robots/quadruped.urdf` | 8 | 45 | 4×(hip,knee) |
| wheeled | `robots/wheeled.urdf` | 2 | 21 | continuous joints, unclamped by limits |

## 4. Runtime loop (Layer 4 in detail)

Per tick (`ControlLoop::step`, clock-free):

1. `hal.read()` → `SensorFrame{q, qd, accel, gyro, temps, battery, t}`
2. Madgwick update (gyro+accel, β=0.1). **First frame seeds pitch/roll from
   gravity** (`init_from_gravity`) — a level-default filter takes seconds to
   converge; an unbalanced robot falls in <0.5 s.
3. Build contract-v1 observation.
4. `policy.act(obs)` (timed; stats kept).
5. `watchdog.sanitize(...)` → limit clamp → step-rate clamp → trip checks
   (tilt > `max_tilt_rad`, |qd| > limit, temp > limit, sensor age > timeout,
   NaN, dimension mismatch, latched e-stop). Trip ⇒ hold measured positions,
   latch fault until explicit `reset()`.
6. `hal.write(cmd)`; prev_action := sent cmd; telemetry record.

Scheduling: `run_realtime` uses `next_deadline += period` (no drift
accumulation); ticks past deadline+period count as overruns and re-base.
`run_steps` is the same tick at fixed logical dt (sim/CI).

**Gains honesty:** the heuristic PD balance controller shipped here
(kp=0.50, kd=0.15) is the output of a measured sweep over randomized
actuator plants. kp=1.0/kd=0.22 limit-cycles at ±0.28 rad; kd≥0.24 trips
over-speed on several seeds (derivative lead goes negative through
actuator lag at the oscillation frequency). kp=0.50/kd=0.15 settles all
10 tested randomized seeds to |pitch| < 0.05 rad. The lesson generalizes:
**tune against the identified actuator model, not the ideal one.**

## 5. Actuators & calibration (the sim-to-real gap)

Hobby smart servos (Feetech STS3215 class) have ~20 ms transport delay,
~60 ms first-order lag, ~0.5–1° backlash, and unit-to-unit gain spread.
The simulator plants exactly that per joint
(`ActuatorModel{delay_s, tau_s, backlash_rad, gain}`, defaults
0.020/0.060/0.010/1.0).

Calibration (`src/calibration.rs`, `polybot calibrate --joint ankle_l`):
step one joint, record q(t), estimate delay (10% crossing) and tau
(63% crossing) jointly, steady-state error as backlash proxy. Against the
simulator it recovers the planted model: delay 0.021 s, tau 0.061 s,
backlash 0.005 rad from a 0.5 rad step. On hardware, run the same sweep
through the real HAL and feed the JSON into (a) the Rust simulator and
(b) training domain randomization (§6) so the policy learns on *your*
servos' behaviour.

## 6. Training pipeline (Layer 2, external by design)

Full spec in `training/README.md`. Summary:

- **Env:** Isaac Lab (Newton/PhysX) or MuJoCo; robot model from the same
  URDF (`polybot spec` gives dims/fields/limits). Control at 50 Hz,
  physics substeps ≥200 Hz, action = position targets via the §5 actuator
  model (delay+lag+backlash per joint).
- **Algorithm:** PPO (or any off-policy variant) with observation =
  contract v1 exactly (training already receives q/qd from the simulator;
  estimator quat: feed simulator truth *or* run the same Madgwick filter
  in the loop — recommended, it closes the estimator gap).
- **Domain randomization** (ranges in `configs/domain_randomization.json`,
  mirrored in `DomainRandomization`): gravity ±5%, actuator gain
  0.85–1.15, delay 10–40 ms, tau 40–90 ms, backlash 0.002–0.020 rad,
  initial tilt ±0.05 rad — widened by calibration results for your unit.
- **Export:** ONNX (batched `[1,obs]→[1,act]`, output = scale×net(obs);
  Rust adds neutral) **and** the JSON mirror (`training/export_onnx.py`
  converts between them). Policy is rejected at load if dims mismatch.
- **Acceptance before hardware:** heuristic-beating behaviour in the Rust
  simulator under ≥10 randomized seeds, then bench standing with the
  watchdog at tightened limits, then floor.

`training/make_random_policy.py` generates loadable JSON policies
(zero/random) today so the whole export→load→run chain is exercised
without a GPU.

## 7. Hardware (Layer 3/5) — what to buy and what is proven

**Reference build ("duckling" class, matching `biped_duck`):**

| part | choice | why | status |
|---|---|---|---|
| compute | Jetson Orin Nano 8GB DevKit + 128 GB SSD | TensorRT/CUDA headroom; policies <<1 ms even on CPU | ✅ **owned** (2026-12-10) — `scripts/jetson_setup.sh` + `docs/JETSON.md` bring-up prepared; aarch64 cross-checks pass (`can`, `onnx`), native build pending first run on the board |
| servos | Feetech STS3215 ×6 (hip/knee/ankle ×2) | TTL serial bus, position feedback + temp, ~30 kg·cm @7.4V | encoders ✅ byte-tested; serial transport compiles, bench-pending |
| IMU | BNO055 or BMI270-class on torso | accel+gyro for Madgwick; 200 Hz in URDF | HAL reads via trait; I2C driver = same pattern as serial (⏳) |
| power | 2S/3S LiPo → 7.4V buck for servos, 5V/5A for Jetson | servo voltage sag is a classic fall cause; monitor `battery_v` | watchdog-ready |
| cabling | USB-TTL adapter (bench) → Jetson UART (`/dev/ttyTHS1`) | STS3215 half-duplex @1 Mbaud | `FeetechBus::open(path, baud)` |

Larger builds (quadruped/humanoid): brushless drives (ODrive/CubeMars)
over CAN @500 kbit–1 Mbit/s. Encoders for the ODrive command set
(position/velocity/torque, `(axis<<5)|cmd`) are implemented and
byte-tested; the SocketCAN transport is Linux-only code that **could not
be compiled on this macOS host** and must be bench-verified on the Jetson
before trusting it (§9 table).

**Jetson bring-up (target state):**
```bash
# aarch64, on the Jetson itself:
cargo build --release --features onnx,serial        # +can on Linux builds
# realtime: run the control thread under SCHED_FIFO and pin it:
#   taskset -c 2 chrt -f 80 ./target/release/polybot sim ...   (after HAL wiring)
ip link set can0 up type can bitrate 500000           # CAN builds only
```

**Middleware (Layer 5):** telemetry is one JSON object per tick
(`polybot sim --dump trace.jsonl`). Zenoh (pure-Rust, zero-copy pub/sub)
is the intended buses between control process, cameras, gamepad and
remote logger; the integration seam is the `TelemetrySink` trait and a
matching command-source trait — neither needs control-loop changes.

## 8. Safety case (what the watchdog guarantees, and its limits)

Guaranteed by construction + tests: position targets never leave URDF
limits; per-tick step ≤ `max_cmd_step_rad`; any of tilt/over-speed/
over-temperature/stale/NaN trips to hold-position and *latches*; a
mis-dimensioned policy cannot command a wrong-sized robot.
**Not** claimed: torque limiting (position-mode servos), fall-arrest
mechanics, or electrical safety — those are hardware/operator
responsibilities the software assumes (current-limited bench supply,
e-stop within reach, robot on a bench/soft surface for first stands).

## 8b. Basic world simulator, chat control & training mode

`src/world.rs` is a deliberately small 2D (side-view) simulator of
"standard robot basics", for `robots/mobile_manipulator.urdf`
(wheels + shoulder + elbow + prismatic gripper, 5 joints):

- **Mobility modes:** `rolling` (smooth differential drive) and
  `walking` (stepped profile: speed ripple, bob, pitch sway — a
  locomotion *profile* over the same base, documented as such; legged
  walking RL remains the Layer-2/`sim` story). Switch any time, e.g.
  from chat.
- **Arm:** analytic 2-link IK (elbow-up), first-order joint lags,
  gripper grasp/release against coloured floor blocks (blue goal, red
  distractor). Grasp = closed gripper with tool tip within 8 cm of the
  block centre; the block then follows the tip until released.
- **Vision:** `src/vision.rs` — forward-camera detections (distance,
  bearing, confidence; optional seeded noise) sorted nearest-first,
  "what do you see" replies, and an ASCII side-view render
  (`polybot world --show` / chat `--show`). Hardware cameras plug in
  behind the same `Detection` shape.
- **Chat control:** `polybot chat` REPL (TTY or piped). Rule parser
  handles "pick up the blue object", "go to the red object",
  "move forward 0.5", "lower arm", "drop it", "switch to walking
  mode", etc. `--chat-mode auto|llm` first asks a local Ollama model
  (std-only HTTP, `POLYBOT_CHAT_MODEL`, default tinyllama) to
  normalise free-form text into one controlled phrase, then runs the
  same parser; rules are the fallback. Pickup runs the expert state
  machine (approach → align → descend → close → lift, with re-grasp
  retries) through the normal estimator+watchdog path.
- **Training mode (imitation):** `polybot train` records every tick of
  your manual primitive commands (drive/arm/gripper) as
  (features → action) pairs. Saying `learn` fits a kNN policy
  (wheel actions recorded as per-tick deltas; consecutive-feature
  plateaus collapsed last-action-wins) and tests it from a perturbed
  start. `polybot demo` records expert episodes as ready-made
  datasets; `polybot learn --dataset …` replays any dataset.
  This is behaviour cloning in its simplest honest form — the MLP/PPO
  path (§6) is the upgrade, fed by the same recordings.

Sim-native observation = contract obs + 7 vision extras (tool→target
dx/dy, base→target dx, carrying, grip-closed, visible, vx), appended
after the contract block in world episodes only.

## 9. Verification evidence (this machine, 2026-12-10)

| claim | evidence |
|---|---|
| URDF→dims auto-config | `cargo test` urdf/spec tests: biped 6 joints→37 obs, quadruped 8→45, wheeled continuous handling |
| Loop stands / falls honestly | heuristic: 500 ticks STANDING, final pitch −0.009 rad; zero policy: TRIPPED tilt at tick 26 (exit 3) |
| Robustness to actuator spread | 10 randomized seeds (delay≤40 ms, τ≤90 ms, gain 0.85–1.15, backlash≤0.020): all stand, \|pitch\|<0.05 rad (`tests/platform.rs`) |
| Estimator | static-tilt convergence, gyro integration, gravity-init pitch/roll recovery tests |
| Watchdog | clamp, rate-limit, tilt/temp/speed/stale/NaN/dimension trips, latch+reset tests |
| Calibration | synthetic trace recovery (delay±10 ms, τ±20 ms); sim sweep recovers planted 20 ms/60 ms |
| Wire protocols | STS packets byte-exact (hand-computed checksums; canonical ping `FF FF 01 02 01 FB`); Dynamixel CRC vs independent impl; ODrive frames byte-exact |
| ONNX parity | same random weights via JSON-MLP and ONNX/ort: cmds agree ≤2.7×10⁻⁹ over 5 ticks; ONNX mean inference 0.185 ms (this laptop; first call 0.8 ms) |
| Features compile | `cargo check --features onnx,serial,can` ✅ on host; **aarch64-unknown-linux-gnu cross-checks**: `can` ✅ (after fixing socketcan 3.6 trait imports — first-ever compile of the transport), `onnx` ✅; `serial` cross blocked only by host `libudev-sys` pkg-config (Jetson-native build with `libudev-dev` is the real test) |
| Lint/format | `cargo clippy --all-targets` 0 warnings; `cargo fmt` applied |
| World sim pickup | expert picks blue (rolling 94 ticks, walking 106) and red in `WorldHal`; chat CLI pickup→drop round trip; `world --goal red` SUCCESS (`tests/sim_world.rs`) |
| Chat + vision | "pick up the blue object / what do you see / drop it" via piped stdin; detections list blue 1.35 m before red; live Ollama intent test (`--ignored`, tinyllama rewrote "please grab the blue thing for me" → Pickup{blue}) passes when Ollama is up |
| Imitation learning | manual primitive demo (drive, pre-grasp, grasp point, close, raise) recorded in training mode → kNN policy picks up from perturbed start (+0.15 m); expert-demo dataset (3 episodes) → learned success at 1.20/1.40/1.50 m. Two measured fixes along the way: wheel actions recorded as per-tick deltas, and plateau dedup (last-action-wins) so gripper-close holds don't outvote the lift |

Not verified anywhere yet: real servo/IMU/CAN hardware, Jetson timing
under SCHED_FIFO, trained-policy walking (no GPU training run in this
repo), Zenoh transport, camera-based vision (sim detections only).

## 10. Roadmap

- **M0 ✅ (this drop):** URDF→spec→sim loop, heuristic standing, watchdog,
  calibration, JSON/ONNX parity, mock+sim HALs, CLI.
- **M0.5 ✅:** basic 2D world simulator — rolling/walking modes, arm+gripper
  pickup, vision detections/ASCII view, chat control (rules + optional
  local LLM), training-mode imitation learning from manual demonstrations.
- **M1 Bench bring-up:** Feetech HAL read/write against a real STS3215 on
  USB-TTL; `calibrate` on hardware; IMU I2C driver; standing on bench power.
- **M2 First trained policy:** Isaac Lab/MuJoCo env from contract;
  PPO → ONNX; beats heuristic in Rust sim across randomized seeds.
- **M3 Jetson deployment:** `--features onnx,serial,can` on Orin Nano,
  SCHED_FIFO loop, TensorRT provider, latency/jitter measurement.
- **M4 Middleware:** Zenoh telemetry + gamepad command source; camera/YOLO
  sidecar process publishing detections (control loop unchanged).
- **M5 Generalize:** MJCF full import, arm/gripper joint types, torque-mode
  HAL (CAN drives), multi-robot fleet config.

## 11. Repo map

```
polybot/
  robots/            biped_duck.urdf · quadruped.urdf · wheeled.urdf · mobile_manipulator.urdf
  configs/           biped_duck.json · domain_randomization.json
  training/          README.md (pipeline spec) · make_random_policy.py · export_onnx.py
  docs/BLUEPRINT.md  (this file) · docs/JETSON.md (Orin Nano bring-up)
  scripts/jetson_setup.sh  idempotent Jetson deps+build+smoke script
  src/spec.rs        RobotSpec, obs contract v1, validation
  src/urdf.rs        URDF + MJCF-subset parsers
  src/hal.rs         Hal trait, SensorFrame/JointCommand
  src/drivers/       mock.rs · sim.rs (actuator plant+SimHal) ·
                     feetech.rs (STS/Dynamixel) · can.rs (ODrive/SocketCAN)
  src/estimator.rs   Madgwick AHRS + gravity init
  src/watchdog.rs    safety supervisor
  src/policy.rs      Policy trait: zero/heuristic/MLP-JSON
  src/onnx_policy.rs ONNX Runtime policy (feature onnx)
  src/control.rs     deterministic loop + deadline scheduler + stats
  src/calibration.rs actuator identification sweeps
  src/telemetry.rs   JSONL sink (Zenoh seam)
  src/config.rs      PlatformConfig JSON
  src/world.rs       2D world sim: rolling/walking, arm FK/IK, grasp, episode runner
  src/vision.rs      detections + ASCII camera render
  src/planner.rs     expert pickup state machine + manual primitives + go-to
  src/chat.rs        chat command parser + optional Ollama intent
  src/learn.rs       imitation dataset + kNN policy (training mode)
  src/main.rs        CLI: inspect validate spec sim calibrate run-config world chat train demo learn
  tests/platform.rs  contract, randomized robustness, CLI end-to-end
  tests/sim_world.rs world sim, chat CLI, training-mode learning
```

## 12. Key engineering hurdles (and where each is addressed)

- **Actuator identification (sim-to-real gap):** §5 calibration + per-joint
  planted models + randomization ranges tied to measured values.
- **State estimation drift:** Madgwick fusion + static gravity init;
  estimator-vs-truth agreement ≤0.05 rad in randomized sims.
- **Loop jitter:** deadline scheduler with overrun accounting; tick logic
  is allocation-light and GC-free (Rust); SCHED_FIFO on Jetson (M3).
- **Policy/contract mismatch:** dims checked at policy load; contract JSON
  is generated from the same code the runtime uses — they cannot drift.
- **Cheap-servo reality:** backlash/delay/lag are first-class plant
  parameters, and the shipped PD gains were swept *through* them — the
  naive gains that work on an ideal plant limit-cycle on the real one.
