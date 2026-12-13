# Polybot

A standalone, hardware-agnostic robotics platform in Rust, inspired by the
Open Duck Mini / Microduck workflow: describe a robot in URDF, train a
policy in simulation (Isaac Lab / MuJoCo on a GPU), then run it at a strict
fixed rate in Rust — on a Jetson Orin Nano 8GB, a laptop, or CI — driving
smart servos (Feetech STS3215), brushless CAN drives, or a simulator through
one driver trait. A safety watchdog sits between every policy and every
motor.

📐 **Full design: [docs/BLUEPRINT.md](docs/BLUEPRINT.md)** — five layers,
the training↔runtime contract, hardware BOM, safety case, roadmap, and the
verification evidence behind every claim. Training spec:
[training/README.md](training/README.md).

**Repository:** [github.com/AiGigsme/polybot](https://github.com/AiGigsme/polybot) (public) · **Wiki:** [github.com/AiGigsme/polybot/wiki](https://github.com/AiGigsme/polybot/wiki). On the Jetson: `git clone https://github.com/AiGigsme/polybot.git` — no credentials needed (see [docs/JETSON.md](docs/JETSON.md)).

## Quickstart (no hardware needed)

All commands below run **inside this directory** (`~/polybot`, a standalone
project — the binary is `./target/release/polybot` relative to this folder).

```bash
cd ~/polybot
cargo build --release

# 1. The body blueprint -> policy dimensions are derived automatically
./target/release/polybot inspect robots/biped_duck.urdf
#    joints=6  obs_dim=37  act_dim=6   (quadruped: 8/45, wheeled: 2/21)

# 2. Stand up in simulation with the classical balance controller
./target/release/polybot sim --robot robots/biped_duck.urdf --policy heuristic --steps 500
#    ticks=500 survived=true final_pitch=-0.0094rad ... result: STANDING

# 3. The negative control: no control -> falls, watchdog trips (exit 3)
./target/release/polybot sim --robot robots/biped_duck.urdf --policy zero
#    TRIPPED: tilt 1.074 rad exceeds limit 1.000

# 4. Robustness: randomized actuator delay/lag/backlash/gain per joint
./target/release/polybot sim --robot robots/biped_duck.urdf --policy heuristic --seed 3 --randomized

# 5. Identify a servo's real dynamics (simulated here; same code on hardware)
./target/release/polybot calibrate --robot robots/biped_duck.urdf --joint ankle_l
#    {"delay_s": 0.021, "tau_s": 0.061, "backlash_rad": 0.005, "gain": 0.99, ...}

# 6. Export the contract training must match, and record a flight trace
./target/release/polybot spec robots/biped_duck.urdf --out spec.json
./target/release/polybot sim --robot robots/biped_duck.urdf --policy heuristic --dump trace.jsonl
```

## Run a trained policy

```bash
# pure-Rust MLP weights (laptop/CI, zero native deps):
python3 training/make_random_policy.py --obs-dim 37 --act-dim 6 --mode random --out policy.json
./target/release/polybot sim --robot robots/biped_duck.urdf --policy mlp:policy.json

# ONNX (the Jetson artifact; JSON and ONNX paths agree to <3e-9):
python3 training/export_onnx.py policy.json policy.onnx
cargo run --release --features onnx -- sim --robot robots/biped_duck.urdf --policy onnx:policy.onnx
```

## World simulator, chat control & training mode

A basic 2D simulator of standard robot basics: a mobile base with
**rolling** and **walking** mobility modes, a 2-link arm with gripper that
grabs and lifts coloured blocks, simple **vision** (detections + an ASCII
camera view), **chat control**, and a **training mode** where you drive it
by hand and it learns your movements (imitation learning).

```bash
# one-shot expert pickup with a live ASCII view:
./target/release/polybot world --mode rolling --goal blue --show
./target/release/polybot world --mode walking --goal red

# chat with it (type commands; Ctrl-D exits):
./target/release/polybot chat --mode rolling
#   > pick up the blue object
#   > what do you see?
#   > switch to walking mode
#   > drop it
# optional local-AI intent (--chat-mode auto|llm, needs Ollama):
./target/release/polybot chat --chat-mode auto --model tinyllama

# training mode: move it yourself, then say "learn":
./target/release/polybot train
#   move forward
#   move forward
#   pre-grasp
#   grasp point
#   close gripper
#   raise arm
#   learn          <- replays your movement from a perturbed start

# or record expert demos and replay them learned:
./target/release/polybot demo --episodes 3 --out dataset.json
./target/release/polybot learn --dataset dataset.json --object-x 1.50
```

## Jetson / hardware build

```bash
cargo build --release --features onnx,serial   # Jetson Orin Nano + Feetech servos
cargo build --release --features onnx,serial,can  # + SocketCAN brushless drives (Linux)
```

Default build needs only `serde`/`serde_json`/`quick-xml` and runs anywhere.

## Tests

```bash
cargo test            # 72 tests: URDF/MJCF parsing, contract, Madgwick,
                      # watchdog trips, protocol bytes, calibration recovery,
                      # randomized-seed robustness, CLI end-to-end, world sim
                      # pickup (rolling/walking), chat CLI, training-mode learning
cargo clippy --all-targets   # clean
```

## Status (honest summary)

✅ Implemented & tested: URDF(+MJCF subset)→auto-config, observation
contract, Madgwick estimator with gravity init, safety watchdog, fixed-rate
control loop, heuristic/zero/MLP policies, ONNX Runtime policy (feature),
Feetech/Dynamixel & ODrive-CAN wire encoders, actuator calibration, JSONL
telemetry, mock + simulator HALs, CLI — plus the basic 2D world simulator
(rolling/walking modes, arm+gripper pickup, vision detections/ASCII view,
chat control with optional local-LLM intent, training-mode imitation
learning from manual demonstrations).

🛠️ Compiles, needs a hardware bench: Feetech serial transport
(`--features serial`), SocketCAN transport (`--features can`, Linux-only —
not compilable on macOS).

⏳ External/deferred by design: PPO training itself (GPU rig; interface +
scripts provided), Zenoh middleware (seam = `TelemetrySink` trait), I2C IMU
driver, SCHED_FIFO Jetson timing validation.

The bundled simulators are deliberately basic: a first-order-actuator +
planar-pitch plant for the locomotion loop, and a 2D side-view world
(rolling = smooth drive, walking = stepped gait profile over the same
base) for arm/vision/chat tasks — neither is a rigid-body physics engine.
Real walking physics belongs to MuJoCo/Isaac Lab in training (Layer 2);
the learned-in-simulation policy here is nearest-neighbour imitation,
with the MLP/PPO path as the upgrade.

## Layout

```
robots/     biped_duck.urdf · quadruped.urdf · wheeled.urdf · mobile_manipulator.urdf
configs/    biped_duck.json · domain_randomization.json
training/   README.md · make_random_policy.py · export_onnx.py
docs/       BLUEPRINT.md
src/        spec urdf hal drivers/{mock,sim,feetech,can} estimator
            watchdog policy onnx_policy control calibration telemetry config
            world vision planner chat learn main
tests/      platform.rs (contract + robustness + CLI) · sim_world.rs (world/chat/train)
```
