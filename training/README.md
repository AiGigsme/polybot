# Training pipeline (Layer 2) — spec & scripts

The robot learns on a desktop GPU, not on the Jetson. This directory defines
the exact interface that training must satisfy so the resulting policy drops
into the Rust runtime unchanged, plus two stdlib-friendly scripts to exercise
the export path today.

## The contract

```bash
cd polybot/
cargo run --release -- spec robots/biped_duck.urdf --out spec.json
```

`spec.json` (generated from the same code the runtime uses) contains:
joint order/names/limits/neutral, `obs_dim`/`act_dim`, the observation
block layout, and a field name per observation index. **Training must
produce observations in exactly this layout** (contract v1, see
`docs/BLUEPRINT.md` §3): `[q | qd | q_norm | accel | gyro | quat_wxyz |
prev_action | cmd_vx,vy,yaw]`.

- Quaternions: **wxyz, body→world, world z up**.
- Recommended: run the *same* Madgwick estimator in the training loop
  (port of `src/estimator.rs`, incl. gravity init on the first frame) so
  the policy sees estimator noise/lag in training, not simulator truth.
- Actions: deviations from neutral × `output_scale` (recommend 0.5 rad),
  clipped to URDF limits in the env; the Rust watchdog re-clamps anyway.

## The official Microduck workflow (Isaac Lab 3.0 + Newton)

The workflow Jensen Huang's Microduck demo used is public, step by step:

- **Tutorial (start here):** [Train in Simulation, Deploy on a Real
  Robot: Microduck with Isaac Lab 3.0](https://huggingface.co/blog/nvidia/microduck-isaac-lab-sim-to-real)
  (Hugging Face × NVIDIA, Oct 2026) — install, train, export ONNX, deploy.
- **NVIDIA blog:** [Using AI Agents to Teach Robots Like Microduck to Walk
  in Simulation](https://developer.nvidia.com/blog/using-ai-agents-to-teach-robots-like-microduck-to-walk-in-simulation)
  — the full agent-assisted pipeline (scene assembly in Isaac Sim,
  training in Isaac Lab, physics in Newton).
- **Code:** [IsaacLab](https://github.com/isaac-sim/IsaacLab) (BSD-3;
  `isaaclab_mimic` Apache-2.0) · [Newton](https://github.com/newton-physics/newton)
  (Apache-2.0, Linux Foundation — Disney Research / Google DeepMind /
  NVIDIA) · [Isaac Sim license FAQ](https://docs.isaacsim.omniverse.nvidia.com/latest/common/license-faq.html).

What the tutorial does, in brief: on a **Linux workstation with a
supported NVIDIA GPU**, `git clone` Isaac Lab, `uv sync`, then train the
ready-made Microduck tasks (`IsaacContrib-Velocity-Flat-MicroDuck` /
`-Rough-MicroDuck`, 61 obs → 14 joint targets, 4096 parallel envs,
`presets=backlash`): Newton/MJWarp physics with BAM actuator models
(servos modelled with firmware limits, friction, delay, backlash) plus
domain randomization over mass/CoM, friction, joint inertia, encoder
offsets, battery voltage/sag, command latency, terrain, pushes, and
per-joint backlash. RSL-RL playback auto-exports `policy.onnx`;
Microduck's onboard runtime loads it directly (Microduck Arena on HF
compares/submits policies).

Licence nuance for Isaac Sim specifically: the **source is Apache-2.0**
(since 5.0), but running it needs the Omniverse Kit SDK + NVIDIA assets
under separate NVIDIA terms (free to use; redistribution/services can
trigger an AI Enterprise licence). The **kit-less Newton path in Isaac
Lab 3.0 does not need Isaac Sim at all** — that's the fully-open route
and the one Polybot's M2 should target.

How this maps to Polybot: Microduck's env is for *that* robot
(61→14). Polybot robots need their own Isaac Lab task generated from
our contract (`polybot spec` above) — same stack, same actuator/backlash
modelling ideas (our `ActuatorModel{delay,tau,backlash,gain}` ⇄ BAM +
backlash preset + the DR list above). Training needs a CUDA GPU
workstation/cloud (thousands of parallel envs; the tutorial's headline
1.25M steps/s is a 16-GPU setup) — **the Jetson is the deployment
target** (ONNX inference, which Polybot already runs), not the training
rig, and a Mac without CUDA can't run Isaac Lab. Don't own a GPU box?
Rent one by the hour — see [`docs/CLOUD_TRAINING.md`](../docs/CLOUD_TRAINING.md)
for instance sizing, current prices, and the train→export→terminate runbook.

## Env sketch (Isaac Lab / MuJoCo)

- Robot model: the same URDF (MJCF conversion is MuJoCo-native; for Isaac
  use the URDF directly). Joint names/order must match `spec.json`.
- Stepping: physics ≥200 Hz substeps, control/policy at 50 Hz
  (`--rate 50`; 100 Hz supported by the runtime, verify actuator budget first).
- Actuation: per-joint delay + first-order lag + backlash, using the
  calibrated `ActuatorModel` for *your* servos (`polybot calibrate` →
  JSON). Defaults until calibrated: delay 0.020 s, tau 0.060 s,
  backlash 0.010 rad, gain 1.0.
- Episode: initial tilt ±0.05 rad (domain-randomized), terminate on
  tilt > 1.0 rad (mirrors the runtime watchdog default) or timeout.
- Reward (starting point): upright pitch/roll penalty, height, forward
  velocity tracking vs `cmd`, action-rate penalty, joint-limit penalty,
  survival bonus. Tune against the heuristic controller's behaviour —
  it is the baseline to beat.

## Domain randomization

Ranges live in `configs/domain_randomization.json` and in Rust as
`DomainRandomization` (keep them in sync):

| parameter | range | notes |
|---|---|---|
| gravity scale | 0.95–1.05 | |
| actuator gain | 0.85–1.15 | per joint |
| delay | 0.010–0.040 s | per joint |
| tau | 0.040–0.090 s | per joint |
| backlash | 0.002–0.020 rad | per joint |
| initial tilt | ±0.05 rad | |

After calibrating real hardware, *replace* the actuator ranges with
measured mean ± spread (and keep ±20% margin). Friction/mass/battery
variation belong in the simulator's own randomization on top of this table.

## Algorithm & export

PPO (stable-baselines3 / Isaac Lab RSL-RL) with a 2-hidden-layer MLP
(e.g. 256-256 tanh or ELU) is the standard starting point — the architecture
doesn't matter, the contract does. Export **both**:

1. **ONNX** — batched `[1, obs_dim] → [1, act_dim]`, output =
   `output_scale × net(obs)` (Rust adds neutral). This is the Jetson artifact.
2. **JSON mirror** — `{"obs_dim","act_dim","output_scale","layers":[…]}`
   with per-layer `weights` [out][in], `bias`, `activation`
   (`tanh`/`linear`). This is the laptop/CI artifact (pure-Rust `MlpPolicy`).

`export_onnx.py` converts JSON→ONNX (needs `pip install onnx numpy`) and
was used to prove the two paths agree to <3×10⁻⁹ on identical weights.
If your trainer exports ONNX directly, still emit the JSON mirror from the
same weights for CI testing.

## Scripts here

```bash
# loadable untrained policies (stdlib only):
python3 make_random_policy.py --obs-dim 37 --act-dim 6 --mode zero   --out zero.json
python3 make_random_policy.py --obs-dim 37 --act-dim 6 --mode random --hidden 64 --seed 7 --out random.json

# run them (laptop path, no features needed):
cargo run --release -- sim --robot robots/biped_duck.urdf --policy mlp:zero.json
cargo run --release -- sim --robot robots/biped_duck.urdf --policy mlp:random.json

# ONNX path (Jetson artifact):
python3 export_onnx.py random.json random.onnx
cargo run --release --features onnx -- sim --robot robots/biped_duck.urdf --policy onnx:random.onnx
```

Expect untrained policies to fall and trip the watchdog (exit 3) — that is
the safety system working, and the negative control for training progress.

## Acceptance gates before hardware

1. Policy stands ≥10 s in the **Rust** simulator (`SimHal`) across ≥10
   domain-randomized seeds (`--randomized`), beating the heuristic's
   final-pitch error.
2. Bench: robot powered from a current-limited supply, watchdog tilt
   limit tightened (e.g. 0.6 rad), operator hand on e-stop.
3. Floor standing, then locomotion commands (`cmd_vx` …).

## In-simulator imitation learning (no GPU needed)

Before the GPU pipeline, the basic world simulator supports
demonstration-based learning directly in Rust:

```bash
# you drive, it records every tick, then "learn" replays your movement:
polybot train
#   move forward / move forward / pre-grasp / grasp point
#   close gripper / raise arm / learn

# or record the expert planner as demonstrations and replay learned:
polybot demo --episodes 3 --out dataset.json
polybot learn --dataset dataset.json --object-x 1.50
```

Recordings are plain JSON (`features` = vision extras + arm joints,
`actions` = joint targets with wheel dims as per-tick deltas). The
learner is a kNN policy (nearest neighbour replay, with
consecutive-feature plateaus collapsed last-action-wins — both choices
were forced by measured failures: absolute wheel targets and
hold-plateau outvoting). Verified: a single manual demonstration and
3-episode expert datasets both replay to successful pickups from
perturbed starts (±0.15 m). Treat this as the on-ramp, not the
destination: demos recorded here can seed the PPO pipeline above, and
the action/feature format maps onto the MLP contract.
