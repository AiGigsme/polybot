# Polybot's own Isaac Lab tasks (`biped_duck`)

GPU training tasks for Polybot's biped robot, structured after NVIDIA's
Microduck tasks (`isaaclab_tasks.contrib.microduck`) but emitting
**Polybot contract v1**: observations 37 dims
(`[q | qd | q_norm | accel | gyro | quat_wxyz | prev_action | cmd]`),
actions 6 absolute joint-position targets. A policy trained here exports
to ONNX `[1,37] → [1,6]` and loads directly into Polybot's Rust runtime:

```bash
polybot sim --robot robots/biped_duck.urdf --policy onnx:<exported>/policy.onnx
# (build Polybot with --features onnx; check dims with `polybot spec robots/biped_duck.urdf`)
```

## Install into an Isaac Lab checkout

```bash
# from this repo:
cp -r training/isaaclab_polybot/contrib_polybot/* \
  <IsaacLab>/source/isaaclab_tasks/isaaclab_tasks/contrib/polybot/
mkdir -p <IsaacLab>/source/isaaclab_tasks/isaaclab_tasks/contrib/polybot/assets
```

## Convert the robot URDF → USD (once)

```bash
cd <IsaacLab>
uv run python scripts/tools/convert_urdf.py \
  source/isaaclab_tasks/isaaclab_tasks/contrib/polybot/robots/biped_duck.urdf \
  source/isaaclab_tasks/isaaclab_tasks/contrib/polybot/assets/
# the importer writes assets/biped_duck/biped_duck.usda (or similar);
# point the task at it:
export POLYBOT_BIPED_USD=$PWD/source/isaaclab_tasks/isaaclab_tasks/contrib/polybot/assets/biped_duck/biped_duck.usda
```

Note: the URDF importer comes from Isaac Sim
(`standalone_importers_available`). In a kit-less Newton-only install it
is absent — either convert on a machine with Isaac Sim installed and
share the resulting `.usd(a)` (+ payloads), or on the GPU box run
`uv pip install "isaacsim[all]"` once and prefix conversions with
`OMNI_KIT_ACCEPT_EULA=YES` (run the converter via `.venv/bin/python`,
not `uv run`, so the extra packages aren't synced away). Also: keep the
URDF comment text free of `--` (invalid inside XML comments for strict
parsers) — fixed in `robots/biped_duck.urdf`.

## Verify registration + smoke test

```bash
uv run isaaclab list_envs --keyword Polybot
# expect both Polybot-Velocity-Flat/Rough-BipedDuck tasks listed

# tiny-train smoke (creates envs, steps, learns 3 iterations; ~2-3 min):
uv run python /path/to/polybot/training/isaaclab_polybot/tools/smoke_env.py
# expect: actor Linear(in_features=37 ... out_features=6), Learning iteration lines, SMOKE OK
```

Validated 2026-12-11 on a Brev RTX 6000 instance (Isaac Lab main,
Newton/MJWarp): registration, URDF→USD conversion, and 3-iteration
train smokes for **both** flat and rough tasks (rough terrain
curriculum active). Fixes applied during validation: DelayedPD field
names (`actuator_effort_limit`), `terrain_levels_vel` import location,
and Newton `ProxyArray` → `.torch` conversion in custom observations.

## Train

```bash
# flat (start here)
uv run isaaclab train --rl_library rsl_rl \
  --task Polybot-Velocity-Flat-BipedDuck --num_envs 4096

# rough terrain (curriculum terrain levels, builtin terrain_levels_vel)
uv run isaaclab train --rl_library rsl_rl \
  --task Polybot-Velocity-Rough-BipedDuck --num_envs 4096
# resume later: add --checkpoint <path-to-model_N.pt>
# (note: terrain curriculum levels are NOT stored in checkpoints —
#  resumed runs re-climb from level 0; long continuous runs preferred)
```

## Export + validate (acceptance gate)

```bash
uv run isaaclab play --rl_library rsl_rl \
  --task Polybot-Velocity-Flat-BipedDuck --checkpoint latest \
  --num_envs 16 --viz newton_gl
# → logs/rsl_rl/polybot_biped_flat/<run>/exported/policy.onnx  ([1,37]->[1,6])
```

Then the Polybot-side gate (from the Polybot repo):

```bash
polybot spec robots/biped_duck.urdf | grep -E "obs_dim|act_dim"   # must be 37 / 6
polybot sim --robot robots/biped_duck.urdf --policy onnx:<path-to-policy.onnx> --steps 500
```

The learned policy should beat the heuristic controller's final-pitch
error in the Rust simulator across randomized seeds before it is trusted
on hardware (see `training/README.md`).

## Deliberate v1 simplifications vs. the MicroDuck recipe

- **Actuators:** `DelayedPDActuatorCfg` (2–6 physics-step delay ≈ Polybot's
  calibrated 20 ms delay class) instead of BAM servo models + backlash USD
  variant. Upgrade path: fit BAM parameters from `polybot calibrate`
  sweeps of the real servos (see Microduck's `BamActuatorCfg` usage).
- **Rewards:** velocity tracking + upright + regularization only; no
  foot air-time/clearance/contact rewards (needs contact sensors + foot
  body names from the converted USD — add once the USD layout is known).
- **No symmetry augmentation** (Microduck has `*_symmetry` runners) and no
  head joints (biped_duck has none).
- **DR:** friction/mass/CoM/push randomization mirroring
  `configs/domain_randomization.json`; widen from hardware calibration.

Status: scaffold mirroring the installed Isaac Lab 3.0 Microduck task
APIs; registration + USD conversion + tiny-train smokes (flat AND rough)
validated on a Brev RTX 6000 instance 2026-12-11. Full training run
(4096 envs, export, Polybot-side gate) is the next step on a rented GPU
(`docs/CLOUD_TRAINING.md`).
