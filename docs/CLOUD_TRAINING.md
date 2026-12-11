# Renting a cloud GPU for training (first runbook)

Goal: run the official Microduck tutorial
([HF × NVIDIA](https://huggingface.co/blog/nvidia/microduck-isaac-lab-sim-to-real))
on a rented Linux + NVIDIA GPU instance, export `policy.onnx`, download
it, and **terminate the instance** so hourly billing stops.

## What to rent

- **GPU:** RTX 4090 24 GB class (or L40S 48 GB if you want headroom for
  rough-terrain at 4096 envs). Prices checked Dec 2026: RunPod RTX 4090
  ≈ $0.34/hr Community Cloud / $0.89/hr Secure Cloud; Vast.ai marketplace
  can be cheaper still but host quality varies.
  **Provider actually used for our runs: Lambda
  ([cloud.lambda.com](https://cloud.lambda.com), formerly
  cloud.lambdalabs.com) — instance type `gpu_1x_rtx6000`
  (Quadro RTX 6000, 24 GB, 14 vCPUs / 46 GiB RAM / 512 GiB SSD) at
  $0.69/hr.** That picker also lists A10 24 GB at $1.29/hr (same VRAM,
  double price), H100 at $3.79/hr, and multi-A100 cards at
  $7.96–25.52/hr (massive overkill for a first run).
  (Earlier drafts of this runbook misidentified the provider as Brev —
  the consoles look alike; Lambda's pricing page matches our instance
  specs exactly.)
- **Image/OS:** Ubuntu 22.04/24.04. Note Lambda's plain Ubuntu image
  has **no NVIDIA driver preinstalled** — see the fresh-instance
  checklist below (driver 570 install + live `modprobe`, no reboot).
- **Disk:** ≥100 GB (Isaac Lab `uv sync` env + checkpoints are chunky).
- **Budget for the first experiment:** plan 2–5 hours including setup
  and oopses → roughly **$1–5** at RunPod rates. Set a hard mental cap
  and terminate when done; storage also bills (~$0.05/GB/mo, small).

Community/spot capacity is cheapest but can be reclaimed — export
checkpoints/ONNX promptly and keep copies locally. Secure/on-demand if
you can't afford an interruption mid-run.

## Steps on the rented instance

### Fresh-instance checklist (learned the hard way, Dec 2026)

1. **Driver:** plain Ubuntu images on Lambda may have *no* NVIDIA driver
   (`nvidia-smi: command not found`, GPU visible in `lspci` as TU102).
   Fix: `sudo apt-get update && sudo apt-get install -y nvidia-driver-570 linux-headers-$(uname -r)`,
   then `sudo modprobe nvidia nvidia_uvm nvidia_modeset` — **no reboot
   needed** (verified: driver 580.196.07, CUDA 13.0, loads live).
   Isaac-Sim launchable images come with this preinstalled.
2. **EULA:** only needed if `isaacsim` was pip-installed into the env
   (Kit launcher): prefix commands with `OMNI_KIT_ACCEPT_EULA=YES`.
   Kit-less Newton training needs neither Isaac Sim nor the EULA.
3. **Polybot tasks:** `git clone` the public Polybot repo, copy
   `training/isaaclab_polybot/contrib_polybot/` into
   `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/polybot/`
   (converted USD assets are committed in the repo — no conversion
   step needed), verify with `uv run isaaclab list_envs --keyword Polybot`.
4. **Monitoring:** training runs detached (`setsid nohup … > log 2>&1 &`);
   check `grep "Learning iteration" log | tail -1`, `Mean reward`,
   `fell_over`, and for rough also `Curriculum/terrain_levels`.
   **Do not stop/restart mid-run if avoidable:** checkpoints do not
   preserve terrain curriculum levels (restart = mass-demote to level 0,
   ~1,000 iterations to re-climb). Export at a checkpoint, then stop.

```bash
# 1. Toolchain (per the official tutorial)
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
git clone --branch main https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && uv sync

# 2. Confirm the Microduck tasks exist
uv run isaaclab list_envs --keyword MicroDuck --show_presets

# 3. Train (start FLAT — cheapest/fastest sanity run)
uv run isaaclab train \
  --rl_library rsl_rl \
  --task IsaacContrib-Velocity-Flat-MicroDuck \
  --num_envs 4096 \
  presets=backlash
# If VRAM OOMs on a 24 GB card, retry with --num_envs 2048 (slower learning per hour, same result eventually).
# Rough-terrain variant: --task IsaacContrib-Velocity-Rough-MicroDuck

# 4. Evaluate + auto-export ONNX (RSL-RL playback writes exported/policy.onnx)
uv run isaaclab play \
  --rl_library rsl_rl \
  --task IsaacContrib-Velocity-Flat-MicroDuck \
  --checkpoint latest --num_envs 16 --viz newton_gl \
  presets=backlash
ls -lh exported/
```

## Get the artifacts home, then STOP the instance

```bash
# from your Mac/laptop:
scp <instance>:~/IsaacLab/exported/policy.onnx ~/polybot-policy.onnx
scp <instance>:~/IsaacLab/logs/... ./training-logs/   # optional, for debugging
```

Then **terminate/delete the pod** in the provider console (stopping may
still bill storage; deleting ends compute billing). Verify in the
console that it's gone — an idle instance left running is the classic
way a $2 experiment becomes $200.

## What the exported policy is (and isn't)

`policy.onnx` from the tutorial takes Microduck's 61 observations →
14 joint targets. It runs on a **Microduck robot** (or in Microduck
Arena on Hugging Face). It does **not** plug into Polybot's robots
directly — different body, different observation layout (our contract:
`polybot spec robots/biped_duck.urdf` → 37→6). The point of this first
run is proving the pipeline end-to-end; Polybot's own task (M2) reuses
the same stack with our contract, actuator models, and DR ranges —
see `training/README.md`.

## After the run

1. Sanity-check the ONNX: Polybot's runtime loads ONNX via
   `--features onnx` (`policy.act` path) — dims will mismatch our
   robots, which is expected; the check is that `ort` loads/serves it.
2. Note wall-clock training time + steps/s on the rented GPU — that
   calibrates how big a Polybot training run to budget for.
3. Record the outcome in `tools/results.tsv`-style notes (provider,
   GPU, hours, cost) before renting again.
