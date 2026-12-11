#!/usr/bin/env python3
"""Smoke-test the Polybot Isaac Lab tasks via a tiny 3-iteration train run.

Direct gym.make() does not handle Isaac Lab's cfg-entry-point kwargs, so
the reliable smoke is the real training entry point with tiny overrides:

    uv run python training/isaaclab_polybot/tools/smoke_env.py [--task ...]

(run from the Isaac Lab repo root, after installing the task package —
see ../README.md). Asserts the actor is 37->6 (Polybot contract v1) and
that learning iterations ran. Exits non-zero on any failure.
"""

import argparse
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Polybot-Velocity-Flat-BipedDuck")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--max-iterations", type=int, default=3)
    args = ap.parse_args()

    cmd = [
        "uv", "run", "isaaclab", "train",
        "--rl_library", "rsl_rl",
        "--task", args.task,
        "--num_envs", str(args.num_envs),
        "--max_iterations", str(args.max_iterations),
    ]
    print("running:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = proc.stdout + proc.stderr
    ok_dims = "in_features=37" in log and "out_features=6" in log
    ok_iters = "Learning iteration" in log
    print(f"rc={proc.returncode} actor_37_to_6={ok_dims} iterations_ran={ok_iters}")
    if proc.returncode != 0 or not ok_dims or not ok_iters:
        print(log[-3000:])
        return 1
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
