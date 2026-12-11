#!/usr/bin/env python3
"""Diagnose spawn stability: create the env, hold zero actions, print root pose.

Run from the Isaac Lab repo root (after installing the task package):
    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python diag_env.py [--num-envs 8] [--steps 30]
"""

import argparse
import contextlib

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config


def _t(x):
    t = getattr(x, "torch", x)
    return t if isinstance(t, torch.Tensor) else torch.as_tensor(t)


def main() -> int:
    # NOTE: add_launcher_args' parser handling in Isaac Lab 3.0 rejects
    # sibling custom flags, so task/num_envs/steps come from env vars:
    #   DIAG_TASK / DIAG_NUM_ENVS / DIAG_STEPS
    import os

    task = os.environ.get("DIAG_TASK", "Polybot-Velocity-Flat-BipedDuck")
    num_envs = int(os.environ.get("DIAG_NUM_ENVS", "8"))
    steps = int(os.environ.get("DIAG_STEPS", "30"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=task)
    add_launcher_args(ap)
    args = ap.parse_args()
    args.task = task

    env_cfg, _agent_cfg = resolve_task_config(task, "")
    env_cfg.scene.num_envs = num_envs

    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(lambda: env.close())
        obs, _ = env.reset()
        robot = env.unwrapped.scene["robot"]
        print("policy obs shape:", tuple(obs["policy"].shape))
        for step in range(steps + 1):
            if step % 5 == 0:
                pos = _t(robot.data.root_pos_w)[0]
                quat = _t(robot.data.root_quat_w)[0]
                grav = _t(robot.data.projected_gravity_b)[0]
                jpos = _t(robot.data.joint_pos)[0]
                print(
                    f"step {step:3d} root_pos={pos.tolist()} quat(wxyz)={[round(v,3) for v in quat.tolist()]} "
                    f"proj_grav={[round(v,3) for v in grav.tolist()]} joint0={jpos[0]:.3f}"
                )
            if step < steps:
                obs, _r, terminated, truncated, _info = env.step(torch.zeros(env.action_space.shape))
                if bool(terminated.any()):
                    print(f"step {step}: terminated (fell) for {int(terminated.sum())} envs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
