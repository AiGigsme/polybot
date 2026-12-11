# SPDX-License-Identifier: BSD-3-Clause
"""Observations implementing Polybot contract v1 for ``biped_duck``.

Contract (37 dims, order matters — see Polybot ``src/spec.rs``):
``[q(6) | qd(6) | q_norm(6) | accel(3) | gyro(3) | quat_wxyz(4) |
prev_action(6) | cmd_vx,vy,yaw(3)]``

``q`` is the *absolute* joint position (URDF-zero encoder convention) and
actions are absolute position targets (the env cfg uses
``use_default_offset=False``), so a policy exported from here loads into
Polybot's runtime unchanged (`polybot sim --policy onnx:<file>`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_rotate_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# URDF limits for biped_duck in JOINT order (hip, knee, ankle) x2.
_JOINT_LOWER = (-1.2, -2.2, -0.8, -1.2, -2.2, -0.8)
_JOINT_UPPER = (1.2, 0.2, 0.8, 1.2, 0.2, 0.8)


def _asset(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg):
    return env.scene[asset_cfg.name]


def _t(x) -> torch.Tensor:
    """Newton ProxyArray -> torch.Tensor (observation manager requires Tensor)."""
    t = getattr(x, "torch", x)
    return t if isinstance(t, torch.Tensor) else torch.as_tensor(t)


def joint_pos_abs(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Absolute joint positions [rad] (contract ``q`` block)."""
    asset = _asset(env, asset_cfg)
    return _t(asset.data.joint_pos)[:, asset_cfg.joint_ids]


def joint_pos_norm(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(q - mid) / range`` per joint (contract ``q_norm`` block, -0.5..0.5 at limits)."""
    asset = _asset(env, asset_cfg)
    q = _t(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    lower = torch.tensor(_JOINT_LOWER, device=q.device, dtype=q.dtype)
    upper = torch.tensor(_JOINT_UPPER, device=q.device, dtype=q.dtype)
    # joint_ids may be a slice/list in servo order; limits above are in the
    # same servo order as JOINT_NAMES in robot_cfg (document order).
    if isinstance(asset_cfg.joint_ids, (list, tuple)) and len(asset_cfg.joint_ids) != q.shape[1]:
        lower, upper = lower[: q.shape[1]], upper[: q.shape[1]]
    return (q - 0.5 * (lower + upper)) / (upper - lower)


def base_accel_body(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Body-frame linear acceleration [m/s^2] (contract ``accel`` block).

    Finite difference of world-frame root velocity, rotated into the body
    frame. Gravity is *not* removed here beyond what the finite difference
    of velocity contains (matching an IMU-mounted accelerometer up to the
    usual specific-force sign convention: stationary reads ~[0,0,+g] when
    level only if gravity is added back — we add it so the channel matches
    Polybot's documented IMU convention).
    """
    asset = _asset(env, asset_cfg)
    lin_vel_w = _t(asset.data.root_lin_vel_w)
    quat = _t(asset.data.root_quat_w)
    prev = getattr(env, "_polybot_prev_lin_vel", None)
    if prev is None or prev.shape != lin_vel_w.shape:
        env._polybot_prev_lin_vel = lin_vel_w.clone()
        return torch.zeros_like(lin_vel_w)
    acc_w = (lin_vel_w - prev) / env.step_dt
    env._polybot_prev_lin_vel = lin_vel_w.clone()
    acc_b = quat_rotate_inverse(quat, acc_w)
    gravity_b = quat_rotate_inverse(
        quat, torch.tensor([0.0, 0.0, 9.81], device=acc_w.device, dtype=acc_w.dtype)
    )
    return acc_b + gravity_b


def root_quat_wxyz(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root orientation quaternion, wxyz, body->world (contract ``quat`` block)."""
    asset = _asset(env, asset_cfg)
    return _t(asset.data.root_quat_w)
