# SPDX-License-Identifier: BSD-3-Clause
"""Polybot ``biped_duck`` robot configuration for Isaac Lab (Newton).

The articulation is expected as a USD converted from
``robots/biped_duck.urdf`` (see the package README for the convert
command). Override the path with the ``POLYBOT_BIPED_USD`` env var.
"""

import os
from pathlib import Path

from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

BIPEDDUCK_JOINT_NAMES: list[str] = [
    "hip_l",
    "knee_l",
    "ankle_l",
    "hip_r",
    "knee_r",
    "ankle_r",
]
"""Servo order = Polybot policy/action order (URDF document order)."""

# Matches scripts/tools/convert_urdf.py output layout: <out>/biped_duck/biped_duck.usda
_DEFAULT_USD = str(Path(__file__).resolve().parent / "assets" / "biped_duck" / "biped_duck.usda")
BIPEDDUCK_USD_PATH = os.environ.get("POLYBOT_BIPED_USD", _DEFAULT_USD)

BIPEDDUCK_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=BIPEDDUCK_USD_PATH,
        activate_contact_sensors=False,
        articulation_props=NewtonArticulationCfg(self_collision_enabled=False),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # foot bottom at z = pos.z -0.02(hip) -0.14(thigh) -0.14(shank) -0.015(foot centre) -0.015(half box);
        # 0.34 leaves +1 cm clearance (0.31 penetrated the floor by 2 cm and popped the robot over)
        pos=(0.0, 0.0, 0.34),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Delayed implicit PD approximates Polybot's calibrated actuator model:
        # delay_s=0.020 at 200 Hz physics ≈ 4 steps (range 2..6 sampled per
        # env by the actuator). Implicit (solver-side) PD is required for
        # stability at 200 Hz with these tiny link inertias — explicit PD
        # (DelayedPDActuatorCfg) launches the robot at spawn (measured:
        # root z +8 cm and tumble within 5 steps, diag_env.py).
        # Tighten gains from `polybot calibrate` on real hardware.
        "legs": DelayedImplicitActuatorCfg(
            joint_names_expr=BIPEDDUCK_JOINT_NAMES,
            stiffness=50.0,
            damping=3.0,
            # Reflected rotor inertia through the gearbox. Without it the
            # effective joint inertia is the bare link inertia (~4e-4), so
            # effort-limited PD torques flail the legs explosively under
            # exploratory actions (measured: mean episode length ~3 steps).
            armature=0.03,
            actuator_effort_limit=4.0,
            actuator_velocity_limit=4.0,
            min_delay=2,
            max_delay=6,
        ),
    },
)
"""biped_duck (6 servos) with delayed PD actuators, standing pose = URDF zero."""
