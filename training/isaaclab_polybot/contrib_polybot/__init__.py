# SPDX-License-Identifier: BSD-3-Clause
"""Polybot biped velocity-walking tasks for Isaac Lab (Newton backend).

Copy this package's contents into an Isaac Lab checkout at
``source/isaaclab_tasks/isaaclab_tasks/contrib/polybot/`` — the contrib
tree is auto-discovered, so no other registration edits are needed.
See ``training/isaaclab_polybot/README.md`` in the Polybot repo.
"""

import gymnasium as gym

gym.register(
    id="Polybot-Velocity-Flat-BipedDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.biped_env_cfg:PolybotBipedFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:PolybotPPORunnerCfg",
    },
)

gym.register(
    id="Polybot-Velocity-Rough-BipedDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.biped_env_cfg:PolybotBipedRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:PolybotRoughPPORunnerCfg",
    },
)
