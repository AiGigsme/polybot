# SPDX-License-Identifier: BSD-3-Clause
"""PPO runner configs for the Polybot biped tasks (adapted from MicroDuck's)."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from ..biped_env_cfg import POLYBOT_STEPS_PER_ITERATION


@configclass
class PolybotPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO for flat biped_duck walking. Exported ONNX is [1,37] -> [1,6]."""

    num_steps_per_env = POLYBOT_STEPS_PER_ITERATION
    max_iterations = 3000
    save_interval = 250
    experiment_name = "polybot_biped_flat"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        # init_std 0.4 (MicroDuck uses 1.0 with BAM motor-model actuators;
        # our PD position targets at std 1.0 flail explosively — measured)
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.4, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=0.001,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class PolybotRoughPPORunnerCfg(PolybotPPORunnerCfg):
    """Same PPO recipe, separate experiment directory for rough terrain."""

    experiment_name = "polybot_biped_rough"
