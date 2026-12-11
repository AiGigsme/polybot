# SPDX-License-Identifier: BSD-3-Clause
"""Polybot ``biped_duck`` velocity-walking tasks (flat + rough), Newton backend.

Adapted in structure from the MicroDuck tasks
(``isaaclab_tasks.contrib.microduck``) but emitting **Polybot contract v1**
observations (37 dims) and absolute joint-position actions (6 dims), so
exported ONNX policies load directly into Polybot's Rust runtime
(``polybot sim --robot robots/biped_duck.urdf --policy onnx:<file>``).

Deliberately simpler than the MicroDuck recipe in v1: no head joints, no
contact-sensor rewards, no symmetry augmentation, no backlash USD variant
(delayed-PD actuator delay + domain randomization cover the first-order
sim-to-real effects; see the package README for upgrade paths).
"""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg

import isaaclab.terrains as terrain_gen
from isaaclab_tasks.core.velocity.mdp.curriculums import terrain_levels_vel

from .mdp import observations as poly_obs
from .robot_cfg import BIPEDDUCK_CFG, BIPEDDUCK_JOINT_NAMES

POLYBOT_STEPS_PER_ITERATION = 24

_SERVO_JOINT_CFG = SceneEntityCfg("robot", joint_names=BIPEDDUCK_JOINT_NAMES, preserve_order=True)
_TRUNK_BODY_CFG = SceneEntityCfg("robot", body_names=["base_link"])
_FOOT_BODY_CFG = SceneEntityCfg("robot", body_names=["foot_l", "foot_r"], preserve_order=True)


@configclass
class PolybotSceneCfg(InteractiveSceneCfg):
    """Scene with the biped_duck robot on a ground plane."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
        debug_vis=False,
    )
    robot = BIPEDDUCK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9))
    )


@configclass
class CommandsCfg:
    """Velocity command specifications."""

    base_velocity = base_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 8.0),
        rel_standing_envs=0.1,
        ranges=base_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.4, 0.4), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class ActionsCfg:
    """Absolute joint-position targets (Polybot action convention)."""

    joint_pos = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=BIPEDDUCK_JOINT_NAMES,
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


@configclass
class ObservationsCfg:
    """Observations. Policy group = Polybot contract v1 (37 dims)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Deploy contract: [q | qd | q_norm | accel | gyro | quat_wxyz | prev_action | cmd]."""

        joint_pos = ObsTerm(
            func=poly_obs.joint_pos_abs,
            params={"asset_cfg": _SERVO_JOINT_CFG},
            noise=Unoise(n_min=-0.001, n_max=0.001),
        )
        joint_vel = ObsTerm(
            func=base_mdp.joint_vel,
            params={"asset_cfg": _SERVO_JOINT_CFG},
            noise=Unoise(n_min=-0.25, n_max=0.25),
        )
        joint_pos_norm = ObsTerm(func=poly_obs.joint_pos_norm, params={"asset_cfg": _SERVO_JOINT_CFG})
        accel = ObsTerm(func=poly_obs.base_accel_body, noise=Unoise(n_min=-0.05, n_max=0.05))
        gyro = ObsTerm(func=base_mdp.base_ang_vel)
        quat = ObsTerm(func=poly_obs.root_quat_wxyz)
        actions = ObsTerm(func=base_mdp.last_action)
        velocity_commands = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "base_velocity"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged observations for the value function."""

        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel, params={"asset_cfg": _SERVO_JOINT_CFG})
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, params={"asset_cfg": _SERVO_JOINT_CFG})
        actions = ObsTerm(func=base_mdp.last_action)
        velocity_commands = ObsTerm(func=base_mdp.generated_commands, params={"command_name": "base_velocity"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    """Domain randomization + resets (ranges mirror Polybot configs/domain_randomization.json)."""

    foot_friction = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": _FOOT_BODY_CFG,
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.7, 1.3),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    mass_scaling = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": _TRUNK_BODY_CFG,
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    randomize_com = EventTerm(
        func=base_mdp.randomize_rigid_body_com,
        mode="reset",
        params={"asset_cfg": _TRUNK_BODY_CFG, "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)}},
    )
    reset_base = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.005, 0.005), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )
    reset_robot_joints = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
    )
    push_robot = EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 6.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )


@configclass
class RewardsCfg:
    """Velocity-tracking locomotion rewards (v1 set; foot/contact rewards deferred)."""

    track_lin_vel = RewTerm(
        func=base_mdp.track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel = RewTerm(
        func=base_mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )
    upright = RewTerm(func=base_mdp.flat_orientation_l2, weight=-1.0)
    joint_deviation = RewTerm(
        func=base_mdp.joint_deviation_l1, weight=-0.05, params={"asset_cfg": _SERVO_JOINT_CFG}
    )
    joint_vel = RewTerm(func=base_mdp.joint_vel_l2, weight=-0.001, params={"asset_cfg": _SERVO_JOINT_CFG})
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.05)
    joint_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": _SERVO_JOINT_CFG})


@configclass
class TerminationsCfg:
    """Episode terminations."""

    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    fell_over = DoneTerm(func=base_mdp.bad_orientation, params={"limit_angle": 1.22})  # ~70 deg


def _newton_sim_cfg() -> SimulationCfg:
    """Newton/MJWarp sim config (solver values mirror the MicroDuck recipe)."""
    return SimulationCfg(
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=96,
                nconmax=16,
                iterations=100,
                ls_iterations=50,
                cone="pyramidal",
                impratio=1.0,
                integrator="implicitfast",
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2500000),
            default_shape_cfg=NewtonShapeCfg(margin=0.0),
            num_substeps=1,
        )
    )


@configclass
class PolybotBipedFlatEnvCfg(ManagerBasedRLEnvCfg):
    """biped_duck flat-ground velocity walking (Polybot contract, Newton)."""

    sim: SimulationCfg = _newton_sim_cfg()
    scene: PolybotSceneCfg = PolybotSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.use_newton_actuators = True
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(0.8, 0.8, 0.4), lookat=(0.0, 0.0, 0.1))

    def play_mode(self):
        super().play_mode()
        self.events.push_robot = None


@configclass
class PolybotBipedRoughEnvCfg(PolybotBipedFlatEnvCfg):
    """biped_duck rough-terrain velocity walking with terrain-level curriculum."""

    scene: PolybotSceneCfg = PolybotSceneCfg(num_envs=4096, env_spacing=2.0)

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                size=(8.0, 8.0),
                border_width=20.0,
                num_rows=10,
                num_cols=20,
                horizontal_scale=0.1,
                vertical_scale=0.005,
                slope_threshold=0.75,
                use_cache=False,
                sub_terrains={
                    "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                        proportion=0.2,
                        step_height_range=(0.02, 0.12),
                        step_width=0.3,
                        platform_width=3.0,
                        border_width=1.0,
                        holes=False,
                        convert_to_heightfield=False,
                    ),
                    "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                        proportion=0.2,
                        step_height_range=(0.02, 0.12),
                        step_width=0.3,
                        platform_width=3.0,
                        border_width=1.0,
                        holes=False,
                        convert_to_heightfield=False,
                    ),
                    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
                        proportion=0.2,
                        grid_width=0.45,
                        grid_height_range=(0.02, 0.08),
                        platform_width=2.0,
                        convert_to_heightfield=False,
                    ),
                    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                        proportion=0.2,
                        noise_range=(0.01, 0.05),
                        noise_step=0.02,
                        border_width=0.25,
                        convert_to_heightfield=False,
                    ),
                    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                        proportion=0.1,
                        slope_range=(0.0, 0.25),
                        platform_width=2.0,
                        border_width=0.25,
                        convert_to_heightfield=False,
                    ),
                    "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                        proportion=0.1,
                        slope_range=(0.0, 0.25),
                        platform_width=2.0,
                        border_width=0.25,
                        convert_to_heightfield=False,
                    ),
                },
            ),
            max_init_terrain_level=5,
            physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
            debug_vis=False,
        )
        self.sim.physics_material = self.scene.terrain.physics_material
        self.curriculum = RoughCurriculumCfg()


@configclass
class RoughCurriculumCfg:
    """Terrain-level curriculum (built-in velocity-task term)."""

    terrain_levels = CurrTerm(func=terrain_levels_vel)
