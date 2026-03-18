# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import (
    GroundPlaneCfg,
    UsdFileCfg,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp
# NOTE: We keep joint-group utilities in `joint_groups.py`, but this env
# currently hard-codes a right-arm-only control setup for debugging.

##
# Pre-defined configs
##

# Get PROJECT_ROOT from environment variable, default to ~/unitree_sim_isaaclab
# This points to the Unitree assets directory
PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.expanduser("~/unitree_sim_isaaclab")
)

# G1 robot with dex3 hands configuration
# Copied from unitree_sim_isaaclab/robots/unitree.py
G129_CFG_WITH_DEX3_BASE_FIX = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=(
            f"{PROJECT_ROOT}/assets/robots/"
            "g1-29dof-dex3-base-fix-usd/g1_29dof_with_dex3_base_fix.usd"
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=True,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.75),
        joint_pos={
            # legs joints
            "left_hip_yaw_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.05,
            "left_knee_joint": 0.2,
            "left_ankle_pitch_joint": -0.15,
            "left_ankle_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.05,
            "right_knee_joint": 0.2,
            "right_ankle_pitch_joint": -0.15,
            "right_ankle_roll_joint": 0.0,
            # waist joints
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            # arms joints
            "left_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.0,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.0,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
            # fingers joints
            "left_hand_index_0_joint": 0.0,
            "left_hand_middle_0_joint": 0.0,
            "left_hand_thumb_0_joint": 0.0,
            "left_hand_index_1_joint": 0.0,
            "left_hand_middle_1_joint": 0.0,
            "left_hand_thumb_1_joint": 0.0,
            "left_hand_thumb_2_joint": 0.0,
            "right_hand_index_0_joint": 0.0,
            "right_hand_middle_0_joint": 0.0,
            "right_hand_thumb_0_joint": 0.0,
            "right_hand_index_1_joint": 0.0,
            "right_hand_middle_1_joint": 0.0,
            "right_hand_thumb_1_joint": 0.0,
            "right_hand_thumb_2_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            effort_limit=None,
            velocity_limit=None,
            stiffness=None,
            damping=None,
            armature=None,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
                "waist_roll_joint",
                "waist_pitch_joint",
            ],
            effort_limit=1000.0,
            velocity_limit=0.0,
            stiffness={
                "waist_yaw_joint": 10000.0,
                "waist_roll_joint": 10000.0,
                "waist_pitch_joint": 10000.0,
            },
            damping={
                "waist_yaw_joint": 10000.0,
                "waist_roll_joint": 10000.0,
                "waist_pitch_joint": 10000.0,
            },
            armature=None,
        ),
        "feet": ImplicitActuatorCfg(
            effort_limit=None,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=None,
            damping=None,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*_joint",
                ".*_elbow_joint",
                ".*_wrist_.*_joint",
            ],
            effort_limit=None,
            velocity_limit=None,
            stiffness={
                ".*_shoulder_.*_joint": 300.0,
                ".*_elbow_joint": 400.0,
                ".*_wrist_.*_joint": 400.0,
            },
            damping={
                ".*_shoulder_.*_joint": 3.0,
                ".*_elbow_joint": 2.5,
                ".*_wrist_.*_joint": 2.5,
            },
            armature=None,
        ),
        "hands": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hand_index_.*_joint",
                ".*_hand_middle_.*_joint",
                ".*_hand_thumb_.*_joint",
            ],
            effort_limit=300,
            velocity_limit=100.0,
            stiffness={
                ".*": 100.0,
            },
            damping={
                ".*": 10.0,
            },
            armature={
                ".*": 0.1,
            },
        ),
    },
)


##
# Scene definition
##


@configclass
class G1BrickStackingSceneCfg(InteractiveSceneCfg):
    """G1 brick stacking scene - simplified with table, robot, and brick."""

    # Ground plane
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=GroundPlaneCfg(),
    )

    # Table (from Unitree reference - exact USD file)
    packing_table = AssetBaseCfg(
        prim_path="/World/envs/env_.*/PackingTable",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(-4.3, -4.2, -0.2),  # Exact position from Unitree reference
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=UsdFileCfg(
            usd_path=f"{PROJECT_ROOT}/assets/objects/table_with_yellowbox.usd",
        ),
    )

    # Brick/object (from Unitree reference - exact same config)
    object = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(-4.25, -4.03, 0.84),  # Exact position from Unitree reference
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.06),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.01,
                rest_offset=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.0, 0.0),  # Red brick
                metallic=0.0,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="max",
                restitution_combine_mode="min",
                static_friction=10.0,
                dynamic_friction=1.5,
                restitution=0.01,
            ),
        ),
    )

    # Robot with dex3 hands - positioned exactly as in Unitree reference
    # Set initial joint positions to a standing pose
    # Note: Lower body (legs + waist = 15 DOF) is frozen for training.
    #       Only upper body (arms + hands = 28 DOF) is controlled.
    #       This matches AGILE WBC division for later integration.
    robot: ArticulationCfg = G129_CFG_WITH_DEX3_BASE_FIX.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=G129_CFG_WITH_DEX3_BASE_FIX.init_state.replace(
            # Exact position from Unitree reference
            pos=(-4.2, -3.7, 0.76),
            # Exact rotation from Unitree reference
            rot=(0.7071, 0.0, 0.0, -0.7071),
            joint_pos={
                # Leg joints - standing pose (matching Unitree reference)
                "left_hip_yaw_joint": 0.0,
                "left_hip_roll_joint": 0.0,
                "left_hip_pitch_joint": -0.05,
                "left_knee_joint": 0.2,
                "left_ankle_pitch_joint": -0.15,
                "left_ankle_roll_joint": 0.0,
                "right_hip_yaw_joint": 0.0,
                "right_hip_roll_joint": 0.0,
                "right_hip_pitch_joint": -0.05,
                "right_knee_joint": 0.2,
                "right_ankle_pitch_joint": -0.15,
                "right_ankle_roll_joint": 0.0,
                # Waist joints
                "waist_yaw_joint": 0.0,
                "waist_roll_joint": 0.0,
                "waist_pitch_joint": 0.0,
                # Arm joints
                "left_shoulder_pitch_joint": 0.0,
                "left_shoulder_roll_joint": 0.0,
                "left_shoulder_yaw_joint": 0.0,
                "left_elbow_joint": 0.0,
                "left_wrist_roll_joint": 0.0,
                "left_wrist_pitch_joint": 0.0,
                "left_wrist_yaw_joint": 0.0,
                "right_shoulder_pitch_joint": 0.0,
                "right_shoulder_roll_joint": 0.0,
                "right_shoulder_yaw_joint": 0.0,
                "right_elbow_joint": 0.0,
                "right_wrist_roll_joint": 0.0,
                "right_wrist_pitch_joint": 0.0,
                "right_wrist_yaw_joint": 0.0,
                # Dex3 finger joints (all at 0.0 for open hand position)
                "left_hand_index_0_joint": 0.0,
                "left_hand_middle_0_joint": 0.0,
                "left_hand_thumb_0_joint": 0.0,
                "left_hand_index_1_joint": 0.0,
                "left_hand_middle_1_joint": 0.0,
                "left_hand_thumb_1_joint": 0.0,
                "left_hand_thumb_2_joint": 0.0,
                "right_hand_index_0_joint": 0.0,
                "right_hand_middle_0_joint": 0.0,
                "right_hand_thumb_0_joint": 0.0,
                "right_hand_index_1_joint": 0.0,
                "right_hand_middle_1_joint": 0.0,
                "right_hand_thumb_1_joint": 0.0,
                "right_hand_thumb_2_joint": 0.0,
            },
            joint_vel={".*": 0.0},
        ),
    )

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP.

    Lower body (legs + waist = 15 DOF) is frozen for training.
    Only the **right** arm and **right** hand joints are active.
    The entire left arm and left hand remain fixed at the initial pose.
    """

    # Use joint position control with default offset.
    # Only upper body joints are active (arms + hands).
    # Lower body (legs + waist) remains frozen at initial standing pose.
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        # Right arm + right hand only (freeze left side completely)
        joint_names=[
            # Right arm
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
            # Right hand (dex3)
            "right_hand_index_0_joint",
            "right_hand_middle_0_joint",
            "right_hand_thumb_0_joint",
            "right_hand_index_1_joint",
            "right_hand_middle_1_joint",
            "right_hand_thumb_1_joint",
            "right_hand_thumb_2_joint",
        ],
        scale=1.0,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group (Lift/Reach style)."""

        # Robot joint states (right arm + right hand only).
        # Left side + lower body are frozen.
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        # Right arm
                        "right_shoulder_pitch_joint",
                        "right_shoulder_roll_joint",
                        "right_shoulder_yaw_joint",
                        "right_elbow_joint",
                        "right_wrist_roll_joint",
                        "right_wrist_pitch_joint",
                        "right_wrist_yaw_joint",
                        # Right hand (dex3)
                        "right_hand_index_0_joint",
                        "right_hand_middle_0_joint",
                        "right_hand_thumb_0_joint",
                        "right_hand_index_1_joint",
                        "right_hand_middle_1_joint",
                        "right_hand_thumb_1_joint",
                        "right_hand_thumb_2_joint",
                    ],
                ),
            },
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        # Right arm
                        "right_shoulder_pitch_joint",
                        "right_shoulder_roll_joint",
                        "right_shoulder_yaw_joint",
                        "right_elbow_joint",
                        "right_wrist_roll_joint",
                        "right_wrist_pitch_joint",
                        "right_wrist_yaw_joint",
                        # Right hand (dex3)
                        "right_hand_index_0_joint",
                        "right_hand_middle_0_joint",
                        "right_hand_thumb_0_joint",
                        "right_hand_index_1_joint",
                        "right_hand_middle_1_joint",
                        "right_hand_thumb_1_joint",
                        "right_hand_thumb_2_joint",
                    ],
                ),
            },
        )

        # Lift-style task-space observations (expressed in robot root frame)
        brick_pos_b = ObsTerm(
            func=mdp.desired_object_position_in_robot_root_frame
        )
        target_pos_b = ObsTerm(func=mdp.target_position_in_robot_root_frame)

        # Reach/Lift include last action to help smooth control
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events.

    Lower body joints are NOT reset - they remain frozen at initial pose.
    Only upper body joints are reset for training diversity.
    """

    # Reset right arm joints for training diversity
    # Lower body (legs + waist) and entire left arm/hand remain frozen
    # and are NOT reset.
    reset_arm_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            # Reset right arm joints for training diversity
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "right_shoulder_pitch_joint",
                    "right_elbow_joint",
                ],
            ),
            "position_range": (-0.3 * math.pi, 0.3 * math.pi),
            "velocity_range": (-0.2 * math.pi, 0.2 * math.pi),
        },
    )

    # Cache the desired/original brick pose at reset-time.
    # Rewards/observations can then reference this pose even if the brick is
    # bumped during exploration.
    cache_brick_pose = EventTerm(
        func=mdp.cache_desired_object_pose,
        mode="reset",
        params={
            "object_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for dense pick-and-place shaping (Lift/Reach style)."""

    # (1) Reach the brick: dense tanh kernel on EE->brick distance
    reaching_object = RewTerm(
        func=mdp.object_ee_distance_tanh,
        params={"std": 0.10, "ee_link_name": "right_hand_base_link"},
        weight=1.0,
    )

    # (2) Lift the brick: binary (lifted above table by minimal height)
    lifting_object = RewTerm(
        func=mdp.object_is_lifted_above_table,
        params={"minimal_height": 0.04, "table_height": 0.84},
        weight=15.0,
    )

    # (3) Move brick to the target: gated by lift, coarse + fine-grained
    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance_tanh,
        params={"std": 0.30, "minimal_height": 0.04, "table_height": 0.84},
        weight=16.0,
    )
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance_tanh,
        params={"std": 0.05, "minimal_height": 0.04, "table_height": 0.84},
        weight=5.0,
    )

    # (4) Regularizers (same pattern as Lift/Reach)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-4,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    # Right arm
                    "right_shoulder_pitch_joint",
                    "right_shoulder_roll_joint",
                    "right_shoulder_yaw_joint",
                    "right_elbow_joint",
                    "right_wrist_roll_joint",
                    "right_wrist_pitch_joint",
                    "right_wrist_yaw_joint",
                    # Right hand (dex3)
                    "right_hand_index_0_joint",
                    "right_hand_middle_0_joint",
                    "right_hand_thumb_0_joint",
                    "right_hand_index_1_joint",
                    "right_hand_middle_1_joint",
                    "right_hand_thumb_1_joint",
                    "right_hand_thumb_2_joint",
                ],
            )
        },
    )


@configclass
class CurriculumCfg:
    """Curriculum terms (Lift/Reach style): ramp regularizers over time."""

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "action_rate",
            "weight": -1e-1,
            "num_steps": 10000,
        },
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "joint_vel",
            "weight": -1e-1,
            "num_steps": 10000,
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # Success: brick is placed in yellow square
    placement_success = DoneTerm(
        func=mdp.placement_success,
        time_out=False,
    )

    # Failure: brick falls off table or moves out of bounds
    placement_failure = DoneTerm(
        func=mdp.placement_failure,
        time_out=False,
    )

    # Reset if the brick is knocked/slid too far from its
    # desired/original pose.
    # This is useful during early curriculum stages (hover/reach) where moving
    # the brick is always incorrect.
    brick_displaced = DoneTerm(
        func=mdp.object_displaced_from_desired,
        time_out=False,
        params={"threshold": 0.05},
    )

    # Time out: episode length exceeded
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


##
# Environment configuration
##


@configclass
class G1BrickStackingEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: G1BrickStackingSceneCfg = G1BrickStackingSceneCfg(
        num_envs=4096, env_spacing=4.0
    )
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        # Use a long episode length for debugging so we can observe
        # full pick-and-place attempts before time-out resets.
        self.episode_length_s = 20.0
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
