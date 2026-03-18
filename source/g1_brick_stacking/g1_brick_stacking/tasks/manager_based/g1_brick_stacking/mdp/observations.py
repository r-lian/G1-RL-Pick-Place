# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for G1 brick pick-and-place task.

These are intentionally modeled after Isaac Lab's `manipulation/lift` and
`manipulation/reach` tasks:
- express task-relevant quantities in the robot root frame
- optionally include the goal/target as an observation
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def get_object_pose(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Get object (brick) pose relative to robot base.

    Returns [num_envs, 7]: position (3) + quaternion (4)
    """
    robot: Articulation = env.scene["robot"]
    object: RigidObject = env.scene[object_cfg.name]

    # Robot base pose
    robot_pos = robot.data.root_state_w[:, :3]  # [num_envs, 3]
    # robot_quat currently unused (kept for possible future frame transforms)

    # Object pose in world frame
    object_pos_w = object.data.root_pos_w  # [num_envs, 3]
    object_quat_w = object.data.root_quat_w  # [num_envs, 4]

    # Transform object pose to robot base frame
    # For simplicity, return relative position.
    # (We can add quaternion transforms later if needed.)
    object_pos_rel = object_pos_w - robot_pos

    # Concatenate position and quaternion
    object_pose = torch.cat([object_pos_rel, object_quat_w], dim=1)

    return object_pose


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Brick position expressed in the robot root frame (like Lift).

    Returns: (num_envs, 3)
    """
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    obj_pos_w = obj.data.root_pos_w[:, :3]
    obj_pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, obj_pos_w
    )
    return obj_pos_b


def desired_object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Desired/original brick position in robot root frame (cached at reset).

    Returns: (num_envs, 3)
    """
    robot: Articulation = env.scene[robot_cfg.name]
    if not hasattr(env, "_desired_object_pos_w"):
        # fallback: if cache isn't available, use live object position
        return object_position_in_robot_root_frame(env, robot_cfg=robot_cfg)

    obj_pos_w = env._desired_object_pos_w  # (num_envs, 3)
    obj_pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, obj_pos_w
    )
    return obj_pos_b


def get_end_effector_pose(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    link_name: str = "right_hand_base_link",
) -> torch.Tensor:
    """Get end-effector (right hand) pose relative to robot base.

    Returns [num_envs, 7]: position (3) + quaternion (4)
    """
    robot: Articulation = env.scene[robot_cfg.name]

    # Robot base pose
    robot_pos = robot.data.root_state_w[:, :3]
    robot_quat = robot.data.root_state_w[:, 3:7]

    # Find end-effector link
    try:
        ee_idx = robot.data.body_names.index(link_name)
        ee_pos_w = robot.data.body_state_w[:, ee_idx, :3]
        ee_quat_w = robot.data.body_state_w[:, ee_idx, 3:7]
    except (ValueError, IndexError):
        # Fallback: use robot base
        ee_pos_w = robot_pos
        ee_quat_w = robot_quat

    # Relative position
    ee_pos_rel = ee_pos_w - robot_pos

    # Concatenate
    ee_pose = torch.cat([ee_pos_rel, ee_quat_w], dim=1)

    return ee_pose


def get_target_pose(
    env: ManagerBasedRLEnv,
    target_x: float = -4.19,
    target_y: float = -3.94,
    target_z: float = 0.84,
) -> torch.Tensor:
    """Get target (yellow square) pose relative to robot base.

    Returns [num_envs, 3]: position only
    """
    robot: Articulation = env.scene["robot"]
    robot_pos = robot.data.root_state_w[:, :3]

    # Target position in world frame
    target_pos_w = torch.tensor(
        [target_x, target_y, target_z],
        device=env.device,
        dtype=robot_pos.dtype,
    ).unsqueeze(0).expand(env.num_envs, -1)

    # Relative to robot base
    target_pos_rel = target_pos_w - robot_pos

    return target_pos_rel


def target_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    target_x: float = -4.19,
    target_y: float = -3.94,
    target_z: float = 0.84,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Target (yellow square center) position in the robot root frame.

    Returns: (num_envs, 3)
    """
    robot: Articulation = env.scene[robot_cfg.name]
    target_pos_w = torch.tensor(
        [target_x, target_y, target_z],
        device=env.device,
        dtype=robot.data.root_pos_w.dtype,
    ).unsqueeze(0)
    target_pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, target_pos_w
    )
    return target_pos_b
