# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for G1 brick pick-and-place task.

These are modeled after Isaac Lab's `manipulation/lift` and
`manipulation/reach` tasks:
- use smooth tanh kernels for distance-based dense shaping
- gate later-stage rewards (place) on earlier-stage progress (lift)
- add small regularization penalties (action-rate, joint-velocity)
  in the env cfg
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_is_lifted_above_table(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    table_height: float = 0.84,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Binary reward.

    Returns 1 if object is lifted above (table_height + minimal_height).
    """
    obj: RigidObject = env.scene[object_cfg.name]
    return torch.where(
        obj.data.root_pos_w[:, 2] > (table_height + minimal_height),
        1.0,
        0.0,
    )


def object_ee_distance_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    ee_link_name: str = "right_hand_base_link",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Dense reaching reward: $1 - \\tanh(\\|ee - object\\| / std)$."""
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    if hasattr(env, "_desired_object_pos_w"):
        obj_pos_w = env._desired_object_pos_w[:, :3]
    else:
        obj_pos_w = obj.data.root_pos_w[:, :3]
    try:
        ee_idx = robot.data.body_names.index(ee_link_name)
        ee_pos_w = robot.data.body_state_w[:, ee_idx, :3]
    except (ValueError, IndexError):
        ee_pos_w = robot.data.root_pos_w[:, :3]
    d = torch.norm(obj_pos_w - ee_pos_w, dim=1)
    return 1.0 - torch.tanh(d / std)


def object_goal_distance_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    table_height: float = 0.84,
    target_x: float = -4.19,
    target_y: float = -3.94,
    target_z: float = 0.84,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Dense placing reward (Lift-style).

    Gate on lift height, then return $1 - \\tanh(\\|obj - target\\| / std)$.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    if hasattr(env, "_desired_object_pos_w"):
        obj_pos_w = env._desired_object_pos_w[:, :3]
    else:
        obj_pos_w = obj.data.root_pos_w[:, :3]
    target_pos_w = torch.tensor(
        [target_x, target_y, target_z],
        device=env.device,
        dtype=obj_pos_w.dtype,
    ).unsqueeze(0)
    d = torch.norm(obj_pos_w - target_pos_w, dim=1)
    lifted = obj.data.root_pos_w[:, 2] > (table_height + minimal_height)
    return lifted * (1.0 - torch.tanh(d / std))


# Backwards-compatible alias used by older config snippets
compute_pick_place_reward = object_goal_distance_tanh


def compute_reward(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Legacy wrapper.

    Note: not used when rewards are configured as multiple RewTerms.
    """
    return object_goal_distance_tanh(
        env, std=0.3, minimal_height=0.04, object_cfg=object_cfg
    )
