# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination functions for G1 brick pick-and-place task."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def placement_success(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_x: float = -4.19,
    target_y: float = -3.94,
    target_z: float = 0.84,
    tolerance: float = 0.05,
) -> torch.Tensor:
    """Check if brick is successfully placed in yellow square.

    Returns [num_envs] boolean tensor: True if placed successfully.
    """
    object: RigidObject = env.scene[object_cfg.name]
    object_pos = object.data.root_pos_w

    target_pos = torch.tensor(
        [target_x, target_y, target_z],
        device=env.device,
        dtype=object_pos.dtype,
    ).unsqueeze(0)

    dist_to_target = torch.norm(object_pos - target_pos, dim=1)
    is_placed = dist_to_target < tolerance

    return is_placed


def placement_failure(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_height: float = 0.5,
) -> torch.Tensor:
    """Check if brick has fallen off table or moved out of bounds.

    Returns [num_envs] boolean tensor: True if failed.
    """
    object: RigidObject = env.scene[object_cfg.name]
    object_height = object.data.root_pos_w[:, 2]

    is_failed = object_height < min_height

    return is_failed


def object_displaced_from_desired(
    env: ManagerBasedRLEnv,
    threshold: float = 0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reset if the object deviates too far from the cached desired pose.

    This is useful in early curricula (e.g. hover training) where knocking the
    object away is always considered incorrect behavior.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    if not hasattr(env, "_desired_object_pos_w"):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    delta = obj.data.root_pos_w[:, :3] - env._desired_object_pos_w[:, :3]
    dist = torch.norm(delta, dim=1)
    return dist > threshold
