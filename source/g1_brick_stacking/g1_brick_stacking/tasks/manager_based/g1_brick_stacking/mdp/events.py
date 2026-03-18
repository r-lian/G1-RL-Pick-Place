# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event helpers for G1 brick pick-and-place task.

We use this to cache a *desired/original* brick pose at reset-time, so rewards
and observations can reference that pose even if the brick gets bumped during
exploration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def cache_desired_object_pose(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> None:
    """Cache the object's current pose as the desired/original pose for these env_ids."""
    obj: RigidObject = env.scene[object_cfg.name]
    pos_w = obj.data.root_pos_w[env_ids, :3]
    quat_w = obj.data.root_quat_w[env_ids, :4]

    # lazily allocate buffers on first use
    if not hasattr(env, "_desired_object_pos_w") or env._desired_object_pos_w is None:
        env._desired_object_pos_w = torch.zeros(
            (env.num_envs, 3), device=env.device, dtype=pos_w.dtype
        )
    if not hasattr(env, "_desired_object_quat_w") or env._desired_object_quat_w is None:
        env._desired_object_quat_w = torch.zeros(
            (env.num_envs, 4), device=env.device, dtype=quat_w.dtype
        )

    env._desired_object_pos_w[env_ids] = pos_w
    env._desired_object_quat_w[env_ids] = quat_w

