# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Joint grouping utilities for G1 robot.

This module defines joint groups for the G1 robot to support:
- Freezing lower body for upper body manipulation training
- Integration with AGILE WBC (Whole-Body Control)
- Easy experimentation with different joint freezing strategies

Joint Structure (29 DOF base + 14 DOF hands = 43 DOF total):
- Legs: 12 DOF (6 per leg: hip pitch/roll/yaw, knee, ankle pitch/roll)
- Waist: 3 DOF (yaw, roll, pitch)
- Arms: 14 DOF (7 per arm: shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw)
- Hands (dex3): 14 DOF (7 per hand: index/middle/thumb joints)
"""

from typing import List, Dict


def get_leg_joint_names() -> List[str]:
    """Get all leg joint names (12 DOF).
    
    These are typically considered "lower body" for balance control.
    """
    return [
        # Left leg (6 DOF)
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        # Right leg (6 DOF)
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ]


def get_waist_joint_names() -> List[str]:
    """Get all waist joint names (3 DOF).
    
    NOTE: Waist classification depends on WBC framework:
    - Some frameworks include waist in "lower body" (affects balance)
    - Others include waist in "upper body" (affects manipulation reach)
    - AGILE WBC: Need to research which category waist belongs to
    """
    return [
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
    ]


def get_arm_joint_names() -> List[str]:
    """Get all arm joint names (14 DOF).
    
    These are typically considered "upper body" for manipulation.
    """
    return [
        # Left arm (7 DOF)
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        # Right arm (7 DOF)
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ]


def get_hand_joint_names() -> List[str]:
    """Get all hand joint names for dex3 (14 DOF).
    
    These are part of "upper body" for manipulation.
    """
    return [
        # Left hand (7 DOF)
        "left_hand_index_0_joint",
        "left_hand_middle_0_joint",
        "left_hand_thumb_0_joint",
        "left_hand_index_1_joint",
        "left_hand_middle_1_joint",
        "left_hand_thumb_1_joint",
        "left_hand_thumb_2_joint",
        # Right hand (7 DOF)
        "right_hand_index_0_joint",
        "right_hand_middle_0_joint",
        "right_hand_thumb_0_joint",
        "right_hand_index_1_joint",
        "right_hand_middle_1_joint",
        "right_hand_thumb_1_joint",
        "right_hand_thumb_2_joint",
    ]


def get_lower_body_joint_names(include_waist: bool = False) -> List[str]:
    """Get lower body joint names for freezing.
    
    Args:
        include_waist: If True, include waist joints in lower body.
                     If False, only include leg joints.
                     
    Returns:
        List of joint names to freeze for lower body.
        
    NOTE: AGILE WBC lower body includes legs + waist (confirmed from Isaac Lab).
          For AGILE integration, use include_waist=True.
    """
    joints = get_leg_joint_names()
    if include_waist:
        joints.extend(get_waist_joint_names())
    return joints


def get_upper_body_joint_names(include_waist: bool = True) -> List[str]:
    """Get upper body joint names for manipulation.
    
    Args:
        include_waist: If True, include waist joints in upper body.
                     If False, only include arms and hands.
                     
    Returns:
        List of joint names for upper body manipulation.
    """
    joints = []
    if include_waist:
        joints.extend(get_waist_joint_names())
    joints.extend(get_arm_joint_names())
    joints.extend(get_hand_joint_names())
    return joints


def get_all_joint_names() -> List[str]:
    """Get all joint names (legs + waist + arms + hands)."""
    joints = []
    joints.extend(get_leg_joint_names())
    joints.extend(get_waist_joint_names())
    joints.extend(get_arm_joint_names())
    joints.extend(get_hand_joint_names())
    return joints


# Common freezing strategies for experimentation
FREEZING_STRATEGIES = {
    "legs_only": {
        "description": "Freeze only leg joints (12 DOF). Waist remains active.",
        "frozen_joints": get_leg_joint_names(),
        "active_joints": get_upper_body_joint_names(include_waist=True),
    },
    "legs_and_waist": {
        "description": "Freeze legs + waist (15 DOF). Only arms/hands active.",
        "frozen_joints": get_lower_body_joint_names(include_waist=True),
        "active_joints": get_arm_joint_names() + get_hand_joint_names(),
    },
    "agile_lower_body": {
        "description": "AGILE WBC lower body - confirmed from Isaac Lab AGILE config. "
                       "Includes legs (12 DOF) + waist (3 DOF) = 15 DOF total.",
        "frozen_joints": get_lower_body_joint_names(include_waist=True),
        "active_joints": get_arm_joint_names() + get_hand_joint_names(),
        "note": "AGILE lower body policy controls: hip, knee, ankle, and waist joints. "
                "Source: isaaclab_tasks/manager_based/locomanipulation/pick_place/"
                "configs/agile_locomotion_observation_cfg.py",
    },
}


def print_joint_summary():
    """Print a summary of joint groups for reference."""
    print("=" * 60)
    print("G1 Robot Joint Structure Summary")
    print("=" * 60)
    print(f"\nLegs (Lower Body): {len(get_leg_joint_names())} DOF")
    for joint in get_leg_joint_names():
        print(f"  - {joint}")
    
    print(f"\nWaist: {len(get_waist_joint_names())} DOF")
    for joint in get_waist_joint_names():
        print(f"  - {joint}")
    
    print(f"\nArms (Upper Body): {len(get_arm_joint_names())} DOF")
    for joint in get_arm_joint_names():
        print(f"  - {joint}")
    
    print(f"\nHands (Upper Body, dex3): {len(get_hand_joint_names())} DOF")
    for joint in get_hand_joint_names():
        print(f"  - {joint}")
    
    print(f"\nTotal: {len(get_all_joint_names())} DOF")
    print("\n" + "=" * 60)
    print("Freezing Strategies:")
    print("=" * 60)
    for name, strategy in FREEZING_STRATEGIES.items():
        print(f"\n{name}:")
        print(f"  {strategy['description']}")
        print(f"  Frozen: {len(strategy['frozen_joints'])} DOF")
        print(f"  Active: {len(strategy['active_joints'])} DOF")
        if 'note' in strategy:
            print(f"  Note: {strategy['note']}")


if __name__ == "__main__":
    # Print summary when run directly
    print_joint_summary()
