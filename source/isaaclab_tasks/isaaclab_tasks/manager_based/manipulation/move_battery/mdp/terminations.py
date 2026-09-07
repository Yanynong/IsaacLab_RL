# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to activate certain terminations for the lift task.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.sensors import FrameTransformer, ContactSensor
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def leave_button(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """当press_button从True变为False时返回True（falling edge）。"""
    # 当前帧press状态
    press = env.observation_manager.compute_group("subtask_terms")['press']
    # 读取上一步状态
    if not hasattr(env, "_last_press_for_termination"):
        env._last_press_for_termination = torch.zeros_like(press, dtype=torch.bool, device=press.device)
    last_press = env._last_press_for_termination
    
    # 检测falling edge: 上一步为True，本步为False
    leave = last_press & (~press)

    # 更新缓存
    env._last_press_for_termination = press.clone()

    # leave = torch.tensor([True],device=env.device)
    return leave


def leave_spanner(
    env: ManagerBasedRLEnv,
    spanner_cfg: SceneEntityCfg = SceneEntityCfg("spanner"),
    desk_cfg: SceneEntityCfg = SceneEntityCfg("desk"),
    height_threshold: float = 0.005,
    height_diff: float = 1.15,
) -> torch.Tensor:
    
    spanner: RigidObject = env.scene[spanner_cfg.name]
    desk: RigidObject = env.scene[desk_cfg.name]
    
    pos_diff_desk_spanner = spanner.data.root_pos_w - desk.data.root_pos_w
    
    # Compute height difference
    h_dist_desk_spanner = torch.norm(pos_diff_desk_spanner[:, 2:], dim=1)

    leave_1 = abs(h_dist_desk_spanner) - height_diff > height_threshold
    
    """当grasp_spanner从True变为False时返回True（falling edge）。"""
    # 当前帧press状态
    grasp = env.observation_manager.compute_group("subtask_terms")['grasp']
    
    # 检测2: grasp
    leave_2 = grasp
    
    leave = leave_1 & leave_2
    
    # leave = torch.tensor([True],device=env.device)
    return leave


def spanner_stacked(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    spanner_cfg: SceneEntityCfg = SceneEntityCfg("spanner"),
    desk_cfg: SceneEntityCfg = SceneEntityCfg("desk"),
    height_threshold: float = 0.005,
    height_diff: float = 1.0,
    gripper_open_val: torch.tensor = torch.tensor([-0.03]),
    gripper_threshold: float = 0.005,
    atol=0.0001,
    rtol=0.0001,
):
    robot: Articulation = env.scene[robot_cfg.name]
    spanner: RigidObject = env.scene[spanner_cfg.name]
    desk: RigidObject = env.scene[desk_cfg.name]

    pos_diff_desk_spanner = spanner.data.root_pos_w - desk.data.root_pos_w
    
    # Compute height difference
    h_dist_desk_spanner = torch.norm(pos_diff_desk_spanner[:, 2:], dim=1)

    # Check positions
    stacked = h_dist_desk_spanner - height_diff < height_threshold

    # Check gripper positions
    stacked = torch.logical_and(
        robot.data.joint_pos[:, -1] - gripper_open_val.to(env.device) < gripper_threshold, stacked
    )
    stacked = torch.logical_and(
        robot.data.joint_pos[:, -2] - gripper_open_val.to(env.device) < gripper_threshold, stacked
    )
    
    # if torch.any(stacked):
    #     print("Spanner stacked")

    return stacked


def battery_stacked(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    battery_cfg: SceneEntityCfg = SceneEntityCfg("battery"),
    charger_cfg: SceneEntityCfg = SceneEntityCfg("charger"),
    x_threshold: float = 0.005,
    y_threshold: float = 0.005,
    z_threshold: float = 0.005,
    x_diff: float = -0.0522,
    y_diff: float = -0.0553,
    z_diff: float = -0.0008,
    gripper_open_val: torch.tensor = torch.tensor([-0.03]),
    gripper_threshold: float = 0.005,
):
    robot: Articulation = env.scene[robot_cfg.name]
    battery: RigidObject = env.scene[battery_cfg.name]
    charger: RigidObject = env.scene[charger_cfg.name]

    pos_diff = battery.data.root_pos_w - charger.data.root_pos_w
    # print("pos_diff_battery_charger:", pos_diff)
    
    x_aligned = torch.abs(pos_diff[:, 0] - x_diff) < x_threshold
    y_aligned = torch.abs(pos_diff[:, 1] - y_diff) < y_threshold
    z_aligned = torch.abs(pos_diff[:, 2] - z_diff) < z_threshold

    # Check positions
    stacked = torch.logical_and(x_aligned, y_aligned)
    stacked = torch.logical_and(stacked, z_aligned)

    # Check gripper positions
    stacked = torch.logical_and(
        robot.data.joint_pos[:, -1] - gripper_open_val.to(env.device) < gripper_threshold, stacked
    )
    stacked = torch.logical_and(
        robot.data.joint_pos[:, -2] - gripper_open_val.to(env.device) < gripper_threshold, stacked
    )
    
    if torch.any(stacked):
        print("Battery stacked")

    return stacked
