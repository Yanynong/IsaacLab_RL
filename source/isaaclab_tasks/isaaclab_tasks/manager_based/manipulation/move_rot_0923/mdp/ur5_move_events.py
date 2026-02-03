# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
import random
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def set_view_settings(env: ManagerBasedEnv, env_ids: torch.Tensor):
    """Set the view settings for the environment."""
    env.sim.set_camera_view(
        eye=(-1.81532, 0.97065, 4.73775), target=(1.215, -3.200, 2.860)
    )


def set_default_joint_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    default_pose: torch.Tensor,
    asset_cfg: SceneEntityCfg,
):
    # Set the default pose for robots in all envs
    asset = env.scene[asset_cfg.name]
    asset.data.default_joint_pos = torch.tensor(default_pose, device=env.device).repeat(
        env.num_envs, 1
    )


def randomize_joint_by_gaussian_offset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    mean: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset: Articulation = env.scene[asset_cfg.name]

    # Add gaussian noise to joint states
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()

    joint_pos += math_utils.sample_gaussian(
        mean, std, joint_pos.shape, joint_pos.device
    )

    # Clamp joint pos to limits
    joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])

    # Don't noise the gripper poses
    ## ur5
    joint_pos[:, -8:] = asset.data.default_joint_pos[env_ids, -8:]

    # Set into the physics simulation
    asset.set_joint_position_target(joint_pos, env_ids=env_ids)
    asset.set_joint_velocity_target(joint_vel, env_ids=env_ids)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def sample_object_poses(
    pose_range: dict[str, tuple[float, float]] = {},
):
    range_list = [
        pose_range.get(key, (0.0, 0.0))
        for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    pose_list = []

    sample = [random.uniform(range[0], range[1]) for range in range_list]
    pose_list.append(sample)

    return pose_list


def randomize_object_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfgs: list[SceneEntityCfg],
    pose_range: dict[str, tuple[float, float]] = {},
):
    if env_ids is None or len(asset_cfgs) == 0:
        return

    asset_cfg1, asset_cfg2 = asset_cfgs[0], asset_cfgs[1]
    asset1 = env.scene[asset_cfg1.name]
    asset2 = env.scene[asset_cfg2.name]

    # 定义 asset2 相对于 asset1 的初始位置偏移和旋转
    rel_pos = torch.tensor(
        [-10, -0.04, -10], device=env.device
    )  # asset2 相对于 asset1 的位置偏移
    rel_rot = (
        math_utils.quat_from_euler_xyz(  # asset2 相对于 asset1 的旋转 (绕 x 轴 90 度)
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([math.pi / 2], device=env.device),
        )
    )

    for cur_env in env_ids.tolist():
        # 生成第一个物体的随机位姿
        pose1 = sample_object_poses(pose_range=pose_range)[0]

        # 转换为张量并写入仿真
        pose_tensor1 = torch.tensor([pose1], device=env.device)
        positions1 = pose_tensor1[:, 0:3] + env.scene.env_origins[cur_env, 0:3]
        orientations1 = math_utils.quat_from_euler_xyz(
            pose_tensor1[:, 3], pose_tensor1[:, 4], pose_tensor1[:, 5]
        )

        # 设置 asset1 的位姿
        asset1.write_root_pose_to_sim(
            torch.cat([positions1, orientations1], dim=-1),
            env_ids=torch.tensor([cur_env], device=env.device),
        )
        asset1.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([cur_env], device=env.device),
        )

        # 计算 asset2 的位姿
        # 位置 = asset1 的位置 + 相对位置偏移
        positions2 = positions1 - rel_pos.unsqueeze(0)
        # 旋转 = asset1 的旋转 * 相对旋转
        orientations2 = math_utils.quat_mul(orientations1, rel_rot)

        # # 设置 asset2 的位姿
        asset2.write_root_pose_to_sim(
            torch.cat([positions2, orientations2], dim=-1),
            env_ids=torch.tensor([cur_env], device=env.device),
        )
        asset2.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([cur_env], device=env.device),
        )


def randomize_single_object_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfgs: list[SceneEntityCfg],
    pose_range: dict[str, tuple[float, float]] = {},
):
    if env_ids is None or len(asset_cfgs) == 0:
        return

    asset_cfg1 = asset_cfgs[0]
    asset1 = env.scene[asset_cfg1.name]

    for cur_env in env_ids.tolist():
        # 生成第一个物体的随机位姿
        pose1 = sample_object_poses(pose_range=pose_range)[0]

        # 转换为张量并写入仿真
        pose_tensor1 = torch.tensor([pose1], device=env.device)
        positions1 = pose_tensor1[:, 0:3] + env.scene.env_origins[cur_env, 0:3]
        orientations1 = math_utils.quat_from_euler_xyz(
            pose_tensor1[:, 3], pose_tensor1[:, 4], pose_tensor1[:, 5]
        )

        # 设置 asset1 的位姿
        asset1.write_root_pose_to_sim(
            torch.cat([positions1, orientations1], dim=-1),
            env_ids=torch.tensor([cur_env], device=env.device),
        )
        asset1.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([cur_env], device=env.device),
        )


def set_boxjoint_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    target_joint_pos: float,
):
    """Reset the box joint position to a specified value."""
    box: Articulation = env.scene[asset_cfg.name]

    joint_indices, joint_names = box.find_joints("boxjoint")

    target_positions = torch.full(
        size=(len(env_ids), len(joint_indices)),
        fill_value=target_joint_pos,
        device=env.device,
        dtype=torch.float,
    )

    box.set_joint_position_target(
        target=target_positions, joint_ids=joint_indices, env_ids=env_ids
    )

    box.write_data_to_sim()


def reset_termination_state(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
):
    """Reset termination-related cached states.

    This resets the cached states used by termination functions:
    - _last_press_for_termination: used by leave_button() to detect falling edge of press
    - _leave_triggered: legacy flag (kept for backwards compatibility)
    """
    # Reset the press state cache used by leave_button termination
    if hasattr(env, "_last_press_for_termination"):
        env._last_press_for_termination[env_ids] = False

    # Reset legacy leave triggered flag
    if hasattr(env, "_leave_triggered"):
        env._leave_triggered[env_ids] = False


# ==============================================================================
# 测试场景预设函数
# ==============================================================================

# 全局测试场景状态
_test_scene_mode: str | None = None


def set_test_scene_mode(mode: str | None):
    """设置当前测试场景模式

    Args:
        mode: 场景模式名称，可选值：
            - None 或 "full_task": 完整任务（默认，4 个子任务连续执行）
            - "move_box": 基础测试 - 调整箱子位置
            - "open_box": 基础测试 - 按下按钮打开箱子
            - "grasp_spanner": 基础测试 - 抓取扳手
            - "long_sequence": 长序列测试（前 3 个子任务）
    """
    global _test_scene_mode
    _test_scene_mode = mode
    print(f"[ur5_move_events] Test scene mode set to: {_test_scene_mode}")


def get_test_scene_mode() -> str | None:
    """获取当前测试场景模式"""
    return _test_scene_mode


def setup_scene_for_move_box(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    box_cfg: SceneEntityCfg = SceneEntityCfg("box"),
    spanner_cfg: SceneEntityCfg = SceneEntityCfg("spanner"),
    heavy_box_cfg: SceneEntityCfg = SceneEntityCfg("heavy_box"),
    alice_cfg: SceneEntityCfg = SceneEntityCfg("alice"),
):
    """设置场景用于 move_box_to_suitable_position 测试

    初始状态：
    - 轻箱子 (box) 在随机位置，方向需要调整
    - 箱盖关闭
    - 扳手隐藏（不需要在箱子里，因为此阶段只测试移动箱子）
    - 重箱子隐藏（远离）
    - Alice 隐藏

    成功条件：lift_eef (夹爪抬起且箱子放好)

    注意：switch_heavybox 状态由 env_proxy 在主进程中管理
    """
    box: Articulation = env.scene[box_cfg.name]
    spanner = env.scene[spanner_cfg.name]
    heavy_box: Articulation = env.scene[heavy_box_cfg.name]
    alice = env.scene[alice_cfg.name]

    # 隐藏位置
    hidden_pos = torch.tensor(
        [[100.0, 100.0, -50.0, 1.0, 0.0, 0.0, 0.0]], device=env.device
    )

    for cur_env in env_ids.tolist():
        env_id_tensor = torch.tensor([cur_env], device=env.device)

        box_x = random.uniform(1.18, 1.25)
        box_y = random.uniform(-3.46, -3.42)
        box_z = 2.9  # 固定 z 高度
        box_yaw = random.uniform(-1.62, -1.52)  # 偏离目标朝向，需要旋转调整

        box_quat = math_utils.quat_from_euler_xyz(
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([box_yaw], device=env.device),
        )
        box_pose = torch.tensor(
            [
                [
                    box_x,
                    box_y,
                    box_z,
                    box_quat[0, 0].item(),
                    box_quat[0, 1].item(),
                    box_quat[0, 2].item(),
                    box_quat[0, 3].item(),
                ]
            ],
            device=env.device,
        )

        box_pose[:, :3] += env.scene.env_origins[cur_env, :3]
        box.write_root_pose_to_sim(box_pose, env_ids=env_id_tensor)
        box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )

        # 2. 确保轻箱子盖子关闭（同时设置 target 和 state）
        box_joint_indices, _ = box.find_joints("boxjoint")
        if len(box_joint_indices) > 0:
            box_joint_pos = torch.zeros((1, len(box_joint_indices)), device=env.device)
            box_joint_vel = torch.zeros((1, len(box_joint_indices)), device=env.device)
            box.set_joint_position_target(
                box_joint_pos, joint_ids=box_joint_indices, env_ids=env_id_tensor
            )
            box.write_joint_state_to_sim(
                box_joint_pos,
                box_joint_vel,
                joint_ids=box_joint_indices,
                env_ids=env_id_tensor,
            )

        # 3. 隐藏扳手（move_box 阶段不需要扳手）
        spanner.write_root_pose_to_sim(hidden_pos, env_ids=env_id_tensor)
        spanner.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )

        # 4. 隐藏重箱子（同时设置关节状态）
        heavy_box.write_root_pose_to_sim(hidden_pos, env_ids=env_id_tensor)
        heavy_box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )
        heavy_joint_indices, _ = heavy_box.find_joints("boxjoint")
        if len(heavy_joint_indices) > 0:
            heavy_joint_pos = torch.zeros(
                (1, len(heavy_joint_indices)), device=env.device
            )
            heavy_joint_vel = torch.zeros(
                (1, len(heavy_joint_indices)), device=env.device
            )
            heavy_box.set_joint_position_target(
                heavy_joint_pos, joint_ids=heavy_joint_indices, env_ids=env_id_tensor
            )
            heavy_box.write_joint_state_to_sim(
                heavy_joint_pos,
                heavy_joint_vel,
                joint_ids=heavy_joint_indices,
                env_ids=env_id_tensor,
            )

        # 5. 隐藏 Alice
        alice.write_root_pose_to_sim(hidden_pos, env_ids=env_id_tensor)
        alice.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )


def setup_scene_for_open_box(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    box_cfg: SceneEntityCfg = SceneEntityCfg("box"),
    heavy_box_cfg: SceneEntityCfg = SceneEntityCfg("heavy_box"),
    spanner_cfg: SceneEntityCfg = SceneEntityCfg("spanner"),
    alice_cfg: SceneEntityCfg = SceneEntityCfg("alice"),
):
    """设置场景用于 open_box (按下按钮) 测试

    初始状态：
    - 重箱子在正确位置（按钮朝向机械臂），有小随机
    - 扳手在重箱子内
    - 轻箱子隐藏
    - Alice 隐藏
    - 箱盖关闭

    成功条件：box_open (箱盖打开)

    注意：switch_heavybox 状态由 env_proxy 在主进程中管理
    """
    box: Articulation = env.scene[box_cfg.name]
    heavy_box: Articulation = env.scene[heavy_box_cfg.name]
    spanner = env.scene[spanner_cfg.name]
    alice = env.scene[alice_cfg.name]

    hidden_pos = torch.tensor(
        [[100.0, 100.0, -50.0, 1.0, 0.0, 0.0, 0.0]], device=env.device
    )

    for cur_env in env_ids.tolist():
        env_id_tensor = torch.tensor([cur_env], device=env.device)

        heavy_x = 1.25 + random.uniform(-0.03, 0.03)
        heavy_y = -3.4 + random.uniform(-0.02, 0.02)
        heavy_z = 2.9
        heavy_yaw = random.uniform(-0.1, 0.1)

        heavy_quat = math_utils.quat_from_euler_xyz(
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([heavy_yaw], device=env.device),
        )
        heavy_pose = torch.tensor(
            [
                [
                    heavy_x,
                    heavy_y,
                    heavy_z,
                    heavy_quat[0, 0].item(),
                    heavy_quat[0, 1].item(),
                    heavy_quat[0, 2].item(),
                    heavy_quat[0, 3].item(),
                ]
            ],
            device=env.device,
        )
        heavy_pose[:, :3] += env.scene.env_origins[cur_env, :3]
        heavy_box.write_root_pose_to_sim(heavy_pose, env_ids=env_id_tensor)
        heavy_box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )

        # 2. 确保箱盖关闭（同时设置 target 和 state）
        joint_indices, _ = heavy_box.find_joints("boxjoint")
        if len(joint_indices) > 0:
            joint_pos = torch.zeros((1, len(joint_indices)), device=env.device)
            joint_vel = torch.zeros((1, len(joint_indices)), device=env.device)
            heavy_box.set_joint_position_target(
                joint_pos, joint_ids=joint_indices, env_ids=env_id_tensor
            )
            heavy_box.write_joint_state_to_sim(
                joint_pos, joint_vel, joint_ids=joint_indices, env_ids=env_id_tensor
            )

        # 3. 扳手放在重箱子内（使用正确的相对位置）
        # spanner 中心相对于 box 中心的偏移
        spanner_rel_pos = torch.tensor([0.0, -0.04, 0.001], device=env.device)
        spanner_rel_rot = math_utils.quat_from_euler_xyz(
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([math.pi / 2], device=env.device),
        )
        spanner_pos = heavy_pose[:, :3] - spanner_rel_pos.unsqueeze(0)
        spanner_quat = math_utils.quat_mul(heavy_quat, spanner_rel_rot)
        spanner_pose = torch.cat([spanner_pos, spanner_quat], dim=-1)
        spanner.write_root_pose_to_sim(spanner_pose, env_ids=env_id_tensor)
        spanner.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )

        # 4. 隐藏轻箱子（移到远处并关闭盖子）
        box.write_root_pose_to_sim(hidden_pos, env_ids=env_id_tensor)
        box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )
        # 轻箱子的关节也需要设置
        box_joint_indices, _ = box.find_joints("boxjoint")
        if len(box_joint_indices) > 0:
            box_joint_pos = torch.zeros((1, len(box_joint_indices)), device=env.device)
            box_joint_vel = torch.zeros((1, len(box_joint_indices)), device=env.device)
            box.set_joint_position_target(
                box_joint_pos, joint_ids=box_joint_indices, env_ids=env_id_tensor
            )
            box.write_joint_state_to_sim(
                box_joint_pos,
                box_joint_vel,
                joint_ids=box_joint_indices,
                env_ids=env_id_tensor,
            )

        # 5. 隐藏 Alice
        alice.write_root_pose_to_sim(hidden_pos, env_ids=env_id_tensor)
        alice.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )


def setup_scene_for_grasp_spanner(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    box_cfg: SceneEntityCfg = SceneEntityCfg("box"),
    heavy_box_cfg: SceneEntityCfg = SceneEntityCfg("heavy_box"),
    spanner_cfg: SceneEntityCfg = SceneEntityCfg("spanner"),
    alice_cfg: SceneEntityCfg = SceneEntityCfg("alice"),
):
    """设置场景用于 grasp_spanner 测试

    初始状态：
    - 重箱子在正确位置，有小随机
    - 箱盖已打开
    - 扳手在重箱子内（可见）
    - 轻箱子隐藏
    - Alice 隐藏

    成功条件：leave_spanner (扳手被抓起离开箱子)

    注意：switch_heavybox 状态由 env_proxy 在主进程中管理
    """
    box: Articulation = env.scene[box_cfg.name]
    heavy_box: Articulation = env.scene[heavy_box_cfg.name]
    spanner = env.scene[spanner_cfg.name]
    alice = env.scene[alice_cfg.name]

    hidden_pos = torch.tensor(
        [[100.0, 100.0, -50.0, 1.0, 0.0, 0.0, 0.0]], device=env.device
    )

    for cur_env in env_ids.tolist():
        env_id_tensor = torch.tensor([cur_env], device=env.device)

        heavy_x = 1.25 + random.uniform(-0.03, 0.03)
        heavy_y = -3.4 + random.uniform(-0.02, 0.02)
        heavy_z = 2.9
        heavy_yaw = random.uniform(-0.1, 0.1)

        heavy_quat = math_utils.quat_from_euler_xyz(
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([heavy_yaw], device=env.device),
        )
        heavy_pose = torch.tensor(
            [
                [
                    heavy_x,
                    heavy_y,
                    heavy_z,
                    heavy_quat[0, 0].item(),
                    heavy_quat[0, 1].item(),
                    heavy_quat[0, 2].item(),
                    heavy_quat[0, 3].item(),
                ]
            ],
            device=env.device,
        )
        heavy_pose[:, :3] += env.scene.env_origins[cur_env, :3]
        heavy_box.write_root_pose_to_sim(heavy_pose, env_ids=env_id_tensor)
        heavy_box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )

        # 2. 打开箱盖（同时设置 target 和 state）
        joint_indices, _ = heavy_box.find_joints("boxjoint")
        if len(joint_indices) > 0:
            joint_pos = torch.full((1, len(joint_indices)), 0.33, device=env.device)
            joint_vel = torch.zeros((1, len(joint_indices)), device=env.device)
            heavy_box.set_joint_position_target(
                joint_pos, joint_ids=joint_indices, env_ids=env_id_tensor
            )
            heavy_box.write_joint_state_to_sim(
                joint_pos, joint_vel, joint_ids=joint_indices, env_ids=env_id_tensor
            )

        # 3. 扳手放在重箱子内（使用正确的相对位置）
        spanner_rel_pos = torch.tensor([0.0, -0.04, 0.001], device=env.device)
        spanner_rel_rot = math_utils.quat_from_euler_xyz(
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([math.pi / 2], device=env.device),
        )
        spanner_pos = heavy_pose[:, :3] - spanner_rel_pos.unsqueeze(0)
        spanner_quat = math_utils.quat_mul(heavy_quat, spanner_rel_rot)
        spanner_pose = torch.cat([spanner_pos, spanner_quat], dim=-1)
        spanner.write_root_pose_to_sim(spanner_pose, env_ids=env_id_tensor)
        spanner.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )

        # 4. 隐藏轻箱子（移到远处并关闭盖子）
        box.write_root_pose_to_sim(hidden_pos, env_ids=env_id_tensor)
        box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )
        # 轻箱子的关节也需要设置
        box_joint_indices, _ = box.find_joints("boxjoint")
        if len(box_joint_indices) > 0:
            box_joint_pos = torch.zeros((1, len(box_joint_indices)), device=env.device)
            box_joint_vel = torch.zeros((1, len(box_joint_indices)), device=env.device)
            box.set_joint_position_target(
                box_joint_pos, joint_ids=box_joint_indices, env_ids=env_id_tensor
            )
            box.write_joint_state_to_sim(
                box_joint_pos,
                box_joint_vel,
                joint_ids=box_joint_indices,
                env_ids=env_id_tensor,
            )

        # 5. 隐藏 Alice
        alice.write_root_pose_to_sim(hidden_pos, env_ids=env_id_tensor)
        alice.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device), env_ids=env_id_tensor
        )


def setup_scene_for_long_sequence(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    box_cfg: SceneEntityCfg = SceneEntityCfg("box"),
    spanner_cfg: SceneEntityCfg = SceneEntityCfg("spanner"),
    heavy_box_cfg: SceneEntityCfg = SceneEntityCfg("heavy_box"),
    alice_cfg: SceneEntityCfg = SceneEntityCfg("alice"),
):
    """设置场景用于 long_sequence 测试（move_box + open_box + grasp_spanner）

    初始状态（和 move_box 完全相同）：
    - 轻箱子 (box) 在随机位置，方向需要调整
    - 扳手隐藏（不在箱子里）
    - 箱盖关闭
    - 重箱子隐藏
    - Alice 隐藏

    流程：
    1. move_box 完成后，skill 会调用 switch_to_heavy_box()
    2. switch_to_heavy_box() 会把重箱子移到轻箱子位置，并把 spanner 放进去
    3. 然后继续 open_box 和 grasp_spanner

    成功条件：顺序完成 move_box → open_box → grasp_spanner（由 agent 判断）

    注意：switch_heavybox 状态由 env_proxy 在主进程中管理
    """
    # long_sequence 的初始状态和 move_box 完全一样
    setup_scene_for_move_box(
        env, env_ids, box_cfg, spanner_cfg, heavy_box_cfg, alice_cfg
    )


def setup_scene_by_mode(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
):
    """根据当前测试场景模式设置场景

    调用此函数会根据 _test_scene_mode 全局变量的值选择合适的场景设置。
    """
    mode = get_test_scene_mode()

    if mode is None or mode == "full_task":
        # 完整任务使用默认的 reset 事件
        return
    elif mode == "move_box":
        # move_box 只测试移动箱子，不需要扳手
        setup_scene_for_move_box(env, env_ids)
    elif mode == "open_box":
        setup_scene_for_open_box(env, env_ids)
    elif mode == "grasp_spanner":
        setup_scene_for_grasp_spanner(env, env_ids)
    elif mode == "long_sequence":
        # 长序列测试：需要从 move_box 开始，但之后要 open_box 和 grasp_spanner
        # 所以需要扳手在箱子里
        setup_scene_for_long_sequence(env, env_ids)
    else:
        print(f"[ur5_move_events] Unknown test scene mode: {mode}")
