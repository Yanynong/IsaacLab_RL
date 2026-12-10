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


# Legacy root-to-geometry-center offset retained for coordinate diagnostics and
# external import compatibility. RL/task predicates use root_com_pos_w directly.
BATTERY_GEOMETRY_CENTER_OFFSET_B = (-0.04250550, -0.08226776, 0.13527799)
# Successful trial-0 endpoint expressed at the Battery geometry/COM center.
BATTERY_SUCCESS_CENTER_W = (1.435, -3.257, 2.858)
BATTERY_SUCCESS_BOX_SIZE = (0.10, 0.035, 0.03)


def _controlled_gripper_joint_pos(robot: Articulation) -> torch.Tensor:
    """Return the two finger joints directly commanded by the gripper action."""

    joint_ids, _ = robot.find_joints(["finger_joint_1", "finger_joint_2"], preserve_order=True)
    if len(joint_ids) != 2:
        raise RuntimeError(f"Expected finger_joint_1/2, found joint ids {joint_ids} in {robot.joint_names}.")
    return robot.data.joint_pos[:, joint_ids]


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


def _draw_success_region(
    env: ManagerBasedRLEnv,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
    box_size: tuple[float, float, float],
    inside_box: torch.Tensor,
) -> None:
    """Draw the success box red outside and green when the Battery COM enters it."""

    if not env.sim.has_gui():
        if not getattr(env, "_battery_success_region_gui_warning_printed", False):
            print("[battery_success_region] skipped: env.sim.has_gui() is False", flush=True)
            setattr(env, "_battery_success_region_gui_warning_printed", True)
        return

    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    outside_marker = getattr(env, "_battery_success_region_outside_marker", None)
    inside_marker = getattr(env, "_battery_success_region_inside_marker", None)
    if outside_marker is None or inside_marker is None:
        outside_marker = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/BatterySuccessRegionOutside",
                markers={
                    "outside": sim_utils.CuboidCfg(
                        size=(1.0, 1.0, 1.0),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(1.0, 0.05, 0.05),
                            emissive_color=(0.35, 0.0, 0.0),
                            opacity=0.22,
                        ),
                    ),
                },
            )
        )
        inside_marker = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/BatterySuccessRegionInside",
                markers={
                    "inside": sim_utils.CuboidCfg(
                        size=(1.0, 1.0, 1.0),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.05, 1.0, 0.05),
                            emissive_color=(0.0, 0.35, 0.0),
                            opacity=0.22,
                        ),
                    ),
                },
            )
        )
        setattr(env, "_battery_success_region_outside_marker", outside_marker)
        setattr(env, "_battery_success_region_inside_marker", inside_marker)
        print(
            "[battery_success_region] enabled: red=COM outside box, green=COM inside box "
            f"size={box_size} center_w={target_pos_w.detach().cpu().tolist()}",
            flush=True,
        )

    scales = torch.tensor(box_size, device=env.device, dtype=target_pos_w.dtype).unsqueeze(0)
    outside_mask = ~inside_box
    if torch.any(outside_mask):
        outside_marker.set_visibility(True)
        outside_marker.visualize(
            translations=target_pos_w[outside_mask],
            orientations=target_quat_w[outside_mask],
            scales=scales.expand(int(torch.count_nonzero(outside_mask).item()), -1),
        )
    else:
        outside_marker.set_visibility(False)

    if torch.any(inside_box):
        inside_marker.set_visibility(True)
        inside_marker.visualize(
            translations=target_pos_w[inside_box],
            orientations=target_quat_w[inside_box],
            scales=scales.expand(int(torch.count_nonzero(inside_box).item()), -1),
        )
    else:
        inside_marker.set_visibility(False)


def battery_in_placement_region(
    env: ManagerBasedRLEnv,
    battery_cfg: SceneEntityCfg = SceneEntityCfg("battery"),
    success_center: tuple[float, float, float] = BATTERY_SUCCESS_CENTER_W,
    success_box_size: tuple[float, float, float] = BATTERY_SUCCESS_BOX_SIZE,
) -> torch.Tensor:
    """Geometry-only drop protection, using the same COM box as task success."""
    env = getattr(env, "unwrapped", env)
    position = env.scene[battery_cfg.name].data.root_com_pos_w
    center = position.new_tensor(success_center)
    half_extents = position.new_tensor(success_box_size) * 0.5
    return torch.all(torch.abs(position - center) < half_extents, dim=1)


def battery_in_place_region(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    battery_cfg: SceneEntityCfg = SceneEntityCfg("battery"),
    success_center: tuple[float, float, float] = BATTERY_SUCCESS_CENTER_W,
    success_box_size: tuple[float, float, float] = BATTERY_SUCCESS_BOX_SIZE,
    gripper_open_threshold: float = 0.15,
    max_lin_speed: float | None = 0.25,
    max_ang_speed: float | None = 3.0,
    visualize_success_region: bool = False,
) -> torch.Tensor:
    """Check whether the battery center is inside the recorded terminal box.

    Both the live battery position and ``success_center`` refer to the visible
    geometry center, not the offset PhysX rigid root. ``success_box_size``
    contains full world-axis-aligned lengths, not half-extents.
    """

    robot: Articulation = env.scene[robot_cfg.name]
    battery: RigidObject = env.scene[battery_cfg.name]

    target_pos_w = torch.tensor(
        success_center,
        device=env.device,
        dtype=battery.data.root_com_pos_w.dtype,
    ).unsqueeze(0).expand(env.num_envs, -1)
    target_quat_w = torch.zeros(env.num_envs, 4, device=env.device, dtype=battery.data.root_com_pos_w.dtype)
    target_quat_w[:, 0] = 1.0
    # Use COM geometry consistently for success and placement drop protection.
    inside_box = battery_in_placement_region(
        env, battery_cfg=battery_cfg, success_center=success_center, success_box_size=success_box_size
    )
    if visualize_success_region:
        _draw_success_region(env, target_pos_w, target_quat_w, success_box_size, inside_box)

    gripper_open = torch.all(torch.abs(_controlled_gripper_joint_pos(robot)) < gripper_open_threshold, dim=1)
    placed = inside_box & gripper_open
    if max_lin_speed is not None:
        placed = placed & (torch.linalg.norm(battery.data.root_lin_vel_w, dim=1) < max_lin_speed)
    if max_ang_speed is not None:
        placed = placed & (torch.linalg.norm(battery.data.root_ang_vel_w, dim=1) < max_ang_speed)
    return placed


def _training_battery_placed_stable(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    battery_cfg: SceneEntityCfg = SceneEntityCfg("battery"),
    success_center: tuple[float, float, float] = BATTERY_SUCCESS_CENTER_W,
    success_box_size: tuple[float, float, float] = BATTERY_SUCCESS_BOX_SIZE,
    gripper_open_threshold: float = 0.15,
    max_lin_speed: float | None = 0.25,
    max_ang_speed: float | None = 3.0,
    required_stable_steps: int = 10,
    visualize_success_region: bool = False,
) -> torch.Tensor:
    """Terminate successfully after the battery stays placed for consecutive steps."""

    in_place = battery_in_place_region(
        env,
        robot_cfg=robot_cfg,
        battery_cfg=battery_cfg,
        success_center=success_center,
        success_box_size=success_box_size,
        gripper_open_threshold=gripper_open_threshold,
        max_lin_speed=max_lin_speed,
        max_ang_speed=max_ang_speed,
        visualize_success_region=visualize_success_region,
    )

    counter_name = "_battery_place_success_counter"
    counter = getattr(env, counter_name, None)
    if counter is None or counter.shape[0] != env.num_envs:
        counter = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    # The env increments episode_length_buf before termination computation. A
    # value of 1 means this is the first computed step after reset.
    counter[env.episode_length_buf <= 1] = 0
    counter[in_place] += 1
    counter[~in_place] = 0
    setattr(env, counter_name, counter)

    return counter >= required_stable_steps


def battery_far_from_closed_gripper(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    battery_cfg: SceneEntityCfg = SceneEntityCfg("battery"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    gripper_action_term: str = "gripper_action",
    gripper_closed_threshold: float = 0.35,
    dropped_ee_distance: float = 0.35,
    debug: bool = False,
) -> torch.Tensor:
    """Terminate when a still-commanded-closed gripper is too far from the battery.

    An explicit open command suppresses this term immediately, even while the
    physical finger joints are still opening. Deliberate releases are handled
    by :func:`battery_release_failed` instead.
    """

    robot: Articulation = env.scene[robot_cfg.name]
    battery: RigidObject = env.scene[battery_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    ee_pos_w = ee_frame.data.target_pos_w[:, 0, :]
    battery_com_pos_w = battery.data.root_com_pos_w
    ee_distance = torch.linalg.norm(battery_com_pos_w - ee_pos_w, dim=1)

    gripper_closed = torch.all(
        torch.abs(_controlled_gripper_joint_pos(robot)) > gripper_closed_threshold,
        dim=1,
    )
    gripper_term = env.action_manager.get_term(gripper_action_term)
    gripper_raw_action = gripper_term.raw_actions[:, 0]
    close_commanded = gripper_raw_action < 0.0
    too_far = ee_distance > dropped_ee_distance
    failed = close_commanded & gripper_closed & too_far
    if debug:
        for env_id in torch.nonzero(failed, as_tuple=False).flatten().tolist():
            print(
                f"[battery_dropped] env={env_id} ee_distance={float(ee_distance[env_id]):.4f} "
                f"distance_threshold={dropped_ee_distance:.4f} "
                f"gripper_action={float(gripper_raw_action[env_id]):+.4f} "
                f"finger_joint_pos={_controlled_gripper_joint_pos(robot)[env_id].detach().cpu().tolist()} "
                f"closed_threshold={gripper_closed_threshold:.4f} "
                "reason=closed_gripper_too_far",
                flush=True,
            )
    return failed


def battery_release_failed(
    env: ManagerBasedRLEnv,
    battery_cfg: SceneEntityCfg = SceneEntityCfg("battery"),
    min_lift_height: float = 0.03,
    gripper_action_term: str = "gripper_action",
    grace_steps_after_release: int = 150,
    success_term_name: str = "success",
    debug: bool = False,
) -> torch.Tensor:
    """Terminate if no success occurs within a fixed window after releasing a lifted battery.

    Failed grasp attempts are ignored because the state machine is armed only
    after the battery has physically risen above its reset height. Once armed,
    a positive raw binary gripper action is the explicit open/release command.
    """

    battery: RigidObject = env.scene[battery_cfg.name]
    # Terminations are computed after episode_length_buf is incremented, so 1
    # is exactly the first physics-control step of a new episode.
    first_step_mask = env.episode_length_buf == 1

    battery_com_pos_w = battery.data.root_com_pos_w
    initial_pos_name = "_battery_release_initial_com_pos_w"
    initial_pos = getattr(env, initial_pos_name, None)
    if initial_pos is None or initial_pos.shape != battery_com_pos_w.shape:
        initial_pos = battery_com_pos_w.clone()
    initial_pos[first_step_mask] = battery_com_pos_w[first_step_mask]

    lifted = battery_com_pos_w[:, 2] > initial_pos[:, 2] + min_lift_height
    armed_name = "_battery_release_armed"
    armed = getattr(env, armed_name, None)
    if armed is None or armed.shape[0] != env.num_envs:
        armed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    armed[first_step_mask] = False
    newly_armed = lifted & ~armed
    armed |= lifted

    gripper_term = env.action_manager.get_term(gripper_action_term)
    gripper_raw_action = gripper_term.raw_actions[:, 0]
    open_commanded = gripper_raw_action >= 0.0

    released_name = "_battery_release_started"
    release_started = getattr(env, released_name, None)
    if release_started is None or release_started.shape[0] != env.num_envs:
        release_started = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    release_started[first_step_mask] = False
    newly_released = armed & open_commanded & ~release_started
    release_started |= newly_released

    counter_name = "_battery_release_failure_counter"
    release_counter = getattr(env, counter_name, None)
    if release_counter is None or release_counter.shape[0] != env.num_envs:
        release_counter = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    release_counter[first_step_mask] = 0
    release_counter[release_started] += 1

    success_now = getattr(env, "_pixelsac_last_success", None)
    if success_now is None:
        success_now = env.termination_manager.get_term(success_term_name)

    failed = release_started & (release_counter >= grace_steps_after_release) & ~success_now

    if debug:
        debug_mask = newly_armed | newly_released | failed
        for env_id in torch.nonzero(debug_mask, as_tuple=False).flatten().tolist():
            event = "armed"
            if bool(newly_released[env_id]):
                event = "released"
            if bool(failed[env_id]):
                event = "FAILED"
            print(
                f"[battery_release_failed] env={env_id} event={event} "
                f"episode_step={int(env.episode_length_buf[env_id])} "
                f"armed={bool(armed[env_id])} open_commanded={bool(open_commanded[env_id])} "
                f"gripper_action={float(gripper_raw_action[env_id]):+.4f} "
                f"lift_height={float((battery_com_pos_w[env_id, 2] - initial_pos[env_id, 2])):.4f} "
                f"release_steps={int(release_counter[env_id])}/{grace_steps_after_release} "
                f"success={bool(success_now[env_id])} "
                f"battery_com_xyz={battery_com_pos_w[env_id].detach().cpu().tolist()}",
                flush=True,
            )

    setattr(env, initial_pos_name, initial_pos)
    setattr(env, armed_name, armed)
    setattr(env, released_name, release_started)
    setattr(env, counter_name, release_counter)
    return failed


def reset_pixelsac_episode_state(env):
    """Clear per-attempt counters without moving any scene object."""
    for name in ("_battery_place_success_counter", "_pixelsac_success_step", "_pixelsac_last_success",
                 "_battery_release_initial_com_pos_w", "_battery_release_armed",
                 "_battery_release_started", "_battery_release_failure_counter"):
        if hasattr(env, name):
            delattr(env, name)


def battery_placed_stable(env, **kwargs):
    """Count at most once per simulator control step, including repeated queries."""
    env = getattr(env, "unwrapped", env)
    step = int(env.common_step_counter)
    if getattr(env, "_pixelsac_success_step", None) != step:
        env._pixelsac_last_success = _training_battery_placed_stable(env, **kwargs)
        env._pixelsac_success_step = step
    return env._pixelsac_last_success


def battery_placed_stable_no_velocity(env, **kwargs):
    """Require COM in the training box and open controlled fingers for ten steps.

    Speed buffers are deliberately not read: neither linear nor angular velocity
    participates in this deployment success predicate.
    """
    return battery_placed_stable(env, max_lin_speed=None, max_ang_speed=None, **kwargs)
