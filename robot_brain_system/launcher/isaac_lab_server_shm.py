#!/usr/bin/env python3
"""
Isaac Lab Server - Pure Environment Server (Shared Memory + Unix Socket).
This script provides ONLY environment operations - no skill management, no robot_brain_system dependencies.
AppLauncher is imported first before any other packages.
"""

import argparse
import functools
import json
import os
import pickle
import socket
import struct
import sys
import time
from typing import Any, Dict, Optional
from multiprocessing import shared_memory


class BatteryDropDetector:
    """Track a grasp-lift-separation sequence without mutating the scene.

    The detector is intentionally independent from Isaac/torch so its state
    transitions can be unit-tested without starting Isaac Sim.  A drop is only
    armed after the battery has been close to a closed gripper and lifted above
    the height observed when the assemble skill started.  This prevents normal
    approach motion from being classified as a drop. Commanded releases and
    the target placement region protect normal placement before stable success.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        grasp_distance_threshold: float = 0.20,
        release_distance_threshold: float = 0.08,
        lift_height_threshold: float = 0.04,
        fall_distance_threshold: float = 0.03,
        consecutive_steps: int = 1,
    ):
        self.enabled = bool(enabled)
        self.grasp_distance_threshold = float(grasp_distance_threshold)
        self.release_distance_threshold = float(release_distance_threshold)
        self.lift_height_threshold = float(lift_height_threshold)
        self.fall_distance_threshold = float(fall_distance_threshold)
        self.consecutive_steps = max(int(consecutive_steps), 1)
        self.reset(0.0, active=False)

    def reset(self, initial_height: float, *, active: bool = True) -> None:
        self.active = bool(active and self.enabled)
        self.initial_height = float(initial_height)
        self.peak_height = float(initial_height)
        self.seen_grasp = False
        self.armed = False
        self.drop_steps = 0
        self.drop_reported = False
        self.force_drop_pending = False
        self.release_started = False
        self.release_height = None
        self.drop_suppression_reason = None

    def request_forced_drop(self) -> bool:
        # Manual injection is only meaningful after the detector has observed
        # a real grasp followed by a lift.  Do not let a test command turn an
        # arbitrary approach pose into a false recovery episode.
        if not self.active or not self.armed or self.release_started:
            return False
        self.force_drop_pending = True
        return True

    def update(
        self,
        *,
        distance_to_gripper: float,
        height: float,
        gripper_closed: bool,
        placement_success: bool = False,
        gripper_open_commanded: bool = False,
        placement_region_reached: bool = False,
    ) -> bool:
        if not self.active or self.drop_reported:
            return False

        height = float(height)
        distance_to_gripper = float(distance_to_gripper)
        self.peak_height = max(self.peak_height, height)
        self.drop_suppression_reason = None

        # A manual /drop_battery command is authoritative.  The physical
        # separation is still applied by the server command, while this flag
        # makes the recovery transition deterministic on the next action step.
        if self.force_drop_pending:
            self.force_drop_pending = False
            self.drop_reported = True
            self.active = False
            return True

        # A valid released placement must never be mistaken for a drop.
        if placement_success:
            self.active = False
            return False

        held_now = (
            bool(gripper_closed)
            and distance_to_gripper <= self.grasp_distance_threshold
            and not gripper_open_commanded
        )
        if held_now:
            self.seen_grasp = True

        if (
            self.seen_grasp
            and height >= self.initial_height + self.lift_height_threshold
        ):
            self.armed = True

        # The commanded opening is authoritative even while the physical
        # fingers still look closed. Latch the release across later close
        # commands during retreat; a new nearby grasp AND lift must re-arm it.
        if self.armed and gripper_open_commanded and not self.release_started:
            self.release_started = True
            self.release_height = height
        if self.release_started:
            if held_now and height >= self.release_height + self.lift_height_threshold:
                self.release_started = False
                self.initial_height = self.release_height
                self.peak_height = height
                self.drop_steps = 0
            else:
                self.drop_steps = 0
                self.drop_suppression_reason = "intentional_release"
                return False

        # Normal lowering into the charger may satisfy distance/fall thresholds
        # before the gripper opens or the stable-success counter reaches ten.
        # This is only a drop guard; it never declares task success.
        if placement_region_reached:
            self.drop_steps = 0
            self.drop_suppression_reason = "placement_region"
            return False

        separated = distance_to_gripper >= self.release_distance_threshold
        fell_from_peak = (
            self.peak_height - height >= self.fall_distance_threshold
        )
        if self.armed and separated and fell_from_peak:
            self.drop_steps += 1
        else:
            self.drop_steps = 0

        if self.drop_steps >= self.consecutive_steps:
            self.drop_reported = True
            self.active = False
            return True
        return False


def battery_near_charger(
    env, xy_radius: float = 0.18, z_threshold: float = 0.08,
    charger_z_offset: float = 0.0,
):
    """Original placement geometry shared by business success and the drop guard."""
    import torch

    task_env = getattr(env, "unwrapped", env)
    charger_pos_local = torch.tensor([1.52645, -3.35, 2.79005], device=task_env.device)
    charger_pos_w = task_env.scene.env_origins[:, :3] + charger_pos_local
    pos_diff = task_env.scene["battery"].data.root_pos_w - charger_pos_w
    return ((torch.linalg.norm(pos_diff[:, :2], dim=1) < xy_radius)
            & (torch.abs(pos_diff[:, 2] - charger_z_offset) < z_threshold))


def release_gripper_and_drop_battery(
    env, *, z_offset: float, downward_velocity: float, inject_drop: bool = True,
    require_handle_release: bool = False,
) -> dict:
    """Release at the current arm pose, then finish opening without VLA steps.

    Resolve everything before changing targets.  Once release starts, report an
    accepted command even if physical opening fails: resuming the interrupted
    action chunk against a partially changed scene would be incorrect.
    With inject_drop=False, only the gripper is controlled; battery pose and
    velocity are never written.
    """
    import torch

    robot = env.scene["robot"]
    battery = env.scene["battery"] if inject_drop else None
    contact_sensor = env.scene["contact_sensor"] if require_handle_release else None
    gripper_action = env.action_manager.get_term("gripper_action")
    driver_ids, _ = robot.find_joints("finger_joint_.*")
    if len(driver_ids) == 0:
        raise RuntimeError("No finger_joint_* gripper drivers found")
    held_joint_pos = robot.data.joint_pos.clone()
    held_joint_vel = torch.zeros_like(held_joint_pos)
    if robot.data.joint_pos_target.shape != held_joint_pos.shape:
        raise RuntimeError("Robot joint targets do not match measured joint positions")
    open_action = torch.ones(
        (env.num_envs, gripper_action.action_dim),
        device=env.device,
        dtype=held_joint_pos.dtype,
    )
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if inject_drop:
        old_pos = battery.data.root_pos_w.clone()
        target_pos = old_pos.clone()
        target_pos[:, 2] -= z_offset
        target_pose = torch.cat((target_pos, battery.data.root_quat_w.clone()), dim=-1)
        target_velocity = torch.zeros(
            (env.num_envs, 6), device=env.device, dtype=target_pos.dtype
        )
        target_velocity[:, 2] = downward_velocity
    is_rendering = env.sim.has_gui() or env.sim.has_rtx_sensors()
    result = {
        "success": True,
        "release_started": True,
        "battery_dropped": False,
        "z_offset": z_offset,
        "downward_velocity": downward_velocity,
        "gripper_open": False,
        "gripper_control_steps": 0,
        "gripper_stable_steps": 0,
        "gripper_driver_error": None,
    }
    if inject_drop:
        result["old_position"] = old_pos.detach().cpu().tolist()
        result["new_position"] = target_pos.detach().cpu().tolist()
    if require_handle_release:
        result.update(handle_released=False, handle_release_stable_steps=0,
                      handle_contact_force=None)
    try:
        # Retain all current joints, then let the configured binary action
        # replace only its gripper targets (including the inner fingers).
        robot.set_joint_position_target(held_joint_pos)
        robot.set_joint_velocity_target(held_joint_vel)
        gripper_action.process_actions(open_action)
        gripper_action.apply_actions()
        open_joint_targets = robot.data.joint_pos_target.clone()

        # Keep the original injection pose/velocity relative to command entry;
        # opening the gripper must not consume the requested drop displacement.
        if inject_drop:
            battery.write_root_pose_to_sim(target_pose, env_ids=env_ids)
            result["battery_dropped"] = True
            battery.write_root_velocity_to_sim(target_velocity, env_ids=env_ids)
        if hasattr(env.sim, "forward"):
            env.sim.forward()

        for control_step in range(1, 61):
            robot.set_joint_position_target(open_joint_targets)
            robot.set_joint_velocity_target(held_joint_vel)
            for _ in range(env.cfg.decimation):
                env._sim_step_counter += 1
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                if (
                    env._sim_step_counter % env.cfg.sim.render_interval == 0
                    and is_rendering
                ):
                    env.sim.render()
                env.scene.update(dt=env.physics_dt)

            driver_error = torch.max(
                torch.abs(
                    robot.data.joint_pos[:, driver_ids]
                    - open_joint_targets[:, driver_ids]
                )
            ).item()
            result["gripper_control_steps"] = control_step
            result["gripper_driver_error"] = driver_error
            if control_step >= 20 and driver_error <= 0.12:
                result["gripper_stable_steps"] += 1
            else:
                result["gripper_stable_steps"] = 0
            result["gripper_open"] = result["gripper_stable_steps"] >= 5
            if require_handle_release:
                # The configured sensor period is 0.2 s. Read a fresh contact
                # sample on every control step rather than counting a cached
                # zero-force sample five times.
                contact_sensor.update(0.0, force_recompute=True)
                forces = contact_sensor.data.force_matrix_w
                if forces is None or forces.numel() == 0 or not torch.isfinite(forces).all():
                    raise RuntimeError("Handle sensor has no valid filtered gripper contact forces")
                force = torch.linalg.vector_norm(forces, dim=-1).max().item()
                result["handle_contact_force"] = force
                if control_step >= 20 and driver_error <= 0.12 and force <= 0.1:
                    result["handle_release_stable_steps"] += 1
                else:
                    result["handle_release_stable_steps"] = 0
                result["handle_released"] = result["handle_release_stable_steps"] >= 5
            if result["gripper_open"] and (
                not require_handle_release or result["handle_released"]
            ):
                break
        if not result["gripper_open"]:
            result["gripper_open_error"] = (
                "Gripper did not open within 60 control steps; "
                f"main_driver_error={result['gripper_driver_error']:.5f}"
            )
        elif require_handle_release and not result["handle_released"]:
            result["handle_release_error"] = (
                "Handle contact did not clear within 60 control steps; "
                f"filtered_force={result['handle_contact_force']:.5f} N"
            )
    except Exception as exc:
        result["error"] = str(exc)
        result["gripper_open_error"] = str(exc)
    return result


def open_battery_gripper(env) -> dict:
    """Physically open the gripper at the current arm pose; never write battery state."""
    return release_gripper_and_drop_battery(
        env, z_offset=0.0, downward_velocity=0.0, inject_drop=False
    )


def capture_battery_box_root_pose(env):
    """Save the measured world-frame root pose once, after startup warm-up.

    The USD articulation root can be offset/rotated inside the spawned prim.
    cfg.init_state/default_root_state describe the spawn frame, so they cannot
    be used as the measured articulation root pose for this asset.
    """
    import torch

    saved = getattr(env, "_battery_box_initial_root_pose_w", None)
    if saved is not None:
        return saved.clone()
    box = env.scene["box"]
    pose = torch.cat((box.data.root_pos_w, box.data.root_quat_w), dim=-1).detach().clone()
    if pose.shape != (env.num_envs, 7) or not torch.isfinite(pose).all():
        raise RuntimeError("Invalid measured battery box root pose at startup")
    env._battery_box_initial_root_pose_w = pose
    return pose.clone()


def reset_battery_box_root(env) -> None:
    """Restore the startup world root pose; never add origins or write other assets."""
    import torch

    saved = getattr(env, "_battery_box_initial_root_pose_w", None)
    if saved is None:
        # A lazy snapshot here could save a box that has already been knocked
        # away. Never fall back to the spawn-frame default_root_state either.
        raise RuntimeError("Battery box startup root pose was not captured")
    box = env.scene["box"]
    pose = saved.clone()
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    box.write_root_pose_to_sim(pose, env_ids=env_ids)
    box.write_root_velocity_to_sim(
        torch.zeros((env.num_envs, 6), device=pose.device, dtype=pose.dtype), env_ids=env_ids
    )


def capture_battery_test_scene(env):
    """Freeze measured startup states, including USD offsets, once after warm-up."""
    import torch

    saved = getattr(env, "_battery_test_initial_scene", None)
    if saved is not None:
        return saved
    articulation_paths = [a.cfg.prim_path.rstrip("/") for a in env.scene.articulations.values()]
    saved = {"articulations": {}, "rigid_objects": {}, "decimation": env.cfg.decimation}
    for family in ("articulations", "rigid_objects"):
        for name, asset in getattr(env.scene, family).items():
            # The handle is also exposed as a rigid-object view of a box link.
            # Restore it through its articulation, never teleport a child twice.
            if family == "rigid_objects" and any(
                asset.cfg.prim_path.startswith(path + "/") for path in articulation_paths
            ):
                continue
            state = {"root_pose": torch.cat(
                (asset.data.root_pos_w, asset.data.root_quat_w), dim=-1
            ).detach().clone()}
            if family == "articulations":
                state["joint_pos"] = asset.data.joint_pos.detach().clone()
            if not all(torch.isfinite(value).all() for value in state.values()):
                raise RuntimeError(f"Invalid startup state for battery scene asset '{name}'")
            saved[family][name] = state
    env._battery_test_initial_scene = saved
    return saved


def set_battery_box_joint_state(env, target_joint_pos):
    import torch

    box = env.scene["box"]
    joint_ids, _ = box.find_joints("boxjoint")
    if not len(joint_ids):
        raise RuntimeError("Battery toolbox has no boxjoint")
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    positions = torch.full((env.num_envs, len(joint_ids)), float(target_joint_pos), device=env.device)
    velocities = torch.zeros_like(positions)
    box.set_joint_position_target(positions, joint_ids=joint_ids, env_ids=env_ids)
    box.set_joint_velocity_target(velocities, joint_ids=joint_ids, env_ids=env_ids)
    box.write_joint_state_to_sim(positions, velocities, joint_ids=joint_ids, env_ids=env_ids)


def refresh_battery_observation(env):
    """Render changed transforms, then explicitly invalidate all policy camera caches."""
    env.sim.forward()
    env.sim.render()
    env.scene.update(dt=0.0)
    for name in ("topcamera", "sidecamera", "wristcamera"):
        env.scene.sensors[name].update(0.0, force_recompute=True)
    env.obs_buf = env.observation_manager.compute()
    return env.obs_buf


def prepare_battery_test_scene(env, box_joint_pos):
    """Restore every dynamic asset before any physics step; publish only fresh images."""
    import torch

    saved = getattr(env, "_battery_test_initial_scene", None)
    if saved is None:
        raise RuntimeError("Battery test startup scene was not captured")
    env.cfg.decimation = saved["decimation"]
    env.reset()  # Reset task managers/events without advancing physics.
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    for family in ("articulations", "rigid_objects"):
        for name, state in saved[family].items():
            asset = env.scene[name]
            asset.write_root_pose_to_sim(state["root_pose"].clone(), env_ids=env_ids)
            asset.write_root_velocity_to_sim(torch.zeros((env.num_envs, 6), device=env.device), env_ids=env_ids)
            if family == "articulations":
                pos = state["joint_pos"].clone()
                vel = torch.zeros_like(pos)
                asset.write_joint_state_to_sim(pos, vel, env_ids=env_ids)
                asset.set_joint_position_target(pos, env_ids=env_ids)
                asset.set_joint_velocity_target(vel, env_ids=env_ids)
                asset.set_joint_effort_target(torch.zeros_like(pos), env_ids=env_ids)
    set_battery_box_joint_state(env, box_joint_pos)
    env.scene.write_data_to_sim()
    observation = refresh_battery_observation(env)
    return observation, {"success": True}


def dynamic_set_attr(obj: object, kwargs: dict, path: list = []):
    """Dynamically set attributes on an object from a nested dictionary."""
    if kwargs is None:
        return

    for k, v in kwargs.items():
        if hasattr(obj, k):
            attr = getattr(obj, k)
            if isinstance(v, dict) and hasattr(attr, "__dict__"):
                next_path = path.copy()
                next_path.append(k)
                dynamic_set_attr(attr, v, next_path)
            else:
                try:
                    current_val = getattr(obj, k)
                    if isinstance(
                        current_val, (int, float, bool, str)
                    ) and not isinstance(v, type(current_val)):
                        # Type conversion if needed
                        v = type(current_val)(v)
                    setattr(obj, k, v)
                    print(f"Set {'.'.join(path + [k])} from {getattr(obj, k)} to {v}")
                except Exception as e:
                    print(f"Error setting attribute {'.'.join(path + [k])}: {e}")
        else:
            print(f"Warning: Attribute {k} not found in {'.'.join(path)}")


def with_time(func):
    """
    一个用于测量函数执行时间的简单装饰器。
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        start_time = time.perf_counter()
        result = func(self, *args, **kwargs)
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        print(f"⏱️  Function '{func.__name__}' executed in {elapsed:.4f} seconds")
        return result

    return wrapper


# Shared Memory Manager
class SharedMemoryManager:
    """Manager for shared memory buffers used for high-performance data transfer."""

    def __init__(self, name_prefix: str):
        self.name_prefix = name_prefix
        self.shm_obs: shared_memory.SharedMemory | None = None
        self.shm_action: shared_memory.SharedMemory | None = None
        self.shm_metadata: shared_memory.SharedMemory | None = None

    def create_buffers(
        self,
        obs_size: int = 10 * 1024 * 1024,
        action_size: int = 16 * 1024,
        metadata_size: int = 4096,
    ):
        """Create shared memory buffers (server side)."""
        self.shm_obs = shared_memory.SharedMemory(
            name=f"{self.name_prefix}_obs", create=True, size=obs_size
        )
        self.shm_action = shared_memory.SharedMemory(
            name=f"{self.name_prefix}_action", create=True, size=action_size
        )
        self.shm_metadata = shared_memory.SharedMemory(
            name=f"{self.name_prefix}_metadata", create=True, size=metadata_size
        )
        # Initialize metadata
        self._write_metadata({"ready": False, "obs_size": 0, "action_size": 0})

    def cleanup(self):
        """Clean up shared memory buffers."""
        for shm in [self.shm_obs, self.shm_action, self.shm_metadata]:
            if shm:
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    pass

    def _write_metadata(self, metadata: Dict[str, Any]):
        """Write metadata to shared memory."""
        if not self.shm_metadata:
            raise RuntimeError("Metadata shared memory not initialized")
        data = pickle.dumps(metadata)
        size = len(data)
        self.shm_metadata.buf[:4] = struct.pack("!I", size)
        self.shm_metadata.buf[4 : 4 + size] = data

    def write_observation(self, obs_data: Any):
        """Write observation to shared memory."""
        if not self.shm_obs:
            raise RuntimeError("Observation shared memory not initialized")
        data = pickle.dumps(obs_data)
        size = len(data)
        if size > len(self.shm_obs.buf) - 4:
            raise ValueError(
                f"Observation too large: {size} > {len(self.shm_obs.buf) - 4}"
            )
        self.shm_obs.buf[:4] = struct.pack("!I", size)
        self.shm_obs.buf[4 : 4 + size] = data

    def read_action(self) -> Any:
        """Read action from shared memory."""
        if not self.shm_action:
            raise RuntimeError("Action shared memory not initialized")
        size = struct.unpack("!I", bytes(self.shm_action.buf[:4]))[0]
        if size == 0:
            return None
        data = bytes(self.shm_action.buf[4 : 4 + size])
        return pickle.loads(data)


def send_message(sock: socket.socket, message: Dict[str, Any]) -> None:
    """Send a message with length prefix via Unix socket."""
    data = pickle.dumps(message)
    length = struct.pack("!I", len(data))
    sock.sendall(length + data)


def receive_message(sock: socket.socket) -> Dict[str, Any]:
    """Receive a message with length prefix via Unix socket."""
    # Read 4-byte length prefix
    raw_length = b""
    while len(raw_length) < 4:
        chunk = sock.recv(4 - len(raw_length))
        if not chunk:
            raise ConnectionError("Socket connection closed")
        raw_length += chunk

    length = struct.unpack("!I", raw_length)[0]

    # Read the message data
    data = b""
    while len(data) < length:
        chunk = sock.recv(min(length - len(data), 4096))
        if not chunk:
            raise ConnectionError("Socket connection closed")
        data += chunk

    return pickle.loads(data)


def main():
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from robot_brain_system.bootstrap import activate_local_extensions

    activate_local_extensions()
    parser = argparse.ArgumentParser(description="Isaac Lab Pure Environment Server")
    parser.add_argument("--socket", type=str, required=True, help="Unix socket path")
    parser.add_argument(
        "--config", type=str, required=True, help="JSON config file path"
    )
    parser.add_argument(
        "--shm-name", type=str, required=True, help="Shared memory name prefix"
    )
    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        sim_config = json.load(f)

    print("[IsaacLabServer] Starting PURE environment server")
    print(f"[IsaacLabServer] Unix socket: {args.socket}")
    print(f"[IsaacLabServer] Shared memory prefix: {args.shm_name}")
    print(f"[IsaacLabServer] Config: {sim_config}")

    # === CRITICAL: Import AppLauncher FIRST ===
    try:
        from omegaconf import OmegaConf
        from isaaclab.app import AppLauncher
    except ImportError as e:
        print(f"[IsaacLabServer] FATAL: Failed to import isaaclab.app: {e}")
        sys.exit(1)

    # Convert config and create AppLauncher
    app_launcher_params = OmegaConf.create(sim_config)
    app_launcher_params = OmegaConf.to_container(app_launcher_params, resolve=True)
    skill_cfgs = app_launcher_params.pop("skills", {})
    app_launcher = AppLauncher(app_launcher_params)
    simulation_app = app_launcher.app

    print("[IsaacLabServer] AppLauncher initialized successfully")

    # Now import everything else
    import torch
    import numpy as np
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab.managers import TerminationTermCfg
    from isaaclab.assets.articulation import Articulation

    # Import known termination helpers used by skills (extend as needed)
    try:
        from isaaclab_tasks.manager_based.manipulation.move_rot_0923.mdp import (
            lift_eef,
            leave_spanner,
            box_open,
        )
    except Exception:
        # If these are not available in this install, we'll warn and continue
        lift_eef = leave_spanner = box_open = None
    from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
    from argparse import Namespace
    import gymnasium as gym
    import yaml

    # Initialize shared memory
    shm_manager = SharedMemoryManager(args.shm_name)
    # Increase action buffer to accommodate pickled Action objects that may
    # include small metadata. Default is set to 16KB to avoid occasional
    # "Action too large" errors when serialized actions exceed 1KB.
    shm_manager.create_buffers(action_size=16 * 1024)
    print("[IsaacLabServer] Shared memory buffers created")

    # Create Unix socket server
    server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    server_sock.bind(args.socket)
    server_sock.listen(1)

    print(f"[IsaacLabServer] Listening on Unix socket: {args.socket}")

    client_sock, _ = server_sock.accept()
    print("[IsaacLabServer] Client connected")

    env = None

    try:
        # Initialize environment
        cli_args = Namespace(**app_launcher_params)
        print("[IsaacLabServer] Initializing environment...")

        env_cfg = parse_env_cfg(
            cli_args.task,
            device=cli_args.device,
            num_envs=cli_args.num_envs,
            use_fabric=not cli_args.disable_fabric,
        )

        # Remove termination conditions (client will handle)
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None
        if hasattr(env_cfg, "terminations") and hasattr(
            env_cfg.terminations, "time_out"
        ):
            env_cfg.terminations.time_out = None

        # Load custom config if provided
        if hasattr(cli_args, "env_config_file") and cli_args.env_config_file:
            with open(cli_args.env_config_file, "r") as f:
                env_new_cfg = yaml.safe_load(f)
                dynamic_set_attr(env_cfg, env_new_cfg)
        print(f"[IsaacLabServer] Environment config: {env_cfg}")
        env = gym.make(cli_args.task, cfg=env_cfg)
        _env: DirectRLEnv | ManagerBasedRLEnv = env.unwrapped
        _sim = _env.sim
        _sim.set_camera_view((-2.08, -1.12, 3.95), (0.6, -2.0, 2.818))

        obs, info = env.reset()

        # Warm-up
        print("[IsaacLabServer] Starting environment warm-up...")
        if hasattr(_env, "action_manager") and hasattr(
            _env.action_manager, "total_action_dim"
        ):
            action_dim = _env.action_manager.total_action_dim
            zero_action = torch.zeros(
                (_env.num_envs, action_dim), device=_env.device, dtype=torch.float32
            )
            zero_action[..., -1] = 1  # Gripper open

            warmup_steps = getattr(cli_args, "warmup_steps", 10)
            for i in range(warmup_steps):
                obs, reward, terminated, truncated, info = env.step(zero_action)
                if (i + 1) % 5 == 0:
                    print(f"[IsaacLabServer] Warm-up step {i + 1}/{warmup_steps}")

            print(f"[IsaacLabServer] Warm-up complete after {warmup_steps} steps")

        if "battery" in _env.scene.keys() and "box" in _env.scene.keys():
            initial_box_pose = capture_battery_box_root_pose(_env)
            initial_scene = capture_battery_test_scene(_env)
            print(
                "[IsaacLabServer] Captured battery box startup world root pose: "
                f"{initial_box_pose.cpu().tolist()}"
            )
            print("[IsaacLabServer] Captured battery test startup assets: "
                  f"{list(initial_scene['articulations']) + list(initial_scene['rigid_objects'])}")

        # Helper function to prepare observation
        def _prepare_observation(obs_dict):
            """Prepare observation for shared memory transfer."""
            obs_dict_out = {}
            if isinstance(obs_dict, dict):
                for obs_key in obs_dict.keys():
                    obs_dict_out[obs_key] = {}
                    if isinstance(obs_dict[obs_key], dict):
                        for key, val in obs_dict[obs_key].items():
                            if isinstance(val, torch.Tensor):
                                obs_dict_out[obs_key][key] = val.detach().cpu()
                            else:
                                obs_dict_out[obs_key][key] = val

                    else:
                        value = obs_dict[obs_key]
                        obs_dict_out[obs_key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value

            return {
                "data": obs_dict_out,
                "metadata": {},
                "timestamp": time.time(),
            }

        # Prepare initial observation
        current_obs = obs
        latest_obs = _prepare_observation(current_obs)
        shm_manager.write_observation(latest_obs)
        print("[IsaacLabServer] Initial observation written to shared memory")

        # === Build success_item_map from config if provided ===
        success_item_map: Dict[str, Dict[str, Any]] = {}

        def _battery_box_open(env, joint_threshold: float = 0.1):
            task_env = getattr(env, "unwrapped", env)
            box = task_env.scene["box"]
            joint_indices, _ = box.find_joints("boxjoint")
            joint_index = joint_indices[0]
            return torch.abs(box.data.joint_pos[:, joint_index]) < joint_threshold

        def _battery_stacked_success(
            env,
            xy_radius: float = 0.18,
            z_threshold: float = 0.08,
            charger_z_offset: float = 0.0,
            gripper_threshold: float = 0.005,
        ):
            task_env = getattr(env, "unwrapped", env)
            robot = task_env.scene["robot"]

            # The charger is a volume asset, so success should mean the released
            # battery is near the charger body, not at a millimeter-accurate pose.
            # The configured charger origin is used as the center of this loose
            # placement region.
            near_charger = battery_near_charger(
                task_env, xy_radius=xy_radius, z_threshold=z_threshold,
                charger_z_offset=charger_z_offset,
            )

            gripper_open_val = torch.tensor([-0.03], device=task_env.device)
            near_charger = torch.logical_and(
                near_charger,
                robot.data.joint_pos[:, -1] - gripper_open_val < gripper_threshold,
            )
            near_charger = torch.logical_and(
                near_charger,
                robot.data.joint_pos[:, -2] - gripper_open_val < gripper_threshold,
            )
            if torch.any(near_charger):
                print("[IsaacLabServer] Battery near charger success detected")
            return near_charger

        # Helper to resolve a named success_item to a TerminationTermCfg
        def _resolve_success_item(name: str) -> Optional[TerminationTermCfg]:
            if not name:
                return None
            # Map common names to known functions
            mapping = {
                "box_open": box_open,
                "leave_spanner": leave_spanner,
                "lift_eef": lift_eef,
                "battery_box_open": _battery_box_open,
                "battery_stacked": _battery_stacked_success,
            }
            func = mapping.get(name)
            if func is None:
                # Try to import by dotted path if provided
                try:
                    components = name.split(".")
                    mod_name = ".".join(components[:-1])
                    fn_name = components[-1]
                    mod = __import__(mod_name, fromlist=[fn_name])
                    func = getattr(mod, fn_name)
                except Exception:
                    func = None

            if func is None:
                return None

            return TerminationTermCfg(func=func)

        # Populate from skill-specific configs
        for skill_name, cfg in skill_cfgs.items():
            if not isinstance(cfg, dict):
                continue
            si_name = cfg.get("success_item")
            if si_name:
                term = _resolve_success_item(si_name)
                if term:
                    success_item_map[skill_name] = {"success_item": term}
                else:
                    print(
                        f"[IsaacLabServer] Warning: unable to resolve success_item '{si_name}' for skill '{skill_name}'"
                    )

        if success_item_map:
            print(
                f"[IsaacLabServer] Registered success_item_map for skills: {list(success_item_map.keys())}"
            )

        assemble_skill_cfg = skill_cfgs.get("assemble_battery", {})
        if not isinstance(assemble_skill_cfg, dict):
            assemble_skill_cfg = {}
        battery_drop_cfg = assemble_skill_cfg.get("drop_detection", {})
        if not isinstance(battery_drop_cfg, dict):
            battery_drop_cfg = {}
        battery_drop_detector = BatteryDropDetector(
            enabled=battery_drop_cfg.get("enabled", True),
            grasp_distance_threshold=battery_drop_cfg.get(
                "grasp_distance_threshold", 0.20
            ),
            release_distance_threshold=battery_drop_cfg.get(
                "release_distance_threshold", 0.08
            ),
            lift_height_threshold=battery_drop_cfg.get(
                "lift_height_threshold", 0.04
            ),
            fall_distance_threshold=battery_drop_cfg.get(
                "fall_distance_threshold", 0.03
            ),
            consecutive_steps=battery_drop_cfg.get("consecutive_steps", 1),
        )
        battery_gripper_closed_threshold = float(
            battery_drop_cfg.get("gripper_closed_threshold", 0.10)
        )
        battery_manual_drop_z_offset = float(
            battery_drop_cfg.get("manual_drop_z_offset", 0.12)
        )
        battery_manual_drop_down_velocity = float(
            battery_drop_cfg.get("manual_drop_down_velocity", -0.50)
        )
        battery_stable_linear_velocity_threshold = float(
            battery_drop_cfg.get("stable_linear_velocity_threshold", 0.03)
        )
        battery_stable_angular_velocity_threshold = float(
            battery_drop_cfg.get("stable_angular_velocity_threshold", 0.20)
        )
        battery_stable_position_delta_threshold = float(
            battery_drop_cfg.get("stable_position_delta_threshold", 0.002)
        )
        battery_stable_consecutive_steps = max(
            int(battery_drop_cfg.get("stable_consecutive_steps", 8)), 1
        )
        battery_stable_max_control_steps = max(
            int(battery_drop_cfg.get("stable_max_control_steps", 180)), 1
        )

        def _battery_drop_measurements():
            """Return minimum gripper-frame distance, height and gripper state."""
            task_env = getattr(env, "unwrapped", env)
            robot = task_env.scene["robot"]
            battery = task_env.scene["battery"]
            ee_frame = task_env.scene["ee_frame"]
            battery_pos = battery.data.root_pos_w[0]
            # target_pos_w contains the gripper base followed by the right and
            # left finger frames in the battery task.  A held battery can be
            # far from the gripper base while still being close to a fingertip,
            # so use the minimum over every configured target frame.
            gripper_frame_pos = ee_frame.data.target_pos_w[0]
            distance = (
                torch.linalg.norm(
                    gripper_frame_pos - battery_pos.unsqueeze(0), dim=-1
                )
                .min()
                .item()
            )
            driver_ids, _ = robot.find_joints("finger_joint_.*")
            if len(driver_ids) == 0:
                raise RuntimeError("No finger_joint_* gripper drivers found")
            driver_pos = robot.data.joint_pos[0, driver_ids]
            gripper_closed = bool(
                torch.max(torch.abs(driver_pos)).item()
                >= battery_gripper_closed_threshold
            )
            return distance, battery_pos[2].item(), gripper_closed

        print(
            "[IsaacLabServer] Battery drop detection "
            f"enabled={battery_drop_detector.enabled}, "
            f"grasp_distance={battery_drop_detector.grasp_distance_threshold}, "
            f"release_distance={battery_drop_detector.release_distance_threshold}, "
            f"lift_height={battery_drop_detector.lift_height_threshold}, "
            f"fall_distance={battery_drop_detector.fall_distance_threshold}"
        )

        # Helper function to extract space info (handles Dict spaces)
        def _extract_space_info(space):
            """Extract space information, handling both Box and Dict spaces."""
            from gymnasium import spaces

            if isinstance(space, spaces.Dict):
                # Nested dictionary of spaces
                space_info = {"type": "Dict", "spaces": {}}
                for key, subspace in space.spaces.items():
                    space_info["spaces"][key] = _extract_space_info(subspace)
                return space_info
            elif isinstance(space, spaces.Box):
                # Box space
                return {
                    "type": "Box",
                    "shape": list(space.shape),
                    "dtype": str(space.dtype),
                    "low": float(space.low.flat[0]) if space.low.size > 0 else None,
                    "high": float(space.high.flat[0]) if space.high.size > 0 else None,
                }
            else:
                # Other space types
                return {
                    "type": type(space).__name__,
                    "shape": list(space.shape) if hasattr(space, "shape") else None,
                    "dtype": str(space.dtype) if hasattr(space, "dtype") else None,
                }

        # Send ready signal
        action_space_info = _extract_space_info(env.action_space)
        obs_space_info = _extract_space_info(env.observation_space)

        send_message(
            client_sock,
            {
                "status": "ready",
                "action_space": action_space_info,
                "observation_space": obs_space_info,
            },
        )
        print(
            "[IsaacLabServer] Sent 'ready' to client - entering pure environment server mode"
        )
        latest_action = zero_action
        # Main loop - Pure environment server
        active = True
        from collections import deque

        loop_dua = deque(maxlen=30)
        while active:
            try:
                # Check for commands
                time_start = time.time()
                client_sock.settimeout(0.01)
                try:
                    command_data = receive_message(client_sock)
                    cmd = command_data.get("command")

                    if cmd == "shutdown":
                        print("[IsaacLabServer] Received shutdown command")
                        active = False
                        send_message(client_sock, {"status": "shutdown_ack"})
                        break

                    elif cmd == "get_observation":
                        # Return current observation
                        obs_payload = _prepare_observation(current_obs)
                        shm_manager.write_observation(obs_payload)
                        send_message(client_sock, {"success": True})

                    elif cmd == "get_current_observation":
                        # Same as get_observation
                        obs_payload = _prepare_observation(current_obs)
                        shm_manager.write_observation(obs_payload)
                        send_message(client_sock, {"success": True})

                    elif cmd == "step_sim":
                        return_obs = command_data.get("return_obs", False)
                        # use zero action to step sim
                        _t = time.time()
                        zero_action = torch.zeros_like(
                            latest_action, device=_env.device
                        )
                        zero_action[:, -1] = latest_action[:, -1]  # Keep gripper state
                        # obs, _, _, _, _ = _env.step(zero_action)
                        _env.sim.render(mode=_env.sim.RenderMode.FULL_RENDERING)
                        if return_obs:
                            _env.scene.update(dt=_env.sim.get_physics_dt())
                            current_obs = _env.observation_manager.compute()
                            _env.obs_buf = current_obs
                        _t_ = time.time()
                        # print(f"[IsaacLabServer-step_sim] step_take: {_t_ - _t:.4f}s")
                        # Write new observation to shared memory
                        if return_obs:
                            obs_payload = _prepare_observation(_env.obs_buf)
                            shm_manager.write_observation(obs_payload)
                        _t_t = time.time()
                        # print(
                        #     f"[IsaacLabServer-step_sim] write_obs_take: {_t_t - _t_:.4f}s"
                        # )
                        send_message(client_sock, {"success": True})

                    elif cmd == "step_env":
                        # Read action, execute step
                        _t = time.time()
                        action_dict = shm_manager.read_action()
                        if action_dict:
                            action_data_np = np.array(action_dict["data"])
                            action_tensor = torch.from_numpy(action_data_np).to(
                                env.device
                            )

                            # Ensure correct dimensions
                            if len(action_tensor.shape) == 1:
                                action_tensor = action_tensor.unsqueeze(0)

                            current_obs, reward, terminated, truncated, info = env.step(
                                action_tensor
                            )
                            latest_action = action_tensor
                            time_after_step = time.time()
                            # print(
                            #     f"[IsaacLabServer-step_env] step_take: {time_after_step - _t:.4f}s"
                            # )
                            # Evaluate success criterion if skill_name present
                            skill_success_flag = False
                            skill_name = None
                            try:
                                metadata = action_dict.get("metadata", {}) or {}
                                skill_name = metadata.get("skill_name")
                                if skill_name and skill_name in success_item_map:
                                    term_cfg = success_item_map[skill_name][
                                        "success_item"
                                    ]
                                    params = getattr(term_cfg, "params", {}) or {}
                                    try:
                                        skill_success_flag = term_cfg.func(
                                            env, **params
                                        )[0].item()
                                    except Exception as e:
                                        print(
                                            f"[IsaacLabServer] Error evaluating success_item for skill {skill_name}: {e}"
                                        )
                                else:
                                    print(
                                        f"[IsaacLabServer] No success_item configured for skill '{skill_name}' in {success_item_map.keys()}"
                                    )
                            except Exception:
                                skill_success_flag = False

                            battery_dropped_flag = False
                            battery_drop_details = {}
                            if (
                                skill_name == "assemble_battery"
                                and battery_drop_detector.enabled
                            ):
                                try:
                                    distance, battery_height, gripper_closed = (
                                        _battery_drop_measurements()
                                    )
                                    detector_was_armed = (
                                        battery_drop_detector.armed
                                    )
                                    raw_gripper_action = float(
                                        _env.action_manager.get_term("gripper_action").raw_actions[0, 0].item()
                                    )
                                    gripper_open_commanded = raw_gripper_action >= 0.0
                                    placement_region_reached = False
                                    if assemble_skill_cfg.get("success_item") == "battery_stacked":
                                        success_params = getattr(
                                            success_item_map.get(skill_name, {}).get("success_item"), "params", {}
                                        ) or {}
                                        region_params = {key: success_params[key] for key in
                                                         ("xy_radius", "z_threshold", "charger_z_offset")
                                                         if key in success_params}
                                        placement_region_reached = bool(
                                            battery_near_charger(_env, **region_params)[0].item()
                                        )
                                    elif "PixelSAC" in cli_args.task:
                                        from isaaclab_tasks.manager_based.manipulation.move_battery.mdp.pixelsac_terminations import battery_in_placement_region

                                        success_params = getattr(
                                            success_item_map.get(skill_name, {}).get("success_item"), "params", {}
                                        ) or {}
                                        region_params = {key: success_params[key] for key in
                                                         ("battery_cfg", "success_center", "success_box_size")
                                                         if key in success_params}
                                        placement_region_reached = bool(
                                            battery_in_placement_region(_env, **region_params)[0].item()
                                        )
                                    previous_suppression = battery_drop_detector.drop_suppression_reason
                                    battery_dropped_flag = battery_drop_detector.update(
                                        distance_to_gripper=distance,
                                        height=battery_height,
                                        gripper_closed=gripper_closed,
                                        placement_success=bool(skill_success_flag),
                                        gripper_open_commanded=gripper_open_commanded,
                                        placement_region_reached=placement_region_reached,
                                    )
                                    suppression = battery_drop_detector.drop_suppression_reason
                                    if suppression and suppression != previous_suppression:
                                        print(
                                            "[IsaacLabServer] Battery placement guard: "
                                            f"{suppression}; raw_gripper_action={raw_gripper_action:.4f}, "
                                            f"placement_region_reached={placement_region_reached}; "
                                            "continuing policy and waiting for placement success"
                                        )
                                    if (
                                        not detector_was_armed
                                        and battery_drop_detector.armed
                                        and not battery_drop_detector.release_started
                                    ):
                                        print(
                                            "[IsaacLabServer] Battery drop detector "
                                            "armed: grasp and lift confirmed; "
                                            "/drop_battery is now allowed. "
                                            f"distance={distance:.4f}, "
                                            f"height={battery_height:.4f}"
                                        )
                                    battery_drop_details = {
                                        "distance_to_gripper": distance,
                                        "battery_height": battery_height,
                                        "gripper_closed": gripper_closed,
                                        "detector_armed": battery_drop_detector.armed,
                                        "peak_height": battery_drop_detector.peak_height,
                                        "raw_gripper_action": raw_gripper_action,
                                        "gripper_open_commanded": gripper_open_commanded,
                                        "placement_region_reached": placement_region_reached,
                                        "release_started": battery_drop_detector.release_started,
                                        "drop_suppression_reason": suppression,
                                    }
                                    if battery_dropped_flag:
                                        # The server owns this action boundary. Open
                                        # before returning, so no old VLA action can
                                        # close the gripper during release.
                                        release = open_battery_gripper(_env)
                                        battery_drop_details["gripper_open"] = release["gripper_open"]
                                        battery_drop_details["gripper_open_error"] = release.get(
                                            "gripper_open_error", ""
                                        )
                                        current_obs = _env.observation_manager.compute()
                                        _env.obs_buf = current_obs
                                        print(
                                            "[IsaacLabServer] Battery drop detected; "
                                            f"preserving scene for local re-grasp: {battery_drop_details}"
                                        )
                                except Exception as e:
                                    print(
                                        "[IsaacLabServer] Error evaluating battery drop "
                                        f"detector: {e}"
                                    )
                            t_after_success = time.time()
                            # print(
                            #     f"[IsaacLabServer-step_env] success_item_take: {t_after_success - time_after_step:.4f}s"
                            # )
                            # Write new observation to shared memory
                            obs_payload = _prepare_observation(current_obs)
                            shm_manager.write_observation(obs_payload)
                            time_after_write = time.time()
                            # print(
                            #     f"[IsaacLabServer-step_env] write_obs_take: {time_after_write - t_after_success:.4f}s"
                            # )
                            send_message(
                                client_sock,
                                {
                                    "success": True,
                                    "reward": float(reward.item())
                                    if hasattr(reward, "item")
                                    else float(reward),
                                    "terminated": bool(terminated.item())
                                    if hasattr(terminated, "item")
                                    else bool(terminated),
                                    "truncated": bool(truncated.item())
                                    if hasattr(truncated, "item")
                                    else bool(truncated),
                                    "info": {
                                        "skill_success": skill_success_flag,
                                        "battery_dropped": battery_dropped_flag,
                                        "battery_drop_details": battery_drop_details,
                                    },
                                },
                            )
                        else:
                            send_message(
                                client_sock,
                                {"success": False, "error": "No action data"},
                            )

                    elif cmd == "reset_battery_drop_detector":
                        try:
                            if "PixelSAC" in cli_args.task:
                                from isaaclab_tasks.manager_based.manipulation.move_battery.mdp.pixelsac_terminations import reset_pixelsac_episode_state

                                reset_pixelsac_episode_state(_env)
                            if not battery_drop_detector.enabled:
                                battery_drop_detector.reset(0.0, active=False)
                                send_message(
                                    client_sock,
                                    {"success": True, "enabled": False},
                                )
                                continue
                            _, battery_height, _ = _battery_drop_measurements()
                            battery_drop_detector.reset(battery_height)
                            print(
                                "[IsaacLabServer] Battery drop detector reset for "
                                f"assemble_battery at initial_height={battery_height:.5f}"
                            )
                            send_message(
                                client_sock,
                                {
                                    "success": True,
                                    "enabled": True,
                                    "initial_height": battery_height,
                                },
                            )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "inject_battery_drop":
                        drop_result = None
                        try:
                            if not battery_drop_detector.active:
                                raise RuntimeError(
                                    "Battery drop detector is not active; "
                                    "run assemble_battery before injecting a drop"
                                )
                            if not battery_drop_detector.armed:
                                raise RuntimeError(
                                    "Battery drop detector is not armed yet; wait until "
                                    "the battery is grasped and lifted before /drop_battery"
                                )
                            if not battery_drop_detector.request_forced_drop():
                                raise RuntimeError(
                                    "Battery drop detector rejected the artificial drop"
                                )
                            z_offset = abs(
                                float(
                                    command_data.get(
                                        "z_offset", battery_manual_drop_z_offset
                                    )
                                )
                            )
                            downward_velocity = -abs(
                                float(
                                    command_data.get(
                                        "downward_velocity",
                                        battery_manual_drop_down_velocity,
                                    )
                                )
                            )
                            drop_result = release_gripper_and_drop_battery(
                                _env,
                                z_offset=z_offset,
                                downward_velocity=downward_velocity,
                            )
                            # A partially applied release must also discard the
                            # preceding close action and interrupted VLA chunk.
                            latest_action = torch.zeros_like(latest_action)
                            latest_action[:, -1] = 1.0
                            _env.sim.render(mode=_env.sim.RenderMode.FULL_RENDERING)
                            current_obs = _env.observation_manager.compute()
                            _env.obs_buf = current_obs
                            shm_manager.write_observation(
                                _prepare_observation(current_obs)
                            )
                            print(
                                "[IsaacLabServer] Artificial battery drop injected; "
                                f"z_offset={z_offset:.4f}, "
                                f"downward_velocity={downward_velocity:.4f}, "
                                f"gripper_open={drop_result['gripper_open']}"
                            )
                            send_message(client_sock, drop_result)
                        except Exception as e:
                            if drop_result is not None:
                                # Release already started.  Observation/render
                                # failures must not resume the old action block.
                                drop_result["observation_error"] = str(e)
                                send_message(client_sock, drop_result)
                            else:
                                battery_drop_detector.force_drop_pending = False
                                send_message(
                                    client_sock, {"success": False, "error": str(e)}
                                )

                    elif cmd == "wait_battery_stable":
                        # Advance physics while holding the robot at its exact
                        # post-drop joint pose.  This lets the battery finish
                        # falling and bouncing without running a VLA action or
                        # resetting any object in the scene.
                        try:
                            linear_threshold = abs(
                                float(
                                    command_data.get(
                                        "linear_velocity_threshold",
                                        battery_stable_linear_velocity_threshold,
                                    )
                                )
                            )
                            angular_threshold = abs(
                                float(
                                    command_data.get(
                                        "angular_velocity_threshold",
                                        battery_stable_angular_velocity_threshold,
                                    )
                                )
                            )
                            position_delta_threshold = abs(
                                float(
                                    command_data.get(
                                        "position_delta_threshold",
                                        battery_stable_position_delta_threshold,
                                    )
                                )
                            )
                            required_stable_steps = max(
                                int(
                                    command_data.get(
                                        "stable_consecutive_steps",
                                        battery_stable_consecutive_steps,
                                    )
                                ),
                                1,
                            )
                            max_control_steps = max(
                                int(
                                    command_data.get(
                                        "max_control_steps",
                                        battery_stable_max_control_steps,
                                    )
                                ),
                                1,
                            )

                            battery = _env.scene["battery"]
                            robot = _env.scene["robot"]
                            held_robot_joint_pos = robot.data.joint_pos.clone()
                            held_robot_joint_vel = torch.zeros_like(
                                held_robot_joint_pos
                            )
                            robot_start_joint_pos = held_robot_joint_pos.clone()
                            previous_battery_pos = (
                                battery.data.root_pos_w.clone()
                            )
                            stable_count = 0
                            stable = False
                            linear_speed = float("inf")
                            angular_speed = float("inf")
                            position_delta = float("inf")
                            is_rendering = (
                                _env.sim.has_gui() or _env.sim.has_rtx_sensors()
                            )

                            print(
                                "[IsaacLabServer] Waiting for battery stability "
                                "while holding the post-drop robot pose..."
                            )
                            for control_step in range(1, max_control_steps + 1):
                                robot.set_joint_position_target(
                                    held_robot_joint_pos
                                )
                                robot.set_joint_velocity_target(
                                    held_robot_joint_vel
                                )
                                for _ in range(_env.cfg.decimation):
                                    _env._sim_step_counter += 1
                                    _env.scene.write_data_to_sim()
                                    _env.sim.step(render=False)
                                    if (
                                        _env._sim_step_counter
                                        % _env.cfg.sim.render_interval
                                        == 0
                                        and is_rendering
                                    ):
                                        _env.sim.render()
                                    _env.scene.update(dt=_env.physics_dt)

                                current_battery_pos = (
                                    battery.data.root_pos_w.clone()
                                )
                                linear_speed = (
                                    torch.linalg.norm(
                                        battery.data.root_lin_vel_w, dim=-1
                                    )
                                    .max()
                                    .item()
                                )
                                angular_speed = (
                                    torch.linalg.norm(
                                        battery.data.root_ang_vel_w, dim=-1
                                    )
                                    .max()
                                    .item()
                                )
                                position_delta = (
                                    torch.linalg.norm(
                                        current_battery_pos
                                        - previous_battery_pos,
                                        dim=-1,
                                    )
                                    .max()
                                    .item()
                                )
                                previous_battery_pos = current_battery_pos

                                if (
                                    linear_speed <= linear_threshold
                                    and angular_speed <= angular_threshold
                                    and position_delta
                                    <= position_delta_threshold
                                ):
                                    stable_count += 1
                                else:
                                    stable_count = 0

                                if stable_count >= required_stable_steps:
                                    stable = True
                                    break

                            current_obs = _env.observation_manager.compute()
                            _env.obs_buf = current_obs
                            shm_manager.write_observation(
                                _prepare_observation(current_obs)
                            )
                            robot_joint_drift = (
                                torch.max(
                                    torch.abs(
                                        robot.data.joint_pos
                                        - robot_start_joint_pos
                                    )
                                )
                                .item()
                            )
                            result = {
                                "success": True,
                                "stable": stable,
                                "control_steps": control_step,
                                "stable_steps": stable_count,
                                "battery_position": battery.data.root_pos_w.detach()
                                .cpu()
                                .tolist(),
                                "linear_speed": linear_speed,
                                "angular_speed": angular_speed,
                                "position_delta": position_delta,
                                "robot_joint_drift": robot_joint_drift,
                            }
                            if stable:
                                print(
                                    "[IsaacLabServer] Battery is stable; "
                                    f"ready for in-place re-grasp: {result}"
                                )
                            else:
                                print(
                                    "[IsaacLabServer] Battery did not stabilize "
                                    f"before the limit: {result}"
                                )
                            send_message(client_sock, result)
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "prepare_battery_test_scene":
                        try:
                            battery_drop_detector.reset(0.0, active=False)
                            current_obs, result = prepare_battery_test_scene(
                                _env, float(command_data["box_joint_pos"])
                            )
                            shm_manager.write_observation(_prepare_observation(current_obs))
                            print(f"[IsaacLabServer] Battery test scene restored and cameras refreshed: {result}")
                            send_message(client_sock, result)
                        except Exception as e:
                            send_message(client_sock, {"success": False, "error": str(e)})

                    elif cmd == "reset_env":
                        # Reset environment
                        # 可选：设置测试场景（用于 visual test 环境）
                        scene_name = command_data.get("scene_name")
                        scene_mode = command_data.get("scene_mode")

                        if scene_name is not None:
                            try:
                                from isaaclab_tasks.manager_based.manipulation.move_rot_0923.mdp.visual_test_events import (
                                    set_current_scene,
                                )

                                set_current_scene(scene_name)
                            except ImportError:
                                pass  # 不是 visual test 环境，忽略

                        # 设置测试场景模式（用于基础操作指令测试）
                        if scene_mode is not None:
                            try:
                                from isaaclab_tasks.manager_based.manipulation.move_rot_0923.mdp.ur5_move_events import (
                                    set_test_scene_mode,
                                )

                                set_test_scene_mode(scene_mode)
                            except ImportError:
                                pass  # 模块未找到，忽略

                        current_obs, info = env.reset()
                        battery_drop_detector.reset(0.0, active=False)

                        # 如果设置了 scene_mode，在 reset 后应用场景预设
                        if scene_mode is not None:
                            try:
                                from isaaclab_tasks.manager_based.manipulation.move_rot_0923.mdp.ur5_move_events import (
                                    setup_scene_by_mode,
                                )

                                env_ids = torch.tensor([0], device=_env.device)
                                setup_scene_by_mode(_env, env_ids)

                                # 步进几帧让物理稳定
                                for _ in range(5):
                                    env.step(
                                        torch.zeros(
                                            (
                                                _env.num_envs,
                                                _env.action_manager.total_action_dim,
                                            ),
                                            device=_env.device,
                                            dtype=torch.float32,
                                        )
                                    )

                                # 重新获取 observation
                                current_obs = _env.observation_manager.compute()
                            except ImportError:
                                pass
                            except Exception as e:
                                print(
                                    f"[IsaacLabServer] Warning: setup_scene_by_mode failed: {e}"
                                )

                        obs_payload = _prepare_observation(current_obs)
                        shm_manager.write_observation(obs_payload)
                        send_message(client_sock, {"success": True})

                    elif cmd == "set_box_joint":
                        box_name = command_data.get("box_name", "box")
                        target_joint_pos = float(command_data.get("target_joint_pos", 0.0))
                        try:
                            if box_name not in _env.scene.keys():
                                raise KeyError(f"Object '{box_name}' not found")
                            box = _env.scene[box_name]
                            joint_indices, _ = box.find_joints("boxjoint")
                            if command_data.get("reset_root_pose", False):
                                reset_battery_box_root(_env)
                                print(
                                    "[IsaacLabServer] Restored battery box startup world root pose: "
                                    f"{_env._battery_box_initial_root_pose_w.cpu().tolist()}"
                                )
                            env_ids = torch.arange(_env.num_envs, device=_env.device, dtype=torch.long)
                            joint_pos = torch.full(
                                (len(env_ids), len(joint_indices)),
                                target_joint_pos,
                                device=_env.device,
                                dtype=torch.float32,
                            )
                            joint_vel = torch.zeros_like(joint_pos)
                            box.set_joint_position_target(
                                joint_pos, joint_ids=joint_indices, env_ids=env_ids
                            )
                            box.write_joint_state_to_sim(
                                joint_pos,
                                joint_vel,
                                joint_ids=joint_indices,
                                env_ids=env_ids,
                            )
                            box.write_data_to_sim()
                            result = {"success": True, "box_name": box_name,
                                      "target_joint_pos": target_joint_pos}
                            if "battery" in _env.scene.keys():
                                current_obs = refresh_battery_observation(_env)
                            else:
                                _env.sim.forward()
                                _env.sim.render(mode=_env.sim.RenderMode.FULL_RENDERING)
                                current_obs = _env.observation_manager.compute()
                                _env.obs_buf = current_obs
                            shm_manager.write_observation(_prepare_observation(current_obs))
                            send_message(client_sock, result)
                        except Exception as e:
                            send_message(client_sock, {"success": False, "error": str(e)})

                    elif cmd == "get_scene_info":
                        # Provide scene state query
                        scene_info = {}
                        if hasattr(_env, "scene"):
                            for key in _env.scene.keys():
                                try:
                                    obj = _env.scene[key]
                                    if hasattr(obj, "data"):
                                        obj_info = {}
                                        if hasattr(obj.data, "root_pos_w"):
                                            obj_info["position"] = (
                                                obj.data.root_pos_w.cpu()
                                                .numpy()
                                                .tolist()
                                            )
                                        if hasattr(obj.data, "root_quat_w"):
                                            obj_info["orientation"] = (
                                                obj.data.root_quat_w.cpu()
                                                .numpy()
                                                .tolist()
                                            )
                                        if hasattr(obj.data, "joint_pos"):
                                            obj_info["joint_positions"] = (
                                                obj.data.joint_pos.cpu()
                                                .numpy()
                                                .tolist()
                                            )
                                        scene_info[key] = obj_info
                                except Exception as e:
                                    print(
                                        f"[IsaacLabServer] Error extracting info for {key}: {e}"
                                    )

                        send_message(
                            client_sock, {"success": True, "scene_info": scene_info}
                        )

                    elif cmd == "get_scene_state":
                        obj_name = command_data.get("target_name")
                        env_id = command_data.get("env_id", 0)
                        state_names = command_data.get("state_names", [])
                        try:
                            if obj_name in _env.scene.keys():
                                obj = _env.scene[obj_name]
                                state_data = {}
                                failed_states = []
                                for state_name in state_names:
                                    if hasattr(obj.data, state_name):
                                        tensor = getattr(obj.data, state_name)
                                        state_data[state_name] = (
                                            tensor[env_id : env_id + 1]
                                            .cpu()
                                            .numpy()
                                            .tolist()
                                        )
                                    else:
                                        failed_states.append(state_name)
                                send_message(
                                    client_sock,
                                    {
                                        "success": True,
                                        "state_data": state_data,
                                        "failed_states": failed_states,
                                    },
                                )
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Object '{obj_name}' not found",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "set_test_scene_mode":
                        # 设置测试场景模式（不重置环境）
                        mode = command_data.get("mode")
                        try:
                            from isaaclab_tasks.manager_based.manipulation.move_rot_0923.mdp.ur5_move_events import (
                                set_test_scene_mode,
                            )

                            set_test_scene_mode(mode)
                            send_message(client_sock, {"success": True, "mode": mode})
                        except ImportError as e:
                            send_message(
                                client_sock,
                                {"success": False, "error": f"Module not found: {e}"},
                            )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "get_robot_state":
                        # Get robot state
                        robot_state = {}
                        if hasattr(_env, "scene") and "robot" in _env.scene.keys():
                            robot = _env.scene["robot"]
                            if hasattr(robot.data, "joint_pos"):
                                robot_state["joint_positions"] = (
                                    robot.data.joint_pos.cpu().numpy().tolist()
                                )
                            if hasattr(robot.data, "joint_vel"):
                                robot_state["joint_velocities"] = (
                                    robot.data.joint_vel.cpu().numpy().tolist()
                                )
                            if hasattr(robot.data, "root_pos_w"):
                                robot_state["end_effector_pos"] = (
                                    robot.data.root_pos_w.cpu().numpy().tolist()
                                )

                        send_message(
                            client_sock, {"success": True, "robot_state": robot_state}
                        )

                    elif cmd == "get_object_pose":
                        # Get object pose (position + quaternion)
                        obj_name = command_data.get("name")
                        env_id = command_data.get("env_id", 0)
                        try:
                            if obj_name in _env.scene.keys():
                                obj = _env.scene[obj_name]
                                pos = (
                                    obj.data.root_pos_w[env_id : env_id + 1]
                                    .cpu()
                                    .numpy()
                                    .tolist()
                                )
                                quat = (
                                    obj.data.root_quat_w[env_id : env_id + 1]
                                    .cpu()
                                    .numpy()
                                    .tolist()
                                )
                                send_message(
                                    client_sock,
                                    {
                                        "success": True,
                                        "position": pos,
                                        "quaternion": quat,
                                    },
                                )
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Object '{obj_name}' not found",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "get_object_velocity":
                        # Get object velocity (linear + angular)
                        obj_name = command_data.get("name")
                        env_id = command_data.get("env_id", 0)
                        try:
                            if obj_name in _env.scene.keys():
                                obj = _env.scene[obj_name]
                                lin_vel = (
                                    obj.data.root_lin_vel_w[env_id : env_id + 1]
                                    .cpu()
                                    .numpy()
                                    .tolist()
                                )
                                ang_vel = (
                                    obj.data.root_ang_vel_w[env_id : env_id + 1]
                                    .cpu()
                                    .numpy()
                                    .tolist()
                                )
                                send_message(
                                    client_sock,
                                    {
                                        "success": True,
                                        "linear_velocity": lin_vel,
                                        "angular_velocity": ang_vel,
                                    },
                                )
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Object '{obj_name}' not found",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "set_object_pose":
                        # Set object pose
                        obj_name = command_data.get("name")
                        env_id = command_data.get("env_id", 0)
                        position = command_data.get("position")
                        quaternion = command_data.get("quaternion")
                        try:
                            if obj_name in _env.scene.keys():
                                obj = _env.scene[obj_name]
                                pose_tensor = torch.tensor(
                                    [position + quaternion],
                                    device=_env.device,
                                    dtype=torch.float32,
                                )
                                obj.write_root_pose_to_sim(
                                    pose_tensor,
                                    env_ids=torch.tensor([env_id], device=_env.device),
                                )
                                send_message(client_sock, {"success": True})
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Object '{obj_name}' not found",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "set_object_velocity":
                        # Set object velocity
                        obj_name = command_data.get("name")
                        env_id = command_data.get("env_id", 0)
                        linear_velocity = command_data.get("linear_velocity")
                        angular_velocity = command_data.get("angular_velocity")
                        try:
                            if obj_name in _env.scene.keys():
                                obj = _env.scene[obj_name]
                                vel_tensor = torch.tensor(
                                    [linear_velocity + angular_velocity],
                                    device=_env.device,
                                    dtype=torch.float32,
                                )
                                obj.write_root_velocity_to_sim(
                                    vel_tensor,
                                    env_ids=torch.tensor([env_id], device=_env.device),
                                )
                                send_message(client_sock, {"success": True})
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Object '{obj_name}' not found",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "get_object_default_state":
                        # Get object default state
                        obj_name = command_data.get("name")
                        try:
                            if obj_name in _env.scene.keys():
                                obj = _env.scene[obj_name]
                                default_state = (
                                    obj.data.default_root_state.cpu().numpy().tolist()
                                )
                                send_message(
                                    client_sock,
                                    {"success": True, "default_state": default_state},
                                )
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Object '{obj_name}' not found",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "get_robot_joint_defaults":
                        # Get robot default joint positions and velocities
                        try:
                            if "robot" in _env.scene.keys():
                                robot = _env.scene["robot"]
                                default_joint_pos = (
                                    robot.data.default_joint_pos.cpu().numpy().tolist()
                                )
                                default_joint_vel = (
                                    robot.data.default_joint_vel.cpu().numpy().tolist()
                                )
                                send_message(
                                    client_sock,
                                    {
                                        "success": True,
                                        "default_joint_pos": default_joint_pos,
                                        "default_joint_vel": default_joint_vel,
                                    },
                                )
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": "Robot not found in scene",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "set_env_decimation":
                        # Set environment simulation decimation
                        decimation = command_data.get("decimation")
                        try:
                            _env.cfg.decimation = decimation
                            send_message(client_sock, {"success": True})
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "reset_action_manager_state":
                        # Clear action history and controller term state only. Do
                        # not reset articulations, rigid bodies or scene objects.
                        try:
                            env_ids = torch.arange(
                                _env.num_envs, device=_env.device, dtype=torch.long
                            )
                            _env.action_manager.reset(env_ids)
                            current_obs = _env.observation_manager.compute()
                            _env.obs_buf = current_obs
                            shm_manager.write_observation(
                                _prepare_observation(current_obs)
                            )
                            send_message(client_sock, {"success": True})
                        except Exception as e:
                            send_message(
                                client_sock,
                                {"success": False, "error": str(e)},
                            )

                    elif cmd == "set_robot_joint_targets":
                        # Set robot joint position and velocity targets
                        pos_target = command_data.get("pos_target")
                        vel_target = command_data.get("vel_target")
                        robot_name = command_data.get("robot_name")
                        try:
                            if robot_name in _env.scene.keys() and isinstance(
                                _env.scene[robot_name], Articulation
                            ):
                                robot = _env.scene[robot_name]
                                if pos_target is not None:
                                    pos_tensor = torch.tensor(
                                        pos_target,
                                        device=_env.device,
                                        dtype=torch.float32,
                                    )
                                    robot.set_joint_position_target(pos_tensor)
                                if vel_target is not None:
                                    vel_tensor = torch.tensor(
                                        vel_target,
                                        device=_env.device,
                                        dtype=torch.float32,
                                    )
                                    robot.set_joint_velocity_target(vel_tensor)
                                send_message(client_sock, {"success": True})
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Robot '{robot_name}' not found in scene",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "get_robot_joint_control_info":
                        robot_name = command_data.get("robot_name")
                        try:
                            if robot_name not in _env.scene.keys() or not isinstance(
                                _env.scene[robot_name], Articulation
                            ):
                                raise KeyError(
                                    f"Robot '{robot_name}' not found in scene"
                                )
                            robot = _env.scene[robot_name]
                            send_message(
                                client_sock,
                                {
                                    "success": True,
                                    "joint_names": list(robot.joint_names),
                                    "joint_pos": robot.data.joint_pos.detach()
                                    .cpu()
                                    .tolist(),
                                    "joint_vel": robot.data.joint_vel.detach()
                                    .cpu()
                                    .tolist(),
                                    "default_joint_pos": robot.data.default_joint_pos.detach()
                                    .cpu()
                                    .tolist(),
                                    "soft_joint_pos_limits": robot.data.soft_joint_pos_limits.detach()
                                    .cpu()
                                    .tolist(),
                                    "control_dt": float(
                                        _env.physics_dt * _env.cfg.decimation
                                    ),
                                },
                            )
                        except Exception as e:
                            send_message(
                                client_sock,
                                {"success": False, "error": str(e)},
                            )

                    elif cmd == "drive_robot_joint_targets":
                        # Apply articulation targets and advance one control step
                        # without asking the task action manager to process a VLA/IK
                        # action. This is used for physical joint-space recovery.
                        pos_target = command_data.get("pos_target")
                        vel_target = command_data.get("vel_target")
                        robot_name = command_data.get("robot_name")
                        joint_ids = command_data.get("joint_ids")
                        try:
                            if robot_name not in _env.scene.keys() or not isinstance(
                                _env.scene[robot_name], Articulation
                            ):
                                raise KeyError(
                                    f"Robot '{robot_name}' not found in scene"
                                )

                            robot = _env.scene[robot_name]
                            pos_tensor = torch.as_tensor(
                                pos_target, device=_env.device, dtype=torch.float32
                            )
                            vel_tensor = torch.as_tensor(
                                vel_target, device=_env.device, dtype=torch.float32
                            )
                            joint_ids_tensor = None
                            if joint_ids is not None:
                                joint_ids_tensor = torch.as_tensor(
                                    joint_ids,
                                    device=_env.device,
                                    dtype=torch.long,
                                )
                            robot.set_joint_position_target(
                                pos_tensor, joint_ids=joint_ids_tensor
                            )
                            robot.set_joint_velocity_target(
                                vel_tensor, joint_ids=joint_ids_tensor
                            )
                            is_rendering = (
                                _env.sim.has_gui() or _env.sim.has_rtx_sensors()
                            )
                            for _ in range(_env.cfg.decimation):
                                _env._sim_step_counter += 1
                                _env.scene.write_data_to_sim()
                                _env.sim.step(render=False)
                                if (
                                    _env._sim_step_counter
                                    % _env.cfg.sim.render_interval
                                    == 0
                                    and is_rendering
                                ):
                                    _env.sim.render()
                                _env.scene.update(dt=_env.physics_dt)

                            current_obs = _env.observation_manager.compute()
                            _env.obs_buf = current_obs
                            shm_manager.write_observation(
                                _prepare_observation(current_obs)
                            )
                            send_message(
                                client_sock,
                                {
                                    "success": True,
                                    "joint_pos": robot.data.joint_pos.detach()
                                    .cpu()
                                    .tolist(),
                                    "joint_vel": robot.data.joint_vel.detach()
                                    .cpu()
                                    .tolist(),
                                },
                            )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "write_robot_joint_state":
                        # Write robot joint state directly to simulation
                        joint_pos = command_data.get("joint_pos")
                        joint_vel = command_data.get("joint_vel")
                        robot_name = command_data.get("robot_name")
                        try:
                            if robot_name in _env.scene.keys() and isinstance(
                                _env.scene[robot_name], Articulation
                            ):
                                robot = _env.scene[robot_name]
                                pos_tensor = torch.tensor(
                                    joint_pos, device=_env.device, dtype=torch.float32
                                )
                                vel_tensor = torch.tensor(
                                    joint_vel, device=_env.device, dtype=torch.float32
                                )
                                robot.write_joint_state_to_sim(pos_tensor, vel_tensor)
                                send_message(client_sock, {"success": True})
                            else:
                                send_message(
                                    client_sock,
                                    {
                                        "success": False,
                                        "error": f"Robot '{robot_name}' not found in scene",
                                    },
                                )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "get_action_dim":
                        # Get action dimension
                        try:
                            action_dim = _env.action_manager.total_action_dim
                            send_message(
                                client_sock, {"success": True, "action_dim": action_dim}
                            )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "get_env_origins":
                        # Get environment origins
                        try:
                            env_origins = _env.scene.env_origins.cpu().numpy().tolist()
                            send_message(
                                client_sock,
                                {"success": True, "env_origins": env_origins},
                            )
                        except Exception as e:
                            send_message(
                                client_sock, {"success": False, "error": str(e)}
                            )

                    elif cmd == "custom_object_command":
                        name = command_data.get("name")
                        func = command_data.get("func")
                        params = command_data.get("params", {})
                        args = params.pop("args", [])
                        if name not in _env.scene.keys():
                            send_message(
                                client_sock,
                                {
                                    "success": False,
                                    "error": f"Object '{name}' not found",
                                },
                            )
                            continue
                        obj = _env.scene[name]
                        if not hasattr(obj, func):
                            send_message(
                                client_sock,
                                {
                                    "success": False,
                                    "error": f"Object '{name}' has no function '{func}'",
                                },
                            )
                            continue
                        method = getattr(obj, func)
                        try:
                            result = method(*args, **params)
                            # Convert result to serializable form
                            if isinstance(result, torch.Tensor):
                                result = result.cpu().numpy().tolist()
                            send_message(
                                client_sock,
                                {"success": True, "result": result},
                            )
                        except Exception as e:
                            send_message(
                                client_sock,
                                {
                                    "success": False,
                                    "error": f"Error executing '{func}' on '{name}': {e}",
                                },
                            )
                            continue

                    elif cmd == "get_object_attribute":
                        name = command_data.get("name")
                        attribute = command_data.get("attribute")
                        if name not in _env.scene.keys():
                            send_message(
                                client_sock,
                                {
                                    "success": False,
                                    "error": f"Object '{name}' not found",
                                },
                            )
                            continue
                        obj = _env.scene[name]
                        if not hasattr(obj, attribute):
                            send_message(
                                client_sock,
                                {
                                    "success": False,
                                    "error": f"Object '{name}' has no attribute '{attribute}'",
                                },
                            )
                            continue
                        attr_value = getattr(obj, attribute)
                        # Convert to serializable form if needed
                        if isinstance(attr_value, torch.Tensor):
                            attr_value = attr_value.cpu().numpy().tolist()
                        send_message(
                            client_sock,
                            {"success": True, "attribute_value": attr_value},
                        )
                    else:
                        send_message(
                            client_sock,
                            {"error": f"Unknown command: {cmd}", "success": False},
                        )

                except socket.timeout:
                    # No command, continue
                    pass
                time_end = time.time()
                loop_dua.append(time_end - time_start)
                if len(loop_dua) == loop_dua.maxlen:
                    avg_loop_time = sum(loop_dua) / len(loop_dua)
                    # print(
                    #     f"[IsaacLabServer] Average loop time over last {loop_dua.maxlen} iterations: {avg_loop_time * 1000:.2f} ms, hz: {1.0 / avg_loop_time:.2f}"
                    # )
                    loop_dua.clear()
            except (ConnectionError, BrokenPipeError, EOFError) as e:
                print(f"[IsaacLabServer] Connection error: {e}")
                active = False
            except Exception as e:
                print(f"[IsaacLabServer] Error in main loop: {e}")
                traceback.print_exc()
                try:
                    send_message(client_sock, {"error": str(e), "success": False})
                except Exception:
                    pass
                time.sleep(0.1)

    except BaseException as e:
        print(f"[IsaacLabServer] Fatal BaseException: {type(e).__name__}: {e}")
        traceback.print_exc()
    # except Exception as e:
    #     print(f"[IsaacLabServer] Fatal error: {e}")
    #     traceback.print_exc()
        try:
            send_message(client_sock, {"status": "error", "error": str(e)})
        except Exception:
            pass
    finally:
        print("[IsaacLabServer] Cleaning up...")

        # Clean up shared memory
        shm_manager.cleanup()
        print("[IsaacLabServer] Shared memory cleaned up")

        if env is not None:
            try:
                env.close()
                print("[IsaacLabServer] Environment closed")
            except Exception as e:
                print(f"[IsaacLabServer] Error closing environment: {e}")

        # Unconditionally close simulation_app (is_running() may return False after env.close())
        try:
            simulation_app.close()
            print("[IsaacLabServer] Isaac App closed")
        except Exception as e:
            print(f"[IsaacLabServer] Error closing Isaac App: {e}")

        client_sock.close()
        server_sock.close()

        # Remove socket file
        if os.path.exists(args.socket):
            os.unlink(args.socket)

        print("[IsaacLabServer] Server terminated")


if __name__ == "__main__":
    main()
