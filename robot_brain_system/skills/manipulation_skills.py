"""
Manipulation skills for robot arm control.
Primarily features the 'assemble_object' skill using a pre-trained policy.
"""

import numpy as np
import requests
import torch
import math
import random
import time
import msgpack
import msgpack_numpy as msgnp
from torchvision.transforms import Compose
from torchvision.transforms.functional import convert_image_dtype
from scipy.spatial.transform import Rotation as R
from collections import OrderedDict

msgnp.patch()  # 服务端也要启用 numpy 支持

# Ensure os module is imported if not already
from typing import TYPE_CHECKING, Any, Dict, List

import isaaclab.utils.math as math_utils

# TODO 不要包含 isaacsim 相关的 package，后续可以从 sub process 获取 skill description
# from isaaclab.assets.rigid_object import RigidObject

from ..core.types import SkillType, ExecutionMode, Action, BaseSkill
from ..core.skill_manager import skill_register, get_skill_registry
from ..skills.observation_skills import ObjectTracking
from robot_brain_system.ui.console import global_console


# Type hinting for Isaac Lab environment if available
if TYPE_CHECKING:
    pass  # Or the specific env type you use


def HWC_to_CHW(image: torch.Tensor, normalize=False) -> torch.Tensor:
    """
    Convert an image tensor from HWC (Height, Width, Channels) format to CHW (Channels, Height, Width).
    This is often required for compatibility with PyTorch models.
    """
    if image.dim() == 3:  # Check if the input is a 3D tensor (HWC)
        image = image.permute(2, 0, 1)  # Change to CHW format
    elif image.dim() == 4:  # Check if the input is a batch of images
        image = image.permute(0, 3, 1, 2)  # Change to BCHW format
    else:
        raise ValueError("Input tensor must be either HWC or BCHW format.")
    return pixcel_normalize(image) if normalize else image


def pixcel_normalize(image: torch.Tensor) -> torch.Tensor:
    """Resize and normalize an image tensor to have pixel values in the range [0, 1]."""

    if image.dtype != torch.uint8:
        global_console.log(
            "skill",
            f"[Warning] Image is not in uint8 format ({image.dtype}), remaining in the original format.",
        )
        return image

    return convert_image_dtype(image, dtype=torch.float32)  # Normalize to [0, 1] range


def _sample_object_poses(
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


def quat_normalize(quat):
    return quat / (torch.norm(quat, dim=-1, keepdim=True) + 1e-8)


class GO1Client:
    def __init__(self, host: str, port: int, timeout: float = 10.0):
        self.host = host
        self.port = port
        self.timeout = float(timeout)

    def predict_action(self, payload: Dict[str, Any]) -> np.ndarray | None:
        """使用 msgpack 传输 numpy 数据，效率高且支持二进制"""
        try:
            # 1. 使用 msgpack 序列化（自动处理 numpy 数组）
            packed = msgpack.packb(payload, use_bin_type=True)
        except Exception as e:
            global_console.log("skill", f"[GO1Client] Failed to serialize payload: {e}")
            return None

        # 2. 发送二进制数据
        response = requests.post(
            f"http://{self.host}:{self.port}/act",
            data=packed,
            headers={"Content-Type": "application/msgpack"},
            timeout=self.timeout,
        )

        if response.status_code != 200:
            global_console.log(
                "skill", f"[GO1Client] Request failed: {response.status_code}"
            )
            global_console.log("skill", f"[GO1Client] Error: {response.text}")
            return None

        # 3. 解包响应
        try:
            action = msgpack.unpackb(response.content, raw=False)

            action = np.array(action, copy=True)

            # action[...,0], action[...,1] = action[...,1], -action[...,0]
            # action[...,3], action[...,4] = action[...,4], -action[3]

            return action

        except Exception as e:
            global_console.log(
                "skill", f"[GO1Client] Failed to deserialize response: {e}"
            )
            return None



class _BatteryVLAPolicySkill(BaseSkill):
    """Shared GO1/VLA policy wrapper for the battery toolbox task."""

    instruction: str = ""
    log_name: str = "BatteryVLAPolicy"
    default_max_requests: int = 80

    def __init__(self, policy_device: str = "cuda", **running_params):
        super().__init__()
        from copy import deepcopy

        skill_name = "assemble_battery" if self.instruction == "assemblebattery" else "open_battery_box"
        supplied_cfg = running_params.pop("_skill_config", None)
        self.cfg = deepcopy(supplied_cfg if supplied_cfg is not None
                            else self.full_cfg.get("skills", {}).get(skill_name, {}))
        for key in ("backend", "host", "port", "request_timeout", "ctrl_freq", "max_requests", "replan_interval"):
            if key in running_params:
                self.cfg[key] = running_params[key]
        self.policy_device = policy_device
        self.running_params = running_params
        self.action_client = GO1Client(
            host=self.cfg.get("host", "localhost"),
            port=self.cfg.get("port", 2000),
            timeout=self.cfg.get("request_timeout", 10.0),
        )
        self.ctrl_freq = float(self.cfg.get("ctrl_freq", 30.0))
        self.max_requests = int(self.cfg.get("max_requests", self.default_max_requests))
        self.replan_interval = int(self.cfg.get("replan_interval", 15))
        self.backend = self.cfg.get("backend", "vla")
        self.noise_policy = None
        if self.backend not in ("vla", "pixelsac_vla"):
            raise ValueError(f"Unknown battery policy backend: {self.backend}")
        if self.backend == "pixelsac_vla":
            from robot_brain_system.policies.battery_pixelsac_policy import (
                FrozenVLAClient, cached_battery_policy,
            )

            if self.instruction != "assemblebattery" or self.replan_interval != 15:
                raise ValueError("PixelSAC requires assemblebattery and replan_interval=15")
            pixel_cfg = self.cfg.get("pixelsac", {})
            self.noise_policy = cached_battery_policy(
                pixel_cfg.get("checkpoint", "models/battery_pixelsac/actor.pt"),
                pixel_cfg.get("device", "cpu"), pixel_cfg.get("noise_mode", "learned"),
                float(pixel_cfg.get("alpha", 1.0)),
            )
            self.action_client = FrozenVLAClient(
                self.cfg.get("host", "127.0.0.1"), self.cfg.get("port", 2000),
                timeout=self.cfg.get("request_timeout", 60.0),
            )
        self.num_requests = 0
        self.camera_keys = {
            "camera_top": "top",
            "camera_side": "right",
            "camera_wrist": "left",
        }
        self.state_key = "joint_pos"
        global_console.log(
            "skill",
            f"[Skill: {self.log_name}] Initialized with instruction={self.instruction}, "
            f"ctrl_freq={self.ctrl_freq}, max_requests={self.max_requests}, "
            f"replan_interval={self.replan_interval}, backend={self.backend}",
        )

    def initialize(self, *args, **kwargs):
        super().initialize(*args, **kwargs)
        self.num_requests = 0
        if self.backend == "pixelsac_vla":
            capabilities = self.action_client.check_shared_noise_support()
            global_console.log("skill", f"[PixelSAC] actor={self.noise_policy.checkpoint}, "
                               f"device={self.noise_policy.device}, mode={self.noise_policy.noise_mode}, "
                               f"alpha={self.noise_policy.alpha}, "
                               f"VLA={capabilities}")
        return None

    @staticmethod
    def _to_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def _build_payload(self, obs_dict: dict) -> Dict[str, Any]:
        if self.backend == "pixelsac_vla":
            from robot_brain_system.policies.battery_pixelsac_policy import build_vla_payload

            payload = build_vla_payload(obs_dict, instruction=self.instruction, ctrl_freq=self.ctrl_freq)
            payload["initial_noisy_action"] = self.noise_policy.noise(obs_dict)
            return payload
        policy_obs_key = "policy"
        if policy_obs_key not in obs_dict:
            raise ValueError(
                f"Expected key '{policy_obs_key}' not found in obs_dict: {obs_dict.keys()}"
            )

        policy_input_source = obs_dict[policy_obs_key]
        payload: Dict[str, Any] = {}
        missing_cameras = []
        for obs_key, server_key in self.camera_keys.items():
            if obs_key not in policy_input_source:
                missing_cameras.append(obs_key)
                continue
            payload[server_key] = self._to_numpy(policy_input_source[obs_key]).squeeze()
        if missing_cameras:
            raise ValueError(f"Missing camera observations for {self.log_name}: {missing_cameras}")
        if self.state_key not in policy_input_source:
            raise ValueError(f"Missing state observation '{self.state_key}' for {self.log_name}")

        state_np = self._to_numpy(policy_input_source[self.state_key]).reshape(1, -1)
        payload["state"] = state_np
        payload["ctrl_freqs"] = np.array([self.ctrl_freq], dtype=np.float32)
        payload["instruction"] = self.instruction
        return payload

    def select_action(self, obs_dict: dict) -> Action:
        if self.num_requests >= self.max_requests:
            global_console.log(
                "skill",
                f"[Skill: {self.log_name}] Maximum VLA requests reached, stopping skill execution.",
            )
            return Action([], metadata={"info": "timeout", "reason": "max_requests_reached"})

        payload = self._build_payload(obs_dict)
        action_np = self.action_client.predict_action(payload)
        if not isinstance(action_np, np.ndarray):
            raise ValueError(f"Expected numpy array from GO1 policy, got {type(action_np)}")

        action_tensor = torch.from_numpy(action_np.copy()).to(dtype=torch.float32)
        if action_tensor.ndim == 2:
            action_tensor = action_tensor.unsqueeze(0)
        elif action_tensor.ndim != 3:
            raise ValueError(f"Unsupported GO1 action shape {tuple(action_tensor.shape)}")
        if self.backend == "pixelsac_vla" and (tuple(action_tensor.shape) != (1, 30, 7)
                                               or not torch.isfinite(action_tensor).all()):
            raise ValueError("PixelSAC VLA returned invalid actions")

        # Match play_go1.py: GO1 predicts a 30-step chunk, but the client only
        # executes replan_interval steps before requesting a fresh prediction.
        # This keeps the policy closed-loop around contact-rich actions.
        if self.replan_interval > 0:
            action_tensor = action_tensor[:, : self.replan_interval, :]

        self.num_requests += 1
        metrics = {}
        if self.noise_policy is not None:
            metrics = dict(self.noise_policy.last_metrics, vla_ms=self.action_client.last_latency_ms,
                           backend=self.backend, actor_sha256=self.noise_policy.actor_sha256)
            global_console.log("skill", f"[PixelSAC] query={self.num_requests}, {metrics}")
        return Action(
            action_tensor,
            metadata={"info": "success", "reason": f"{self.log_name}_policy_action", "policy_metrics": metrics},
        )

    def cleanup(self):
        if self.backend == "pixelsac_vla":
            self.action_client.close()
        super().cleanup()


@skill_register(
    name="recover_battery_home",
    skill_type=SkillType.POLICY,
    execution_mode=ExecutionMode.STEPACTION,
    timeout=60.0,
    enable_monitoring=False,
    criterion={
        "successed": "The UR5 arm has physically returned home and the active gripper is open.",
        "progress": "The UR5 arm is following a bounded joint trajectory back home.",
        "failed": "The UR5 arm or active gripper cannot reach the recovery target.",
    },
    requires_env=True,
)
class RecoverBatteryHome(BaseSkill):
    """Physically recover the named UR5 joints without resetting the scene."""

    ARM_JOINT_NAMES = (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    )
    INNER_GRIPPER_JOINTS = (
        "left_inner_finger_joint",
        "right_inner_finger_joint",
    )

    def __init__(self, policy_device: str = "cuda", **running_params):
        super().__init__()
        self.policy_device = policy_device
        self.running_params = running_params

        def param(name, default):
            return running_params.get(name, self.cfg.get(name, default))

        # Legacy parameters remain valid fallbacks for direct callers.
        self.steps = int(param("steps", 60))
        self.hold_steps = int(param("hold_steps", 5))
        self.max_hold_steps = int(param("max_hold_steps", 180))
        has_new_duration = (
            "min_trajectory_duration" in running_params
            or "min_trajectory_duration" in self.cfg
        )
        self.min_trajectory_duration = float(param("min_trajectory_duration", 2.0))
        self.use_legacy_duration = not has_new_duration
        self.max_joint_velocity = float(param("max_joint_velocity", 0.5))
        self.position_tolerance = float(param("position_tolerance", 0.05))
        self.velocity_tolerance = float(param("velocity_tolerance", 0.08))
        self.settle_steps = int(param("settle_steps", self.hold_steps))
        self.settle_max_steps = int(param("settle_max_steps", self.max_hold_steps))
        self.gripper_min_steps = int(param("gripper_min_steps", 20))
        self.gripper_stable_steps = int(param("gripper_stable_steps", 5))
        self.gripper_max_steps = int(param("gripper_max_steps", 60))
        self.gripper_driver_tolerance = float(
            param("gripper_driver_tolerance", 0.12)
        )
        self.diagnostics_interval = int(param("diagnostics_interval", 10))
        self.joint_limit_margin = float(param("joint_limit_margin", 0.02))
        self.target_joint_pos = running_params.get("target_joint_pos")
        self.use_provided_target = bool(param("use_provided_target", False))

        self.stage = "uninitialized"
        self.init_error = None
        self.recovered = False
        self.control_dt = 0.0
        self.trajectory_duration = 0.0
        self.elapsed_time = 0.0
        self.stage_step = 0
        self.stable_steps = 0
        self.robot = None
        self.joint_names = []
        self.arm_joint_ids = None
        self.active_gripper_ids = None
        self.main_gripper_ids = None
        self.arm_start = None
        self.arm_target = None
        self.arm_zero_velocity = None
        self.gripper_open_target = None

    @staticmethod
    def _select_nearest_equivalent(
        current: torch.Tensor,
        home: torch.Tensor,
        limits: torch.Tensor,
        margin: float = 0.0,
    ) -> torch.Tensor:
        """Select the nearest ``home + 2*pi*k`` candidate inside soft limits."""
        two_pi = 2.0 * math.pi
        nearest_k = torch.round((current - home) / two_pi)
        offsets = torch.arange(-2, 3, device=current.device, dtype=current.dtype)
        candidates = home.unsqueeze(-1) + two_pi * (
            nearest_k.unsqueeze(-1) + offsets
        )
        lower = limits[..., 0].unsqueeze(-1) + margin
        upper = limits[..., 1].unsqueeze(-1) - margin
        valid = (candidates >= lower) & (candidates <= upper)
        distance = torch.where(
            valid,
            torch.abs(candidates - current.unsqueeze(-1)),
            torch.full_like(candidates, float("inf")),
        )
        if torch.any(~torch.any(valid, dim=-1)):
            raise ValueError("no equivalent home target lies inside the soft joint limits")
        candidate_index = torch.argmin(distance, dim=-1, keepdim=True)
        return torch.gather(candidates, -1, candidate_index).squeeze(-1)

    @staticmethod
    def _quintic_reference(s: float) -> tuple[float, float]:
        """Return quintic position blend and derivative with respect to ``s``."""
        s = min(max(float(s), 0.0), 1.0)
        blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        derivative = 30.0 * s**2 - 60.0 * s**3 + 30.0 * s**4
        return blend, derivative

    def _joint_ids(self, names: tuple[str, ...]) -> list[int]:
        missing = [name for name in names if name not in self.joint_names]
        if missing:
            raise ValueError(f"missing required robot joints: {missing}")
        return [self.joint_names.index(name) for name in names]

    def _log_joint_diagnostics(
        self, label: str, measured_pos: torch.Tensor, measured_vel: torch.Tensor
    ):
        errors = torch.abs(measured_pos - self.arm_target)
        values = []
        for local_id, name in enumerate(self.ARM_JOINT_NAMES):
            values.append(
                f"{name}:err={errors[0, local_id].item():.4f},"
                f"vel={measured_vel[0, local_id].item():.4f}"
            )
        global_console.log(
            "skill", f"[Skill: RecoverBatteryHome] {label}; " + "; ".join(values)
        )

    def _failure(self, reason: str) -> Action:
        global_console.log("error", f"[Skill: RecoverBatteryHome] {reason}")
        return Action(None, metadata={"info": "error", "reason": reason})

    def initialize(self, env):
        super().initialize(env)
        try:
            self.robot = env.scene["robot"]
            info = self.robot.get_joint_control_info()
            self.joint_names = list(info["joint_names"])
            current = info["joint_pos"].to(env.device)
            default = info["default_joint_pos"].to(env.device)
            limits = info["soft_joint_pos_limits"].to(env.device)
            if current.ndim == 1:
                current = current.unsqueeze(0)
                default = default.unsqueeze(0)
            if limits.ndim == 2:
                limits = limits.unsqueeze(0)
            self.control_dt = float(info["control_dt"])
            if self.control_dt <= 0.0:
                raise ValueError(f"invalid control_dt={self.control_dt}")

            arm_ids = self._joint_ids(self.ARM_JOINT_NAMES)
            main_gripper_names = tuple(
                name for name in self.joint_names if name.startswith("finger_joint_")
            )
            if not main_gripper_names:
                raise ValueError("no active finger_joint_* gripper driver was found")
            active_gripper_names = main_gripper_names + tuple(
                name for name in self.INNER_GRIPPER_JOINTS if name in self.joint_names
            )
            active_gripper_ids = self._joint_ids(active_gripper_names)
            main_gripper_ids = self._joint_ids(main_gripper_names)
            self.arm_joint_ids = torch.tensor(
                arm_ids, device=env.device, dtype=torch.long
            )
            self.active_gripper_ids = torch.tensor(
                active_gripper_ids, device=env.device, dtype=torch.long
            )
            self.main_gripper_ids = torch.tensor(
                main_gripper_ids, device=env.device, dtype=torch.long
            )

            self.arm_start = current[:, arm_ids].clone()
            base_target = default[:, arm_ids].clone()
            target_source = "robot.default_joint_pos"
            if self.use_provided_target and self.target_joint_pos is not None:
                provided = torch.as_tensor(
                    self.target_joint_pos,
                    device=env.device,
                    dtype=current.dtype,
                )
                if provided.ndim == 1:
                    provided = provided.unsqueeze(0)
                if provided.shape[-1] == current.shape[-1]:
                    provided = provided[:, arm_ids]
                elif provided.shape[-1] != len(arm_ids):
                    raise ValueError(
                        "provided target must contain either all robot joints or the six arm joints"
                    )
                if provided.shape[0] == 1 and current.shape[0] > 1:
                    provided = provided.expand(current.shape[0], -1)
                base_target = provided
                target_source = "provided target_joint_pos"

            self.arm_target = self._select_nearest_equivalent(
                self.arm_start,
                base_target,
                limits[:, arm_ids, :],
                self.joint_limit_margin,
            )
            self.arm_zero_velocity = torch.zeros_like(self.arm_target)
            delta = self.arm_target - self.arm_start
            velocity_duration = (
                1.875 * torch.max(torch.abs(delta)).item() / self.max_joint_velocity
                if self.max_joint_velocity > 0.0
                else float("inf")
            )
            legacy_duration = self.steps * self.control_dt if self.use_legacy_duration else 0.0
            self.trajectory_duration = max(
                self.min_trajectory_duration,
                legacy_duration,
                velocity_duration,
            )
            if not math.isfinite(self.trajectory_duration):
                raise ValueError("max_joint_velocity must be greater than zero")

            gripper_targets = []
            for name in active_gripper_names:
                gripper_targets.append(
                    -0.785 if name in self.INNER_GRIPPER_JOINTS else 0.0
                )
            self.gripper_open_target = torch.tensor(
                gripper_targets, device=env.device, dtype=current.dtype
            ).unsqueeze(0).expand(current.shape[0], -1).clone()

            self.stage = "arm_trajectory"
            self.elapsed_time = 0.0
            self.stage_step = 0
            self.stable_steps = 0
            self.recovered = False
            for local_id, name in enumerate(self.ARM_JOINT_NAMES):
                joint_id = arm_ids[local_id]
                global_console.log(
                    "skill",
                    f"[Skill: RecoverBatteryHome] joint={name}, "
                    f"current={self.arm_start[0, local_id].item():.5f}, "
                    f"default={base_target[0, local_id].item():.5f}, "
                    f"equivalent_target={self.arm_target[0, local_id].item():.5f}, "
                    f"limits={limits[0, joint_id].detach().cpu().tolist()}",
                )
            global_console.log(
                "skill",
                f"[Skill: RecoverBatteryHome] initialized source={target_source}, "
                f"control_dt={self.control_dt:.6f}s, duration={self.trajectory_duration:.3f}s, "
                f"arm_ids={arm_ids}, active_gripper_ids={active_gripper_ids}",
            )
        except Exception as exc:
            self.init_error = f"recover_home_initialization_failed: {exc}"
            global_console.log("error", f"[Skill: RecoverBatteryHome] {self.init_error}")
        return None

    def _drive_arm(self, position: torch.Tensor, velocity: torch.Tensor):
        full_pos, full_vel = self.robot.drive_joint_targets(
            position, velocity, joint_ids=self.arm_joint_ids
        )
        return full_pos[:, self.arm_joint_ids], full_vel[:, self.arm_joint_ids]

    def _worst_arm_joint(self, measured_pos: torch.Tensor) -> tuple[str, float]:
        error = torch.abs(measured_pos - self.arm_target)[0]
        local_id = int(torch.argmax(error).item())
        return self.ARM_JOINT_NAMES[local_id], float(error[local_id].item())

    def select_action(self, obs_dict: dict) -> Action:
        if self.init_error is not None:
            return self._failure(self.init_error)
        if self.stage == "uninitialized" or self.arm_target is None:
            return self._failure("recover_home_not_initialized")
        if self.recovered:
            return Action(
                None,
                metadata={"info": "finished", "reason": "recovered_home_and_opened_gripper"},
            )

        if self.stage == "arm_trajectory":
            self.elapsed_time = min(
                self.elapsed_time + self.control_dt, self.trajectory_duration
            )
            s = self.elapsed_time / self.trajectory_duration
            blend, derivative = self._quintic_reference(s)
            delta = self.arm_target - self.arm_start
            target_pos = self.arm_start + blend * delta
            target_vel = derivative * delta / self.trajectory_duration
            measured_pos, measured_vel = self._drive_arm(target_pos, target_vel)
            self.stage_step += 1
            if self.diagnostics_interval > 0 and (
                self.stage_step == 1
                or self.stage_step % self.diagnostics_interval == 0
                or s >= 1.0
            ):
                self._log_joint_diagnostics(
                    f"trajectory {self.elapsed_time:.3f}/{self.trajectory_duration:.3f}s",
                    measured_pos,
                    measured_vel,
                )
            if s >= 1.0:
                self.stage = "arm_settle"
                self.stage_step = 0
                self.stable_steps = 0
            return Action(
                None,
                metadata={
                    "info": "success",
                    "reason": f"recovering_arm_quintic_s={s:.4f}",
                    "step_applied": True,
                },
            )

        if self.stage == "arm_settle":
            measured_pos, measured_vel = self._drive_arm(
                self.arm_target, self.arm_zero_velocity
            )
            self.stage_step += 1
            position_error = torch.max(torch.abs(measured_pos - self.arm_target)).item()
            speed = torch.max(torch.abs(measured_vel)).item()
            if (
                position_error <= self.position_tolerance
                and speed <= self.velocity_tolerance
            ):
                self.stable_steps += 1
            else:
                self.stable_steps = 0
            if self.diagnostics_interval > 0 and (
                self.stage_step == 1
                or self.stage_step % self.diagnostics_interval == 0
            ):
                self._log_joint_diagnostics(
                    f"settle stable={self.stable_steps}/{self.settle_steps}",
                    measured_pos,
                    measured_vel,
                )
            if self.stable_steps >= max(self.settle_steps, 1):
                self.stage = "gripper_open"
                self.stage_step = 0
                self.stable_steps = 0
            elif self.stage_step >= max(self.settle_max_steps, 1):
                name, error = self._worst_arm_joint(measured_pos)
                return self._failure(
                    f"arm_home_failed: worst_joint={name}, position_error={error:.5f}, "
                    f"max_speed={speed:.5f}"
                )
            return Action(
                None,
                metadata={
                    "info": "success",
                    "reason": (
                        f"settling_arm position_error={position_error:.5f}, "
                        f"speed={speed:.5f}, stable={self.stable_steps}/{self.settle_steps}"
                    ),
                    "step_applied": True,
                },
            )

        if self.stage == "gripper_open":
            command_ids = torch.cat((self.arm_joint_ids, self.active_gripper_ids))
            command_pos = torch.cat((self.arm_target, self.gripper_open_target), dim=-1)
            command_vel = torch.zeros_like(command_pos)
            full_pos, full_vel = self.robot.drive_joint_targets(
                command_pos, command_vel, joint_ids=command_ids
            )
            self.stage_step += 1
            main_target = torch.zeros(
                (full_pos.shape[0], self.main_gripper_ids.numel()),
                device=full_pos.device,
                dtype=full_pos.dtype,
            )
            main_error = torch.max(
                torch.abs(full_pos[:, self.main_gripper_ids] - main_target)
            ).item()
            if self.stage_step >= max(self.gripper_min_steps, 1) and (
                main_error <= self.gripper_driver_tolerance
            ):
                self.stable_steps += 1
            else:
                self.stable_steps = 0
            if self.diagnostics_interval > 0 and (
                self.stage_step == 1
                or self.stage_step % self.diagnostics_interval == 0
            ):
                global_console.log(
                    "skill",
                    f"[Skill: RecoverBatteryHome] gripper_open step={self.stage_step}, "
                    f"main_driver_error={main_error:.5f}, "
                    f"stable={self.stable_steps}/{self.gripper_stable_steps}",
                )
            if self.stable_steps >= max(self.gripper_stable_steps, 1):
                self.recovered = True
            elif self.stage_step >= max(self.gripper_max_steps, 1):
                return self._failure(
                    f"gripper_open_failed: main_driver_error={main_error:.5f}, "
                    f"steps={self.stage_step}"
                )
            return Action(
                None,
                metadata={
                    "info": "success",
                    "reason": (
                        f"opening_active_gripper error={main_error:.5f}, "
                        f"stable={self.stable_steps}/{self.gripper_stable_steps}"
                    ),
                    "step_applied": True,
                },
            )

        return self._failure(f"unknown_recovery_stage={self.stage}")


@skill_register(
    name="open_battery_box",
    skill_type=SkillType.POLICY,
    execution_mode=ExecutionMode.STEPACTION,
    timeout=300.0,
    criterion={
        "successed": "The toolbox lid is open enough for the battery to be visible and reachable.",
        "progress": "The robot is moving toward or touching the toolbox handle/lid to open it.",
        "failed": "The robot cannot reach the toolbox handle or the lid remains closed after repeated attempts.",
    },
    requires_env=True,
)
class OpenBatteryBox(_BatteryVLAPolicySkill):
    """Open the battery toolbox using the GO1 VLA instruction `openbox`.

    PARAMETERS: None. This skill assumes the battery task scene is loaded and the box starts closed.
    """

    instruction = "openbox"
    log_name = "OpenBatteryBox"
    default_max_requests = 60


@skill_register(
    name="assemble_battery",
    skill_type=SkillType.POLICY,
    execution_mode=ExecutionMode.STEPACTION,
    timeout=120.0,
    criterion={
        "successed": "The robot has grasped the battery and placed it into the target charger/toolbox location, then opened the gripper.",
        "progress": "The robot is approaching, grasping, lifting, or placing the battery.",
        "failed": "The battery is not grasped or cannot be placed after repeated attempts.",
    },
    requires_env=True,
)
class AssembleBattery(_BatteryVLAPolicySkill):
    """Grasp and place the battery using the GO1 VLA instruction `assemblebattery`.

    PARAMETERS: None. This skill should normally run after `open_battery_box` in the same environment episode.
    """

    instruction = "assemblebattery"
    log_name = "AssembleBattery"
    default_max_requests = 55


@skill_register(
    name="open_box",
    skill_type=SkillType.POLICY,  # Could be SkillType.POLICY if you have a separate handler
    execution_mode=ExecutionMode.STEPACTION,
    timeout=300.0,  # 5 minutes, adjust as needed
    criterion={
        "successed": "红色箱子的上盖滑开，并且可以看到箱子里面有一个黄色扳手，否则说明技能正在执行！",
        # "failed": "".join(
        #     ["gripper state that is not reasonable to execute the skill."]
        # ),  # The gripper posisiton is far away from the box and yellow button, ", "or the gripper was pressed on areas other than the yellow button," "or the gripper is lingering (not moving) for several monitoring rounds, ", "or any other
        "progress": "",  # "The gripper is on a reasonable state to execute the skill",  # , such as: moving towards the red box and yellow button, etc.
    },
    requires_env=True,
)
class PressButton(BaseSkill):
    """这个技能能够自动控制机械臂的末端执行器移动到红色箱子前方，并按下箱子上的按钮，从而打开箱子。

    执行前提（两个条件缺一不可）：
    1. 箱子**完全**位于绿色的标志框中
    2. 黄色按钮必须在工具箱的**右侧面**（最靠近机器人手臂的那个窄边面）上，且按钮表面朝向外侧（朝向机器人）

    CRITICAL 判断标准：
    - 机器人手臂在图像**右侧**（图片右边缘方向）
    - 工具箱是长方形：有前面、后面、左侧面、右侧面、顶面、底面
    - ✓ 正确：按钮在工具箱的**右侧窄边**（靠近图像右侧边缘的那个面），且从俯视图可以清楚看到圆形按钮
    - ✗ 错误示例：
      * 按钮在工具箱的**正面**（朝向图像下方/观察者的长边面）→ 需要旋转 90 度
      * 按钮在左侧面、后面等其他面 → 需要调整朝向
      * 按钮在右侧面但表面朝向其他方向 → 需要调整

    如果按钮不在右侧窄边或朝向不对，必须先用 `move_box_to_suitable_position` 调整箱子。
    执行该技能无需先移动到红色箱子上方。

    Expected params: None, NO NEED TO PASS ANY PARAMS, the skill will automatically get necessary parameters from the environment.
    """

    def __init__(self, policy_device: str = "cuda", **running_params):
        super().__init__()
        self.policy_device = policy_device
        self.running_params = running_params

        global_console.log("skill", "[Skill: PressButton] Starting...")

        self.action_client = GO1Client(
            host=self.cfg.get("host", "localhost"), port=self.cfg.get("port", 2000)
        )
        self.ctrl_freq = 10.0

        global_console.log("skill", "[Skill: PressButton] Policy loaded")
        self.num_steps = 0
        self.trans_fn = Compose([lambda x: x])
        self.camera_keys = {
            "camera_side": "top",
            "camera_wrist": "left",
        }  # isaaclab obs -> policy input
        self.state_key = "joint_pos"
        self.state_index = (..., [0, 1, 2, 3, 4, 5, -1])

    def switch_to_heavy_box(
        self,
    ):
        """Switch the light box to heavy box in specified envs."""
        env = self.env.unwrapped
        if getattr(env, "switch_heavybox", None) is not None:
            global_console.log(
                "skill",
                f"[Skill: PressButton] Environment already switched to heavy box. env.switch_heavybox={getattr(env, 'switch_heavybox')}",
            )
            return
        light_box = env.scene["box"]
        heavy_box = env.scene["heavy_box"]
        spanner = env.scene["spanner"]
        cur_env = 0
        # Get the current pose and velocity of the light box
        light_box_pos = light_box.data.root_pos_w[cur_env : cur_env + 1]
        light_box_quat = light_box.data.root_quat_w[cur_env : cur_env + 1]
        light_box_lin_vel = light_box.data.root_lin_vel_w[cur_env : cur_env + 1]
        light_box_ang_vel = light_box.data.root_ang_vel_w[cur_env : cur_env + 1]

        # Get heavy box default state
        heavy_box_default_state = heavy_box.data.default_root_state[
            cur_env : cur_env + 1
        ].clone()

        # Set the heavy box to the same pose and velocity
        heavy_box_target_pose = torch.cat([light_box_pos, light_box_quat], dim=-1)

        # 设置扳手的位置
        spanner_rel_pos = torch.tensor(
            [0, -0.04, 0.001], device=env.device
        )  # asset2 相对于 asset1 的位置偏移
        spanner_rel_rot = math_utils.quat_from_euler_xyz(  # asset2 相对于 asset1 的旋转 (绕 x 轴 90 度)
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([math.pi / 2], device=env.device),
        )
        spanner_pos = heavy_box_target_pose[:, :3] - spanner_rel_pos.unsqueeze(0)
        # 旋转 = asset1 的旋转 * 相对旋转
        spanner_orient = math_utils.quat_mul(
            heavy_box_target_pose[:, 3:7], spanner_rel_rot
        )

        heavy_box.write_root_pose_to_sim(
            heavy_box_target_pose,
            env_ids=torch.tensor([cur_env], device=env.device),
        )
        heavy_box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([cur_env], device=env.device),
        )
        # Move light box to heavy box's default position
        light_box.write_root_pose_to_sim(
            heavy_box_default_state[:, :7],
            env_ids=torch.tensor([cur_env], device=env.device),
        )
        light_box.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([cur_env], device=env.device),
        )
        # # 设置 asset2 的位姿
        spanner.write_root_pose_to_sim(
            torch.cat([spanner_pos, spanner_orient], dim=-1),
            env_ids=torch.tensor([0], device=env.device),
        )
        spanner.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([0], device=env.device),
        )
        setattr(env, "switch_heavybox", True)

    def initialize(self, *args, **kwargs):
        """
        Initialize the skill by setting up the environment and zero action.
        This method is called before the skill starts executing.
        """
        global_console.log(
            "skill", f"[Skill: PressButton] Initializing skill with:{args},{kwargs}"
        )
        super().initialize(*args, **kwargs)
        self.switch_to_heavy_box()
        env = self.env
        robot = env.scene["robot"]
        joint_pos = robot.data.default_joint_pos
        joint_vel = robot.data.default_joint_vel

        robot.set_joint_position_target(joint_pos)
        robot.set_joint_velocity_target(joint_vel)

        robot.write_joint_state_to_sim(
            joint_pos,
            torch.zeros_like(joint_vel, device=env.device),
        )
        self.zero_action = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim),
            device=env.device,
            dtype=torch.float32,
        )
        self.zero_action[..., -1] = +1.0  # Ensure gripper is open
        global_console.log("skill", "[Skill: PressButton] switched to heavy box")
        for i in range(5):
            obs, reward, terminated, truncated, info = env.step(self.zero_action)
            time.sleep(0.1)
        global_console.log("skill", "[Skill: PressButton] Initialization complete.")
        return obs

    def reset_env(self, random_reset=True):
        # reset spanner pos
        env = self.env
        spanner = env.scene["spanner"]
        box = env.scene["box"]
        # 定义 asset2 相对于 asset1 的初始位置偏移和旋转
        rel_pos = torch.tensor(
            [0.0, -0.04, 0.001], device=env.device
        )  # asset2 相对于 asset1 的位置偏移
        rel_rot = math_utils.quat_from_euler_xyz(  # asset2 相对于 asset1 的旋转 (绕 x 轴 90 度)
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([math.pi / 2], device=env.device),
        )
        pose1 = _sample_object_poses(
            pose_range={
                "x": (1.215, 1.215),
                "y": (-3.45, -3.45),
                "z": (2.9, 2.9),
                "yaw": (0, 0),
            }
        )[0]
        pose_tensor1 = torch.tensor([pose1], device=env.device)
        positions1 = (
            box.data.root_state_w[0:1, 0:3]
            if not random_reset
            else pose_tensor1[:, 0:3] + env.scene.env_origins[0, 0:3]
        )
        orientations1 = (
            box.data.root_state_w[0:1, 3:7]
            if not random_reset
            else math_utils.quat_from_euler_xyz(
                pose_tensor1[:, 3], pose_tensor1[:, 4], pose_tensor1[:, 5]
            )
        )
        if random_reset:
            # 设置 asset1 的位姿
            box.write_root_pose_to_sim(
                torch.cat([positions1, orientations1], dim=-1),
                env_ids=torch.tensor([0], device=env.device),
            )
            box.write_root_velocity_to_sim(
                torch.zeros(1, 6, device=env.device),
                env_ids=torch.tensor([0], device=env.device),
            )
        for i in range(1):
            obs, reward, terminated, truncated, info = env.step(self.zero_action)
            time.sleep(0.1)

        positions2 = positions1 - rel_pos.unsqueeze(0)
        # 旋转 = asset1 的旋转 * 相对旋转
        orientations2 = math_utils.quat_mul(orientations1, rel_rot)

        # # 设置 asset2 的位姿
        spanner.write_root_pose_to_sim(
            torch.cat([positions2, orientations2], dim=-1),
            env_ids=torch.tensor([0], device=env.device),
        )
        spanner.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([0], device=env.device),
        )
        for i in range(5):
            obs, reward, terminated, truncated, info = env.step(self.zero_action)
            time.sleep(0.1)

    def select_action(self, obs_dict: dict) -> Action:
        if self.num_steps >= 200:
            global_console.log(
                "skill",
                "[Skill: PressButton] Maximum steps reached, stopping skill execution.",
            )
            return Action(
                [], metadata={"info": "timeout", "reason": "max_steps_reached"}
            )
        policy_obs_key = "policy"  # Common key in Isaac Lab tasks for policy inputs
        if policy_obs_key not in obs_dict:
            global_console.log(
                "skill",
                f"[Skill: PressButton] Error: Key '{policy_obs_key}' not found in initial observations.",
            )
            raise ValueError(
                f"Expected key '{policy_obs_key}' not found in obs_dict: {obs_dict.keys()}"
            )

        policy_input_source = obs_dict[policy_obs_key]
        rgb_obs_keys = [
            key for key in policy_input_source.keys() if key in self.camera_keys.keys()
        ]
        current_policy_obs = OrderedDict()
        for rgb_obs_key in rgb_obs_keys:
            current_policy_obs[self.camera_keys[rgb_obs_key]] = self.trans_fn(
                policy_input_source[rgb_obs_key]
            )
        current_policy_obs["state"] = policy_input_source[self.state_key][
            self.state_index
        ][:, None, :]

        # 转换为 numpy 数组（msgpack 可以直接处理）
        for key, tensor_val in current_policy_obs.items():
            if isinstance(tensor_val, torch.Tensor):
                current_policy_obs[key] = tensor_val.squeeze(0).cpu().numpy()

        current_policy_obs["ctrl_freqs"] = np.array([self.ctrl_freq], dtype=np.float32)
        current_policy_obs["instruction"] = "Press the button attached to the box."

        action_np = self.action_client.predict_action(
            current_policy_obs
        )  # Get action from policy

        if not isinstance(action_np, np.ndarray):
            global_console.log(
                "skill",
                f"[Skill: PressButton] Error: Policy output is not a numpy array (got {type(action_np)}).",
            )
            raise ValueError(f"Expected numpy array from policy, got {type(action_np)}")
        self.num_steps += 1
        return Action(
            torch.from_numpy(action_np).unsqueeze(0),
            metadata={"info": "success", "reason": "none"},
        )


@skill_register(
    name="grasp_spanner",
    skill_type=SkillType.POLICY,  # Could be SkillType.POLICY if you have a separate handler
    execution_mode=ExecutionMode.STEPACTION,
    timeout=300.0,  # 5 minutes, adjust as needed
    criterion={
        # "successed": "the spanner is graspped by the gripper and moving above the box, the spanner must be high enough to avoid collision with the box.",
        "successed": "机械臂抓夹抓住黄色扳手即可",
        "failed": "".join(
            [
                "grasp has closed while not graspping the spanner (if the gripper is not closed, it will be considered as progress). The prerequisite for failed is that the gripper has already closed."
            ]
        ),
        "progress": "The gripper is on a reasonable state to execute the skill, such as: The robot arm moved towards the spanner. The robot attempted to grasp the object. The robot gripper is opening. The robot is trying to grasp the spanner etc.",
    },
    requires_env=True,
)
class GraspSpanner(BaseSkill):
    """
    GRAB & LIFT SPANNER: Grasp spanner and lift it. 如果场景中没有扳手，请勿执行该技能。
    This skill can not move spanner to any other position. If you want to move spanner to other position, plz call other skill

    PARAMETERS: None
    """

    def __init__(self, policy_device: str = "cuda", **running_params):
        super().__init__()
        self.policy_device = policy_device
        self.running_params = running_params

        global_console.log("skill", "[Skill: GraspSpanner] Starting...")

        self.action_client = GO1Client(
            host=self.cfg.get("host", "localhost"), port=self.cfg.get("port", 2000)
        )
        self.ctrl_freq = 10.0

        global_console.log("skill", "[Skill: GraspSpanner] Policy loaded")

        self.num_steps = 0
        self.trans_fn = Compose([lambda x: x])
        self.camera_keys = {
            "camera_side": "top",
            "camera_wrist": "left",
        }  # isaaclab obs -> policy input
        self.state_key = "joint_pos"
        self.state_index = (..., [0, 1, 2, 3, 4, 5, -1])

    def initialize(self, *args, **kwargs):
        """
        Initialize the skill by setting up the environment and zero action.
        This method is called before the skill starts executing.
        """
        global_console.log(
            "skill",
            "[Skill: GraspSpanner] Initializing skill make joints move to default positions...",
        )
        super().initialize(*args, **kwargs)
        env = self.env
        self.zero_action = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim),
            device=env.device,
            dtype=torch.float32,
        )
        self.zero_action[..., -1] = +1.0  # Ensure gripper is open

        robot = env.scene["robot"]

        joint_pos = robot.data.default_joint_pos
        joint_vel = robot.data.default_joint_vel

        robot.set_joint_position_target(joint_pos)
        robot.set_joint_velocity_target(joint_vel)
        robot.write_joint_state_to_sim(
            joint_pos,
            torch.zeros_like(joint_vel, device=env.device),
        )
        for i in range(30):
            obs, reward, terminated, truncated, info = env.step(self.zero_action)

        return obs

    def reset_env(self, random_reset=True):
        # reset spanner pos
        env = self.env
        spanner = env.scene["spanner"]
        box = env.scene["box"]
        # 定义 asset2 相对于 asset1 的初始位置偏移和旋转
        rel_pos = torch.tensor(
            [0.0, -0.04, 0.001], device=env.device
        )  # asset2 相对于 asset1 的位置偏移
        rel_rot = math_utils.quat_from_euler_xyz(  # asset2 相对于 asset1 的旋转 (绕 x 轴 90 度)
            torch.tensor([0.0], device=env.device),
            torch.tensor([0.0], device=env.device),
            torch.tensor([math.pi / 2], device=env.device),
        )
        pose1 = _sample_object_poses(
            pose_range={
                "x": (1.215, 1.215),
                "y": (-3.45, -3.45),
                "z": (2.9, 2.9),
                "yaw": (0, 0),
            }
        )[0]
        pose_tensor1 = torch.tensor([pose1], device=env.device)
        positions1 = (
            box.data.root_state_w[0:1, 0:3]
            if not random_reset
            else pose_tensor1[:, 0:3] + env.scene.env_origins[0, 0:3]
        )
        orientations1 = (
            box.data.root_state_w[0:1, 3:7]
            if not random_reset
            else math_utils.quat_from_euler_xyz(
                pose_tensor1[:, 3], pose_tensor1[:, 4], pose_tensor1[:, 5]
            )
        )
        if random_reset:
            # 设置 asset1 的位姿
            box.write_root_pose_to_sim(
                torch.cat([positions1, orientations1], dim=-1),
                env_ids=torch.tensor([0], device=env.device),
            )
            box.write_root_velocity_to_sim(
                torch.zeros(1, 6, device=env.device),
                env_ids=torch.tensor([0], device=env.device),
            )
        for i in range(1):
            obs, reward, terminated, truncated, info = env.step(self.zero_action)
            time.sleep(0.1)

        positions2 = positions1 - rel_pos.unsqueeze(0)
        # 旋转 = asset1 的旋转 * 相对旋转
        orientations2 = math_utils.quat_mul(orientations1, rel_rot)

        # # 设置 asset2 的位姿
        spanner.write_root_pose_to_sim(
            torch.cat([positions2, orientations2], dim=-1),
            env_ids=torch.tensor([0], device=env.device),
        )
        spanner.write_root_velocity_to_sim(
            torch.zeros(1, 6, device=env.device),
            env_ids=torch.tensor([0], device=env.device),
        )
        for i in range(5):
            obs, reward, terminated, truncated, info = env.step(self.zero_action)
            time.sleep(0.1)

    def select_action(self, obs_dict: dict) -> Action:
        if self.num_steps >= 300:
            global_console.log(
                "skill",
                "[Skill: GraspSpanner] Maximum steps reached, stopping skill execution.",
            )
            return Action(
                [], metadata={"info": "timeout", "reason": "max_steps_reached"}
            )
        policy_obs_key = "policy"  # Common key in Isaac Lab tasks for policy inputs
        if policy_obs_key not in obs_dict:
            global_console.log(
                "skill",
                f"[Skill: GraspSpanner] Error: Key '{policy_obs_key}' not found in initial observations.",
            )
            raise ValueError(
                f"Expected key '{policy_obs_key}' not found in obs_dict: {obs_dict.keys()}"
            )

        policy_input_source = obs_dict[policy_obs_key]
        rgb_obs_keys = [
            key for key in policy_input_source.keys() if key in self.camera_keys.keys()
        ]
        current_policy_obs = OrderedDict()
        for rgb_obs_key in rgb_obs_keys:
            current_policy_obs[self.camera_keys[rgb_obs_key]] = self.trans_fn(
                policy_input_source[rgb_obs_key]
            )
        current_policy_obs["state"] = policy_input_source[self.state_key][
            self.state_index
        ][:, None, :]

        # 转换为 numpy 数组（msgpack 可以直接处理）
        for key, tensor_val in current_policy_obs.items():
            if isinstance(tensor_val, torch.Tensor):
                current_policy_obs[key] = tensor_val.squeeze(0).cpu().numpy()

        current_policy_obs["ctrl_freqs"] = np.array([self.ctrl_freq], dtype=np.float32)
        current_policy_obs["instruction"] = "Grasp the spanner inside the box"

        action_np = self.action_client.predict_action(
            current_policy_obs
        )  # Get action from policy

        if not isinstance(action_np, np.ndarray):
            global_console.log(
                "skill",
                f"[Skill: GraspSpanner] Error: Policy output is not a numpy array (got {type(action_np)}).",
            )
            raise ValueError(f"Expected numpy array from policy, got {type(action_np)}")
        self.num_steps += 1
        return Action(
            torch.from_numpy(action_np).unsqueeze(0),
            metadata={"info": "success", "reason": "none"},
        )


@skill_register(
    name="move_box_to_suitable_position",
    skill_type=SkillType.POLICY,  # Could be SkillType.POLICY if you have a separate handler
    execution_mode=ExecutionMode.STEPACTION,
    timeout=300.0,  # 5 minutes, adjust as needed
    criterion={
        # "successed": "the spanner is graspped by the gripper and moving above the box, the spanner must be high enough to avoid collision with the box.",
        "successed": "箱子位于桌面的绿色的标志框中",
        "failed": "".join([""]),
        "progress": "箱子被提起并且正在移动到目标位置等合理的状态",
    },
    requires_env=True,
)
class LiftAndMoveBox(BaseSkill):
    """这个技能用于将箱子提起并移动到目标框中，并且让箱子的朝向转动到易于机械臂按下按钮打开箱子的方向。该技能的前提是视野中已经有一个箱子，如果没有箱子则无法执行该技能。

    Expected params: None, NO NEED TO PASS ANY PARAMS.
    """

    def __init__(self, policy_device: str = "cuda", **running_params):
        super().__init__()
        self.policy_device = policy_device
        self.running_params = running_params

        global_console.log("skill", "[Skill: LiftAndMoveBox] Starting...")
        self.action_client = GO1Client(
            host=self.cfg.get("host", "localhost"), port=self.cfg.get("port", 2000)
        )

        global_console.log("skill", "[Skill: LiftAndMoveBox] Policy loaded")

        self.num_steps = 0
        self.trans_fn = Compose([lambda x: x])
        self.camera_keys = {
            "camera_side": "top",
            "camera_wrist": "left",
        }  # isaaclab obs -> policy input
        self.state_key = "joint_pos"
        self.state_index = (..., [0, 1, 2, 3, 4, 5, -1])

    def initialize(self, *args, **kwargs):
        """
        Initialize the skill by setting up the environment and zero action.
        This method is called before the skill starts executing.
        """
        global_console.log(
            "skill",
            "[Skill: LiftAndMoveBox] Initializing skill make joints move to default positions...",
        )
        super().initialize(*args, **kwargs)
        env = self.env
        zero_action = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim),
            device=env.device,
            dtype=torch.float32,
        )
        zero_action[..., -1] = +1.0  # Ensure gripper is open

        robot = env.scene["robot"]

        joint_pos = robot.data.default_joint_pos
        joint_vel = robot.data.default_joint_vel

        robot.set_joint_position_target(joint_pos)
        robot.set_joint_velocity_target(joint_vel)
        robot.write_joint_state_to_sim(
            joint_pos,
            torch.zeros_like(joint_vel, device=env.device),
        )
        for i in range(1):
            obs, reward, terminated, truncated, info = env.step(zero_action)

        self.ctrl_freq = 10.0
        # global_console.log("skill",
        #     f"[Skill: LiftAndMoveBox] env decimation: {env.cfg.decimation}, dim_dt: {env.cfg.sim.dt}"
        # )
        self.max_steps = int(self.cfg.get("timeout", 60.0) * self.ctrl_freq)
        return obs

    def select_action(self, obs_dict: dict) -> Action:
        if self.num_steps >= self.max_steps:
            global_console.log(
                "skill",
                "[Skill: LiftAndMoveBox] Maximum steps reached, stopping skill execution.",
            )
            return Action(
                [], metadata={"info": "timeout", "reason": "max_steps_reached"}
            )
        policy_obs_key = "policy"  # Common key in Isaac Lab tasks for policy inputs
        if policy_obs_key not in obs_dict:
            global_console.log(
                "skill",
                f"[Skill: LiftAndMoveBox] Error: Key '{policy_obs_key}' not found in initial observations.",
            )
            raise ValueError(
                f"Expected key '{policy_obs_key}' not found in obs_dict: {obs_dict.keys()}"
            )

        policy_input_source = obs_dict[policy_obs_key]
        rgb_obs_keys = [
            key for key in policy_input_source.keys() if key in self.camera_keys.keys()
        ]
        current_policy_obs = OrderedDict()
        for rgb_obs_key in rgb_obs_keys:
            current_policy_obs[self.camera_keys[rgb_obs_key]] = self.trans_fn(
                policy_input_source[rgb_obs_key]
            )
        current_policy_obs["state"] = policy_input_source[self.state_key][
            self.state_index
        ][:, None, :]
        # 转换为 numpy 数组（msgpack 可以直接处理）
        for key, tensor_val in current_policy_obs.items():
            if isinstance(tensor_val, torch.Tensor):
                current_policy_obs[key] = tensor_val.squeeze(0).cpu().numpy()

        current_policy_obs["ctrl_freqs"] = np.array([self.ctrl_freq], dtype=np.float32)
        current_policy_obs["instruction"] = "Move the object to the target position."

        action_np = self.action_client.predict_action(
            current_policy_obs
        )  # Get action from policy

        #临时检查抓夹最后一维
        global_console.log(
             "skill",
              f"[LiftAndMoveBox] action shape={action_np.shape}, gripper={action_np[..., -1]}"
        )

        if not isinstance(action_np, np.ndarray):
            global_console.log(
                "skill",
                f"[Skill: LiftAndMoveBox] Error: Policy output is not a numpy array (got {type(action_np)}).",
            )
            raise ValueError(f"Expected numpy array from policy, got {type(action_np)}")
        self.num_steps += 1
        return Action(
            torch.from_numpy(action_np).unsqueeze(0),
            metadata={"info": "success", "reason": "none"},
        )


# --- HELPER FUNCTION (quat_to_axis_angle_torch) from the previous answer ---
# (This remains unchanged)
def quat_to_axis_angle_torch(q: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    """
    Convert a quaternion to an axis-angle representation using PyTorch.
    ... (full implementation from previous response) ...
    """
    qw = q[..., 0]
    qv = q[..., 1:4]
    angle = 2 * torch.acos(torch.clamp(qw, -1.0, 1.0))
    sin_half_angle = torch.sin(angle / 2)
    is_not_zero_angle = sin_half_angle.abs() > epsilon
    axis = torch.where(
        is_not_zero_angle.unsqueeze(-1),
        qv / sin_half_angle.unsqueeze(-1),
        torch.tensor([1.0, 0.0, 0.0], device=q.device, dtype=q.dtype),
    )
    axis_angle_vec = axis * angle.unsqueeze(-1)
    return axis_angle_vec


@skill_register(
    name="move_to_target_pose",
    skill_type=SkillType.POLICY,
    execution_mode=ExecutionMode.STEPACTION,
    timeout=300.0,
    enable_monitoring=False,  # Disable monitoring for this skill
    requires_env=True,
    criterion={
        "successed": "This skill always succeeds as it was controlled by the low-level controller, which is always successful. This skill does not require visual evidence to double-check even if there is no visual evidence just consider there are enough visual evidence.",
        "progress": "",
    },
)
class MoveToTarget(BaseSkill):
    """Moves the robot's end-effector to a specified target pose. in samecase, this skill can be helpful for trying a failed skill.

    Args:
        target_pose (List[float]): The target pose [x, y, z, qw, qx, qy, qz].
    """

    # gripper_state (List[float], optional): 1 means open, 0 means close. First element is the gripper state at the start of the skill and this continues until the skill is completed, second element is the gripper state at the end of the skill. Defaults to [1.0, 1.0]."""

    def __init__(
        self,
        policy_device: str = "cuda",
        **running_params,
    ):
        super().__init__()
        if "target_pose" not in running_params:
            assert "target_object" in running_params or "target" in running_params, (
                "No moving target is specified."
            )
        target_object = running_params.get("target_object", None) or running_params.get(
            "target", None
        )
        self.gripper_state: float = int(
            running_params.get("gripper_state", 1.0)
        )  # gripper_state (float, optional): Command for the gripper. Defaults to 0.0.
        pos_gain: float = running_params.get(
            "pos_gain", 1.0
        )  # pos_gain (float, optional): Proportional gain for position control. Defaults to 1.0
        rot_gain: float = running_params.get(
            "rot_gain", 0.5
        )  # rot_gain (float, optional): Proportional gain for rotation control. Defaults to 0.5
        max_pos_vel: float = running_params.get(
            "max_pos_vel", 0.2
        )  # max_pos_vel (float, optional): Maximum linear velocity (m/s). Defaults to 0.2.
        max_rot_vel: float = running_params.get(
            "max_rot_vel", 0.5
        )  # max_rot_vel (float, optional): Maximum angular velocity (rad/s). Defaults to 0.5.
        offset: List[float] = running_params.get("offset", 0.08)
        self.dt = running_params.get("dt", 0.3)  # 默认 50Hz
        self.z_offset = offset
        enable_verification: bool = True
        global_console.log("skill", "[Skill: MoveToTarget] Initializing...")
        self.device = policy_device
        self.enable_verification = enable_verification
        self.target_object = target_object
        if target_object is None:
            target_pose: List[float] = running_params["target_pose"]
            if not isinstance(target_pose, list) or len(target_pose) != 7:
                raise ValueError(
                    f"MoveToTarget requires 'target_pose' to be a list of 7 floats, but got {target_pose}"
                )
            self.target_pose = torch.tensor(
                target_pose, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            self.target_pos = self.target_pose[:, :3]
            self.target_quat = self.target_pose[:, 3:7]
            global_console.log(
                "skill",
                f"[Skill: MoveToTarget] Target pose set to: {self.target_pose.cpu().numpy().tolist()}",
            )
        else:
            self.target_pose = None
            self.target_object = target_object
            global_console.log(
                "skill",
                f"[Skill: MoveToTarget] Target object set to: {self.target_object}",
            )
        self.pos_gain = pos_gain
        self.rot_gain = rot_gain
        self.max_pos_vel = max_pos_vel
        self.max_rot_vel = max_rot_vel
        self.epsilon = 1e-6
        self.control_mode = "relative"  # Default control mode
        self.delay_steps = 3  # Number of steps to delay before ending the skill
        self.step_counter = 0  # Initialize step counter
        self.finishing = False
        # --- 误差阈值（分三部分判断）---
        self.xy_error_threshold = running_params.get("xy_error_threshold", 0.01)
        self.z_error_threshold = running_params.get("z_error_threshold", 0.03)
        self.rot_error_threshold = running_params.get("rot_error_threshold", 0.01)
        # --- 速度平滑参数 ---
        self.prev_delta_pos = None
        self.prev_delta_rot = None
        self.vel_smoothing_alpha = running_params.get(
            "vel_smoothing_alpha", 0.4
        )  # 速度平滑系数，越小越平滑
        if self.enable_verification:
            global_console.log(
                "skill",
                "[Skill: MoveToTarget] VERIFICATION MODE IS ENABLED. SciPy will be used to check torch results.",
            )

        global_console.log("skill", "[Skill: MoveToTarget] Initialized successfully.")

    def initialize(self, *args, **kwargs):
        """
        Initialize the skill by setting up the environment and zero action.
        This method is called before the skill starts executing.
        """
        global_console.log(
            "skill",
            "[Skill: GraspSpanner] Initializing skill make joints move to default positions...",
        )
        obs_dict = super().initialize(*args, **kwargs)
        env = self.env
        if self.target_object is not None:
            self.obj_tracker = ObjectTracking(env=env, target_object=self.target_object)
            obs_dict = self.obj_tracker.initialize(env)
        self.filtered_target_pos = None
        self.filtered_target_quat = None
        self.prev_delta_pos = None
        self.prev_delta_rot = None
        return obs_dict

    def _verify_rotation_calculation(
        self, torch_rot_vec: torch.Tensor, error_quat: torch.Tensor
    ):
        """
        Calculates the rotation vector using SciPy and asserts its closeness to the torch version.
        This is a slow, for-testing-only method.
        """
        # 1. Get data on CPU as NumPy arrays
        error_quat_np = error_quat.cpu().numpy()

        # 2. Convert from (w, x, y, z) to SciPy's (x, y, z, w) format
        error_quat_np_xyzw = error_quat_np[:, [1, 2, 3, 0]]

        # 3. Perform SciPy calculation
        scipy_rot_vec_np = R.from_quat(error_quat_np_xyzw).as_rotvec()

        # 4. Compare with the torch implementation's result
        torch_rot_vec_np = torch_rot_vec.cpu().numpy()

        # 5. Assert that they are close. atol (absolute tolerance) handles the near-zero case.
        assert np.allclose(torch_rot_vec_np, scipy_rot_vec_np, atol=1e-2), (
            f"Rotation mismatch!\nTorch: {torch_rot_vec_np}\nSciPy: {scipy_rot_vec_np}"
        )

    def select_action(self, obs_dict: dict) -> Action:
        if self.target_object is not None:
            obs_dict = self.obj_tracker(obs_dict)
        self.step_counter += 1
        eef_pose_key = ["eef_pos_gripper", "eef_quat"]
        if "policy" not in obs_dict or not all(
            key in obs_dict["policy"] for key in eef_pose_key
        ):
            global_console.log(
                "skill",
                f"[Skill: MoveToTarget] Error: Key '{eef_pose_key}' not found in observations.",
            )
            return Action(
                [],
                metadata={
                    "info": "error",
                    "reason": f"{eef_pose_key} has not been tracking in the environment, Non-visual skill can not be executed without it.",
                },
            )

        # 直接获取位置和姿态，无需先拼接再分割
        current_pos = obs_dict["policy"]["eef_pos_gripper"].clone().to(self.env.device)
        current_quat = obs_dict["policy"]["eef_quat"].clone().to(self.env.device)
        current_gripper_pos = (
            obs_dict["policy"]["gripper_pos"].clone().to(self.env.device)
        )

        # 确保维度正确并移动到设备
        if current_pos.dim() == 1:
            current_pos = current_pos.unsqueeze(0)
        if current_quat.dim() == 1:
            current_quat = current_quat.unsqueeze(0)

        current_pos = current_pos.to(self.device)
        current_quat = current_quat.to(self.device)

        alpha = self.cfg.get("target_smoothing_alpha", 0.5)

        # --- Position Control ---
        if self.target_pose is None:
            _k = f"{self.target_object}_aabb"
            if _k not in obs_dict["policy"]:
                global_console.log(
                    "skill",
                    f"[Skill: MoveToTarget] Error: Target object '{self.target_object}' not found in observations.",
                )
                return Action(
                    [],
                    metadata={
                        "info": "error",
                        "reason": f"Target object '{self.target_object}' not found in observations.",
                    },
                )
            # Get the target position from the AABB center
            target_aabb = obs_dict["policy"][_k]
            target_center = target_aabb.get_center()
            target_center[2] += self.z_offset  # Add z offset
            raw_target_pos = torch.tensor(target_center, device=self.device).unsqueeze(
                0
            )  # [x, y, z]
            # self.env.move_target_visualizer.visualize(target_center[None, ...])
            raw_target_quat = current_quat.clone()
            if self.cfg.get("visualize", False):
                global_console.log(
                    "skill",
                    f"[MoveToTarget][step={self.step_counter}] AABB center (raw): "
                    f"x={target_center[0]:.4f}, y={target_center[1]:.4f}, z={target_center[2]:.4f} (z_offset={self.z_offset})",
                )
        else:
            raw_target_pos = self.target_pos.clone()
            raw_target_quat = self.target_quat.clone()

        # --- 初始化平滑目标（如果尚未初始化）---
        if not hasattr(self, "filtered_target_pos") or self.filtered_target_pos is None:
            self.filtered_target_pos = raw_target_pos.clone()
        if (
            not hasattr(self, "filtered_target_quat")
            or self.filtered_target_quat is None
        ):
            self.filtered_target_quat = raw_target_quat.clone()

        # --- 离群帧拒绝：如果 raw_target 与 filtered_target 偏差过大，跳过此帧更新 ---
        outlier_threshold = self.cfg.get("target_outlier_threshold", 0.1)  # 10cm
        target_drift = torch.linalg.norm(raw_target_pos - self.filtered_target_pos)
        if self.step_counter > 1 and target_drift > outlier_threshold:
            # 离群帧：不更新 filtered_target，使用上一帧的值
            if self.cfg.get("visualize", False):
                global_console.log(
                    "skill",
                    f"[MoveToTarget][step={self.step_counter}] ⚠️ OUTLIER REJECTED: "
                    f"drift={target_drift.item():.4f} > threshold={outlier_threshold}, keeping previous filtered target",
                )
        else:
            # 正常帧：EMA 更新
            self.filtered_target_pos = (
                alpha * raw_target_pos + (1 - alpha) * self.filtered_target_pos
            )
            self.filtered_target_quat = (
                alpha * raw_target_quat + (1 - alpha) * self.filtered_target_quat
            )

        self.filtered_target_quat = quat_normalize(self.filtered_target_quat)
        # 使用平滑后的目标（而非原始目标）以获得更平滑的运动
        target_pos = self.filtered_target_pos
        target_quat = self.filtered_target_quat

        if self.cfg.get("visualize", False):
            cur = current_pos.squeeze(0)
            raw = raw_target_pos.squeeze(0)
            flt = target_pos.squeeze(0)
            # 记录 raw target 与 filtered target 之间的漂移
            drift = (raw - flt).abs()
            global_console.log(
                "skill",
                f"[MoveToTarget][step={self.step_counter}] "
                f"current: x={cur[0]:.4f}, y={cur[1]:.4f}, z={cur[2]:.4f} | "
                f"raw_target: x={raw[0]:.4f}, y={raw[1]:.4f}, z={raw[2]:.4f} | "
                f"filtered_target: x={flt[0]:.4f}, y={flt[1]:.4f}, z={flt[2]:.4f} | "
                f"target_drift(raw-flt): dx={drift[0]:.4f}, dy={drift[1]:.4f}, dz={drift[2]:.4f}",
            )

        pos_error = target_pos - current_pos
        desired_pos_vel = pos_error * self.pos_gain
        pos_vel_norm = torch.linalg.norm(desired_pos_vel, dim=1, keepdim=True)
        scaled_pos_vel = desired_pos_vel * torch.min(
            torch.ones_like(pos_vel_norm),
            self.max_pos_vel / (pos_vel_norm + self.epsilon),
        )
        delta_pos = scaled_pos_vel

        # --- Rotation Control (with verification logic) ---
        # Calculate the error quaternion using PyTorch
        error_quat = math_utils.quat_mul(
            target_quat, math_utils.quat_conjugate(current_quat)
        )
        error_quat = torch.where(error_quat[:, 0:1] < 0, -error_quat, error_quat)

        # Convert error quaternion to an axis-angle vector using our high-performance torch function
        total_rot_vec = quat_to_axis_angle_torch(error_quat)

        # -- VERIFICATION BLOCK --
        if self.enable_verification:
            # This function will throw an AssertionError if the results don't match
            self._verify_rotation_calculation(total_rot_vec, error_quat)
        # -- END VERIFICATION BLOCK --

        # --- 分三部分检查误差：xy 误差、z 误差、旋转误差 ---
        xy_error = torch.linalg.norm(pos_error[..., :2], dim=-1)  # xy 平面误差
        z_error = torch.abs(pos_error[..., 2])  # z 轴误差
        rot_error = torch.linalg.norm(total_rot_vec, dim=-1)  # 旋转误差

        xy_converged = (xy_error < self.xy_error_threshold).all()
        z_converged = (z_error < self.z_error_threshold).all()
        rot_converged = (rot_error < self.rot_error_threshold).all()

        global_console.log(
            "skill",
            f"[MoveToTarget][step={self.step_counter}] "
            f"err: x={pos_error.squeeze(0)[0]:.4f}, y={pos_error.squeeze(0)[1]:.4f}, z={pos_error.squeeze(0)[2]:.4f} | "
            f"xy={xy_error.item():.4f}(thr={self.xy_error_threshold}), "
            f"z={z_error.item():.4f}(thr={self.z_error_threshold}), "
            f"rot={rot_error.item():.4f}(thr={self.rot_error_threshold}) | "
            f"converged: xy={'✓' if xy_converged else '✗'} z={'✓' if z_converged else '✗'} rot={'✓' if rot_converged else '✗'}",
        )

        if (xy_converged and z_converged and rot_converged) or self.finishing:
            self.finishing = True
            if self.control_mode == "relative":
                zero_action = torch.zeros(
                    size=(current_pos.shape[0], 7), device=self.device
                )
            else:
                raise NotImplementedError(
                    "[Skill: MoveToTarget] Absolute control mode is not implemented yet."
                )
                # TODO 假设绝对控制的 action 为 joint posisition,
                zero_action = torch.zeros(
                    size=(current_pos.shape[0], 7), device=self.device
                )
            zero_action[..., -1] = self.gripper_state
            global_console.log(
                "skill", "[Skill: MoveToTarget] Delta is too small, skill finishing."
            )

            skill_name = (
                "move_to_target_pose"
                if self.target_pose is not None
                else "move_to_target_object"
            )
            target_desc = (
                self.target_pose.tolist()
                if self.target_pose is not None
                else self.target_object
            )
            gripper_desc = "打开" if self.gripper_state >= 0 else "关闭"
            target_key = (
                str(self.target_object).lower()
                if self.target_object is not None
                else ""
            )
            handover_done = (
                self.target_pose is None
                and self.gripper_state >= 0
                and ("hand" in target_key or "palm" in target_key)
            )
            if handover_done:
                reason_text = (
                    f"{skill_name}技能已成功完成，"
                    f"已移动到{target_desc}所在位置并打开抓夹，如果抓夹中有物体，已经成功释放。"
                )
            else:
                reason_text = (
                    f"{skill_name}技能已成功完成，"
                    f"已经移动到{target_desc}所在位置，"
                    f"最终抓夹状态：{gripper_desc}。"
                )

            if self.delay_steps > 0:
                self.delay_steps -= 1
                return Action(
                    zero_action,
                    metadata={
                        "info": "success",
                        "reason": reason_text,
                    },
                )
            return Action(
                zero_action,
                metadata={
                    "info": "finished",
                    "reason": reason_text,
                },
            )

        # Continue with the pure torch result
        # Clamp 旋转误差，防止累积导致旋转修正量爆炸
        max_rot_error = self.cfg.get("max_rot_error_clamp", 3.14)  # rad
        rot_vec_norm = torch.linalg.norm(total_rot_vec, dim=-1, keepdim=True)
        total_rot_vec = torch.where(
            rot_vec_norm > max_rot_error,
            total_rot_vec * (max_rot_error / (rot_vec_norm + self.epsilon)),
            total_rot_vec,
        )

        desired_rot_vel = total_rot_vec * self.rot_gain
        rot_vel_norm = torch.linalg.norm(desired_rot_vel, dim=1, keepdim=True)
        scaled_rot_vel = desired_rot_vel * torch.min(
            torch.ones_like(rot_vel_norm),
            self.max_rot_vel / (rot_vel_norm + self.epsilon),
        )
        delta_rot = scaled_rot_vel

        # --- 速度平滑：对 delta_pos 和 delta_rot 进行指数移动平均 ---
        va = self.vel_smoothing_alpha
        if self.prev_delta_pos is not None:
            delta_pos = va * delta_pos + (1 - va) * self.prev_delta_pos
            delta_rot = va * delta_rot + (1 - va) * self.prev_delta_rot
        self.prev_delta_pos = delta_pos.clone()
        self.prev_delta_rot = delta_rot.clone()

        # --- Combine and create final action ---
        delta_pose_action = torch.cat([delta_pos * self.dt, delta_rot * self.dt], dim=1)

        # 在移动过程中保持当前抓夹状态，而不是设置为期望状态
        # 判断当前抓夹是开着还是关着的：如果平均绝对值大于阈值，说明抓夹是打开的
        current_gripper_open_level = current_gripper_pos.abs().mean(dim=1, keepdim=True)
        # 保持当前状态：大于 0.5 认为是关闭的 (-1.0)，小于等于 0.5 认为是打开的 (+1.0)
        gripper_action = torch.where(current_gripper_open_level > 0.5, -1.0, 1.0)
        gripper_action = -torch.ones_like(gripper_action, device=gripper_action.device)

        R_world_to_base = torch.tensor(
            [
                [0, -1, 0],  # 世界 X → 基 Y
                [1, 0, 0],  # 世界 Y → 基-X
                [0, 0, 1],  # 世界 Z → 基 Z
            ],
            device=delta_pose_action.device,
            dtype=delta_pose_action.dtype,
        )

        delta_pose_action[..., :3] = delta_pose_action[..., :3] @ R_world_to_base
        delta_pose_action[..., 3:] = delta_pose_action[..., 3:] @ R_world_to_base
        action = torch.cat(
            [delta_pose_action, gripper_action],
            dim=1,
        )
        if self.cfg.get("visualize", False):
            dp = delta_pos.squeeze(0)
            dr = delta_rot.squeeze(0)
            a = action.squeeze(0)
            global_console.log(
                "skill",
                f"[MoveToTarget][step={self.step_counter}] "
                f"delta_pos(world): dx={dp[0]:.4f}, dy={dp[1]:.4f}, dz={dp[2]:.4f} | "
                f"delta_rot(world): rx={dr[0]:.4f}, ry={dr[1]:.4f}, rz={dr[2]:.4f} | "
                f"action(base): [{a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}, {a[3]:.3f}, {a[4]:.3f}, {a[5]:.3f}, {a[6]:.1f}]",
            )
        else:
            global_console.log(
                "skill",
                f"[MoveToTarget]: action: {np.array2string(action.cpu().numpy(), precision=2)}",
            )
        return Action(action, metadata={"info": "success", "reason": "none"})

    def cleanup(self):
        self.obj_tracker.cleanup()


registry = get_skill_registry()
registry.register_skill(
    skill_type=SkillType.POLICY,
    execution_mode=ExecutionMode.STEPACTION,
    name="move_to_target_object",
    function=MoveToTarget,
    description="""Moves the robot's end-effector to the pose of the target object. 末端执行器最终将被移动到目标物体上方 3cm 的位置，并执行设定的 gripper_state.
Args:
    target_object (str): The name of the target object.
    gripper_state (float, optional): Command for the gripper after arrivival. 1 means open, -1 means close. default is 1. For example, if you want to drop the object after arrivival, set it to 1. If you want to grasp the object after arrivival, set it to -1.""",
    timeout=300,
    enable_monitoring=False,  # Disable monitoring for this skill
    requires_env=True,
)
# For example, `object_tracking` skill can be used to add the target object tracking information to the environment observation. However you need to call the `object_tracking` skill before this skill, so that the necessary observation information can be available when this skill starts.
# This skill can not understand the visual information, only automatically retrieve the target object's pose from the environment observation by the specified target object name.
# So the target object related observation must be provided in the environment observation.
