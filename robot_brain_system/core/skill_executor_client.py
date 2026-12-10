"""
Client-side Skill Executor.
Runs in robot_brain_system process, uses EnvProxy to access remote environment.
"""

from datetime import datetime
import os
import queue
import threading
import time
from typing import Dict, Any, List, Optional, Callable
from PIL import Image
import cv2

from robot_brain_system.core.types import SkillStatus
from robot_brain_system.core.skill_manager import SkillRegistry
from robot_brain_system.core.env_proxy import EnvProxy
from robot_brain_system.utils.metric_utils import with_time
from robot_brain_system.skills.alice_control_skills import AliceControl
from robot_brain_system.ui.console import global_console


class SkillExecutorClient:
    """
    Client-side skill executor that runs skills locally but accesses remote environment.
    This replaces the server-side SkillExecutor for the decoupled architecture.

    Key differences from original SkillExecutor:
    - Runs in robot_brain_system process (not server)
    - Uses EnvProxy instead of direct env access
    - Skills execute locally, only env queries are remote
    """

    def __init__(
        self,
        skill_registry: SkillRegistry,
        env_proxy: EnvProxy,
        input_queue: queue.Queue = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize client-side skill executor.

        Args:
            skill_registry: Registry of available skills
            env_proxy: Proxy for remote environment access
        """
        self.enable_alice = False
        self.registry = skill_registry
        self.env_proxy = env_proxy
        self.config = config or {}

        # Current skill state
        self.current_skill: Optional[Callable] = None
        self.current_skill_name: Optional[str] = None
        self.current_skill_params: Optional[Dict[str, Any]] = None
        self.preaction_skills: list[Callable] = []

        # Execution status
        self.status: SkillStatus = SkillStatus.IDLE
        self.status_info: str = ""

        # Device info
        self.env_device = env_proxy.device
        self.skill_success_item_map = {}

        # Auto-execution thread
        self.execution_thread: Optional[threading.Thread] = None
        self.is_executing = False
        self.execution_lock = threading.Lock()
        self._battery_drop_request: Optional[Dict[str, Any]] = None
        self.skill_step_interval = 0.0001  # 50 Hz (20ms)

        # Alice is only present in the original toolbox/wrench scene. Battery
        # tasks run with the UR5 scene and should skip this controller.
        alice_cfg = self.config.get("skills", {}).get("alicecontrol", {})
        self.alice_control = None
        self.enable_alice = bool(alice_cfg.get("enabled", True))
        if self.enable_alice:
            self.alice_control = AliceControl(mode="dynamic")
            self.alice_control.initialize(self.env_proxy)

        # --- [新增] 录制状态变量 ---
        self.is_recording = False
        self.recording_keys = []
        self.recording_root_dir = ""
        self.recording_idx = 0

        self.skill_specific_queue = queue.Queue()

    def inject_input(self, text: str):
        """接收外部注入的输入 (由 System 调用)"""
        # print 改为 console.log 需要引用，或者简单 print
        self.print(f"Injecting input to skill: {text}")
        self.skill_specific_queue.put(text)

    def print(self, msg: str):
        global_console.log("skill-exec", msg)

    def initialize_skill(
        self,
        skill_name: str,
        parameters: Dict[str, Any],
        policy_device=None,
        obs_dict: dict = {},
    ):
        """
        Initialize and start skill execution.

        Args:
            skill_name: Name of skill to execute
            parameters: Skill parameters
            policy_device: Device for policy (default: env device)
            obs_dict: Initial observation dictionary

        Returns:
            Tuple of (success: bool, obs_dict: dict)
        """
        self.status = SkillStatus.NOT_STARTED
        self.status_info = ""
        self._reset_current_skill_state()

        if not policy_device:
            policy_device = self.env_device

        if self.is_running():
            self.print(
                f"[SkillExecutorClient] Another skill '{self.current_skill_name}' is already running. Terminating it."
            )
            self.terminate_current_skill()

        skill_def = self.registry.get_skill(skill_name)
        if not skill_def:
            self.print(
                f"[SkillExecutorClient] Skill '{skill_name}' not found, available skills: {self.registry.list_skills()}"
            )
            self.status = SkillStatus.FAILED
            return False, obs_dict

        if skill_name == "human_intervention":
            try:
                while True:
                    self.skill_specific_queue.get_nowait()
            except queue.Empty:
                pass

            # 将队列通过参数传递给技能实例
            # 这样技能内部就可以读取 self.params['_input_queue'] 来获取指令
            parameters["_input_queue"] = self.skill_specific_queue

        try:
            from robot_brain_system.core.types import ExecutionMode

            # if skill_name == "move_box_to_suitable_position":
            #     self.env_proxy._simulator.set_env_decimation(10)
            # else:
            #     self.env_proxy._simulator.set_env_decimation(5)
            if skill_name in ("open_battery_box", "assemble_battery"):
                self.env_proxy._simulator.set_env_decimation(3)
            elif skill_name == "move_box_to_suitable_position":
                self.env_proxy._simulator.set_env_decimation(10)
            else:
                self.env_proxy._simulator.set_env_decimation(5)

            if skill_name == "assemble_battery":
                if not self.env_proxy.reset_battery_drop_detector():
                    raise RuntimeError(
                        "Failed to initialize battery drop detection"
                    )

            if skill_def.execution_mode == ExecutionMode.STEPACTION:
                # Set skill name BEFORE creating instance so initialization can use it
                self.current_skill_name = skill_name
                self.current_skill_params = parameters
                
                # Set skill name in env_proxy for bare tensor action metadata
                self.env_proxy._current_skill_name = skill_name
                
                # Clear last step info before initialization
                self.env_proxy._last_step_info = {}
                
                # Create skill instance (passes env_proxy as 'env')
                init_parameters = dict(parameters)
                if skill_name in ("open_battery_box", "assemble_battery"):
                    from copy import deepcopy

                    init_parameters["_skill_config"] = deepcopy(self.config.get("skills", {}).get(skill_name, {}))
                self.current_skill = skill_def.function(policy_device, **init_parameters)

                # Initialize skill with env_proxy (skills see it as regular env)
                obs_dict = (
                    self.current_skill.initialize(
                        self.env_proxy,  # Pass proxy instead of env.unwrapped
                    )
                    or obs_dict
                )

                # Check if success_item was triggered during initialization
                last_info = getattr(self.env_proxy, '_last_step_info', {})
                if isinstance(last_info, dict) and last_info.get("skill_success"):
                    self.status = SkillStatus.COMPLETED
                    self.status_info = "Succeeded by server success_item during initialization"
                    self.print(
                        f"[SkillExecutorClient] Skill '{skill_name}' succeeded during initialization (server-reported)"
                    )
                    return True, obs_dict

                self.status = SkillStatus.RUNNING

                # Start auto-execution thread
                self._start_execution_thread()

                self.print(f"[SkillExecutorClient] Started policy skill: {skill_name}")
                return True, obs_dict

            elif skill_def.execution_mode == ExecutionMode.PREACTION:
                # PREACTION skills are initialized and added to preaction_skills list
                # They will be called in step() to preprocess observations
                self.current_skill_name = skill_name
                self.current_skill_params = parameters
                self.status = SkillStatus.RUNNING

                # Create skill instance and initialize it
                skill_instance = skill_def.function(
                    policy_device, self.env_proxy, **parameters
                )

                # Initialize the skill with env_proxy
                obs_dict = skill_instance.initialize(self.env_proxy) or obs_dict

                # Add to preaction skills list for step() processing
                self.preaction_skills.append(skill_instance)

                # PREACTION skills complete initialization immediately
                self.status = SkillStatus.IDLE
                self.status_info = "PREACTION skill initialized successfully."
                self.print(
                    f"[SkillExecutorClient] Initialized PREACTION skill: {skill_name}"
                )
                return True, obs_dict

            else:
                self.print(
                    f"[SkillExecutorClient] Unknown execution mode: {skill_def.execution_mode}"
                )
                self.status = SkillStatus.FAILED
                return False, obs_dict

        except Exception as e:
            self.print(
                f"[SkillExecutorClient] Error initializing skill '{skill_name}': {e}"
            )
            import traceback

            traceback.print_exc()
            self.status = SkillStatus.FAILED
            self.status_info = str(e)
            return False, obs_dict

    @with_time
    def step(self, obs_dict: dict) -> tuple[Any, SkillStatus, str]:
        """
        Execute one step of current skill.

        Args:
            obs_dict: Current observation dictionary

        Returns:
            Tuple of (action, status, status_info)
        """
        # First, preprocess observation with all PREACTION skills
        for preaction_skill in self.preaction_skills:
            obs_dict = preaction_skill(obs_dict)

        if not self.is_running():
            return None, self.status, self.status_info

        try:
            # Unified interface: skills must implement `select_action(obs_dict)`
            # which returns an `Action` object with metadata indicating status.
            action = self.current_skill.select_action(obs_dict)

            # Expect an Action object
            try:
                info = action.metadata.get("info", "success")
                reason = action.metadata.get("reason", "")
            except Exception:
                # If action doesn't follow the Action interface, mark as error
                raise TypeError(
                    "Skill.select_action must return an Action with metadata['info']"
                )

            # Map metadata info to SkillStatus
            if info == "error":
                new_status = SkillStatus.FAILED
            elif info == "finished":
                new_status = SkillStatus.COMPLETED
            elif info == "timeout":
                new_status = SkillStatus.TIMEOUT
            elif info == "interrupted":
                new_status = SkillStatus.INTERRUPTED
            else:
                new_status = SkillStatus.RUNNING

            self.status = new_status
            self.status_info = reason

            return action, self.status, self.status_info

        except Exception as e:
            self.print(f"[SkillExecutorClient] Error in skill step: {e}")
            import traceback

            traceback.print_exc()
            self.status = SkillStatus.FAILED
            self.status_info = str(e)
            return None, self.status, self.status_info

    def is_running(self) -> bool:
        """Check if a skill is currently running."""
        return self.status == SkillStatus.RUNNING

    def inject_battery_drop(
        self,
        z_offset: Optional[float] = None,
        downward_velocity: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Release the battery between actions, discarding the current VLA chunk."""
        request = {
            "z_offset": z_offset,
            "downward_velocity": downward_velocity,
            "completed": threading.Event(),
        }
        with self.execution_lock:
            worker = self.execution_thread
            if (
                not self.is_running()
                or self.current_skill_name != "assemble_battery"
                or not self.is_executing
                or worker is None
                or not worker.is_alive()
            ):
                raise RuntimeError("Battery drops require a running assemble_battery skill")
            if self._battery_drop_request is not None:
                raise RuntimeError("A battery drop is already pending")
            self._battery_drop_request = request

        # The worker owns action dispatch. Let any in-flight action/inference
        # finish, then perform the release before another VLA action is applied.
        while not request["completed"].wait(0.05):
            if not worker.is_alive():
                with self.execution_lock:
                    if self._battery_drop_request is request:
                        self._battery_drop_request = None
                raise RuntimeError("Skill execution stopped before the battery drop")
        if "error" in request:
            raise RuntimeError(str(request["error"])) from request["error"]
        # Finish cleanup before the existing lifecycle starts the retry worker.
        worker.join()
        return request["response"]

    def _handle_pending_battery_drop(self) -> bool:
        """Called only by the execution worker at an action boundary."""
        with self.execution_lock:
            request = self._battery_drop_request
            self._battery_drop_request = None
        if request is None:
            return False
        try:
            response = self.env_proxy.inject_battery_drop(
                z_offset=request["z_offset"],
                downward_velocity=request["downward_velocity"],
            )
        except Exception as exc:
            # A rejected drop (for example, before lift) leaves the skill running.
            request["error"] = exc
            request["completed"].set()
            return False

        with self.execution_lock:
            self.status = SkillStatus.FAILED
            self.is_executing = False
            prefix = (
                "battery_dropped_preserve_scene"
                if response.get("gripper_open", True)
                else "battery_drop_gripper_open_failed"
            )
            self.status_info = f"{prefix}: {response}"
        request["response"] = response
        request["completed"].set()
        return True

    def terminate_current_skill(
        self, skill_status: SkillStatus = SkillStatus.INTERRUPTED, status_info: str = ""
    ):
        """
        Terminate current skill execution.

        Args:
            skill_status: Final status for the skill
            status_info: Additional status information
        """
        if self.current_skill:
            self.print(
                f"[SkillExecutorClient] Terminating skill: {self.current_skill_name}"
            )

            # Stop execution thread if running
            self._stop_execution_thread()

            try:
                if hasattr(self.current_skill, "cleanup"):
                    self.current_skill.cleanup()
            except Exception as e:
                self.print(f"[SkillExecutorClient] Error during skill cleanup: {e}")

        self.status = skill_status
        self.status_info = status_info
        self._reset_current_skill_state()
        
        # Clear skill name in env_proxy
        if hasattr(self.env_proxy, '_current_skill_name'):
            self.env_proxy._current_skill_name = None

    def change_current_skill_status(self, status: SkillStatus):
        """
        Change current skill status (e.g., pause/resume).

        Args:
            status: New status
        """
        if self.current_skill:
            self.status = status
            self.print(
                f"[SkillExecutorClient] Changed skill '{self.current_skill_name}' status to {status.value}"
            )
        else:
            self.print("[SkillExecutorClient] No active skill to change status")

    def get_status(self) -> Dict[str, Any]:
        """
        Get current executor status.

        Returns:
            Dictionary with status information
        """
        return {
            "status": self.status.value
            if isinstance(self.status, SkillStatus)
            else str(self.status),
            "skill_name": self.current_skill_name,
            "skill_params": self.current_skill_params,
            "status_info": self.status_info,
        }

    def _reset_current_skill_state(self):
        """Reset current skill state."""
        self.current_skill = None
        self.current_skill_name = None
        self.current_skill_params = None

    def clear_preaction_skills(self):
        """Clear preaction skills list to release GPU memory (e.g. ObjectTracking models).
        
        Should be called on system reset to prevent GPU memory leak from
        accumulated PREACTION skill instances holding SAM2/CUTIE models.
        """
        if self.preaction_skills:
            self.print(f"[SkillExecutorClient] Clearing {len(self.preaction_skills)} preaction skills")
            self.preaction_skills.clear()
        self.preaction_skills = []

    def _start_execution_thread(self):
        """Start the auto-execution thread for skill."""
        if self.execution_thread and self.execution_thread.is_alive():
            self.print("[SkillExecutorClient] Execution thread already running")
            return

        self.is_executing = True
        self.execution_thread = threading.Thread(
            target=self._execution_loop, daemon=True, name="SkillExecutionThread"
        )
        self.execution_thread.start()
        self.print("[SkillExecutorClient] Started execution thread")

    def _stop_execution_thread(self):
        """Stop the auto-execution thread."""
        self.is_executing = False
        if self.execution_thread and self.execution_thread.is_alive():
            self.execution_thread.join(timeout=2.0)
            self.print("[SkillExecutorClient] Stopped execution thread")

    def _execution_loop(self):
        """
        Auto-execution loop that runs in a separate thread.
        This mimics the behavior of the old SERVER-side skill_executor loop.
        """
        self.print(
            f"[SkillExecutorClient] Execution loop started for skill: {self.current_skill_name}"
        )

        while self.is_executing and self.status == SkillStatus.RUNNING:
            try:
                if self._handle_pending_battery_drop():
                    break
                # Get current observation from env_proxy
                obs = (
                    (
                        self.alice_control.update(return_obs=True, update_sim=True)
                        or self.env_proxy.get_current_observation()
                    )
                    if self.enable_alice
                    else self.env_proxy.get_current_observation()
                )
                if obs is None:
                    time.sleep(self.skill_step_interval)
                    continue
                obs_dict = obs.data

                # Execute one step of the skill (this handles PREACTION and STEPACTION)
                action, new_status, status_info = self.step(obs_dict)

                # A prediction may have been in flight when /drop_battery was
                # requested. Discard it before dispatching any of its actions.
                if self._handle_pending_battery_drop():
                    break

                # A timeout/stop may arrive while inference is in flight.
                # Discard that prediction before dispatching any action.
                if not self.is_executing:
                    break

                # Check if skill finished
                if new_status != SkillStatus.RUNNING:
                    self.print(
                        f"[SkillExecutorClient] Skill '{self.current_skill_name}' finished with status: {new_status.value}"
                    )
                    break

                # Apply action to environment if skill produced one
                if action is not None:
                    from robot_brain_system.core.types import Action as ActionType

                    # Ensure the server can evaluate success criteria by providing skill name
                    if action.metadata is None:
                        action.metadata = {}
                    action.metadata.setdefault("skill_name", self.current_skill_name)

                    # Some code skills apply a dedicated low-level control step
                    # atomically on the server. Do not advance or overwrite that
                    # command with a second environment action.
                    if action.metadata.get("step_applied") and action.data is None:
                        pass
                    # Check for update_only mode (e.g., HumanIntervention skill).
                    elif action.metadata.get("update_only") and action.data is None:
                        # Just update simulation without stepping with action
                        self.env_proxy.update(return_obs=False)
                    else:
                        # Normal action execution
                        raw_data = action.data

                        if len(raw_data.shape) == 2:
                            raw_data = raw_data.unsqueeze(
                                1
                            )  # (num_envs, 1, action_dim)
                        elif len(raw_data.shape) != 3:
                            raise ValueError(
                                f"Unsupported action shape {raw_data.shape}, expect 2D tensor"
                            )

                        for chunk_id in range(raw_data.shape[1]):
                            if self._handle_pending_battery_drop():
                                break
                            chunk_action = raw_data[:, chunk_id, :]
                            action_chunk = ActionType(
                                data=chunk_action, metadata=action.metadata
                            )
                            if self.enable_alice:
                                self.alice_control.update(
                                    return_obs=False, update_sim=False
                                )
                            step_result = self.env_proxy.step(action_chunk)
                            # Server may return success flag in info
                            if step_result is not None:
                                obs, reward, terminated, truncated, info = step_result
                                if self.is_recording:
                                    self._save_obs_frame(obs)
                                if isinstance(info, dict) and info.get(
                                    "battery_dropped"
                                ):
                                    details = info.get("battery_drop_details", {})
                                    with self.execution_lock:
                                        self.status = SkillStatus.FAILED
                                        self.is_executing = False
                                        prefix = (
                                            "battery_dropped_preserve_scene"
                                            if details.get("gripper_open", False)
                                            else "battery_drop_gripper_open_failed"
                                        )
                                        self.status_info = f"{prefix}: {details}"
                                    # raw_data contains the remaining prediction;
                                    # do not carry any of it into a new attempt.
                                    action = None
                                    raw_data = None
                                    self.print(
                                        "[SkillExecutorClient] Battery dropped during "
                                        "assemble_battery; stopping the current action "
                                        "chunk for an in-place re-grasp."
                                    )
                                    break
                                if isinstance(info, dict) and info.get("skill_success"):
                                    with self.execution_lock:
                                        self.status = SkillStatus.COMPLETED
                                        self.status_info = (
                                            "Succeeded by server success_item"
                                        )
                                    self.print(
                                        f"[SkillExecutorClient] Skill '{self.current_skill_name}' succeeded (server-reported)"
                                    )
                                    break
                            if chunk_id == 15 or self.is_executing is False:
                                break
                        if self.status != SkillStatus.RUNNING:
                            break
                # Check if skill finished
                if new_status != SkillStatus.RUNNING:
                    self.print(
                        f"[SkillExecutorClient] Skill '{self.current_skill_name}' finished with status: {new_status.value}"
                    )
                    break
                # High-frequency execution
                time.sleep(self.skill_step_interval)

            except Exception as e:
                self.print(f"[SkillExecutorClient] Error in execution loop: {e}")
                import traceback

                traceback.print_exc()
                with self.execution_lock:
                    self.status = SkillStatus.FAILED
                    self.status_info = str(e)
                break
        # if self.current_skill_name == "move_to_target_object":
        #     self.env_proxy.release_env_lock()
        # Skill exited (finished/failed/interrupted). Run skill-level cleanup if provided.
        try:
            if self.current_skill and hasattr(self.current_skill, "cleanup"):
                self.current_skill.cleanup()
        except Exception as e:
            self.print(f"[SkillExecutorClient] Error during skill cleanup: {e}")

        self.is_executing = False
        with self.execution_lock:
            request = self._battery_drop_request
            self._battery_drop_request = None
        if request is not None:
            request["error"] = RuntimeError(
                "Skill execution stopped before the battery drop"
            )
            request["completed"].set()
        self.print(
            f"[SkillExecutorClient] Execution loop stopped for skill: {self.current_skill_name}"
        )

    def move_alice_to_operation_position(self):
        """Move Alice to operation position using AliceControl."""
        if not self.enable_alice or self.alice_control is None:
            self.print(
                "[SkillExecutorClient] Alice control disabled; skip operation position move."
            )
            return
        self.alice_control.move_to_operation_position()

    def move_alice_to_play_position(self):
        """Move Alice to play position using AliceControl."""
        if not self.enable_alice or self.alice_control is None:
            self.print(
                "[SkillExecutorClient] Alice control disabled; skip play position move."
            )
            return
        self.alice_control.move_to_play_position()

    def start_recording(self, keys: List[str], save_root: str = "camera_data"):
        """开启录制"""
        with self.execution_lock:
            self.recording_keys = keys
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.recording_root_dir = os.path.join(save_root, timestamp)
            self.recording_idx = 0

            # 预创建文件夹
            for key in keys:
                os.makedirs(os.path.join(self.recording_root_dir, key), exist_ok=True)

            self.is_recording = True
            self.print(
                f"[SkillExecutor] Start recording {keys} to {self.recording_root_dir}"
            )

    def stop_recording(self):
        """停止录制"""
        self.is_recording = False
        self.print(
            f"[SkillExecutor] Stop recording. Saved {self.recording_idx} frames."
        )

    def _save_obs_frame(self, obs):
        """使用用户指定的简化逻辑保存图片"""
        if not self.is_recording:
            return
        try:
            for key in self.recording_keys:
                # 直接按照您的要求提取数据
                # 假设 obs.data["policy"] 存在且格式正确
                if "policy" in obs.data and key in obs.data["policy"]:
                    frame_data = obs.data["policy"][key][0].cpu().numpy()
                elif key in obs.data:
                    # 兼容性回退：如果不在 policy 下，尝试直接从 data 获取
                    val = obs.data[key]
                    frame_data = val[0].cpu().numpy() if hasattr(val, "cpu") else val[0]
                else:
                    continue

                # 保存图片
                save_path = os.path.join(
                    self.recording_root_dir, key, f"{self.recording_idx}.jpg"
                )
                Image.fromarray(frame_data).save(save_path)

            self.recording_idx += 1
        except Exception as e:
            self.print(f"[Recording Error] {e}")

    @staticmethod
    def create_video_from_folder(
        folder_path: str, output_path: str = None, fps: float = 10.0
    ):
        """
        将指定文件夹内的所有 jpg 图片合成 MP4 视频。
        默认 fps=10 (即 0.1s 一张图)。
        """
        import glob

        # 获取所有图片并按数字顺序排序
        files = sorted(
            glob.glob(os.path.join(folder_path, "*.jpg")),
            key=lambda x: int(os.path.splitext(os.path.basename(x))[0]),
        )

        if not files:
            global_console.log("info", f"No images found in {folder_path}")
            return

        # 读取第一张图获取尺寸
        first_img = cv2.imread(files[0])
        if first_img is None:
            global_console.log("info", "Failed to read first image.")
            return
        height, width, _ = first_img.shape

        # 确定输出路径
        if output_path is None:
            output_path = folder_path.rstrip("/\\") + ".mp4"

        # 初始化 VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        global_console.log(
            "info", f"Generating video: {output_path} with {len(files)} frames..."
        )
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                out.write(img)

        out.release()
        global_console.log("info", "Video generation complete.")


def create_skill_executor_client(
    skill_registry: SkillRegistry,
    env_proxy: EnvProxy,
    config: Optional[Dict[str, Any]] = None,
) -> SkillExecutorClient:
    """
    Factory function to create client-side skill executor.

    Args:
        skill_registry: Registry of available skills
        env_proxy: Proxy for remote environment access

    Returns:
        SkillExecutorClient instance
    """
    return SkillExecutorClient(skill_registry, env_proxy, config=config)
