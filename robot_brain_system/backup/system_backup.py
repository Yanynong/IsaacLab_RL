"""
Main robot brain system that orchestrates all components.
"""

import queue
import time
import os
import threading
from typing import (
    Optional,
    Dict,
    Any,
    cast,
)  # Generator might not be needed at this level anymore
import traceback  # For debugging
from PIL import Image
from omegaconf import DictConfig, OmegaConf

from .types import (
    SystemStatus,
    SystemState,
    SkillStatus,
)
from .isaac_simulator import IsaacSimulator
from .brain import QwenVLBrain
from .skill_manager import get_skill_registry
from .skill_executor_client import SkillExecutorClient
from ..ui.console import global_console

# Import skills to register them in client-side registry for brain planning
import robot_brain_system.skills  # noqa: F401


class RobotBrainSystem:
    """
    Main system that orchestrates the Isaac simulator, skills, and brain.
    """

    def __init__(self, config: DictConfig):
        self.config = cast(Dict[str, Any], OmegaConf.to_container(config, resolve=True))
        self.visualize = True
        self.log_path = config["monitoring"]["log_dir"]
        self.state = SystemState()
        self.pending_human_feedback: Optional[str] = None  # 存储待处理的人类反馈
        self.scene_mode = self.config.get("simulator", {}).get("scene_mode", "default")
        self.scene_ready = self.scene_mode != "missing_box_human_intervention_test"

        # 测试场景模式 (用于基础操作指令测试)
        self.current_test_scene: Optional[str] = None
        self.task_start_time: Optional[float] = (
            None  # 任务启动时间，用于基础场景超时判断
        )
        # 从配置中读取基础场景超时时间，默认 300 秒
        self.basic_scene_timeout: float = self.config.get("test_scenes", {}).get(
            "basic_scene_timeout", 300.0
        )

        # AutoTest 状态
        self.is_autotesting = False
        self.autotest_thread: Optional[threading.Thread] = None
        self.autotest_results = []  # 存储测试结果
        self.autotest_current_index = 0
        self.autotest_total_count = 0
        self.autotest_scene = ""

        # Core components
        self.simulator: Optional[IsaacSimulator] = None
        self.env_proxy = None  # EnvProxy for remote env access
        self.skill_executor: Optional[SkillExecutorClient] = (
            None  # Client-side skill executor
        )
        self.skill_registry: "SkillRegistry" = None  # Global registry
        self.brain: QwenVLBrain = QwenVLBrain(config.get("brain", {}))

        # Threading
        self.main_thread: Optional[threading.Thread] = None
        self.is_shutdown_requested = (
            False  # Changed from self.is_shutdown to avoid conflict with method
        )

        # ui
        self.console = global_console
        self.console.set_status_provider(self._provide_ui_status)

        self.print("[RobotBrainSystem] Initialized")

    def print(self, message: str):
        """Helper to print messages to both console and standard output."""
        self.console.log("system", message)

    def initialize(self) -> bool:
        """Initialize all system components."""
        try:
            self.print("[RobotBrainSystem] Starting Console UI...")
            self.console.start()
            self.console.log(
                "system", "UI started early for initialization monitoring."
            )

            self.console.log("system", "Initializing components...")

            # 1. Initialize Isaac simulator (CLIENT proxy)
            sim_config_dict = self.config["simulator"]
            sim_config_dict["skills"] = self.config["skills"]
            self.simulator = IsaacSimulator(sim_config=sim_config_dict)

            if not self.simulator.initialize():
                self.print("[RobotBrainSystem] Failed to initialize simulator")
                self.state.status = SystemStatus.ERROR
                self.state.error_message = "Simulator initialization failed"
                return False
            self.console.log("system", "Simulator initialized successfully.")

            # 2. Create env_proxy for remote environment access
            from .env_proxy import create_env_proxy

            self.env_proxy = create_env_proxy(
                self.simulator, scene_mode=self.scene_mode
            )
            self.console.log("system", "EnvProxy created successfully.")

            # 缺箱子测试场景：启动即将箱子/扳手移走，等待人工重置
            if self.scene_mode == "missing_box_human_intervention_test":
                try:
                    self.env_proxy.reset_box_and_spanner("far")
                    self.scene_ready = False
                    self.console.log(
                        "system",
                        "Scene mode=missing_box_human_intervention_test: box/spanner moved far for intervention test.",
                    )
                except Exception as e:
                    self.console.log("error", f"Failed to place far-mode assets: {e}")

            # 3. Get global skill registry (CLIENT-side for planning and execution)
            self.skill_registry = get_skill_registry()
            if self.skill_registry is None:
                self.console.log(
                    "error", "[RobotBrainSystem] Failed to get global skill registry"
                )
                self.state.status = SystemStatus.ERROR
                self.state.error_message = "Failed to get skill registry"
                return False

            self.console.log(
                "system",
                f"Loaded {len(self.skill_registry.list_skills())} skills for brain planning.",
            )

            # 4. Create skill_executor_client for CLIENT-side skill execution
            self.skill_executor = SkillExecutorClient(
                self.skill_registry,
                self.env_proxy,
                input_queue=self.console.input_queue,  # [NEW] 传入输入队列引用
            )
            self.console.log("system", "SkillExecutorClient created successfully.")

            # 5. Initialize brain and connect to skill registry
            self.brain.initialize()
            self.brain.set_skill_registry(self.skill_registry)
            self.brain.set_system_state(state=self.state)

            self.state.status = SystemStatus.IDLE
            self.console.log("system", "Initialization complete")

            os.makedirs(self.log_path, exist_ok=True)
            self.brain.log_path = self.log_path  # Set log path for brain
            self.brain.visualize = self.visualize  # Set visualization flag

            return True

        except Exception as e:
            self.print(f"[RobotBrainSystem] Initialization failed: {e}")
            traceback.print_exc()
            self.state.error_message = str(e)
            self.state.status = SystemStatus.ERROR
            return False

    def start(self) -> bool:
        """Start the main system loop."""
        if self.state.status == SystemStatus.ERROR:
            self.console.log(
                "error", "[RobotBrainSystem] Cannot start - system in error state"
            )
            return False
        if self.state.is_running:
            self.console.log("system", "[RobotBrainSystem] System already running.")
            return True

        try:
            self.is_shutdown_requested = False
            self.state.is_running = True

            # Start main loop in separate thread
            self.main_thread = threading.Thread(target=self._main_loop, daemon=True)
            self.main_thread.start()

            self.console.log("system", "System started successfully.")
            return True

        except Exception as e:
            self.console.log("error", f"[RobotBrainSystem] Failed to start: {e}")
            traceback.print_exc()
            self.state.is_running = False
            return False

    def _run_autotest(self, scene_name: str, num_tests: int):
        """自动测试循环（在独立线程中运行）"""
        import json
        from datetime import datetime

        self.is_autotesting = True
        self.autotest_scene = scene_name
        self.autotest_total_count = num_tests
        self.autotest_results = []
        self.autotest_current_index = 0

        start_time_overall = time.time()
        test_scenes_config = self.config.get("test_scenes", {})
        scene_display_names = test_scenes_config.get("scene_display_names", {})
        scene_name_cn = scene_display_names.get(scene_name, scene_name)

        self.console.log(
            "system",
            f"🤖 开始自动测试：{scene_name_cn} ({scene_name})，共 {num_tests} 次",
        )

        try:
            for i in range(num_tests):
                if not self.is_autotesting:
                    self.console.log("system", "⚠️ 自动测试被用户中断")
                    break

                self.autotest_current_index = i + 1
                test_result = {
                    "index": i + 1,
                    "scene": scene_name,
                    "status": "UNKNOWN",
                    "start_time": time.time(),
                    "end_time": None,
                    "duration": 0.0,
                    "error_message": "",
                }

                self.console.log(
                    "system",
                    f"\n{'='*60}\n测试 {i+1}/{num_tests} - {scene_name_cn}\n{'='*60}",
                )

                try:
                    # 1. 切换场景
                    self._switch_test_scene(scene_name)
                    time.sleep(0.3)  # 等待场景稳定

                    # 2. 执行任务
                    default_instructions = test_scenes_config.get(
                        "default_instructions", {}
                    )
                    instruction = default_instructions.get(
                        scene_name, f"执行 {scene_name_cn} 任务"
                    )
                    self.execute_task(instruction)

                    # 3. 等待任务结束（成功/失败/超时）
                    timeout = self.basic_scene_timeout + 10  # 留一点余量
                    wait_start = time.time()
                    while self.state.status != SystemStatus.IDLE:
                        if time.time() - wait_start > timeout:
                            self.console.log("error", "⚠️ 等待超时，强制终止")
                            self.interrupt_task("AutoTest timeout")
                            test_result["status"] = "TIMEOUT"
                            break
                        time.sleep(0.5)

                    # 4. 判断结果
                    if test_result["status"] == "UNKNOWN":
                        # 检查最后一个技能的状态
                        if self.state.skill_history:
                            last_skill = self.state.skill_history[-1]
                            last_result = last_skill.get("result", "UNKNOWN").upper()
                            if last_result == "COMPLETED":
                                test_result["status"] = "SUCCESS"
                            elif last_result in ["FAILED", "TIMEOUT"]:
                                test_result["status"] = "FAILED"
                                test_result["error_message"] = last_skill.get(
                                    "status_info", ""
                                )
                            else:
                                test_result["status"] = "UNKNOWN"
                        else:
                            test_result["status"] = "FAILED"
                            test_result["error_message"] = "No skill executed"

                except Exception as e:
                    test_result["status"] = "ERROR"
                    test_result["error_message"] = str(e)
                    self.console.log("error", f"测试执行出错：{e}")
                    import traceback

                    traceback.print_exc()

                finally:
                    test_result["end_time"] = time.time()
                    test_result["duration"] = (
                        test_result["end_time"] - test_result["start_time"]
                    )
                    self.autotest_results.append(test_result)

                    # 显示实时统计
                    self._show_autotest_progress()

                    # 5. 重新随机化场景
                    if i < num_tests - 1:  # 最后一次不需要 rerandom
                        try:
                            self._rerandom_current_scene()
                            time.sleep(0.5)  # 等待物理稳定
                        except Exception as e:
                            self.console.log("error", f"Rerandom 失败：{e}")

            # 测试完成，生成报告
            self._generate_autotest_report(start_time_overall)

        except Exception as e:
            self.console.log("error", f"自动测试流程出错：{e}")
            import traceback

            traceback.print_exc()
        finally:
            self.is_autotesting = False
            self.console.log("system", "✓ 自动测试结束")

    def _show_autotest_progress(self):
        """显示自动测试实时进度"""
        total = len(self.autotest_results)
        if total == 0:
            return

        success = sum(1 for r in self.autotest_results if r["status"] == "SUCCESS")
        failed = sum(1 for r in self.autotest_results if r["status"] == "FAILED")
        timeout = sum(1 for r in self.autotest_results if r["status"] == "TIMEOUT")
        error = sum(1 for r in self.autotest_results if r["status"] == "ERROR")
        success_rate = (success / total * 100) if total > 0 else 0

        self.console.log(
            "system",
            f"📊 [{self.autotest_scene}] ({total}/{self.autotest_total_count}) - "
            f"成功: {success}, 失败: {failed}, 超时: {timeout}, 错误: {error} - "
            f"成功率: {success_rate:.1f}%",
        )

    def _generate_autotest_report(self, start_time_overall: float):
        """生成自动测试报告"""
        import json
        from datetime import datetime

        total = len(self.autotest_results)
        success = sum(1 for r in self.autotest_results if r["status"] == "SUCCESS")
        failed = sum(1 for r in self.autotest_results if r["status"] == "FAILED")
        timeout = sum(1 for r in self.autotest_results if r["status"] == "TIMEOUT")
        error = sum(1 for r in self.autotest_results if r["status"] == "ERROR")
        success_rate = (success / total * 100) if total > 0 else 0

        # 计算平均时长
        success_durations = [
            r["duration"] for r in self.autotest_results if r["status"] == "SUCCESS"
        ]
        failed_durations = [
            r["duration"]
            for r in self.autotest_results
            if r["status"] in ["FAILED", "TIMEOUT"]
        ]
        avg_success_time = (
            sum(success_durations) / len(success_durations)
            if success_durations
            else 0
        )
        avg_failed_time = (
            sum(failed_durations) / len(failed_durations) if failed_durations else 0
        )

        total_time = time.time() - start_time_overall

        # 生成报告
        report = f"""
{'='*70}
                    自动测试报告
{'='*70}
场景: {self.autotest_scene}
总测试次数: {total}
总耗时: {total_time:.1f}s

结果统计:
  ✓ 成功: {success} ({success_rate:.1f}%)
  ✗ 失败: {failed}
  ⏱ 超时: {timeout}
  ⚠ 错误: {error}

时间统计:
  平均成功时长: {avg_success_time:.1f}s
  平均失败时长: {avg_failed_time:.1f}s
{'='*70}
"""

        if failed + timeout + error > 0:
            report += "\n失败案例详情:\n"
            for r in self.autotest_results:
                if r["status"] != "SUCCESS":
                    report += f"  - Test #{r['index']}: {r['status']} - {r['error_message'][:50]}\n"

        self.console.show_info_dialog(report, "自动测试报告")

        # 保存到文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(
            self.log_path, f"autotest_{self.autotest_scene}_{timestamp}.json"
        )
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "scene": self.autotest_scene,
                    "total": total,
                    "success": success,
                    "failed": failed,
                    "timeout": timeout,
                    "error": error,
                    "success_rate": success_rate,
                    "avg_success_time": avg_success_time,
                    "avg_failed_time": avg_failed_time,
                    "total_time": total_time,
                    "results": self.autotest_results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        self.console.log("system", f"测试报告已保存至：{report_file}")

    def _handle_autotest_command(self, args: list):
        """处理自动测试命令

        /autotest <scene_name> <num_tests>
        /autotest all <num_tests>  - 对所有基础场景各测试 num_tests 次
        """
        if self.is_autotesting:
            self.console.log("warning", "自动测试正在运行中，请先使用 /stop_autotest 停止")
            return

        if len(args) < 2:
            self.console.log(
                "error",
                "用法: /autotest <scene_name> <num_tests>\\n"
                "示例: /autotest move_box 100\\n"
                "     /autotest all 50  (对所有基础场景各测试 50 次)",
            )
            return

        scene_name = args[0]
        try:
            num_tests = int(args[1])
        except ValueError:
            self.console.log("error", f"无效的测试次数: {args[1]}")
            return

        if num_tests <= 0:
            self.console.log("error", "测试次数必须大于 0")
            return

        # 获取基础场景列表
        test_scenes_config = self.config.get("test_scenes", {})
        basic_scenes = test_scenes_config.get("basic_scenes", [])

        if scene_name == "all":
            # 对所有基础场景进行测试
            self.console.log(
                "system",
                f"将对所有基础场景各测试 {num_tests} 次: {', '.join(basic_scenes)}",
            )
            for scene in basic_scenes:
                if not self.is_autotesting:  # 检查是否被中断
                    self.console.log("system", "⚠️ 批量测试被中断")
                    break
                self._run_autotest(scene, num_tests)
        elif scene_name in basic_scenes:
            # 对指定场景测试
            self._run_autotest(scene_name, num_tests)
        else:
            self.console.log(
                "error",
                f"未知场景: {scene_name}\\n可用场景: {', '.join(basic_scenes + ['all'])}",
            )

    def shutdown(self):
        """Shutdown the system."""
        # 停止自动测试（如果正在运行）
        if self.is_autotesting:
            self.console.log("system", "正在停止自动测试...")
            self.is_autotesting = False
            if self.autotest_thread and self.autotest_thread.is_alive():
                self.autotest_thread.join(timeout=5)

        self.print("[RobotBrainSystem] Shutting down...")
        if self.is_shutdown_requested and not self.state.is_running:
            self.print("[RobotBrainSystem] Already shutdown or shutdown in progress.")
            return

        self.is_shutdown_requested = True  # Signal main loop to stop
        self.state.is_running = False  # Prevent new operations

        # Interrupt any running tasks in the brain
        if self.brain and (self.brain.has_task() or self.brain.has_plan()):
            self.brain.interrupt_task("System shutdown")

        # Terminate any skill in the CLIENT-side skill_executor
        if self.skill_executor and self.skill_executor.is_running():
            self.print("[RobotBrainSystem] Terminating skill in skill_executor...")
            self.skill_executor.terminate_current_skill()

        # Shutdown simulator (this will also stop its server process)
        if self.simulator and self.simulator.is_initialized:
            self.simulator.shutdown()

        # Wait for main thread
        if self.main_thread and self.main_thread.is_alive():
            if self.main_thread is threading.current_thread():
                self.print(
                    "[RobotBrainSystem] Shutdown called from main loop thread; skipping join."
                )
            else:
                self.print("[RobotBrainSystem] Waiting for main loop to terminate...")
                self.main_thread.join(timeout=10)
                if self.main_thread.is_alive():
                    self.print(
                        "[RobotBrainSystem] Warning: Main loop did not terminate in time."
                    )

        self.state.status = SystemStatus.SHUTDOWN
        self.print("[RobotBrainSystem] Shutdown complete")

    def execute_task(self, instruction: str) -> bool:
        """
        Execute a high-level task instruction.
        The brain will parse, plan, and then the system will start the first skill.
        """
        if not self.state.is_running:
            self.print("[RobotBrainSystem] System is not running. Cannot execute task.")
            return False

        # Check if Brain already has a task
        if self.brain.has_task():
            self.print(
                "[RobotBrainSystem] Brain is busy with another task. Please wait or interrupt."
            )
            return False

        # Check if a skill is running in the skill_executor from a previous plan
        if self.skill_executor.is_running():
            self.print(
                f"[RobotBrainSystem] SkillExecutor is busy executing skill: {self.skill_executor.current_skill_name}. Please wait or interrupt."
            )
            return False

        self.print(f"[RobotBrainSystem] Received task instruction: {instruction}")
        try:
            # 记录任务启动时间（用于基础场景超时判断）
            self.task_start_time = time.time()

            # 状态转换：IDLE -> THINKING
            self.state.status = SystemStatus.THINKING
            obs = self.env_proxy.get_latest_observation()
            if obs is None:
                self.print(
                    "[RobotBrainSystem] No observations available from simulator. Cannot execute task."
                )
                self.state.status = SystemStatus.ERROR
                self.state.error_message = "No observations available"
                return False
            inspector_rgb = obs.data["policy"]["inspector_side"][0].cpu().numpy()
            if self.visualize:
                import matplotlib.pyplot as plt

                plt.imshow(inspector_rgb)
                plt.axis("off")
                plt.savefig(
                    os.path.join(self.log_path, f"{time.time()}_execute_task_input.png")
                )
            image_data = Image.fromarray(inspector_rgb)

            # Brain 解析并存储任务
            task = self.brain.parse_task(instruction, image_data)

            # Brain 规划任务 (Brain 不修改系统状态，但会存储 task 和 plan)
            plan = self.brain.execute_task(task)
            if not plan or not plan.steps:
                self.print("[RobotBrainSystem] Brain did not produce a valid plan.")
                self.state.status = SystemStatus.ERROR  # 规划失败视为错误
                self.state.error_message = "No plan generated"
                self.brain.interrupt_task("No plan generated")  # Reset brain state
                return False

            # 记录到历史（但不再在 state 中存储 current_task/current_plan 副本）
            self.state.plan_history.append(plan)

            # 状态转换：THINKING -> EXECUTING
            self.state.status = SystemStatus.EXECUTING
            self.print(
                f"[RobotBrainSystem] Brain planned {len(plan.steps)} skills. Starting execution..."
            )

            return True

        except Exception as e:
            self.print(f"[RobotBrainSystem] Failed to start task execution: {e}")
            traceback.print_exc()
            self.state.error_message = str(e)
            self.state.status = SystemStatus.ERROR
            # Brain 异常时清理状态
            if self.brain.has_task():
                self.brain.interrupt_task(f"Error during task start: {e}")
            return False

    def interrupt_task(self, reason: str = "User interrupt"):
        """Interrupt the current high-level task being managed by the brain."""
        self.print(f"[RobotBrainSystem] Interrupting current task: {reason}")
        if self.brain:
            self.brain.interrupt_task(reason)  # This resets brain's plan

        # Terminate any skill running in the skill_executor_client
        if self.skill_executor and self.skill_executor.is_running():
            self.print(
                "[RobotBrainSystem] Sending terminate signal to skill_executor..."
            )
            self.skill_executor.terminate_current_skill()

        self.state.status = SystemStatus.IDLE
        self.state.sub_skill_status = {}

    def interrupt_skill(
        self,
        reason: str = "UNKOWN",
        skill_status: SkillStatus = SkillStatus.INTERRUPTED,
    ):
        brain_skill_info = self.brain.get_next_skill()
        if not brain_skill_info:
            self.print(
                "[RobotBrainSystem] No skill in the brain! ignore interrupt requirement!"
            )
            return True
        self.print(
            f"[RobotBrainSystem] Interrupting current skill:\n{brain_skill_info}, with status: {skill_status} and reason: {reason}\n"
        )

        # Terminate skill in skill_executor_client
        if self.skill_executor:
            executor_status = self.skill_executor.get_status()
            self.print(
                f"[RobotBrainSystem] Current skill_status in executor: {executor_status}"
            )

            # Verify brain and executor are in sync
            if brain_skill_info["name"] == executor_status.get("skill_name"):
                self.skill_executor.terminate_current_skill(
                    skill_status, status_info=reason
                )
                return True
            else:
                self.print(
                    f"[RobotBrainSystem] Warning: Brain skill {brain_skill_info['name']} != executor skill {executor_status.get('skill_name')}"
                )
                # Still terminate to be safe
                self.skill_executor.terminate_current_skill(
                    skill_status, status_info=reason
                )
                return True
        return False

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        sim_status = {}
        if self.simulator:
            sim_status = {
                "initialized": self.simulator.is_initialized,
                "is_running_subprocess": self.simulator.is_running,  # is the subprocess itself alive
                "device": self.simulator.device
                if hasattr(self.simulator, "device")
                else None,
                "num_envs": self.simulator.num_envs
                if hasattr(self.simulator, "num_envs")
                else 0,
                "skill_executor": self.skill_executor.get_status()
                if (self.skill_executor and self.simulator.is_initialized)
                else {"status": "not_initialized"},
            }

        brain_s = self.brain.get_status() if self.brain else {}

        # 从 Brain 获取当前任务信息
        current_task = self.brain.get_current_task() if self.brain else None

        # 根据 System 状态和 Brain 状态构造详细的当前操作描述
        current_system_op = self.state.status.value

        if self.state.status == SystemStatus.EXECUTING:
            # System 处于执行状态
            if brain_s.get("has_pending_skills"):
                # Brain 还有待执行的技能
                executor_status = sim_status.get("skill_executor", {})
                if executor_status.get("status") == "running":
                    # 技能正在运行
                    current_system_op = f"executing_plan (skill_running: {executor_status.get('skill_name')})"
                else:
                    # 等待启动下一个技能
                    next_skill_info = self.brain.get_next_skill()
                    if next_skill_info:
                        current_system_op = f"executing_plan (waiting_to_start_skill: {next_skill_info.get('name')})"
                    else:
                        current_system_op = "executing_plan (transitioning)"
            else:
                # Brain 没有待执行技能，计划即将完成
                current_system_op = "executing_plan (finishing)"

        elif self.state.status == SystemStatus.THINKING:
            current_system_op = "thinking (brain_planning)"

        return {
            "system": {
                "status": current_system_op,
                "is_running_main_loop": self.state.is_running,
                "error_message": self.state.error_message,
                "current_high_level_task_id": current_task.id if current_task else None,
                "current_high_level_task_desc": current_task.description
                if current_task
                else None,
            },
            "simulator": sim_status,
            "brain": brain_s,
            "skills_global_registry": {
                "registered_count": len(self.skill_registry.list_skills()),
                "available_list": self.skill_registry.list_skills()[:10],  # Show a few
            },
        }

    def get_available_skills(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all available skills from the global registry."""
        skills_info = {}
        for skill_name in self.skill_registry.list_skills():
            skill_info = self.skill_registry.get_skill_info(skill_name)
            if skill_info:
                skills_info[skill_name] = skill_info
        return skills_info

    def reset_simulation(self, scene_mode: Optional[str] = None) -> bool:
        """Reset the simulation environment.

        Args:
            scene_mode: 如果指定，会根据该模式重置场景。
                        如果为 None，则使用 self.current_test_scene。
        """
        if not self.simulator or not self.simulator.is_initialized:
            self.print("[RobotBrainSystem] Simulator not ready for reset.")
            return False

        # 确定要使用的场景模式
        mode = scene_mode or self.current_test_scene

        try:
            if mode:
                # 如果有场景模式，使用带模式的重置
                self.print(f"[RobotBrainSystem] Resetting with scene mode: {mode}")
                resp, _ = self.env_proxy.reset_with_scene_mode(mode)
            else:
                # 默认重置
                resp, _ = self.env_proxy.reset()

            if resp is not None:
                self.print("[RobotBrainSystem] Simulation reset successfully.")
                return True
            else:
                self.print(
                    "[RobotBrainSystem] Simulation reset failed to return observation."
                )
                return False
        except Exception as e:
            self.print(f"[RobotBrainSystem] Reset failed: {e}")
            traceback.print_exc()
            return False

    def reset(self, scene_mode: Optional[str] = None) -> bool:
        """Reset the entire system.

        Args:
            scene_mode: 可选的场景模式，如果指定会重置到该场景状态。
        """
        self.print("[RobotBrainSystem] Resetting system...")

        # 1. Reset simulation environment (with scene mode if specified)
        self.reset_simulation(scene_mode)

        # 2. Reset Brain (includes BrainState with task_memory, and BrainMemory instances)
        self.brain.reset()

        # 3. Reset SystemState (creates new instance, clears all history)
        self.state = SystemState()
        self.is_shutdown_requested = False
        self.state.is_running = True

        # 4. Clear pending human feedback
        self.pending_human_feedback = None

        # 5. Clear EnvProxy observation buffer if exists
        if self.env_proxy:
            self.env_proxy.clear_observation_buffer()
            self.print("[RobotBrainSystem] EnvProxy observation buffer cleared")

        # 6. Reset SkillExecutor state if exists
        if self.skill_executor:
            # Ensure no thread is running
            if self.skill_executor.is_running():
                self.skill_executor.terminate_current_skill()
            # Reset executor status
            self.skill_executor.status = SkillStatus.IDLE
            self.skill_executor.status_info = ""
            self.skill_executor._reset_current_skill_state()
            self.print("[RobotBrainSystem] SkillExecutor state reset")

        # 7. Core components - use global registry
        self.skill_registry = get_skill_registry()
        self.print("[RobotBrainSystem] Initialized")
        if self.skill_registry is None:
            self.print("[RobotBrainSystem] Failed to get global skill registry")
            self.state.status = SystemStatus.ERROR
            self.state.error_message = "Failed to get skill registry"
            return False

        self.print(
            f"[RobotBrainSystem] get {len(self.skill_registry.list_skills())} skills from simulator."
        )

        # 8. Connect brain to skill registry (for planning purposes)
        self.brain.set_skill_registry(self.skill_registry)
        self.brain.set_system_state(state=self.state)

        self.state.status = SystemStatus.IDLE
        self.print("[RobotBrainSystem] Initialization complete")
        self.print("[RobotBrainSystem] Resetting finish")
        return True

    def _handle_skill_completion(
        self, result_status: str, state_info: str, need_summary=True
    ):
        """
        Handles the logic after a skill finishes, including summarization,
        state updates, and triggering a replan.
        """
        self.print(
            f"[RobotBrainSystem] Handling completion of skill [{self.state.skill_history[-1]['name']}] with status: {result_status}"
        )

        # 1. Update the skill history with the final result
        self.state.skill_history[-1]["result"] = result_status
        self.state.skill_history[-1]["status_info"] = state_info

        # 2. Get the latest observation for summarization and replanning
        obs = self.env_proxy.get_latest_observation()

        # 3. 通过 Brain 的 API 更新技能状态 (Brain 是 Source of Truth)
        skill_index = self.state.skill_history[-1]["index"]
        self.brain.mark_skill_status(skill_index, SkillStatus[result_status.upper()])

        if need_summary:
            self.print("[RobotBrainSystem] Generating execution summary with brain...")
            # summary_skill_execution 内部会自动更新 task_memory
            execution_summary = self.brain.summary_skill_execution(
                self.state.skill_history[-1], obs
            )
            self.state.skill_history[-1]["execution_summary"] = execution_summary
        else:
            # 对于不走 monitor 的技能，仍然记录一句摘要，避免空白
            if (
                self.state.skill_history[-1].get("name") == "human_intervention"
                and state_info
            ):
                self.state.skill_history[-1]["execution_summary"] = state_info
            else:
                self.state.skill_history[-1]["execution_summary"] = "N/A"

        if self.state.skill_history[-1]["name"] == "grasp_spanner":
            # 如果成功抓起来 spanner，则移动 Alice 到操作位置
            self.skill_executor.move_alice_to_operation_position()
            obs = self.env_proxy.get_latest_observation()

        # 4. Trigger the brain to replan based on the new state
        current_task = self.brain.get_current_task()
        current_plan = self.brain.get_current_plan()
        if current_task and obs and current_plan:
            self.print("[RobotBrainSystem] Triggering brain to replan...")
            # 获取并消费 pending human feedback
            human_feedback = self.pending_human_feedback or ""
            self.pending_human_feedback = None  # 消费后清除

            _ = self.brain.replan_task(  # replan_task 会修改 plan (in-place)
                current_task,
                current_plan,  # 从 Brain 获取当前计划
                self.state.skill_history,
                obs,
                human_feedback=human_feedback,
            )

        # Note: Observation history is now managed by EnvProxy buffer,
        # which is cleared automatically before each skill starts

    def _start_next_skill(self):
        """
        Gets the next pending skill from the brain's plan and asks the
        skill_executor_client to start it.
        """
        retry_time = 3
        for i in range(retry_time + 1):
            next_skill_to_run = self.brain.get_next_skill()
            if next_skill_to_run:
                skill_name = next_skill_to_run["name"]
                skill_params = next_skill_to_run["parameters"]
                self.print(
                    f"[RobotBrainSystem] Requesting skill_executor to start skill: {skill_name}"
                )

                # Clear observation buffer before starting new skill
                # This ensures buffer only contains observations from this skill
                self.env_proxy.clear_observation_buffer()

                # Get current observation for skill initialization
                obs = self.env_proxy.get_latest_observation()
                obs_dict = obs.data if obs else {}

                # Initialize skill using skill_executor_client
                success, obs_dict = self.skill_executor.initialize_skill(
                    skill_name,
                    parameters=skill_params,
                    policy_device=self.config.get("policy_device", "cuda"),
                    obs_dict=obs_dict,
                )

                self.state.skill_history.append(next_skill_to_run)

                if success:
                    self.print(
                        f"[RobotBrainSystem] Successfully started skill: {skill_name}"
                    )
                    return True
                else:
                    # Get skill status from skill_executor_client
                    skill_status = self.skill_executor.get_status()
                    status = skill_status.get("status", "")
                    status_info = skill_status.get("status_info", "")

                    if i < retry_time and status_info:
                        self.print(
                            f"[RobotBrainSystem] Warning: Skill '{skill_name}' failed with status: {status_info}, replanning..."
                        )
                        self._handle_skill_completion(
                            status,
                            status_info,
                            need_summary=False,
                        )
                        continue
                    else:
                        self.print(
                            f"[RobotBrainSystem] CRITICAL: Failed to start skill '{skill_name}' with unknown reason."
                        )
                        self.interrupt_task(f"Failed to start skill {skill_name}")
                        self.state.status = SystemStatus.ERROR
                        self.state.error_message = f"Failed to start skill {skill_name}"
                        return True
            else:
                # No more skills in the plan. Treat as plan completion.
                if self.brain.has_plan():
                    if self.brain.is_plan_complete():
                        self.print(
                            "[RobotBrainSystem] All skills in the plan are complete. Task finished."
                        )
                    else:
                        self.print(
                            "[RobotBrainSystem] Plan has no remaining skills but is not marked complete. Interrupting for safety."
                        )
                    self.brain.interrupt_task("Plan completed successfully")

                self.state.status = SystemStatus.IDLE
                return True

    def _provide_ui_status(self) -> dict:
        """提供 UI 状态栏显示的信息"""
        # 当前技能信息
        current_skill = "None"
        if self.skill_executor and self.skill_executor.is_running():
            current_skill = self.skill_executor.current_skill_name or "Unknown"
        elif self.state.skill_history:
            # 技能未运行时，显示最后一个技能的信息
            last_skill = self.state.skill_history[-1]
            last_result = last_skill.get("result", "?")
            current_skill = f"{last_skill.get('name', '?')} [{last_result}]"

        # 当前任务
        current_task = self.brain.get_current_task() if self.brain else None
        task_desc = current_task.description if current_task else None

        # Brain 状态 - 更细粒度
        if self.state.status == SystemStatus.THINKING:
            brain_state = "Planning"
        elif self.state.status == SystemStatus.EXECUTING:
            if self.skill_executor and self.skill_executor.is_running():
                brain_state = "Executing"
            else:
                brain_state = "Transitioning"
        elif self.state.status == SystemStatus.IDLE:
            brain_state = "Idle"
        elif self.state.status == SystemStatus.ERROR:
            brain_state = "Error"
        else:
            brain_state = self.state.status.name

        # 是否有待处理的 human feedback
        feedback_indicator = ""
        if self.pending_human_feedback:
            feedback_indicator = " [FB pending]"

        return {
            "system_status": self.state.status.name + feedback_indicator,
            "current_task": task_desc,
            "current_skill": current_skill,
            "brain_state": brain_state,
        }

    def _check_basic_scene_termination(self) -> bool:
        """
        检查基础测试场景（move_box, open_box, grasp_spanner）的自动终止条件。

        Returns:
            bool: 如果触发了终止条件返回 True，否则返回 False
        """
        # 从配置文件读取基础测试场景列表
        test_scenes_config = self.config.get("test_scenes", {})
        basic_scenes = test_scenes_config.get("basic_scenes", [])

        if self.current_test_scene not in basic_scenes:
            return False

        # 从配置文件读取场景到技能的映射
        scene_to_skill = test_scenes_config.get("scene_to_skill", {})
        skill_name = scene_to_skill.get(self.current_test_scene)
        if not skill_name:
            return False

        # 获取 success_item 函数（从 config 中配置的）
        success_item_name = (
            self.config.get("skills", {}).get(skill_name, {}).get("success_item")
        )
        if not success_item_name:
            return False

        try:
            # 检查 success_item 是否满足（优先走 skill_name → 配置映射）
            # 注意：这里需要访问实际的 env，通过 simulator 获取
            success_result = self.simulator.check_success_item(
                success_item_name=success_item_name,
                skill_name=skill_name,
            )

            if success_result:
                # 成功条件满足，终止任务
                # 从配置文件读取场景显示名称
                scene_display_names = test_scenes_config.get("scene_display_names", {})
                scene_name_cn = scene_display_names.get(
                    self.current_test_scene, self.current_test_scene
                )

                self.console.log(
                    "system",
                    f"基础场景测试 '{scene_name_cn}' 成功完成！(满足成功条件：{success_item_name})",
                )

                # 中止当前技能并结束任务
                if self.skill_executor.is_running():
                    self.skill_executor.terminate_current_skill()

                # 重置 brain 状态
                self.brain.interrupt_task(f"基础场景 '{scene_name_cn}' 测试成功")

                # 更新系统状态
                self.state.status = SystemStatus.IDLE
                self.task_start_time = None

                # 自动重新随机化场景，准备下一轮测试
                self.console.log(
                    "system",
                    f"正在自动重新随机化场景 '{scene_name_cn}' 准备下一轮测试...",
                )
                try:
                    self._rerandom_current_scene()
                    self.console.log(
                        "system",
                        "✓ 场景已重新随机化，可使用 /execute 开始新一轮测试",
                    )
                except Exception as e:
                    self.console.log("error", f"自动重新随机化失败：{e}")

                return True

            # 检查超时
            if self.task_start_time is not None:
                elapsed = time.time() - self.task_start_time
                if elapsed > self.basic_scene_timeout:
                    # 从配置文件读取场景显示名称
                    scene_display_names = test_scenes_config.get(
                        "scene_display_names", {}
                    )
                    scene_name_cn = scene_display_names.get(
                        self.current_test_scene, self.current_test_scene
                    )

                    self.console.log(
                        "error",
                        f"基础场景测试 '{scene_name_cn}' 超时失败！(超过 {self.basic_scene_timeout}s 未满足成功条件)",
                    )

                    # 中止当前技能并结束任务
                    if self.skill_executor.is_running():
                        self.skill_executor.terminate_current_skill()

                    # 重置 brain 状态
                    self.brain.interrupt_task(f"基础场景 '{scene_name_cn}' 测试超时")

                    # 更新系统状态
                    self.state.status = SystemStatus.IDLE
                    self.task_start_time = None

                    return True

        except Exception as e:
            self.console.log("error", f"检查基础场景终止条件时出错：{e}")
            import traceback

            traceback.print_exc()

        return False

    def _manage_skill_lifecycle(self, skill_status):
        """
        处理非运行状态下的技能逻辑：检查上一个技能结果，启动下一个技能。
        """
        # --- 3b. 检查上一个技能是否刚结束 ---
        if self.state.skill_history and len(self.state.skill_history) > 0:
            last_skill = self.state.skill_history[-1]

            # 检查是否还没有结果（意味着刚结束）
            if "result" not in last_skill or last_skill["result"] is None:
                enable_monitoring = last_skill.get("enable_monitoring", True)

                # 获取状态字符串
                skill_status_str = (
                    skill_status.value
                    if isinstance(skill_status, SkillStatus)
                    else str(skill_status)
                )
                skill_status_info = self.skill_executor.status_info

                # Capture human feedback; if 来自 human_intervention，则存入其摘要而不触发中断重规划提示
                if skill_status_info:
                    info_lower = skill_status_info.lower()
                    if info_lower.startswith("human feedback:"):
                        feedback_text = skill_status_info.split(":", 1)[1].strip()
                        if feedback_text:
                            if last_skill.get("name") == "human_intervention":
                                # 作为技能结果记录，不注入 replan "URGENT" 提示
                                last_skill["execution_summary"] = (
                                    f"Human feedback: {feedback_text}"
                                )
                            else:
                                self.pending_human_feedback = feedback_text
                                self.console.log(
                                    "system",
                                    f"Captured human feedback from skill: {feedback_text}",
                                )

                if skill_status in [
                    SkillStatus.COMPLETED,
                    SkillStatus.FAILED,
                    SkillStatus.TIMEOUT,
                    SkillStatus.INTERRUPTED,
                ]:
                    # 技能结束，处理完成逻辑
                    self._handle_skill_completion(
                        skill_status_str,
                        skill_status_info,
                        need_summary=enable_monitoring,
                    )
                elif skill_status == SkillStatus.IDLE:
                    # 罕见情况：技能以 IDLE 结束
                    # 这通常意味着技能在初始化阶段就结束了，视为成功完成
                    self.console.log(
                        "system",
                        "Skill finished with 'idle' status, treating as completed.",
                    )
                    self._handle_skill_completion(
                        "completed",
                        "Skill ended in IDLE state",
                        need_summary=False,  # IDLE 结束通常不需要总结
                    )
                elif skill_status == SkillStatus.PAUSED:
                    # 技能被暂停，等待恢复，不做处理
                    pass
                elif skill_status == SkillStatus.RUNNING:
                    # 技能仍在运行，不应该进入这个分支
                    self.console.log(
                        "system",
                        f"Warning: Skill {last_skill['name']} reported as RUNNING but is_running() is False",
                    )

        # --- 4. 检查并启动下一个技能 ---
        if self.brain.has_pending_skills():
            self._start_next_skill()
        else:
            # 所有技能完成，任务结束
            if self.state.status == SystemStatus.EXECUTING:
                self.console.log(
                    "system", "All skills in the plan are complete. Task finished."
                )
                self.state.status = SystemStatus.IDLE
                self.brain.interrupt_task("Plan completed successfully")

    def _main_loop(self):
        """
        Main system loop that runs in a separate thread.

        This loop is responsible for:
        1. Collecting observations from simulator (for monitoring)
        2. Brain monitoring at lower frequency (~0.5Hz)
        3. Managing skill lifecycle (starting next skill when current finishes)
        4. System state management

        Note: Skill execution itself is handled by SkillExecutorClient's
        auto-execution thread at high frequency (50Hz).
        """
        self.console.log("system", "Main loop active.")
        heartbeat_interval = 0.2  # seconds for monitoring and planning

        while not self.is_shutdown_requested:
            try:
                try:
                    # 如果有输入，立即返回；没输入则等待 heartbeat_interval
                    user_input = self.console.input_queue.get(
                        timeout=heartbeat_interval
                    )
                    self._handle_user_input(user_input)
                except queue.Empty:
                    # 无输入时的处理
                    # 只在 IDLE 状态（等待任务开始）时更新环境，防止仿真器卡死
                    # EXECUTING 状态下由 skill_executor 负责 update，避免重复调用
                    if self.state.status == SystemStatus.IDLE:
                        try:
                            self.env_proxy.update(return_obs=False)
                        except Exception as e:
                            self.console.log("error", f"Environment update error: {e}")

                if not self.state.is_running:  # Paused or shutting down
                    continue

                if self.state.status != SystemStatus.EXECUTING:
                    continue

                # --- We are in EXECUTING state, now manage the skill lifecycle ---

                # 检查基础测试场景的自动终止条件
                if self._check_basic_scene_termination():
                    continue  # 已触发终止，跳过本次循环

                # 2. Get the current skill status
                is_skill_running = self.skill_executor.is_running()
                skill_status = self.skill_executor.status

                if is_skill_running:
                    # 3a. A skill is currently running (execution happens in SkillExecutorClient thread).

                    # Check if we should monitor (less frequent)
                    # Get accumulated observation history from buffer
                    obs_history = self.env_proxy.get_and_clear_observation_buffer()

                    if self.brain.should_monitor(
                        obs_history, system_status=self.state.status
                    ):
                        self.console.log(
                            "brain",
                            f"Monitoring execution with {len(obs_history)} observations...",
                        )
                        # Pause skill execution for monitoring
                        self.skill_executor.change_current_skill_status(
                            SkillStatus.PAUSED
                        )

                        monitoring_result = self.brain.monitor_skill_execution(
                            obs_history
                        )

                        # Resume skill execution after monitoring
                        self.skill_executor.change_current_skill_status(
                            SkillStatus.RUNNING
                        )
                        self._handle_monitoring_result(monitoring_result)
                else:
                    self._manage_skill_lifecycle(skill_status)

                # 5. Final system state check
                if self.brain.state.error_message:  # Brain 有错误信息
                    self.console.log(
                        "error",
                        f"Brain encountered error: {self.brain.state.error_message}",
                    )
                    self.state.status = SystemStatus.ERROR
                    self.state.error_message = self.brain.state.error_message

            except Exception as e:
                self.console.log("error", f"Critical error in main loop: {e}")
                traceback.print_exc()
                self.state.error_message = str(e)
                self.state.status = SystemStatus.ERROR
                # Potentially try to recover or shutdown gracefully
                if self.brain:
                    self.brain.interrupt_task("Main loop critical error")
                time.sleep(1)  # Longer sleep on error

        self.print("[RobotBrainSystem] Main loop stopped.")

    def _handle_monitoring_result(self, monitoring_result: Dict[str, Any]):
        """Handle brain monitoring result.
        Brain monitor may determine the status of a skill as succcessed, failed, progress , etc.,
            which are defined in the criterion property when regirstering one skill.
        It should be noticed that, when one skill function ended normally,
            it also return the status of skill termination, maybe success, timeout, etc.,
            which are defined in the skill function inside.
        This function only handle the skill status determined by brain monitor, nor the original status returned by skill function self.
        While if monitoring dicision is success or failed, system may interrupt one skill directly, instead of waiting for
            skill to finish executing itself, this (or other) action may changed the status of one skill that return by
            the skill executor. (The original skill status also return to skill exector, and we only get statue status info from skill exectuor)
        """
        result = monitoring_result.get("result", "progress")
        reason = monitoring_result.get("reason", "")
        self.print(
            f"[RobotBrainSystem] Brain monitoring result: {result}, Reason: {reason}"
        )

        if result == "failed":
            self.interrupt_skill(
                f"Brain decision: {reason}", skill_status=SkillStatus.FAILED
            )
        elif result == "success" or result == "successed":
            self.print(f"[RobotBrainSystem] Brain decided skill is success: {reason}")
            self.interrupt_skill(
                f"Brain decision: {reason}", skill_status=SkillStatus.COMPLETED
            )
        elif result == "not enough":
            # not enough observation to determine
            pass
        elif result == "grogress":
            # Observation history is managed by EnvProxy buffer
            # No need to clear state.obs_history (deprecated)
            pass

    # [NEW] 用户输入路由逻辑
    def _handle_user_input(self, user_input: str):
        """统一处理用户输入：指令 vs 自然语言"""
        user_input = user_input.strip()
        if not user_input:
            return

        # 1. 编辑/命令模式
        if user_input.startswith("/"):
            self._handle_slash_command(user_input)
            return

        # 2. 技能交互模式 (HumanIntervention)
        # 如果当前正在运行特定技能，且技能需要输入，则优先转发并阻止系统级中断逻辑
        current_skill_name = "None"
        if self.skill_executor.is_running():
            current_skill_name = self.skill_executor.current_skill_name

        if current_skill_name == "human_intervention":
            self.skill_executor.inject_input(user_input)
            return

        # 3. 默认模式：自然语言交互
        if self.state.status == SystemStatus.IDLE:
            self.console.log("system", f"New Task Request: {user_input}")
            # threading.Thread(target=self.execute_task, args=(user_input,)).start()
            self.execute_task(user_input)
            return

        elif self.state.status == SystemStatus.EXECUTING:
            self.console.log(
                "system", f"⚠️  INTERRUPTION: Human Feedback received: '{user_input}'"
            )
            # 启动反馈重规划
            # threading.Thread(
            #     target=self._trigger_feedback_replan, args=(user_input,)
            # ).start()
            return self._trigger_feedback_replan(user_input)

        else:
            self.console.log(
                "info", f"System busy ({self.state.status.name}), input ignored."
            )

    # [NEW] 反馈重规划逻辑
    def _trigger_feedback_replan(self, feedback_text: str):
        """
        存储人类反馈并打断当前技能。

        不直接调用 replan_task，而是：
        1. 存储 feedback 到 pending_human_feedback
        2. 终止当前技能（状态设为 INTERRUPTED）
        3. 让状态机自然流转：
           - _manage_skill_lifecycle 检测到技能结束
           - _handle_skill_completion 被调用
           - 其中会消费 pending_human_feedback 并传递给 replan_task

        这样避免了重复 replan 的问题。
        """
        # 1. 存储反馈，等待状态机消费
        self.pending_human_feedback = feedback_text
        self.console.log(
            "system", "Human feedback stored, will be used in next replan."
        )

        # 2. 终止当前技能（如果正在运行）
        if self.skill_executor.is_running():
            self.skill_executor.terminate_current_skill(
                SkillStatus.INTERRUPTED, status_info=f"Human Feedback: {feedback_text}"
            )
            # 不需要手动调用 replan，状态机会自动处理
        else:
            # 技能未运行，可能在等待下一个技能启动
            # 此时直接触发 replan
            self.console.log(
                "system", "No skill running, triggering immediate replan..."
            )
            try:
                obs = self.env_proxy.get_latest_observation()
                current_task = self.brain.get_current_task()
                current_plan = self.brain.get_current_plan()

                if current_task and current_plan and obs:
                    human_feedback = self.pending_human_feedback or ""
                    self.pending_human_feedback = None

                    self.brain.replan_task(
                        current_task,
                        current_plan,
                        self.state.skill_history,
                        obs,
                        human_feedback=human_feedback,
                    )
            except Exception as e:
                self.console.log("error", f"Immediate replan failed: {e}")

    # [NEW] Slash 命令处理
    def _handle_slash_command(self, command_str: str):
        """处理 /cmd 参数 指令"""
        parts = command_str[1:].split(" ")
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ["exit", "quit"]:
            self.shutdown()
        elif cmd in ["stop", "abort"]:
            self.interrupt_task("User command /stop")
        elif cmd in ["plan", "ls"]:
            current_plan = self.brain.get_current_plan() if self.brain else None
            if current_plan:
                self.console.log("brain", "\n" + current_plan.pretty_print())
            else:
                self.console.log("info", "No active plan.")
        elif cmd == "del":
            current_plan = self.brain.get_current_plan() if self.brain else None
            if current_plan and args:
                try:
                    idx = int(args[0])
                    current_plan.delete_skill(idx)
                    self.console.log("brain", f"Deleted step {idx}.")
                except Exception:
                    self.console.log("error", "Usage: /del <index>")
            else:
                self.console.log("info", "No active plan or missing index.")
        elif cmd == "help":
            help_text = """
 Robot Brain System - 命令帮助
------------------------------------------------------------------
 任务控制：
   /stop, /abort       - 中止当前任务
   /plan, /ls          - 显示当前执行计划
   /del <idx>          - 删除计划中指定步骤

 场景切换（测试模式）：
   /scenes             - 列出所有可用测试场景
   /scene <mode>       - 切换测试场景并重置
                         可用：move_box, open_box, grasp_spanner
                               long_sequence, full_task
   /rerandom           - 重新随机化当前场景
   /execute [指令]     - 执行任务（留空使用当前场景默认指令）

 自动测试：
   /autotest <scene> <N>  - 对指定场景进行 N 次自动化测试
                            示例: /autotest move_box 100
   /autotest all <N>      - 对所有基础场景各测试 N 次
   /stop_autotest         - 停止正在运行的自动测试

 环境控制：
   /reset              - 完整重置系统
   /reset_box [mode]   - 重置箱子位置 (normal/far)
   /reset_spanner      - 重置扳手位置

 其他：
   /help               - 显示此帮助
   /exit, /quit        - 退出程序
"""
            self.console.show_info_dialog(help_text, "命令帮助")
        elif cmd == "reset_box":
            mode = "normal"
            if args and args[0] in ["far", "normal"]:
                mode = args[0]
            try:
                self.env_proxy.reset_box(
                    mode,
                    snapshot_path=os.path.join(
                        self.log_path, f"{time.time()}_reset_box.png"
                    ),
                )
                self.scene_ready = mode == "normal"
                self.console.log(
                    "system",
                    f"""/reset_box applied with mode={mode}. scene_ready={
                        self.scene_ready
                    }. Snapshot={
                        os.path.join(self.log_path, f"{time.time()}_reset_box.png")
                        if mode == "normal"
                        else "skipped"
                    }""",
                )

            except Exception as e:
                self.console.log("error", f"/reset_box failed: {e}")

        elif cmd == "reset_spanner":
            # 人为干扰使得扳手位置重置
            try:
                self.env_proxy.reset_spanner_position()
                self.console.log(
                    "system",
                    """/reset_spanner applied.""",
                )
            except Exception as e:
                self.console.log("error", f"/reset_spanner failed: {e}")
        elif cmd == "reset":
            try:
                self.reset()
                self.console.log("system", "/reset completed.")
            except Exception as e:
                self.console.log("error", f"/reset failed: {e}")
        elif cmd == "scene":
            # 切换测试场景模式
            self._handle_scene_command(args)
        elif cmd == "scenes":
            # 列出可用场景
            self._list_test_scenes()
        elif cmd == "rerandom":
            # 重新随机化当前场景
            self._rerandom_current_scene()
        elif cmd in ["execute", "exec", "run"]:
            # 执行任务（可选指令参数）
            self._handle_execute_command(args)
        elif cmd == "autotest":
            # 自动测试
            self._handle_autotest_command(args)
        elif cmd == "stop_autotest":
            # 停止自动测试
            if self.is_autotesting:
                self.is_autotesting = False
                self.console.log("system", "正在停止自动测试...")
            else:
                self.console.log("info", "当前没有运行中的自动测试")
        else:
            self.console.log("error", f"Unknown command: {cmd}")

    def _handle_execute_command(self, args: list):
        """处理执行任务命令

        /execute [instruction] - 执行任务
        如果有参数，使用参数作为指令；否则使用当前场景的默认指令
        """
        # 检查系统状态
        if self.state.status == SystemStatus.EXECUTING:
            self.console.log(
                "warning",
                "Task is already running. Use /stop to abort first, or input text to interrupt and replan.",
            )
            return

        # 获取指令
        if args:
            # 使用用户提供的指令
            instruction = " ".join(args)
        else:
            # 使用当前场景的默认指令
            current_scene = getattr(self, "current_test_scene", None) or "full_task"
            test_scenes_config = self.config.get("test_scenes", {})
            default_instructions = test_scenes_config.get("default_instructions", {})
            instruction = default_instructions.get(current_scene)

            if not instruction:
                # 回退到全局默认指令
                instruction = self.config.get("task", {}).get("default_instruction")

            if not instruction:
                self.console.log(
                    "error",
                    f"No default instruction configured for scene '{current_scene}'. "
                    "Please provide an instruction: /execute <your instruction>",
                )
                return

            self.console.log("info", f"Using default instruction for '{current_scene}'")

        self.console.log("system", f"Starting task: {instruction}")
        self.execute_task(instruction)

    def _handle_scene_command(self, args: list):
        """处理场景切换命令"""
        if not args:
            self.console.log(
                "error",
                "Usage: /scene <mode>\nAvailable modes: full_task, move_box, open_box, grasp_spanner, long_sequence",
            )
            return

        mode = args[0].lower()
        valid_modes = [
            "full_task",
            "move_box",
            "open_box",
            "grasp_spanner",
            "long_sequence",
        ]

        # 支持简写
        mode_aliases = {
            "full": "full_task",
            "move": "move_box",
            "open": "open_box",
            "grasp": "grasp_spanner",
            "long": "long_sequence",
            "1": "move_box",
            "2": "open_box",
            "3": "grasp_spanner",
            "4": "long_sequence",
        }
        mode = mode_aliases.get(mode, mode)

        if mode not in valid_modes:
            self.console.log(
                "error", f"Unknown scene mode: {mode}. Available: {valid_modes}"
            )
            return

        try:
            # 设置场景模式
            self.env_proxy.set_test_scene_mode(mode)
            self.current_test_scene = mode

            # 重置系统状态（传入场景模式以确保环境按正确配置重置）
            self.reset(scene_mode=mode)

            # 根据模式显示对应的成功条件
            success_items = {
                "full_task": "完整任务（由 agent 判断）",
                "move_box": "lift_eef（夹爪抬起）",
                "open_box": "box_open（箱盖打开）",
                "grasp_spanner": "leave_spanner（扳手离开箱子）",
                "long_sequence": "完整前 3 阶段（由 agent 判断）",
            }

            self.console.log(
                "system",
                f"Scene mode set to: {mode}\n"
                f"Success condition: {success_items.get(mode, 'N/A')}\n"
                f"Environment reset completed.",
            )
        except Exception as e:
            self.console.log("error", f"Scene switch failed: {e}")

    def _list_test_scenes(self):
        """列出所有可用测试场景"""
        current = getattr(self, "current_test_scene", None) or "full_task"
        scenes_info = """
 测试场景列表
------------------------------------------------------------------
 基础操作指令测试：
   /scene move_box      - 调整箱子位置（成功条件：lift_eef）
   /scene open_box      - 按下按钮开箱（成功条件：box_open）
   /scene grasp_spanner - 抓取扳手（成功条件：leave_spanner）

 长序列任务测试：
   /scene long_sequence - 连续 3 阶段（由 agent 判断）

 完整任务测试：
   /scene full_task     - 4 阶段完整任务（由 agent 判断）

 其他命令：
   /rerandom            - 重新随机化当前场景
   /reset               - 完整重置系统
"""
        current = getattr(self, "current_test_scene", None) or "full_task"
        scenes_info += f"\n当前场景：{current}"
        self.console.show_info_dialog(scenes_info, "测试场景列表")

    def _rerandom_current_scene(self):
        """重新随机化当前场景"""
        current = getattr(self, "current_test_scene", None)
        if not current:
            self.console.log("info", "No test scene selected, using full_task mode")
            current = "full_task"

        try:
            # 重置环境触发场景随机化
            self.env_proxy.reset_with_scene_mode(current)

            # 重置系统状态但保留场景模式
            self._reset_system_state_only()

            self.console.log("system", f"Scene '{current}' re-randomized.")
        except Exception as e:
            self.console.log("error", f"Re-random failed: {e}")

    def _reset_system_state_only(self):
        """仅重置系统状态，不重置仿真环境"""
        # Reset Brain
        self.brain.reset()

        # Reset SystemState
        self.state = SystemState()
        self.is_shutdown_requested = False
        self.state.is_running = True

        # Clear pending human feedback
        self.pending_human_feedback = None

        # Clear EnvProxy observation buffer
        if self.env_proxy:
            self.env_proxy.clear_observation_buffer()

        # Reset SkillExecutor state
        if self.skill_executor:
            if self.skill_executor.is_running():
                self.skill_executor.terminate_current_skill()
            self.skill_executor.status = SkillStatus.IDLE
            self.skill_executor.status_info = ""
            self.skill_executor._reset_current_skill_state()

        # Reconnect brain to skill registry
        self.skill_registry = get_skill_registry()
        self.brain.set_skill_registry(self.skill_registry)
        self.brain.set_system_state(state=self.state)

        self.state.status = SystemStatus.IDLE


if __name__ == "__main__":
    import os

    print("TEST ROBOT BRAIN SYSTEM")
    from robot_brain_system.configs.config import DEVELOPMENT_CONFIG

    system = RobotBrainSystem(DEVELOPMENT_CONFIG)
    result = system.initialize()
    system.start()
    # home tensor([[ 1.1291, -3.8319,  3.6731]], device='cuda:2') tensor([[-0.6167,  0.3308, -0.3199, -0.6386]], device='cuda:2')
    # [1.1283, -3.8319,  3.6731, -0.6167,  0.3308, -0.3199, -0.6386]
    system.execute_task(
        "open the red box, move end-effector to home position, and than grasp the spanner in the red box, home position is [1.1283, -3.8319,  3.6731, -0.6167,  0.3308, -0.3199, -0.6386]"
    )
    try:
        while system.state.is_running:
            time.sleep(1)
            status = system.get_status()
            print(f"Current System Status: {status['system']['status']}")
            if status["system"]["status"] == "idle":
                break
    except KeyboardInterrupt:
        print("Keyboard interrupt received. Shutting down system...")
    system.interrupt_task("User requested shutdown")
    system.shutdown()
    print("Robot Brain System test completed.")
