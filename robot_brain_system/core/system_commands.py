"""
Command handling functionality for Robot Brain System.
命令处理功能模块
"""

import os
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .system import RobotBrainSystem

from .types import SystemStatus, SkillStatus


class CommandsMixin:
    """命令处理功能混入类"""

    def _handle_user_input(self: "RobotBrainSystem", user_input: str):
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

    def _trigger_feedback_replan(self: "RobotBrainSystem", feedback_text: str):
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

    def _handle_slash_command(self: "RobotBrainSystem", command_str: str):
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
                            示例：/autotest move_box 100
   /autotest all <N>      - 对所有基础场景各测试 N 次
   /autotest open_battery_box <N> - 独立测试开电池箱
   /autotest assemble_battery <N> - 独立测试抓取电池（含放置）
   /autotest battery_full_task <N> - 先开电池箱，后抓取电池
                            每个技能最多重试 3 次，超时也计入失败
   /stop_autotest         - 停止正在运行的自动测试

 环境控制：
   /reset              - 完整重置系统
   /reset_box [mode]   - 重置箱子位置 (normal/far)
   /reset_spanner      - 重置扳手位置
   /drop_battery [dz] [vz]
                       - assemble_battery 抬升阶段停止 VLA、张爪并制造电池掉落
                         dz 默认 0.12m，vz 默认 -0.50m/s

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
        elif cmd == "drop_battery":
            current_skill = getattr(
                self.skill_executor, "current_skill_name", None
            )
            if (
                not self.skill_executor.is_running()
                or current_skill != "assemble_battery"
            ):
                self.console.log(
                    "error",
                    "/drop_battery is only available while assemble_battery is running.",
                )
                return
            try:
                z_offset = float(args[0]) if len(args) >= 1 else None
                downward_velocity = float(args[1]) if len(args) >= 2 else None
                response = self.skill_executor.inject_battery_drop(
                    z_offset=z_offset,
                    downward_velocity=downward_velocity,
                )
                if not response.get("gripper_open", True):
                    self.console.log(
                        "error",
                        "Battery drop injected, but the gripper did not finish "
                        f"opening. The old VLA chunk was stopped. Details: {response}",
                    )
                    return
                self.console.log(
                    "system",
                    "Stopped the current VLA action chunk, opened the gripper, "
                    "and injected the battery drop. Will retry assemble_battery "
                    "without resetting the robot or battery pose. "
                    f"Details: {response}",
                )
            except (TypeError, ValueError):
                self.console.log(
                    "error", "Usage: /drop_battery [z_offset_m] [downward_velocity_mps]"
                )
            except Exception as e:
                self.console.log("error", f"/drop_battery failed: {e}")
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
                if getattr(self, "_battery_autotest_active", False):
                    self.interrupt_task("Battery autotest stopped")
                self.console.log("system", "正在停止自动测试...")
            else:
                self.console.log("info", "当前没有运行中的自动测试")
        else:
            self.console.log("error", f"Unknown command: {cmd}")

    def _handle_execute_command(self: "RobotBrainSystem", args: list):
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
