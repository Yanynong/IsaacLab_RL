"""
Scene management functionality for Robot Brain System.
场景管理功能模块
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .system import RobotBrainSystem

from .types import SystemStatus, SystemState, SkillStatus
from .skill_manager import get_skill_registry


class SceneMixin:
    """场景管理功能混入类"""

    def _handle_scene_command(self: "RobotBrainSystem", args: list):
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

        self._switch_test_scene(mode)

    def _switch_test_scene(self: "RobotBrainSystem", mode: str):
        """切换测试场景（内部方法）"""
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

    def _list_test_scenes(self: "RobotBrainSystem"):
        """列出所有可用测试场景"""
        scenes_info = """
 测试场景列表
------------------------------------------------------------------
 基础操作指令测试（技能完成即成功，超时 5 分钟）：
   /scene move_box      - 调整箱子位置（成功条件：lift_eef）
   /scene open_box      - 按下按钮开箱（成功条件：box_open）
   /scene grasp_spanner - 抓取扳手（成功条件：leave_spanner）

 长序列任务测试（技能完成即成功，超时 15 分钟）：
   /scene long_sequence - 连续 3 阶段（成功条件：grasp_spanner 完成）

 完整任务测试（Agent 自主判断完成，超时 15 分钟）：
   /scene full_task     - 4 阶段完整任务（由 agent 判断）

 AutoTest 自动测试：
   /autotest move_box 10      - 单场景测试 10 次
   /autotest long_sequence 5  - 长序列测试 5 次
   /autotest full_task 3      - 完整任务测试 3 次
   /autotest all 10           - 所有基础场景各 10 次
   /autotest open_battery_box 10 - 独立开电池箱，最多重试 3 次
   /autotest assemble_battery 10 - 独立抓取电池，最多重试 3 次
   /autotest battery_full_task 10 - 先开箱、后抓电池，各最多重试 3 次

 其他命令：
   /rerandom            - 重新随机化当前场景
   /reset               - 完整重置系统
   /stop_autotest       - 停止自动测试
"""
        current = getattr(self, "current_test_scene", None) or "full_task"
        scenes_info += f"\n当前场景：{current}"
        self.console.show_info_dialog(scenes_info, "测试场景列表")

    def _rerandom_current_scene(self: "RobotBrainSystem"):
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

    def _reset_system_state_only(self: "RobotBrainSystem"):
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
