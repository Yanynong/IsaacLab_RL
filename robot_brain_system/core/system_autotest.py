"""
Autotest functionality for Robot Brain System.
自动测试功能模块
"""

import time
import os
import json
import threading
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .system import RobotBrainSystem

from .types import SystemStatus
from .battery_autotest import (
    BATTERY_TEST_SCENES,
    BatteryAutotestMixin,
    battery_test_summary,
)


class AutotestMixin(BatteryAutotestMixin):
    """自动测试功能混入类"""

    def _run_autotest(self: "RobotBrainSystem", scene_name: str, num_tests: int):
        """自动测试循环（在独立线程中运行）

        注意：is_autotesting 标志由外层控制，此方法不再修改它
        """
        if scene_name in BATTERY_TEST_SCENES:
            return self._run_battery_autotest(scene_name, num_tests)
        # 不再设置 is_autotesting，由调用者控制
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
                    self.console.log("system", "自动测试被用户中断")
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
                    f"\n{'=' * 60}\n测试 {i + 1}/{num_tests} - {scene_name_cn}\n{'=' * 60}",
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
                    # 根据设计，两层架构已足够：
                    # - Layer 1: Skill 的 "finished" / "timeout"
                    # - Layer 2: Server 的 skill_success
                    # 使用场景特定超时配置
                    scene_timeouts = test_scenes_config.get("scene_timeouts", {})
                    timeout = (
                        scene_timeouts.get(scene_name, self.basic_scene_timeout) + 10
                    )  # 留一点余量
                    wait_start = time.time()
                    while self.state.status != SystemStatus.IDLE:
                        if time.time() - wait_start > timeout:
                            self.console.log("error", "⚠️ 等待超时，强制终止")
                            self.interrupt_task("AutoTest timeout")
                            test_result["status"] = "TIMEOUT"
                            break
                        time.sleep(0.5)

                    # 4. 判断结果
                    # 区分 basic_scenes 和 full_task_scenes 的判断逻辑
                    full_task_scenes = test_scenes_config.get("full_task_scenes", [])

                    if test_result["status"] == "UNKNOWN":
                        if scene_name in full_task_scenes:
                            # full_task 场景：需要检查所有 skills 是否都完成
                            # 判断依据：Brain 无待执行任务，所有 skill 都 COMPLETED
                            if self.state.skill_history:
                                all_completed = all(
                                    s.get("result", "").upper() == "COMPLETED"
                                    for s in self.state.skill_history
                                )
                                any_failed = any(
                                    s.get("result", "").upper()
                                    in ["FAILED", "TIMEOUT", "INTERRUPTED"]
                                    for s in self.state.skill_history
                                )

                                if all_completed and len(self.state.skill_history) > 0:
                                    test_result["status"] = "SUCCESS"
                                    test_result["error_message"] = (
                                        f"完成 {len(self.state.skill_history)} 个技能"
                                    )
                                elif any_failed:
                                    test_result["status"] = "FAILED"
                                    # 找到第一个失败的 skill
                                    for s in self.state.skill_history:
                                        if s.get("result", "").upper() in [
                                            "FAILED",
                                            "TIMEOUT",
                                            "INTERRUPTED",
                                        ]:
                                            test_result["error_message"] = (
                                                f"技能 {s.get('name')} 失败: {s.get('status_info', 'Unknown')}"
                                            )
                                            break
                                else:
                                    test_result["status"] = "UNKNOWN"
                            else:
                                test_result["status"] = "FAILED"
                                test_result["error_message"] = "No skill executed"
                        else:
                            # basic_scenes：只需检查最后一个技能的状态
                            if self.state.skill_history:
                                last_skill = self.state.skill_history[-1]
                                last_result = last_skill.get("result", "UNKNOWN")

                                if last_result is None:
                                    # 还在运行（不应该发生）
                                    test_result["status"] = "UNKNOWN"
                                elif last_result.upper() == "COMPLETED":
                                    # 两层中的任一都返回完成
                                    test_result["status"] = "SUCCESS"
                                elif last_result.upper() == "TIMEOUT":
                                    # Skill 报告超时（表示失败）
                                    test_result["status"] = "FAILED"
                                    test_result["error_message"] = "Skill timeout"
                                elif last_result.upper() == "FAILED":
                                    # Skill 报告失败
                                    test_result["status"] = "FAILED"
                                    test_result["error_message"] = last_skill.get(
                                        "status_info", "Skill failed"
                                    )
                                elif last_result.upper() == "INTERRUPTED":
                                    # 被中断
                                    test_result["status"] = "FAILED"
                                    test_result["error_message"] = "Interrupted"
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
            # 不再重置 is_autotesting，由调用者控制
            self.console.log("system", f"✓ 场景 '{scene_name}' 测试结束")

    def _show_autotest_progress(self: "RobotBrainSystem"):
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
            f"成功：{success}, 失败：{failed}, 超时：{timeout}, 错误：{error} - "
            f"成功率：{success_rate:.1f}%",
        )
        if self.autotest_scene in BATTERY_TEST_SCENES:
            summary = battery_test_summary(
                self.autotest_results, BATTERY_TEST_SCENES[self.autotest_scene]
            )
            skill_retries = ", ".join(
                f"{name} 重试 {counts['retry_count']} 次"
                for name, counts in summary["skills"].items()
            )
            self.console.log(
                "system", f"一次成功：{summary['first_attempt_success']}，"
                f"失败重试：{summary['retry_count']}；{skill_retries}"
            )

    def _generate_autotest_report(self: "RobotBrainSystem", start_time_overall: float):
        """生成自动测试报告"""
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
            sum(success_durations) / len(success_durations) if success_durations else 0
        )
        avg_failed_time = (
            sum(failed_durations) / len(failed_durations) if failed_durations else 0
        )

        total_time = time.time() - start_time_overall

        # 生成报告
        report = f"""
{"=" * 70}
                    自动测试报告
{"=" * 70}
场景：{self.autotest_scene}
总测试次数：{total}
总耗时：{total_time:.1f}s

结果统计：
  ✓ 成功：{success} ({success_rate:.1f}%)
  ✗ 失败：{failed}
  ⏱ 超时：{timeout}
  ⚠ 错误：{error}

时间统计：
  平均成功时长：{avg_success_time:.1f}s
  平均失败时长：{avg_failed_time:.1f}s
{"=" * 70}
"""

        if failed + timeout + error > 0:
            report += "\n失败案例详情:\n"
            for r in self.autotest_results:
                if r["status"] != "SUCCESS":
                    report += f"  - Test #{r['index']}: {r['status']} - {r['error_message'][:50]}\n"

        battery_summary = {}
        if self.autotest_scene in BATTERY_TEST_SCENES:
            battery_summary = battery_test_summary(
                self.autotest_results, BATTERY_TEST_SCENES[self.autotest_scene]
            )
            battery_summary["requested_total"] = self.autotest_total_count
            battery_summary["interrupted"] = sum(
                r["status"] == "INTERRUPTED" for r in self.autotest_results
            )
            report += (
                f"\n一次成功次数：{battery_summary['first_attempt_success']}\n"
                f"失败重试次数：{battery_summary['retry_count']}\n"
                f"用户中断次数：{battery_summary['interrupted']}\n"
                "每个技能首次执行后最多重试 3 次；超时计入失败。\n"
            )
            for name, counts in battery_summary["skills"].items():
                report += (
                    f"  {name}: 重试 {counts['retry_count']} 次，"
                    f"失败尝试 {counts['failure_count']} 次（超时 {counts['timeout_count']} 次），"
                    f"一次成功 {counts['first_attempt_success']} 次\n"
                )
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
                    **battery_summary,
                    "results": self.autotest_results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        self.console.log("system", f"测试报告已保存至：{report_file}")

    def _handle_autotest_command(self: "RobotBrainSystem", args: list):
        """处理自动测试命令

        /autotest <scene_name> <num_tests>
        /autotest all <num_tests>  - 对所有基础场景各测试 num_tests 次
        """
        if self.is_autotesting or (
            self.autotest_thread and self.autotest_thread.is_alive()
        ):
            self.console.log(
                "warning", "自动测试正在运行中，请先使用 /stop_autotest 停止"
            )
            return

        if len(args) < 2:
            self.console.log(
                "error",
                "用法：/autotest <scene_name> <num_tests>\n"
                "示例：/autotest move_box 100      (基础场景测试)\n"
                "     /autotest long_sequence 10  (长序列测试，超时 15 分钟)\n"
                "     /autotest full_task 5       (完整任务测试，超时 15 分钟)\n"
                "     /autotest open_battery_box 10 (独立开电池箱)\n"
                "     /autotest assemble_battery 10 (独立抓取电池)\n"
                "     /autotest battery_full_task 10 (先开箱、后抓取电池)\n"
                "     /autotest all 50            (对所有基础场景各测试 50 次)",
            )
            return

        scene_name = args[0]
        if scene_name in BATTERY_TEST_SCENES and (
            self.state.status != SystemStatus.IDLE or self.skill_executor.is_running()
        ):
            self.console.log("warning", "请先停止当前任务，再启动电池自动测试")
            return
        try:
            num_tests = int(args[1])
        except ValueError:
            self.console.log("error", f"无效的测试次数：{args[1]}")
            return

        if num_tests <= 0:
            self.console.log("error", "测试次数必须大于 0")
            return

        # 获取可测试场景列表
        test_scenes_config = self.config.get("test_scenes", {})
        basic_scenes = test_scenes_config.get("basic_scenes", [])
        all_testable_scenes = test_scenes_config.get(
            "all_testable_scenes", basic_scenes
        )
        all_testable_scenes = list(dict.fromkeys([*all_testable_scenes, *BATTERY_TEST_SCENES]))

        # 创建独立线程运行 autotest（避免阻塞主线程）
        if scene_name == "all":
            # 对所有基础场景进行测试（不包含 full_task）
            self.console.log(
                "system",
                f"将对所有基础场景各测试 {num_tests} 次：{', '.join(basic_scenes)}",
            )

            # 先设置标志位，避免立即被中断
            self.is_autotesting = True

            def _run_all_scenes():
                for scene in basic_scenes:
                    if not self.is_autotesting:  # 检查是否被中断
                        self.console.log("system", "⚠️ 批量测试被中断")
                        break
                    self._run_autotest(scene, num_tests)
                # 全部完成后重置标志
                self.is_autotesting = False

            self.autotest_thread = threading.Thread(target=_run_all_scenes, daemon=True)
            self.autotest_thread.start()

        elif scene_name in all_testable_scenes:
            # 对指定场景测试（支持 basic_scenes 和 full_task_scenes）
            scene_timeouts = test_scenes_config.get("scene_timeouts", {})
            timeout = scene_timeouts.get(scene_name, self.basic_scene_timeout)
            self.console.log(
                "system",
                f"场景 '{scene_name}' 超时设置：{timeout:.0f} 秒",
            )

            self.is_autotesting = True  # 单场景测试也需要设置标志

            def _run_single():
                try:
                    self._run_autotest(scene_name, num_tests)
                finally:
                    self.is_autotesting = False

            self.autotest_thread = threading.Thread(target=_run_single, daemon=True)
            self.autotest_thread.start()
        else:
            self.console.log(
                "error",
                f"未知场景：{scene_name}\n可用场景：{', '.join(all_testable_scenes + ['all'])}",
            )
