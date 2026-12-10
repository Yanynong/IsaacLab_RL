"""Submit battery tasks through the normal Brain/System lifecycle and collect results."""

import time

from .types import SkillStatus, SystemStatus


BATTERY_TEST_SCENES = {
    "open_battery_box": ("open_battery_box",),
    "assemble_battery": ("assemble_battery",),
    "battery_full_task": ("open_battery_box", "assemble_battery"),
}
BATTERY_TEST_INSTRUCTIONS = {
    "open_battery_box": "请打开电池工具箱，本轮仅测试 open_battery_box 技能。",
    "assemble_battery": "工具箱已打开。请抓取里面的电池并放到目标位置，本轮仅测试 assemble_battery 技能。",
    "battery_full_task": "请打开工具箱，抓取里面的电池并放到目标位置。",
}
MAX_RETRIES = 3


def battery_test_summary(results, skill_names):
    """Count retries actually started, separately from failed attempts."""
    skills = {}
    for name in skill_names:
        records = [r["skills"][name] for r in results]
        skills[name] = {
            "attempt_count": sum(len(s["attempts"]) for s in records),
            "retry_count": sum(s["retry_count"] for s in records),
            "failure_count": sum(s["failure_count"] for s in records),
            "timeout_count": sum(
                a["status"] == "TIMEOUT" for s in records for a in s["attempts"]
            ),
            "first_attempt_success": sum(s["first_attempt_success"] for s in records),
        }
    return {
        "max_retries_per_skill": MAX_RETRIES,
        "first_attempt_success": sum(r["first_attempt_success"] for r in results),
        "retry_count": sum(r["retry_count"] for r in results),
        "skills": skills,
    }


class BatteryAutotestMixin:
    """The normal main loop owns dispatch, recovery and retries in every mode."""

    def _battery_test_abort(self, reason):
        if self.skill_executor.is_running():
            self.skill_executor.terminate_current_skill()
        self.state.error_message = reason
        self.state.status = SystemStatus.ERROR
        self.brain.interrupt_task(reason)

    def _validate_battery_test_plan(self, plan):
        trial = getattr(self, "_battery_test_trial", None)
        if trial is None:
            return True
        if not self.is_autotesting:
            self.interrupt_task("Battery autotest stopped")
            return False
        actual = tuple(step.name for step in plan.steps)
        if actual != trial["skill_names"]:
            self._battery_test_abort(
                f"Battery test expected plan {trial['skill_names']}, got {actual}"
            )
            return False
        return True

    def _battery_test_skill_started(self, history):
        """Record attempts at the shared dispatcher; never dispatch a skill here."""
        trial = getattr(self, "_battery_test_trial", None)
        if trial is None:
            return True
        if not self.is_autotesting:
            trial["interrupted"] = True
            self.interrupt_task("Battery autotest stopped")
            return False
        name = history["name"]
        if name != "recover_battery_home":
            names = trial["skill_names"]
            if name not in names or any(
                trial["result"]["skills"][previous]["status"] != "SUCCESS"
                for previous in names[:names.index(name)]
            ):
                self._battery_test_abort(f"Unexpected battery test skill order: {name}")
                return False
            skill = trial["result"]["skills"][name]
            if skill["status"] == "SUCCESS" or len(skill["attempts"]) >= MAX_RETRIES + 1:
                self._battery_test_abort(f"Battery test cannot start another {name} attempt")
                return False
            if skill["attempts"]:
                skill["retry_count"] += 1
                trial["result"]["retry_count"] += 1
            attempt = {"status": "RUNNING", "error_message": "", "duration": 0.0}
            skill["attempts"].append(attempt)
            skill["status"] = "RUNNING"
            history["_battery_test_attempt"] = attempt
        history["_battery_test_started"] = time.monotonic()
        return True

    def _battery_test_skill_result(self, history, status, info):
        """Use server success evidence, not IDLE or a Brain verdict, for test success."""
        trial = getattr(self, "_battery_test_trial", None)
        if trial is None or "_battery_test_attempt" not in history:
            return status, info
        if "_battery_test_recorded" in history:
            return history["_battery_test_recorded"], history["status_info"]
        if history.get("_battery_test_forced_status") == SkillStatus.TIMEOUT:
            status, info = SkillStatus.TIMEOUT, "Battery autotest attempt timeout"
        if status == SkillStatus.COMPLETED and not info.startswith("Succeeded by server success_item"):
            status, info = SkillStatus.FAILED, "Battery test success was not confirmed by server"
        outcome = "SUCCESS" if status == SkillStatus.COMPLETED else status.value.upper()
        attempt = history["_battery_test_attempt"]
        attempt.update(status=outcome, error_message=info,
                       duration=time.monotonic() - history["_battery_test_started"])
        skill = trial["result"]["skills"][history["name"]]
        skill["status"] = outcome
        skill["failure_count"] += status in (SkillStatus.FAILED, SkillStatus.TIMEOUT)
        skill["first_attempt_success"] = outcome == "SUCCESS" and len(skill["attempts"]) == 1
        history["_battery_test_recorded"] = status
        history["status_info"] = info
        return status, info

    def _battery_test_budget_reason(self, name):
        trial = getattr(self, "_battery_test_trial", None)
        if trial is not None and trial["result"]["skills"][name]["failure_count"] > MAX_RETRIES:
            reason = f"{name}: 重试 3 次后仍失败（含超时）"
            trial["budget_reason"] = reason
            return reason
        return ""

    def _check_battery_test_skill_timeout(self):
        """Called by the normal main loop, which also handles the resulting TIMEOUT."""
        if getattr(self, "_battery_test_trial", None) is None or not self.state.skill_history:
            return
        history = self.state.skill_history[-1]
        if "_battery_test_started" not in history or history.get("result") is not None:
            return
        timeout = self.config.get("test_scenes", {}).get("scene_timeouts", {}).get(
            history["name"], self.basic_scene_timeout
        )
        if time.monotonic() - history["_battery_test_started"] < timeout:
            return
        if "_battery_test_forced_status" not in history and self.skill_executor.status in (
            SkillStatus.RUNNING, SkillStatus.PAUSED,
        ):
            history["_battery_test_forced_status"] = SkillStatus.TIMEOUT
            self.skill_executor.terminate_current_skill(
                SkillStatus.TIMEOUT, "Battery autotest attempt timeout"
            )
        worker = getattr(self.skill_executor, "execution_thread", None)
        if worker is not None and worker.is_alive() and (
            time.monotonic() - history["_battery_test_started"] >= timeout + 15.0
        ):
            self._battery_test_abort("Battery skill worker did not stop after timeout")

    def _join_battery_test_worker(self):
        worker = getattr(self.skill_executor, "execution_thread", None)
        if worker is not None:
            worker.join(timeout=15.0)
            if worker.is_alive():
                raise RuntimeError("Battery skill worker did not stop; evaluation aborted")

    def _wait_battery_test_task(self, result):
        while self.state.status not in (SystemStatus.IDLE, SystemStatus.ERROR):
            if not self.is_autotesting or not self.state.is_running:
                self._battery_test_trial["interrupted"] = True
                self.interrupt_task("Battery autotest stopped")
                break
            time.sleep(0.05)
        if self.state.status == SystemStatus.ERROR:
            self._battery_test_abort(self.state.error_message or "Battery task failed")
        self._join_battery_test_worker()
        interrupted = (
            not self.is_autotesting or not self.state.is_running
            or self._battery_test_trial.get("interrupted", False)
        )
        # A user interruption/error can end the task without another lifecycle tick.
        for history in self.state.skill_history:
            if "_battery_test_attempt" in history and "_battery_test_recorded" not in history:
                self._battery_test_skill_result(
                    history, SkillStatus.INTERRUPTED if interrupted else SkillStatus.FAILED,
                    self.state.error_message or "Task ended before confirmed skill completion",
                )
        if interrupted:
            result["status"] = "INTERRUPTED"
        elif self.state.status == SystemStatus.ERROR:
            result["error_message"] = self.state.error_message or "Battery task failed"
            result["status"] = (
                "FAILED" if result["error_message"] == self._battery_test_trial.get("budget_reason")
                else "ERROR"
            )
        elif all(s["status"] == "SUCCESS" for s in result["skills"].values()) and not self.brain.has_task():
            result["status"] = "SUCCESS"
            result["first_attempt_success"] = result["retry_count"] == 0
        else:
            result["status"] = "FAILED"
            result["error_message"] = "Task ended without all required server-confirmed skill successes"

    def _run_battery_test_trial(self, result, skill_names, previous_status=None):
        self._join_battery_test_worker()
        if not self.is_autotesting or not self.state.is_running or self.is_shutdown_requested:
            result["status"] = "INTERRUPTED"
            return
        if self.brain.has_task() or self.skill_executor.is_running():
            raise RuntimeError("Another task is active; battery test submission aborted")
        needs_setup = result["scene"] != "battery_full_task" or previous_status == "FAILED"
        if needs_setup:
            self._reset_system_state_only()
        else:
            # Keep the same Brain state as another manual command. Only detach
            # previous history so it cannot be mistaken for this trial's attempt.
            self.state.skill_history = []
            self.state.error_message = None
        self.battery_open_retry_count = 0
        self.battery_assemble_retry_count = 0
        self.battery_drop_retry_count = 0
        self.battery_pending_recovery = None
        # First full-task submission uses the current scene exactly like manual input.
        # Successful normal completion already prepares the next closed-box scene.
        if needs_setup:
            lid = 1.57 if skill_names[0] == "open_battery_box" else 0.0
            if not self._prepare_battery_phase_environment(lid, "battery test task setup"):
                raise RuntimeError("Failed to prepare battery task scene")
        if not self.is_autotesting or not self.state.is_running or self.is_shutdown_requested:
            result["status"] = "INTERRUPTED"
            return
        self._battery_test_trial = {"result": result, "skill_names": tuple(skill_names)}
        if not self.execute_task(result["instruction"]):
            raise RuntimeError(self.state.error_message or "Failed to submit battery task")
        self._wait_battery_test_task(result)

    def _run_battery_autotest(self, scene_name, num_tests):
        self.autotest_scene = scene_name
        self.autotest_total_count = num_tests
        self.autotest_current_index = 0
        self.autotest_results = []
        skill_names = BATTERY_TEST_SCENES[scene_name]
        started = time.time()
        previous_scene = self.current_test_scene
        self._battery_autotest_active = True
        previous_status = None
        self.console.log("system", f"[BatteryTest] 提交自然语言任务 {scene_name}，共 {num_tests} 轮")
        try:
            # Use ordinary reset events, without wrench presets or extra stepping.
            self.current_test_scene = None
            self.env_proxy.set_test_scene_mode("full_task")
            for index in range(num_tests):
                if not self.is_autotesting:
                    break
                self.autotest_current_index = index + 1
                result = {
                    "index": index + 1, "scene": scene_name,
                    "instruction": BATTERY_TEST_INSTRUCTIONS[scene_name],
                    "status": "UNKNOWN", "start_time": time.time(), "error_message": "",
                    "retry_count": 0, "first_attempt_success": False,
                    "skills": {name: {"status": "NOT_STARTED", "retry_count": 0,
                                      "failure_count": 0, "first_attempt_success": False,
                                      "attempts": []} for name in skill_names},
                }
                try:
                    self._run_battery_test_trial(result, skill_names, previous_status)
                except Exception as exc:
                    self._battery_test_abort(str(exc))
                    result.update(status="ERROR" if self.is_autotesting else "INTERRUPTED",
                                  error_message=str(exc))
                    for history in self.state.skill_history:
                        if "_battery_test_attempt" in history and "_battery_test_recorded" not in history:
                            self._battery_test_skill_result(
                                history, SkillStatus.FAILED if self.is_autotesting else SkillStatus.INTERRUPTED,
                                str(exc),
                            )
                    self.console.log("error", f"[BatteryTest] {exc}")
                finally:
                    self._battery_test_trial = None
                    result["end_time"] = time.time()
                    result["duration"] = result["end_time"] - result["start_time"]
                    self.autotest_results.append(result)
                    self._show_autotest_progress()
                previous_status = result["status"]
                if previous_status in ("ERROR", "INTERRUPTED"):
                    break
        finally:
            self._battery_test_trial = None
            self.battery_pending_recovery = None
            self.current_test_scene = previous_scene
            try:
                self.env_proxy.set_test_scene_mode(previous_scene or "full_task")
            finally:
                self._battery_autotest_active = False
                self._generate_autotest_report(started)
