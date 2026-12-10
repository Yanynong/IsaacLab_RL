"""Exercise natural-language submission and the real main loop without Isaac/VLA."""

import json
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from robot_brain_system.core.battery_autotest import (
    BATTERY_TEST_INSTRUCTIONS, BATTERY_TEST_SCENES, battery_test_summary,
)
from robot_brain_system.core.brain import BrainState, QwenVLBrain
from robot_brain_system.core.system_autotest import AutotestMixin
from robot_brain_system.core.system import RobotBrainSystem
from robot_brain_system.core.skill_manager import get_skill_registry
from robot_brain_system.core.types import SkillPlan, SkillStatus, SystemState, SystemStatus

SUCCESS = SkillStatus.COMPLETED
FAILED = SkillStatus.FAILED
TIMEOUT = SkillStatus.TIMEOUT
DROP = (FAILED, "battery_dropped_preserve_scene: {}")


class FastQueue(Queue):
    def get(self, block=True, timeout=None):
        return super().get(block=block, timeout=min(timeout or 0.001, 0.001))


class PlannedBrain(QwenVLBrain):
    """Only replace model inference; retain Brain plan/state/status methods."""

    def __init__(self):
        self.print = Mock()
        self.monitor_memory = Mock()
        self.instructions = []
        self.plan_override = None
        self.should_monitor = Mock(return_value=False)
        self.reset()

    def reset(self):
        self.state = BrainState()

    def parse_task(self, instruction, image_data):
        self.instructions.append(instruction)
        return SimpleNamespace(description=instruction)

    def execute_task(self, task):
        self.state.current_task = task
        names = next(names for scene, names in BATTERY_TEST_SCENES.items()
                     if BATTERY_TEST_INSTRUCTIONS[scene] == task.description)
        self.state.current_plan = SkillPlan(
            "test", [{"method": name} for name in (self.plan_override or names)],
        )
        return self.state.current_plan


class Harness(RobotBrainSystem):
    def __init__(self, outcomes=None):
        self.config = {"task": {}, "test_scenes": {"scene_timeouts": {}}}
        self.basic_scene_timeout = 300
        self.visualize = False
        self.console = Mock(input_queue=FastQueue())
        self.env_proxy = Mock()
        self.env_proxy.get_latest_observation.return_value = SimpleNamespace(
            data={"policy": {"camera_side": torch.zeros((1, 2, 2, 3), dtype=torch.uint8)}},
        )
        self.env_proxy.wait_for_battery_stable.return_value = {"stable": True}
        self.env_proxy.get_and_clear_observation_buffer.return_value = []
        self.current_test_scene = None
        self.state = SystemState(is_running=True)
        self.is_shutdown_requested = False
        self.is_autotesting = True
        self.autotest_thread = None
        self.battery_pending_recovery = None
        self.brain = PlannedBrain()
        self.brain.set_skill_registry(get_skill_registry())
        self.outcomes = {name: iter(items) for name, items in (outcomes or {}).items()}
        self.executed = []
        self.operations = []
        self._prepare_battery_phase_environment = Mock(side_effect=self.prepare)
        self.env_proxy.reset_battery_box.side_effect = lambda: self.operations.append("reset_box") or True
        self._generate_autotest_report = Mock()
        self.skill_executor = SimpleNamespace(
            status=SkillStatus.IDLE, status_info="", execution_thread=None,
            current_skill_name=None, _reset_current_skill_state=Mock(),
            initialize_skill=Mock(side_effect=self.initialize_skill),
            is_running=lambda: self.skill_executor.status == SkillStatus.RUNNING,
            get_status=lambda: {"status": self.skill_executor.status.value,
                                "status_info": self.skill_executor.status_info},
            terminate_current_skill=Mock(side_effect=self.terminate_skill),
        )

    def prepare(self, joint, phase):
        self.operations.append(("prepare", joint, phase))
        return True

    def initialize_skill(self, name, **kwargs):
        self.executed.append(name)
        self.operations.append(name)
        outcome = next(self.outcomes.get(name, iter(())), SUCCESS)
        if callable(outcome):
            outcome = outcome(self)
        initialized = True
        info = ("recovered_home_and_opened_gripper" if name == "recover_battery_home"
                else "Succeeded by server success_item")
        if isinstance(outcome, dict):
            status = outcome["status"]
            initialized = outcome.get("initialized", True)
            info = outcome.get("info", "initialization failed")
        elif isinstance(outcome, tuple):
            status, info = outcome
        else:
            status = outcome
            if status != SUCCESS:
                info = "simulated " + status.value
        self.skill_executor.current_skill_name = name
        self.skill_executor.status = status
        self.skill_executor.status_info = info
        return initialized, {}

    def terminate_skill(self, skill_status=SkillStatus.INTERRUPTED, status_info=""):
        self.skill_executor.status = skill_status
        self.skill_executor.status_info = status_info


class BatteryAutotestTests(unittest.TestCase):
    def run_batch(self, system, scene, count=1):
        main = Thread(target=system._main_loop, daemon=True)
        batch = Thread(target=system._run_autotest, args=(scene, count), daemon=True)
        main.start()
        batch.start()
        try:
            batch.join(timeout=5)
            self.assertFalse(batch.is_alive(), "Autotest failed to finish through the normal main loop")
        finally:
            system.is_autotesting = False
            system.is_shutdown_requested = True
            system.state.is_running = False
            main.join(timeout=2)
            batch.join(timeout=1)
        self.assertFalse(system._battery_autotest_active)
        system._generate_autotest_report.assert_called_once()
        return system

    def run_scene(self, scene, outcomes=None, count=1):
        return self.run_batch(Harness(outcomes), scene, count)

    def target_calls(self, system):
        return [name for name in system.executed if name != "recover_battery_home"]

    def test_full_task_submits_exact_manual_instruction_on_every_round(self):
        system = Harness()
        system.brain.reset = Mock(wraps=system.brain.reset)
        self.run_batch(system, "battery_full_task", count=3)
        system.brain.reset.assert_not_called()
        self.assertEqual(system.brain.instructions, [BATTERY_TEST_INSTRUCTIONS["battery_full_task"]] * 3)
        self.assertEqual(system.executed, ["open_battery_box", "recover_battery_home", "assemble_battery"] * 3)
        self.assertEqual([r["status"] for r in system.autotest_results], ["SUCCESS"] * 3)
        self.assertEqual(battery_test_summary(system.autotest_results, BATTERY_TEST_SCENES["battery_full_task"])["first_attempt_success"], 3)
        # No auto-specific first-round reset or repeated pre-trial reset: only normal completion resets.
        self.assertEqual(system.operations[0], "open_battery_box")
        self.assertEqual(system._prepare_battery_phase_environment.call_count, 3)
        self.assertTrue(all(c.args == (1.57, "open_battery_box ready after success")
                            for c in system._prepare_battery_phase_environment.call_args_list))
        system.env_proxy.prepare_battery_test_scene.assert_not_called()
        system.env_proxy.release_battery_handle.assert_not_called()

    def test_independent_tests_use_natural_submission_and_count_first_success(self):
        for scene in ("open_battery_box", "assemble_battery"):
            with self.subTest(scene=scene):
                system = self.run_scene(scene, count=2)
                self.assertEqual(system.brain.instructions, [BATTERY_TEST_INSTRUCTIONS[scene]] * 2)
                self.assertEqual(self.target_calls(system), [scene] * 2)
                self.assertEqual(system.executed.count("recover_battery_home"),
                                 2 if scene == "open_battery_box" else 0)
                self.assertEqual(battery_test_summary(system.autotest_results, [scene])["first_attempt_success"], 2)
                setups = [c for c in system._prepare_battery_phase_environment.call_args_list
                          if c.args[1] == "battery test task setup"]
                self.assertEqual([c.args[0] for c in setups], [1.57 if scene == "open_battery_box" else 0.0] * 2)

    def test_third_retry_can_succeed(self):
        for scene in ("open_battery_box", "assemble_battery"):
            with self.subTest(scene=scene):
                system = self.run_scene(scene, {scene: [FAILED, TIMEOUT, FAILED, SUCCESS]})
                result = system.autotest_results[0]
                self.assertEqual(result["status"], "SUCCESS")
                self.assertEqual(result["retry_count"], 3)
                self.assertFalse(result["first_attempt_success"])
                self.assertEqual(len(result["skills"][scene]["attempts"]), 4)
                self.assertEqual(system.config["task"], {})

    def test_four_failures_end_trial_after_cleanup_without_fifth_attempt(self):
        for scene in ("open_battery_box", "assemble_battery"):
            with self.subTest(scene=scene):
                system = self.run_scene(scene, {scene: [FAILED] * 4})
                result = system.autotest_results[0]
                self.assertEqual(result["status"], "FAILED")
                self.assertEqual(result["retry_count"], 3)
                self.assertEqual(result["skills"][scene]["failure_count"], 4)
                self.assertEqual(self.target_calls(system), [scene] * 4)
                self.assertEqual(system.executed.count("recover_battery_home"), 4)
                self.assertEqual(system.env_proxy.reset_battery_box.call_count, 4 if scene == "open_battery_box" else 0)

    def test_full_task_budgets_are_independent(self):
        outcomes = [TIMEOUT, FAILED, TIMEOUT, SUCCESS]
        system = self.run_scene("battery_full_task", {name: outcomes for name in BATTERY_TEST_SCENES["battery_full_task"]})
        self.assertEqual(self.target_calls(system), ["open_battery_box"] * 4 + ["assemble_battery"] * 4)
        result = system.autotest_results[0]
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["retry_count"], 6)
        for skill in result["skills"].values():
            self.assertEqual(skill["retry_count"], 3)
            self.assertEqual(skill["failure_count"], 3)

    def test_failed_open_never_starts_grasp(self):
        system = self.run_scene("battery_full_task", {"open_battery_box": [TIMEOUT] * 4})
        result = system.autotest_results[0]
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["skills"]["assemble_battery"]["status"], "NOT_STARTED")
        self.assertNotIn("assemble_battery", system.executed)

    def test_failed_grasp_never_repeats_successful_open(self):
        system = self.run_scene("battery_full_task", {"assemble_battery": [FAILED] * 4})
        self.assertEqual(self.target_calls(system), ["open_battery_box"] + ["assemble_battery"] * 4)
        self.assertEqual(system.autotest_results[0]["status"], "FAILED")
        system.env_proxy.reset_battery_box.assert_not_called()
        system._prepare_battery_phase_environment.assert_not_called()

    def test_wall_timeout_is_terminated_counted_and_retried_by_main_loop(self):
        system = Harness({"open_battery_box": [SkillStatus.RUNNING, SUCCESS]})
        system.config["test_scenes"]["scene_timeouts"]["open_battery_box"] = 0
        self.run_batch(system, "open_battery_box")
        self.assertEqual(system.autotest_results[0]["status"], "SUCCESS")
        system.skill_executor.terminate_current_skill.assert_called_once_with(TIMEOUT, "Battery autotest attempt timeout")
        summary = battery_test_summary(system.autotest_results, ["open_battery_box"])
        self.assertEqual(summary["skills"]["open_battery_box"]["timeout_count"], 1)
        self.assertEqual(summary["retry_count"], 1)

    def test_timeout_record_survives_executor_cleanup_status_change(self):
        system = Harness({"open_battery_box": [SkillStatus.RUNNING, SUCCESS]})
        system.config["test_scenes"]["scene_timeouts"]["open_battery_box"] = 0
        system.skill_executor.terminate_current_skill.side_effect = lambda *args: system.terminate_skill(FAILED, "worker cleanup")
        self.run_batch(system, "open_battery_box")
        attempt = system.autotest_results[0]["skills"]["open_battery_box"]["attempts"][0]
        self.assertEqual(attempt["status"], "TIMEOUT")

    def test_open_retry_uses_shared_recovery_then_only_box_reset(self):
        system = self.run_scene("battery_full_task", {"open_battery_box": [FAILED, SUCCESS]})
        self.assertEqual(system.operations[:4], ["open_battery_box", "recover_battery_home", "reset_box", "open_battery_box"])
        system.env_proxy.release_battery_handle.assert_not_called()
        system.env_proxy.prepare_battery_test_scene.assert_not_called()

    def test_grasp_timeout_preserves_open_box_and_battery(self):
        system = self.run_scene("battery_full_task", {"assemble_battery": [TIMEOUT, SUCCESS]})
        self.assertEqual(system.executed, ["open_battery_box", "recover_battery_home", "assemble_battery", "recover_battery_home", "assemble_battery"])
        system.env_proxy.reset_battery_box.assert_not_called()
        self.assertEqual(system._prepare_battery_phase_environment.call_count, 1)  # completion only

    def test_drop_and_timeout_share_grasp_retry_budget(self):
        system = self.run_scene("assemble_battery", {"assemble_battery": [DROP, TIMEOUT, DROP, DROP]})
        result = system.autotest_results[0]
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["retry_count"], 3)
        self.assertEqual(system.executed.count("recover_battery_home"), 1)
        self.assertEqual(system.env_proxy.wait_for_battery_stable.call_count, 2)
        system.env_proxy.reset_battery_box.assert_not_called()

    def test_recovery_error_aborts_batch_without_grasp(self):
        for outcome in (FAILED, TIMEOUT, SkillStatus.IDLE, SkillStatus.INTERRUPTED):
            with self.subTest(outcome=outcome):
                system = self.run_scene("battery_full_task", {"recover_battery_home": [outcome]}, count=2)
                self.assertEqual(system.executed, ["open_battery_box", "recover_battery_home"])
                self.assertEqual(len(system.autotest_results), 1)
                self.assertEqual(system.autotest_results[0]["status"], "ERROR")

    def test_drop_release_failure_is_error_not_another_retry(self):
        system = self.run_scene("assemble_battery", {"assemble_battery": [(FAILED, "battery_drop_gripper_open_failed: timeout")]})
        self.assertEqual(system.autotest_results[0]["status"], "ERROR")
        self.assertEqual(system.autotest_results[0]["retry_count"], 0)
        self.assertEqual(system.executed, ["assemble_battery"])

    def test_unconfirmed_completion_and_idle_are_failures(self):
        for outcome in ((SUCCESS, "Brain thinks success"), SkillStatus.IDLE):
            with self.subTest(outcome=outcome):
                system = self.run_scene("open_battery_box", {"open_battery_box": [outcome] * 4})
                self.assertEqual(system.autotest_results[0]["status"], "FAILED")
                self.assertEqual(system.autotest_results[0]["skills"]["open_battery_box"]["failure_count"], 4)

    def test_early_idle_without_required_skill_success_is_not_success(self):
        def ended(system):
            system.interrupt_task("Unexpected task termination")
            return SkillStatus.IDLE
        system = self.run_scene("battery_full_task", {"open_battery_box": [ended]})
        self.assertEqual(system.autotest_results[0]["status"], "FAILED")
        self.assertFalse(system.autotest_results[0]["first_attempt_success"])

    def test_wrong_plan_is_rejected_before_any_action(self):
        system = Harness()
        system.brain.plan_override = ("assemble_battery", "open_battery_box")
        self.run_batch(system, "battery_full_task")
        self.assertEqual(system.executed, [])
        self.assertEqual(system.autotest_results[0]["status"], "ERROR")
        self.assertIn("expected plan", system.autotest_results[0]["error_message"])

    def test_initialization_failure_consumes_same_budget(self):
        system = self.run_scene("open_battery_box", {"open_battery_box": [{"status": FAILED, "initialized": False}] * 4})
        self.assertEqual(system.autotest_results[0]["status"], "FAILED")
        self.assertEqual(system.autotest_results[0]["retry_count"], 3)
        self.assertEqual(self.target_calls(system), ["open_battery_box"] * 4)

    def test_user_stop_never_retries_or_submits_next_round(self):
        def stopped(system):
            system._handle_user_input("/stop_autotest")
            return FAILED
        system = self.run_scene("battery_full_task", {"open_battery_box": [stopped]}, count=10)
        self.assertEqual(system.executed, ["open_battery_box"])
        self.assertEqual(len(system.autotest_results), 1)
        self.assertEqual(system.autotest_results[0]["status"], "INTERRUPTED")
        self.assertEqual(system.autotest_results[0]["retry_count"], 0)

    def test_failed_round_is_followed_by_normal_reset_and_new_submission(self):
        system = self.run_scene("battery_full_task", {"open_battery_box": [FAILED] * 4 + [SUCCESS]}, count=2)
        self.assertEqual([r["status"] for r in system.autotest_results], ["FAILED", "SUCCESS"])
        self.assertEqual(len(system.brain.instructions), 2)
        self.assertEqual(system._prepare_battery_phase_environment.call_args_list[0].args,
                         (1.57, "battery test task setup"))

    def test_preparation_error_stops_before_submission(self):
        system = Harness()
        system._prepare_battery_phase_environment.return_value = False
        system._prepare_battery_phase_environment.side_effect = None
        self.run_batch(system, "assemble_battery", count=2)
        self.assertEqual(system.brain.instructions, [])
        self.assertEqual(system.autotest_results[0]["status"], "ERROR")

    def test_previous_worker_prevents_scene_mutation_and_submission(self):
        system = Harness()
        worker = Mock()
        worker.is_alive.return_value = True
        system.skill_executor.execution_thread = worker
        self.run_batch(system, "assemble_battery", count=2)
        self.assertEqual(system.executed, [])
        self.assertEqual(system.autotest_results[0]["status"], "ERROR")
        self.assertEqual(system.state.status, SystemStatus.ERROR)
        system._prepare_battery_phase_environment.assert_not_called()

    def test_terminal_worker_stuck_in_cleanup_aborts_without_retry(self):
        def stuck(system):
            worker = Mock()
            worker.is_alive.return_value = True
            system.skill_executor.execution_thread = worker
            system.state.skill_history[-1]["_battery_test_started"] -= 400
            return FAILED
        system = self.run_scene("battery_full_task", {"open_battery_box": [stuck]}, count=2)
        self.assertEqual(system.executed, ["open_battery_box"])
        self.assertEqual(system.autotest_results[0]["status"], "ERROR")
        system._prepare_battery_phase_environment.assert_not_called()

    def test_shutdown_interrupts_batch_without_resetting_or_submitting_again(self):
        def shutdown(system):
            system.state.is_running = False
            return SkillStatus.RUNNING
        system = self.run_scene("battery_full_task", {"open_battery_box": [shutdown]}, count=2)
        self.assertEqual(system.executed, ["open_battery_box"])
        self.assertEqual(len(system.autotest_results), 1)
        self.assertEqual(system.autotest_results[0]["status"], "INTERRUPTED")
        skill = system.autotest_results[0]["skills"]["open_battery_box"]
        self.assertEqual(skill["failure_count"], 0)
        self.assertEqual(skill["attempts"][0]["status"], "INTERRUPTED")

    def test_regular_manual_task_keeps_its_existing_unlimited_retry_configuration(self):
        system = Harness({"open_battery_box": [FAILED] * 4 + [SUCCESS]})
        system.is_autotesting = False
        system._reset_system_state_only()
        system.battery_open_retry_count = system.battery_assemble_retry_count = system.battery_drop_retry_count = 0
        self.assertTrue(system.execute_task(BATTERY_TEST_INSTRUCTIONS["battery_full_task"]))
        main = Thread(target=system._main_loop, daemon=True)
        main.start()
        try:
            deadline = time.monotonic() + 3
            while system.state.status == SystemStatus.EXECUTING and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(system.state.status, SystemStatus.IDLE)
            self.assertEqual(system.executed.count("open_battery_box"), 5)
            self.assertFalse(any("_battery_test_attempt" in s for s in system.state.skill_history))
        finally:
            system.is_shutdown_requested = True
            main.join(timeout=2)

    def test_json_report_counts_only_started_retries(self):
        system = self.run_scene("battery_full_task", {"assemble_battery": [TIMEOUT, SUCCESS, SUCCESS]}, count=2)
        with TemporaryDirectory() as folder:
            system.log_path = folder
            AutotestMixin._generate_autotest_report(system, 0)
            report = json.loads(next(Path(folder).glob("autotest_*.json")).read_text())
        self.assertEqual(report["total"], 2)
        self.assertEqual(report["requested_total"], 2)
        self.assertEqual(report["success"], 2)
        self.assertEqual(report["first_attempt_success"], 1)
        self.assertEqual(report["retry_count"], 1)
        self.assertEqual(report["skills"]["open_battery_box"]["retry_count"], 0)
        self.assertEqual(report["skills"]["assemble_battery"]["retry_count"], 1)
        self.assertEqual(report["skills"]["assemble_battery"]["timeout_count"], 1)

    def test_commands_accept_battery_scenes_and_do_not_overlap_batches(self):
        for name in BATTERY_TEST_SCENES:
            with self.subTest(scene=name):
                system = Harness()
                system.is_autotesting = False
                with patch("robot_brain_system.core.system_autotest.threading.Thread") as thread:
                    system._handle_autotest_command([name, "2"])
                thread.return_value.start.assert_called_once()
        system = Harness()
        system.is_autotesting = False
        system.autotest_thread = Mock()
        system.autotest_thread.is_alive.return_value = True
        with patch("robot_brain_system.core.system_autotest.threading.Thread") as thread:
            system._handle_autotest_command(["battery_full_task", "2"])
        thread.assert_not_called()


if __name__ == "__main__":
    unittest.main()
