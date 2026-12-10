"""Regression tests for manual drops at VLA worker action boundaries."""

from __future__ import annotations

from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import Mock

import torch

from robot_brain_system.core.skill_executor_client import SkillExecutorClient
from robot_brain_system.core.types import Action, SkillStatus


class ManualBatteryDropTests(unittest.TestCase):
    def make_executor(self, select_action):
        executor = object.__new__(SkillExecutorClient)
        executor.env_proxy = Mock()
        executor.env_proxy.get_current_observation.return_value = SimpleNamespace(data={})
        executor.env_proxy.step.return_value = (None, 0.0, False, False, {})
        executor.env_proxy.inject_battery_drop.return_value = {"success": True}
        executor.current_skill = Mock(select_action=select_action)
        executor.current_skill_name = "assemble_battery"
        executor.current_skill_params = {}
        executor.status = SkillStatus.RUNNING
        executor.status_info = ""
        executor.is_executing = True
        executor.execution_lock = threading.Lock()
        executor.execution_thread = None
        executor.enable_alice = False
        executor.preaction_skills = []
        executor.skill_step_interval = 0
        executor.is_recording = False
        executor._battery_drop_request = None
        executor.print = Mock()
        self.addCleanup(self.stop_worker, executor)
        return executor

    @staticmethod
    def chunk():
        return Action(data=torch.tensor([[[0.0], [1.0], [2.0]]]))

    def wait_for(self, predicate, message):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if predicate():
                return
            threading.Event().wait(0.001)
        self.fail(message)

    def start_worker(self, executor):
        executor.execution_thread = threading.Thread(
            target=executor._execution_loop, daemon=True
        )
        executor.execution_thread.start()

    @staticmethod
    def stop_worker(executor):
        executor.is_executing = False
        worker = executor.execution_thread
        if worker is not None:
            worker.join(timeout=3)

    def request_drop(self, executor):
        outcome = {}

        def request():
            try:
                outcome["result"] = executor.inject_battery_drop(
                    z_offset=0.12, downward_velocity=-0.5
                )
            except Exception as exc:
                outcome["error"] = exc

        caller = threading.Thread(target=request, daemon=True)
        caller.start()
        self.wait_for(
            lambda: executor._battery_drop_request is not None or not caller.is_alive(),
            "manual drop was not queued",
        )
        self.assertTrue(caller.is_alive(), outcome)
        return caller, outcome

    def finish_threads(self, executor, caller):
        caller.join(timeout=3)
        self.assertFalse(caller.is_alive(), "manual drop caller remained blocked")
        executor.execution_thread.join(timeout=3)
        self.assertFalse(executor.execution_thread.is_alive(), "VLA worker did not exit")

    def test_drop_queued_during_inference_discards_predicted_chunk(self):
        inference_started = threading.Event()
        release_inference = threading.Event()
        self.addCleanup(release_inference.set)

        def select_action(_obs):
            inference_started.set()
            self.assertTrue(release_inference.wait(timeout=5))
            return self.chunk()

        executor = self.make_executor(Mock(side_effect=select_action))
        self.start_worker(executor)
        self.assertTrue(inference_started.wait(timeout=3))
        caller, outcome = self.request_drop(executor)
        executor.env_proxy.inject_battery_drop.assert_not_called()
        release_inference.set()
        self.finish_threads(executor, caller)

        self.assertEqual(outcome, {"result": {"success": True}})
        executor.env_proxy.step.assert_not_called()
        executor.env_proxy.inject_battery_drop.assert_called_once_with(
            z_offset=0.12, downward_velocity=-0.5
        )
        self.assertEqual(executor.status, SkillStatus.FAILED)
        self.assertTrue(executor.status_info.startswith("battery_dropped_preserve_scene:"))
        executor.current_skill.cleanup.assert_called_once_with()

    def test_drop_waits_for_active_step_and_discards_remaining_actions(self):
        step_started = threading.Event()
        release_step = threading.Event()
        self.addCleanup(release_step.set)
        applied = []
        executor = self.make_executor(Mock(return_value=self.chunk()))

        def step(action):
            applied.append(action.data.item())
            step_started.set()
            self.assertTrue(release_step.wait(timeout=5))
            return None, 0.0, False, False, {}

        executor.env_proxy.step.side_effect = step
        executor.env_proxy.inject_battery_drop.side_effect = lambda **_kwargs: {
            "success": True, "steps_before_drop": list(applied)
        }
        self.start_worker(executor)
        self.assertTrue(step_started.wait(timeout=3))
        caller, outcome = self.request_drop(executor)
        executor.env_proxy.inject_battery_drop.assert_not_called()
        release_step.set()
        self.finish_threads(executor, caller)

        self.assertEqual(applied, [0.0])
        self.assertEqual(outcome["result"]["steps_before_drop"], [0.0])
        self.assertEqual(executor.status, SkillStatus.FAILED)
        self.assertTrue(executor.status_info.startswith("battery_dropped_preserve_scene:"))

    def test_rejected_drop_resumes_remaining_chunk(self):
        step_started = threading.Event()
        release_step = threading.Event()
        self.addCleanup(release_step.set)
        applied = []
        executor = self.make_executor(Mock(side_effect=[
            self.chunk(), Action(data=None, metadata={"info": "finished"})
        ]))

        def step(action):
            applied.append(action.data.item())
            if len(applied) == 1:
                step_started.set()
                self.assertTrue(release_step.wait(timeout=5))
            return None, 0.0, False, False, {}

        executor.env_proxy.step.side_effect = step
        executor.env_proxy.inject_battery_drop.side_effect = RuntimeError("not armed")
        self.start_worker(executor)
        self.assertTrue(step_started.wait(timeout=3))
        caller, outcome = self.request_drop(executor)
        release_step.set()
        self.finish_threads(executor, caller)

        self.assertIsInstance(outcome.get("error"), RuntimeError)
        self.assertIn("not armed", str(outcome["error"]))
        self.assertEqual(applied, [0.0, 1.0, 2.0])
        self.assertEqual(executor.status, SkillStatus.COMPLETED)
        executor.env_proxy.inject_battery_drop.assert_called_once()

    def test_pending_request_is_released_when_active_step_finishes_skill(self):
        step_started = threading.Event()
        release_step = threading.Event()
        self.addCleanup(release_step.set)
        executor = self.make_executor(Mock(return_value=self.chunk()))

        def step(_action):
            step_started.set()
            self.assertTrue(release_step.wait(timeout=5))
            return None, 0.0, False, False, {"skill_success": True}

        executor.env_proxy.step.side_effect = step
        self.start_worker(executor)
        self.assertTrue(step_started.wait(timeout=3))
        caller, outcome = self.request_drop(executor)
        release_step.set()
        self.finish_threads(executor, caller)

        self.assertIsInstance(outcome.get("error"), RuntimeError)
        executor.env_proxy.inject_battery_drop.assert_not_called()
        self.assertEqual(executor.status, SkillStatus.COMPLETED)

    def test_drop_requires_running_battery_skill(self):
        executor = self.make_executor(Mock())
        executor.status = SkillStatus.IDLE
        executor.is_executing = False
        with self.assertRaises(RuntimeError):
            executor.inject_battery_drop()
        executor.env_proxy.inject_battery_drop.assert_not_called()

    def test_natural_drop_discards_remaining_prediction_and_requests_no_new_one(self):
        prediction = Mock(return_value=self.chunk())
        executor = self.make_executor(prediction)
        executor.env_proxy.step.return_value = (
            None, 0.0, False, False,
            {"battery_dropped": True, "battery_drop_details": {"gripper_open": True}},
        )
        self.start_worker(executor)
        executor.execution_thread.join(timeout=3)
        self.assertFalse(executor.execution_thread.is_alive())
        self.assertEqual(executor.status, SkillStatus.FAILED)
        self.assertTrue(executor.status_info.startswith("battery_dropped_preserve_scene"))
        self.assertEqual(executor.env_proxy.step.call_count, 1)
        prediction.assert_called_once()
        executor.current_skill.cleanup.assert_called_once()

    def test_natural_drop_gripper_failure_never_resumes_prediction(self):
        executor = self.make_executor(Mock(return_value=self.chunk()))
        executor.env_proxy.step.return_value = (
            None, 0.0, False, False,
            {"battery_dropped": True, "battery_drop_details": {"gripper_open": False}},
        )
        self.start_worker(executor)
        executor.execution_thread.join(timeout=3)
        self.assertTrue(executor.status_info.startswith("battery_drop_gripper_open_failed"))
        self.assertEqual(executor.env_proxy.step.call_count, 1)

    def test_stop_during_inference_discards_the_returned_prediction(self):
        inference_started = threading.Event()
        release_inference = threading.Event()
        self.addCleanup(release_inference.set)

        def predict(_obs):
            inference_started.set()
            self.assertTrue(release_inference.wait(timeout=5))
            return self.chunk()

        executor = self.make_executor(Mock(side_effect=predict))
        self.start_worker(executor)
        self.assertTrue(inference_started.wait(timeout=3))
        executor.is_executing = False
        release_inference.set()
        executor.execution_thread.join(timeout=3)
        self.assertFalse(executor.execution_thread.is_alive())
        executor.env_proxy.step.assert_not_called()


if __name__ == "__main__":
    unittest.main()
