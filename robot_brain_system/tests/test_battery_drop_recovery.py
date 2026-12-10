"""Tests for battery-drop detection and in-place retry behavior."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from robot_brain_system.core.system import RobotBrainSystem, SystemStatus
from robot_brain_system.core.types import SkillStatus
from robot_brain_system.launcher.isaac_lab_server_shm import BatteryDropDetector


class BatteryDropDetectorTests(unittest.TestCase):
    def test_relaxed_defaults_confirm_drop_on_first_matching_measurement(self):
        detector = BatteryDropDetector()
        detector.reset(1.0)
        self.assertFalse(detector.update(
            distance_to_gripper=0.05, height=1.06, gripper_closed=True,
        ))
        self.assertTrue(detector.armed)
        self.assertTrue(detector.update(
            distance_to_gripper=0.08, height=1.029, gripper_closed=False,
        ))
        self.assertTrue(detector.drop_reported)

    def test_relaxed_defaults_still_require_both_distance_and_height(self):
        detector = BatteryDropDetector()
        detector.reset(1.0)
        detector.update(distance_to_gripper=0.05, height=1.10, gripper_closed=True)
        self.assertFalse(detector.update(
            distance_to_gripper=0.079, height=1.06, gripper_closed=False,
        ))
        self.assertFalse(detector.update(
            distance_to_gripper=0.10, height=1.08, gripper_closed=False,
        ))
        self.assertTrue(detector.update(
            distance_to_gripper=0.10, height=1.06, gripper_closed=False,
        ))

    def make_detector(self) -> BatteryDropDetector:
        detector = BatteryDropDetector(
            grasp_distance_threshold=0.20,
            release_distance_threshold=0.24,
            lift_height_threshold=0.04,
            fall_distance_threshold=0.05,
            consecutive_steps=2,
        )
        detector.reset(1.0)
        return detector

    def test_requires_grasp_and_lift_before_natural_drop(self):
        detector = self.make_detector()

        self.assertFalse(
            detector.update(
                distance_to_gripper=0.30,
                height=0.90,
                gripper_closed=False,
            )
        )
        self.assertFalse(detector.armed)

        self.assertFalse(
            detector.update(
                distance_to_gripper=0.12,
                height=1.01,
                gripper_closed=True,
            )
        )
        self.assertFalse(
            detector.update(
                distance_to_gripper=0.12,
                height=1.07,
                gripper_closed=True,
            )
        )
        self.assertTrue(detector.armed)

        self.assertFalse(
            detector.update(
                distance_to_gripper=0.30,
                height=1.00,
                gripper_closed=False,
            )
        )
        self.assertTrue(
            detector.update(
                distance_to_gripper=0.31,
                height=0.99,
                gripper_closed=False,
            )
        )

    def test_successful_placement_is_not_a_drop(self):
        detector = self.make_detector()
        detector.update(
            distance_to_gripper=0.10,
            height=1.08,
            gripper_closed=True,
        )

        self.assertFalse(
            detector.update(
                distance_to_gripper=0.30,
                height=1.00,
                gripper_closed=False,
                placement_success=True,
            )
        )
        self.assertFalse(detector.active)

    def test_manual_drop_is_reported_on_next_step(self):
        detector = self.make_detector()
        self.assertFalse(detector.request_forced_drop())
        detector.update(
            distance_to_gripper=0.10,
            height=1.08,
            gripper_closed=True,
        )
        self.assertTrue(detector.armed)
        self.assertTrue(detector.request_forced_drop())
        self.assertTrue(
            detector.update(
                distance_to_gripper=0.10,
                height=1.0,
                gripper_closed=True,
            )
        )
        self.assertFalse(detector.active)

    def test_normal_release_does_not_drop_while_fingers_are_still_closing(self):
        detector = self.make_detector()
        detector.reset(2.73)
        detector.update(distance_to_gripper=0.10, height=2.871777296, gripper_closed=True)
        for _ in range(3):
            self.assertFalse(detector.update(
                distance_to_gripper=0.243255153, height=2.791472673, gripper_closed=True,
                gripper_open_commanded=True,
            ))
        self.assertTrue(detector.release_started)
        self.assertEqual(detector.drop_suppression_reason, "intentional_release")
        self.assertFalse(detector.drop_reported)
        self.assertTrue(detector.active)  # Still waiting for the actual success predicate.
        self.assertFalse(detector.request_forced_drop())

    def test_release_stays_latched_during_close_command_on_retreat(self):
        detector = self.make_detector()
        detector.update(distance_to_gripper=0.10, height=1.10, gripper_closed=True)
        detector.update(distance_to_gripper=0.10, height=1.01, gripper_closed=True,
                        gripper_open_commanded=True)
        for _ in range(3):
            self.assertFalse(detector.update(distance_to_gripper=0.30, height=1.00,
                                             gripper_closed=True, gripper_open_commanded=False))
        # A close command near the placed battery is not by itself a new lift.
        detector.update(distance_to_gripper=0.10, height=1.01, gripper_closed=True)
        self.assertTrue(detector.release_started)

    def test_lowering_in_placement_region_waits_for_success(self):
        detector = self.make_detector()
        detector.update(distance_to_gripper=0.10, height=1.10, gripper_closed=True)
        for _ in range(3):
            self.assertFalse(detector.update(distance_to_gripper=0.30, height=1.00,
                                             gripper_closed=True, placement_region_reached=True))
        self.assertEqual(detector.drop_steps, 0)
        self.assertEqual(detector.drop_suppression_reason, "placement_region")
        self.assertTrue(detector.active)
        self.assertFalse(detector.update(distance_to_gripper=0.30, height=1.00,
                                         gripper_closed=True, placement_success=True))
        self.assertFalse(detector.active)

    def test_true_slip_outside_region_still_triggers(self):
        detector = self.make_detector()
        detector.update(distance_to_gripper=0.10, height=1.10, gripper_closed=True)
        detector.update(distance_to_gripper=0.30, height=1.00, gripper_closed=True,
                        placement_region_reached=True)
        self.assertFalse(detector.update(distance_to_gripper=0.30, height=0.99,
                                         gripper_closed=True, gripper_open_commanded=False))
        self.assertTrue(detector.update(distance_to_gripper=0.31, height=0.98,
                                        gripper_closed=True, gripper_open_commanded=False))

    def test_new_grasp_and_lift_rearms_after_intentional_release(self):
        detector = self.make_detector()
        detector.update(distance_to_gripper=0.10, height=1.10, gripper_closed=True)
        detector.update(distance_to_gripper=0.10, height=1.00, gripper_closed=False,
                        gripper_open_commanded=True)
        detector.update(distance_to_gripper=0.10, height=1.05, gripper_closed=True)
        self.assertFalse(detector.release_started)
        self.assertTrue(detector.armed)
        self.assertFalse(detector.update(distance_to_gripper=0.30, height=0.99, gripper_closed=True))
        self.assertTrue(detector.update(distance_to_gripper=0.30, height=0.99, gripper_closed=True))

    def test_forced_drop_keeps_priority_over_placement_guards(self):
        detector = self.make_detector()
        detector.update(distance_to_gripper=0.10, height=1.10, gripper_closed=True)
        self.assertTrue(detector.request_forced_drop())
        self.assertTrue(detector.update(distance_to_gripper=0.10, height=1.10,
                                        gripper_closed=True, gripper_open_commanded=True,
                                        placement_region_reached=True))

    def test_reset_discards_release_and_placement_phase(self):
        detector = self.make_detector()
        detector.update(distance_to_gripper=0.10, height=1.10, gripper_closed=True)
        detector.update(distance_to_gripper=0.30, height=1.00, gripper_closed=True,
                        gripper_open_commanded=True)
        detector.reset(2.0)
        self.assertFalse(detector.release_started)
        self.assertIsNone(detector.release_height)
        self.assertIsNone(detector.drop_suppression_reason)
        self.assertFalse(detector.armed)


class BatteryDropRetryTests(unittest.TestCase):
    def make_retry_system(self):
        system = object.__new__(RobotBrainSystem)
        system.config = {"task": {"battery_open_retry": True}}
        system.battery_open_retry_count = 0
        system.battery_assemble_retry_count = 0
        system.battery_drop_retry_count = 0
        system._handle_battery_recovery_result = Mock(return_value=False)
        system._start_battery_recovery = Mock(return_value=True)
        system.console = Mock()
        system.brain = Mock()
        system.env_proxy = Mock()
        system.reset_simulation = Mock()
        system.state = SimpleNamespace(status=SystemStatus.EXECUTING, error_message=None)
        return system

    def test_normal_grasp_timeout_only_recovers_arm_and_preserves_scene(self):
        system = self.make_retry_system()
        handled = system._handle_battery_flow_result(
            {"name": "assemble_battery", "index": 1},
            SkillStatus.TIMEOUT, "timeout", "max_requests_reached",
        )
        self.assertTrue(handled)
        system._start_battery_recovery.assert_called_once_with(
            "assemble_battery", 0.0, "assemble_battery retry",
            reset_environment_after_recovery=False,
            reset_box_after_recovery=False, required=True,
        )
        system.reset_simulation.assert_not_called()

    def test_normal_open_failure_and_timeout_recover_then_reset_only_box(self):
        for status in (SkillStatus.FAILED, SkillStatus.TIMEOUT):
            with self.subTest(status=status):
                system = self.make_retry_system()
                system._handle_battery_flow_result(
                    {"name": "open_battery_box", "index": 0}, status, status.value, "failed",
                )
                system._start_battery_recovery.assert_called_once_with(
                    "open_battery_box", 1.57, "open_battery_box retry",
                    reset_environment_after_recovery=False,
                    reset_box_after_recovery=True, required=True,
                )
                system.reset_simulation.assert_not_called()

    def test_retry_limit_still_recovers_then_stops_without_another_attempt(self):
        system = self.make_retry_system()
        system.config["task"]["battery_assemble_max_retries"] = 1
        system._handle_battery_flow_result(
            {"name": "assemble_battery", "index": 1}, SkillStatus.TIMEOUT, "timeout", "timeout",
        )
        system._start_battery_recovery.assert_called_once_with(
            "assemble_battery", 0.0, "assemble_battery retry",
            reset_environment_after_recovery=False, reset_box_after_recovery=False,
            failure_after_recovery="assemble_battery max retries reached", required=True,
        )

    def test_recovery_completion_at_retry_limit_finishes_task(self):
        system = self.make_retry_system()
        system.battery_pending_recovery = {
            "reset_environment": False, "reset_box": True,
            "failure_after_recovery": "open_battery_box max retries reached",
        }
        system.skill_executor = SimpleNamespace(_reset_current_skill_state=Mock())
        # Invoke the real method; the fixture normally mocks it for flow tests.
        RobotBrainSystem._handle_battery_recovery_result(
            system, {"name": "recover_battery_home"}, SkillStatus.COMPLETED, "completed", "",
        )
        system.env_proxy.reset_battery_box.assert_called_once()
        system.reset_simulation.assert_not_called()
        self.assertEqual(system.state.status, SystemStatus.ERROR)
        system.brain.interrupt_task.assert_called_once_with("open_battery_box max retries reached")

    def test_box_retry_helper_never_resets_whole_scene(self):
        system = self.make_retry_system()
        self.assertTrue(system._reset_battery_box_for_retry())
        self.assertEqual(system.env_proxy.method_calls, [
            call.reset_battery_box(), call.reset_action_manager_state(),
            call.clear_observation_buffer(),
        ])
        system.reset_simulation.assert_not_called()

    def test_failed_gripper_open_aborts_instead_of_replanning_grasp(self):
        system = self.make_retry_system()
        self.assertTrue(system._handle_battery_flow_result(
            {"name": "assemble_battery", "index": 1},
            SkillStatus.FAILED, "failed", "battery_drop_gripper_open_failed: timeout",
        ))
        self.assertEqual(system.state.status, SystemStatus.ERROR)
        system._start_battery_recovery.assert_not_called()

    def test_lifecycle_waits_for_old_battery_worker_before_starting_recovery(self):
        system = self.make_retry_system()
        system.state.skill_history = [{"name": "assemble_battery", "index": 1}]
        system.skill_executor = SimpleNamespace(execution_thread=Mock())
        system.skill_executor.execution_thread.is_alive.return_value = True
        system._manage_skill_lifecycle(SkillStatus.FAILED)
        system._start_battery_recovery.assert_not_called()
        self.assertNotIn("result", system.state.skill_history[0])

    def test_retry_preserves_robot_battery_and_environment(self):
        system = object.__new__(RobotBrainSystem)
        system.config = {
            "task": {
                "battery_open_retry": False,
                "battery_drop_max_retries": 0,
            }
        }
        system.battery_drop_retry_count = 0
        system.battery_open_retry_count = 0
        system.battery_assemble_retry_count = 0
        system.battery_pending_recovery = None
        system._handle_battery_recovery_result = Mock(return_value=False)
        system._start_battery_recovery = Mock()
        system.reset_simulation = Mock()
        system.brain = Mock()
        system.console = Mock()
        system.env_proxy = Mock()
        system.env_proxy.reset_action_manager_state.return_value = True
        system.env_proxy.wait_for_battery_stable.return_value = {
            "success": True,
            "stable": True,
            "battery_position": [[1.0, 2.0, 3.0]],
            "robot_joint_drift": 0.0,
        }
        system.skill_executor = SimpleNamespace(
            status=SkillStatus.FAILED,
            status_info="battery_dropped_preserve_scene: {}",
            _reset_current_skill_state=Mock(),
        )
        system.state = SimpleNamespace(
            status=SystemStatus.EXECUTING,
            error_message=None,
        )
        last_skill = {"name": "assemble_battery", "index": 2}

        handled = RobotBrainSystem._handle_battery_flow_result(
            system,
            last_skill,
            SkillStatus.FAILED,
            SkillStatus.FAILED.value,
            "battery_dropped_preserve_scene: {'battery_height': 0.42}",
        )

        self.assertTrue(handled)
        self.assertEqual(system.battery_drop_retry_count, 1)
        self.assertEqual(system.state.status, SystemStatus.EXECUTING)
        system.brain.mark_skill_status.assert_called_once_with(
            2, SkillStatus.FAILED
        )
        self.assertEqual(
            system.env_proxy.method_calls,
            [
                call.reset_action_manager_state(),
                call.wait_for_battery_stable(),
                call.clear_observation_buffer(),
            ],
        )
        system.skill_executor._reset_current_skill_state.assert_called_once_with()
        system._start_battery_recovery.assert_not_called()
        system.reset_simulation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
