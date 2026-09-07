"""Tests for battery-drop detection and in-place retry behavior."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from robot_brain_system.core.system import RobotBrainSystem, SystemStatus
from robot_brain_system.core.types import SkillStatus
from robot_brain_system.launcher.isaac_lab_server_shm import BatteryDropDetector


class BatteryDropDetectorTests(unittest.TestCase):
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


class BatteryDropRetryTests(unittest.TestCase):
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
