"""Physical release tests without starting Isaac Sim."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from robot_brain_system.launcher.isaac_lab_server_shm import (
    open_battery_gripper,
    release_gripper_and_drop_battery,
)


class FakeRobot:
    def __init__(self):
        # Arm, main driver, inner finger, passive joint.
        self.data = SimpleNamespace(
            joint_pos=torch.tensor([[1.25, 0.7, -0.785, 0.3]]),
            joint_pos_target=torch.tensor([[2.5, 0.7, -0.785, 0.8]]),
        )
        self.position_targets = []
        self.velocity_targets = []

    def find_joints(self, _pattern):
        return [1], ["finger_joint_1"]

    def set_joint_position_target(self, target, joint_ids=None):
        if joint_ids is None:
            self.data.joint_pos_target = target.clone()
            self.position_targets.append(target.clone())
        else:
            self.data.joint_pos_target[:, joint_ids] = target

    def set_joint_velocity_target(self, target):
        self.velocity_targets.append(target.clone())


class FakeBattery:
    def __init__(self):
        self.data = SimpleNamespace(
            root_pos_w=torch.tensor([[0.4, -0.2, 1.2]]),
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        )
        self.pose = None
        self.velocity = None

    def write_root_pose_to_sim(self, pose, env_ids):
        self.pose = pose.clone()
        self.env_ids = env_ids.clone()
        self.data.root_pos_w = pose[:, :3].clone()

    def write_root_velocity_to_sim(self, velocity, env_ids):
        self.velocity = velocity.clone()


class FakeGripperAction:
    action_dim = 1

    def __init__(self, robot):
        self.robot = robot
        self.action = None

    def process_actions(self, action):
        self.action = action.clone()

    def apply_actions(self):
        self.robot.set_joint_position_target(
            torch.tensor([[0.0, -0.785]]), joint_ids=[1, 2]
        )


class FakeScene(dict):
    def write_data_to_sim(self):
        pass

    def update(self, dt):
        pass


class FakeSim:
    def __init__(self, robot, *, converges=True, fail=False):
        self.robot = robot
        self.converges = converges
        self.fail = fail
        self.steps = 0

    def has_gui(self):
        return False

    def has_rtx_sensors(self):
        return False

    def forward(self):
        pass

    def step(self, render):
        self.steps += 1
        if self.fail:
            raise RuntimeError("physics interrupted")
        if self.converges:
            self.robot.data.joint_pos = self.robot.data.joint_pos_target.clone()


class BatteryDropReleaseTests(unittest.TestCase):
    def make_env(self, *, converges=True, fail=False):
        robot = FakeRobot()
        battery = FakeBattery()
        gripper = FakeGripperAction(robot)
        env = SimpleNamespace(
            scene=FakeScene(robot=robot, battery=battery),
            action_manager=SimpleNamespace(get_term=lambda _name: gripper),
            num_envs=1,
            device="cpu",
            cfg=SimpleNamespace(decimation=2, sim=SimpleNamespace(render_interval=2)),
            physics_dt=0.005,
            _sim_step_counter=0,
            sim=FakeSim(robot, converges=converges, fail=fail),
        )
        return env, robot, battery, gripper

    def test_open_completes_at_fixed_arm_pose_and_original_drop_parameters(self):
        env, robot, battery, gripper = self.make_env()
        result = release_gripper_and_drop_battery(
            env, z_offset=0.12, downward_velocity=-0.5
        )

        self.assertTrue(result["success"])
        self.assertTrue(result["battery_dropped"])
        self.assertTrue(result["gripper_open"])
        self.assertEqual(result["gripper_control_steps"], 24)
        self.assertEqual(result["gripper_stable_steps"], 5)
        self.assertEqual(env.sim.steps, 48)
        torch.testing.assert_close(gripper.action, torch.ones(1, 1))
        torch.testing.assert_close(
            battery.pose, torch.tensor([[0.4, -0.2, 1.08, 1.0, 0.0, 0.0, 0.0]])
        )
        torch.testing.assert_close(
            battery.velocity, torch.tensor([[0.0, 0.0, -0.5, 0.0, 0.0, 0.0]])
        )
        for target in robot.position_targets:
            self.assertEqual(target[0, 0].item(), 1.25)
            self.assertAlmostEqual(target[0, 3].item(), 0.3)
        for target in robot.velocity_targets:
            torch.testing.assert_close(target, torch.zeros_like(target))
        torch.testing.assert_close(
            robot.data.joint_pos, torch.tensor([[1.25, 0.0, -0.785, 0.3]])
        )

    def test_open_timeout_preserves_accepted_drop_and_is_bounded(self):
        env, _, _, _ = self.make_env(converges=False)
        result = release_gripper_and_drop_battery(
            env, z_offset=0.12, downward_velocity=-0.5
        )

        self.assertTrue(result["success"])
        self.assertTrue(result["battery_dropped"])
        self.assertFalse(result["gripper_open"])
        self.assertEqual(result["gripper_control_steps"], 60)
        self.assertEqual(env.sim.steps, 120)
        self.assertIn("60 control steps", result["gripper_open_error"])

    def test_partial_failure_never_rejects_an_already_changed_scene(self):
        env, _, _, _ = self.make_env(fail=True)
        result = release_gripper_and_drop_battery(
            env, z_offset=0.12, downward_velocity=-0.5
        )

        self.assertTrue(result["success"])
        self.assertTrue(result["release_started"])
        self.assertTrue(result["battery_dropped"])
        self.assertFalse(result["gripper_open"])
        self.assertEqual(result["gripper_open_error"], "physics interrupted")

    def test_invalid_gripper_is_rejected_before_scene_mutation(self):
        env, robot, battery, gripper = self.make_env()
        robot.find_joints = lambda _pattern: ([], [])
        with self.assertRaisesRegex(RuntimeError, "No finger_joint"):
            release_gripper_and_drop_battery(
                env, z_offset=0.12, downward_velocity=-0.5
            )
        self.assertIsNone(gripper.action)
        self.assertIsNone(battery.pose)
        self.assertEqual(robot.position_targets, [])

    def test_natural_drop_opens_gripper_without_writing_battery(self):
        env, robot, battery, _ = self.make_env()
        initial_battery_pos = battery.data.root_pos_w.clone()
        result = open_battery_gripper(env)
        self.assertTrue(result["gripper_open"])
        self.assertFalse(result["battery_dropped"])
        self.assertIsNone(battery.pose)
        self.assertIsNone(battery.velocity)
        torch.testing.assert_close(battery.data.root_pos_w, initial_battery_pos)
        for target in robot.position_targets:
            self.assertEqual(target[0, 0].item(), 1.25)
        self.assertEqual(robot.data.joint_pos[0, 1].item(), 0.0)

    def test_handle_release_requires_open_drivers_and_cleared_filtered_contacts(self):
        env, robot, battery, _ = self.make_env()
        env.scene["contact_sensor"] = SimpleNamespace(update=Mock(), data=SimpleNamespace(
            force_matrix_w=torch.zeros(1, 1, 2, 3),
        ))
        result = release_gripper_and_drop_battery(
            env, z_offset=0.0, downward_velocity=0.0,
            inject_drop=False, require_handle_release=True,
        )
        self.assertTrue(result["gripper_open"])
        self.assertTrue(result["handle_released"])
        self.assertEqual(result["handle_release_stable_steps"], 5)
        self.assertEqual(env.scene["contact_sensor"].update.call_count, 24)
        env.scene["contact_sensor"].update.assert_called_with(0.0, force_recompute=True)
        self.assertIsNone(battery.pose)
        self.assertIsNone(battery.velocity)
        for target in robot.position_targets:
            self.assertEqual(target[0, 0].item(), 1.25)

    def test_open_gripper_with_remaining_handle_contact_does_not_allow_recovery(self):
        env, _, battery, _ = self.make_env()
        env.scene["contact_sensor"] = SimpleNamespace(update=Mock(), data=SimpleNamespace(
            force_matrix_w=torch.tensor([[[[0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]]]),
        ))
        result = release_gripper_and_drop_battery(
            env, z_offset=0.0, downward_velocity=0.0,
            inject_drop=False, require_handle_release=True,
        )
        self.assertTrue(result["gripper_open"])
        self.assertFalse(result["handle_released"])
        self.assertEqual(result["gripper_control_steps"], 60)
        self.assertIn("contact did not clear", result["handle_release_error"])
        self.assertIsNone(battery.pose)

    def test_closed_gripper_is_not_released_even_when_contact_force_is_zero(self):
        env, _, _, _ = self.make_env(converges=False)
        env.scene["contact_sensor"] = SimpleNamespace(update=Mock(), data=SimpleNamespace(
            force_matrix_w=torch.zeros(1, 1, 2, 3),
        ))
        result = release_gripper_and_drop_battery(
            env, z_offset=0.0, downward_velocity=0.0,
            inject_drop=False, require_handle_release=True,
        )
        self.assertFalse(result["gripper_open"])
        self.assertFalse(result["handle_released"])

    def test_release_waits_for_five_new_clear_contact_samples(self):
        env, _, _, _ = self.make_env()
        sensor = SimpleNamespace(update=Mock(), data=SimpleNamespace(
            force_matrix_w=torch.ones(1, 1, 2, 3),
        ))
        def update_contact(*args, **kwargs):
            if sensor.update.call_count >= 26:
                sensor.data.force_matrix_w.zero_()
        sensor.update.side_effect = update_contact
        env.scene["contact_sensor"] = sensor
        result = release_gripper_and_drop_battery(
            env, z_offset=0.0, downward_velocity=0.0,
            inject_drop=False, require_handle_release=True,
        )
        self.assertTrue(result["handle_released"])
        self.assertEqual(result["gripper_control_steps"], 30)

if __name__ == "__main__":
    unittest.main()
