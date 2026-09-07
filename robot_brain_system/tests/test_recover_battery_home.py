"""Focused tests for physical battery-home recovery and wrapped observations."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from robot_brain_system.core.env_proxy import ObjectProxy
from robot_brain_system.skills.manipulation_skills import RecoverBatteryHome


class _FakeRobot:
    def __init__(self):
        self.joint_names = [
            "right_outer_finger_joint",
            "wrist_3_joint",
            "finger_joint_1",
            "shoulder_lift_joint",
            "left_inner_finger_joint",
            "elbow_joint",
            "right_inner_finger_knuckle_joint",
            "shoulder_pan_joint",
            "wrist_2_joint",
            "right_inner_finger_joint",
            "wrist_1_joint",
            "finger_joint_2",
            "left_outer_finger_joint",
        ]
        count = len(self.joint_names)
        self.default = torch.zeros((1, count), dtype=torch.float32)
        home_by_name = {
            "shoulder_pan_joint": math.radians(90.0),
            "shoulder_lift_joint": math.radians(-106.0),
            "elbow_joint": math.radians(40.0),
            "wrist_1_joint": math.radians(-60.0),
            "wrist_2_joint": math.radians(-90.0),
            "wrist_3_joint": math.radians(90.0),
            "left_inner_finger_joint": -0.785,
            "right_inner_finger_joint": -0.785,
        }
        for name, value in home_by_name.items():
            self.default[0, self.joint_names.index(name)] = value
        self.position = self.default.clone()
        self.position[0, self.joint_names.index("wrist_3_joint")] += 4.0 * math.pi + 0.2
        self.position[0, self.joint_names.index("shoulder_pan_joint")] += 0.3
        self.position[0, self.joint_names.index("finger_joint_1")] = 0.7
        self.position[0, self.joint_names.index("finger_joint_2")] = 0.7
        self.position[0, self.joint_names.index("right_outer_finger_joint")] = 0.31
        self.position[0, self.joint_names.index("left_outer_finger_joint")] = -0.27
        self.velocity = torch.zeros_like(self.position)
        self.limits = torch.empty((1, count, 2), dtype=torch.float32)
        self.limits[..., 0] = -20.0
        self.limits[..., 1] = 20.0
        self.commands = []

    def get_joint_control_info(self):
        return {
            "joint_names": self.joint_names,
            "joint_pos": self.position.clone(),
            "joint_vel": self.velocity.clone(),
            "default_joint_pos": self.default.clone(),
            "soft_joint_pos_limits": self.limits.clone(),
            "control_dt": 0.1,
        }

    def drive_joint_targets(self, position, velocity, joint_ids=None):
        ids = torch.as_tensor(joint_ids, dtype=torch.long).cpu().tolist()
        self.commands.append((ids, position.detach().clone(), velocity.detach().clone()))
        self.position[:, ids] = position
        self.velocity.zero_()
        self.velocity[:, ids] = velocity
        return self.position.clone(), self.velocity.clone()


class RecoverBatteryHomeTests(unittest.TestCase):
    def test_quintic_endpoints_have_zero_velocity(self):
        self.assertEqual(RecoverBatteryHome._quintic_reference(0.0), (0.0, 0.0))
        self.assertEqual(RecoverBatteryHome._quintic_reference(1.0), (1.0, 0.0))

    def test_equivalent_target_respects_limits(self):
        current = torch.tensor([[6.0, 3.0]])
        home = torch.zeros_like(current)
        limits = torch.tensor([[[-0.1, 6.4], [-3.2, 3.2]]])
        target = RecoverBatteryHome._select_nearest_equivalent(
            current, home, limits, margin=0.0
        )
        self.assertAlmostEqual(target[0, 0].item(), 2.0 * math.pi, places=5)
        self.assertAlmostEqual(target[0, 1].item(), 0.0, places=5)

    def test_shuffled_joints_short_path_and_passive_gripper_untouched(self):
        robot = _FakeRobot()
        passive_names = {
            "right_outer_finger_joint",
            "left_outer_finger_joint",
            "right_inner_finger_knuckle_joint",
        }
        passive_ids = {robot.joint_names.index(name) for name in passive_names}
        passive_before = robot.position[:, sorted(passive_ids)].clone()
        wrist_id = robot.joint_names.index("wrist_3_joint")
        wrist_start = robot.position[0, wrist_id].item()

        skill = RecoverBatteryHome(
            policy_device="cpu",
            min_trajectory_duration=2.0,
            max_joint_velocity=0.5,
            settle_steps=2,
            settle_max_steps=10,
            gripper_min_steps=3,
            gripper_stable_steps=2,
            gripper_max_steps=10,
            diagnostics_interval=0,
        )
        skill.initialize(SimpleNamespace(scene={"robot": robot}, device="cpu"))
        self.assertIsNone(skill.init_error)

        final_action = None
        for _ in range(100):
            final_action = skill.select_action({})
            if final_action.metadata.get("info") == "finished":
                break
        self.assertIsNotNone(final_action)
        self.assertEqual(final_action.metadata.get("info"), "finished")

        commanded_ids = [joint_id for ids, _, _ in robot.commands for joint_id in ids]
        self.assertTrue(passive_ids.isdisjoint(commanded_ids))
        self.assertTrue(
            torch.equal(robot.position[:, sorted(passive_ids)], passive_before)
        )

        wrist_commands = []
        for ids, positions, _ in robot.commands:
            if wrist_id in ids:
                wrist_commands.append(positions[0, ids.index(wrist_id)].item())
        max_wrist_path = max(abs(value - wrist_start) for value in wrist_commands)
        self.assertLessEqual(max_wrist_path, math.pi + 0.05)

        for name in RecoverBatteryHome.ARM_JOINT_NAMES:
            joint_id = robot.joint_names.index(name)
            target_local_id = RecoverBatteryHome.ARM_JOINT_NAMES.index(name)
            error = abs(
                robot.position[0, joint_id].item()
                - skill.arm_target[0, target_local_id].item()
            )
            self.assertLessEqual(error, 0.05)
            self.assertLessEqual(abs(robot.velocity[0, joint_id].item()), 0.08)
        self.assertAlmostEqual(
            robot.position[0, robot.joint_names.index("finger_joint_1")].item(),
            0.0,
            places=6,
        )


class ObjectProxyTests(unittest.TestCase):
    def test_partial_joint_rpc_returns_full_position_and_velocity(self):
        class Simulator:
            command = None

            def _send_command_and_recv(self, command):
                self.command = command
                return {
                    "success": True,
                    "joint_pos": [[0.0, 1.0, 2.0, 3.0]],
                    "joint_vel": [[0.0, 0.1, 0.2, 0.3]],
                }

        simulator = Simulator()
        env_proxy = SimpleNamespace(device="cpu", _simulator=simulator)
        proxy = ObjectProxy(env_proxy, "robot")
        position, velocity = proxy.drive_joint_targets(
            torch.tensor([[0.2, 0.5]]),
            torch.tensor([[0.0, 0.1]]),
            joint_ids=[1, 3],
        )
        self.assertEqual(simulator.command["joint_ids"], [1, 3])
        self.assertEqual(tuple(position.shape), (1, 4))
        self.assertEqual(tuple(velocity.shape), (1, 4))


class WrappedObservationTests(unittest.TestCase):
    def test_wrapped_observation_keeps_shape_order_and_gripper_values(self):
        module_path = (
            Path(__file__).parents[2]
            / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation"
            / "move_battery/mdp/observations.py"
        )
        source_tree = ast.parse(module_path.read_text())
        selected_nodes = [
            node
            for node in source_tree.body
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name)
                    and target.id == "BATTERY_ARM_JOINT_NAMES"
                    for target in node.targets
                )
            )
            or (
                isinstance(node, ast.FunctionDef)
                and node.name == "battery_joint_pos_rel_wrapped"
            )
        ]
        test_tree = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                *selected_nodes,
            ],
            type_ignores=[],
        )
        namespace = {"torch": torch}
        exec(compile(ast.fix_missing_locations(test_tree), str(module_path), "exec"), namespace)
        module = SimpleNamespace(**namespace)

        joint_pos = torch.tensor(
            [[2.0 * math.pi + 0.2, -4.0 * math.pi - 0.3, 0.0, 0.0, 0.0, 0.0, 0.7]]
        )
        default = torch.zeros_like(joint_pos)
        robot = SimpleNamespace(
            data=SimpleNamespace(joint_pos=joint_pos, default_joint_pos=default)
        )
        env = SimpleNamespace(scene={"robot": robot})
        cfg = SimpleNamespace(name="robot", joint_ids=[0, 1, 2, 3, 4, 5])
        result = module.battery_joint_pos_rel_wrapped(env, cfg)
        slice_robot = SimpleNamespace(
            data=SimpleNamespace(
                joint_pos=joint_pos[:, :6], default_joint_pos=default[:, :6]
            )
        )
        slice_env = SimpleNamespace(scene={"robot": slice_robot})
        cfg.joint_ids = slice(None)
        slice_result = module.battery_joint_pos_rel_wrapped(slice_env, cfg)
        self.assertEqual(tuple(slice_result.shape), (1, 6))
        self.assertAlmostEqual(slice_result[0, 0].item(), 0.2, places=5)
        self.assertEqual(tuple(result.shape), tuple(joint_pos.shape))
        self.assertAlmostEqual(result[0, 0].item(), 0.2, places=5)
        self.assertAlmostEqual(result[0, 1].item(), -0.3, places=5)
        self.assertAlmostEqual(result[0, 6].item(), 0.7, places=5)


if __name__ == "__main__":
    unittest.main()
