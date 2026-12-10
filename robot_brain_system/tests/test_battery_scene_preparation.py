"""Battery scene restoration and fresh images without extra physical control steps."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from robot_brain_system.core.env_proxy import EnvProxy
from robot_brain_system.launcher.isaac_lab_server_shm import (
    capture_battery_test_scene,
    prepare_battery_test_scene,
)


class Asset:
    def __init__(self, env, name, x, *, articulation=False, prim_path=None):
        self.env, self.name = env, name
        self.cfg = SimpleNamespace(prim_path=prim_path or f"/World/{name}")
        self.data = SimpleNamespace(
            root_pos_w=torch.tensor([[x, 0.0, 2.8]]),
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            root_lin_vel_w=torch.zeros(1, 3), root_ang_vel_w=torch.zeros(1, 3),
        )
        if articulation:
            self.data.joint_pos = torch.tensor([[0.3, 0.0]])
            self.data.joint_vel = torch.zeros(1, 2)
            self.data.joint_pos_target = self.data.joint_pos.clone()

    def write_root_pose_to_sim(self, pose, env_ids):
        self.env.operations.append(("restore", self.name))
        self.data.root_pos_w = pose[:, :3].clone()
        self.data.root_quat_w = pose[:, 3:].clone()
        self.env.scene_version += 1

    def write_root_velocity_to_sim(self, velocity, env_ids):
        self.data.root_lin_vel_w = velocity[:, :3].clone()
        self.data.root_ang_vel_w = velocity[:, 3:].clone()

    def write_joint_state_to_sim(self, pos, vel, joint_ids=None, env_ids=None):
        ids = slice(None) if joint_ids is None else joint_ids
        self.data.joint_pos[:, ids] = pos
        self.data.joint_vel[:, ids] = vel

    def set_joint_position_target(self, value, joint_ids=None, env_ids=None):
        self.data.joint_pos_target[:, slice(None) if joint_ids is None else joint_ids] = value

    def set_joint_velocity_target(self, value, joint_ids=None, env_ids=None):
        pass

    def set_joint_effort_target(self, value, env_ids=None):
        pass

    def find_joints(self, pattern):
        return [0], ["boxjoint"]


class Camera:
    def __init__(self, env):
        self.env = env
        self.image_version = -1
        self.forced_reads = 0

    def update(self, dt, force_recompute=False):
        if force_recompute:
            self.image_version = self.env.rendered_version
            self.forced_reads += 1


class Scene(dict):
    def write_data_to_sim(self):
        pass

    def update(self, dt):
        for sensor in self.sensors.values():
            sensor.update(dt)


class Environment:
    def __init__(self):
        self.operations = []
        self.scene_version, self.rendered_version = 0, -1
        self.num_envs, self.device, self.physics_dt = 1, "cpu", 0.01
        self._sim_step_counter = 0
        self.cfg = SimpleNamespace(decimation=3, sim=SimpleNamespace(render_interval=3))
        self.scene = Scene()
        self.scene.articulations = {
            name: Asset(self, name, float(i), articulation=True)
            for i, name in enumerate(("robot", "box"))
        }
        self.scene.rigid_objects = {
            name: Asset(self, name, float(i + 2))
            for i, name in enumerate(("battery", "battery_0", "desk", "charger_1"))
        }
        self.scene.rigid_objects["handle"] = Asset(
            self, "handle", 9.0, prim_path="/World/box/lid/handle",
        )
        dict.update(self.scene, self.scene.articulations)
        dict.update(self.scene, self.scene.rigid_objects)
        self.scene.sensors = {name: Camera(self) for name in ("topcamera", "sidecamera", "wristcamera")}
        self.action_manager = SimpleNamespace(get_term=lambda name: SimpleNamespace(
            action_dim=1, process_actions=lambda action: None, apply_actions=lambda: None,
        ))
        self.sim = SimpleNamespace(
            has_gui=lambda: False, has_rtx_sensors=lambda: False,
            forward=lambda: self.operations.append(("forward",)),
            render=self.render, step=self.step,
        )
        self.observation_manager = SimpleNamespace(compute=self.observe)

    def reset(self):
        self.operations.append(("reset",))
        # A reset event can alter the battery, but must not advance physics.
        self.scene["battery"].data.root_pos_w.fill_(200.0)

    def step(self, render):
        raise AssertionError("Scene preparation must not advance physics")

    def render(self):
        self.operations.append(("render",))
        self.rendered_version = self.scene_version

    def observe(self):
        self.operations.append(("observe",))
        return {name: camera.image_version for name, camera in self.scene.sensors.items()}


class BatteryScenePreparationTests(unittest.TestCase):
    def test_all_startup_assets_restore_and_images_refresh_without_physics_steps(self):
        env = Environment()
        saved = capture_battery_test_scene(env)
        expected = {name: asset.data.root_pos_w.clone() for name, asset in env.scene.items()}
        for asset in env.scene.values():
            asset.data.root_pos_w.add_(100.0)
            asset.data.root_lin_vel_w.fill_(20.0)
            asset.data.root_ang_vel_w.fill_(20.0)
        env.cfg.decimation = 5  # Previous recovery used a different control rate.
        obs, result = prepare_battery_test_scene(env, 1.57)
        self.assertTrue(result["success"])
        self.assertEqual(env.cfg.decimation, 3)
        first_render = env.operations.index(("render",))
        for family in ("articulations", "rigid_objects"):
            for name in saved[family]:
                self.assertLess(env.operations.index(("restore", name)), first_render)
                torch.testing.assert_close(env.scene[name].data.root_pos_w, expected[name])
                torch.testing.assert_close(env.scene[name].data.root_lin_vel_w, torch.zeros(1, 3))
        self.assertNotIn(("restore", "handle"), env.operations)
        self.assertEqual(env.scene["box"].data.joint_pos[0, 0].item(), torch.tensor(1.57).item())
        self.assertEqual(env._sim_step_counter, 0)
        self.assertNotIn("warmup_steps", result)
        self.assertNotIn("stable", result)
        for name, camera in env.scene.sensors.items():
            self.assertEqual(camera.forced_reads, 1)
            self.assertEqual(obs[name], env.scene_version)
        self.assertEqual(env.operations[-1], ("observe",))

    def test_open_lid_override_and_repeated_trials_do_not_overwrite_startup_snapshot(self):
        env = Environment()
        original = capture_battery_test_scene(env)["rigid_objects"]["battery"]["root_pose"].clone()
        for _ in range(2):
            env.scene["battery"].data.root_pos_w.fill_(-50.0)
            prepare_battery_test_scene(env, 0.0)
            self.assertEqual(env.scene["box"].data.joint_pos[0, 0].item(), 0.0)
            torch.testing.assert_close(env.scene["battery"].data.root_pos_w, original[:, :3])
            torch.testing.assert_close(capture_battery_test_scene(env)["rigid_objects"]["battery"]["root_pose"], original)

    def test_scene_preparation_does_not_apply_extra_gripper_or_arm_hold_actions(self):
        env = Environment()
        env.action_manager.get_term = Mock(side_effect=AssertionError("Unexpected extra control action"))
        capture_battery_test_scene(env)
        _, result = prepare_battery_test_scene(env, 1.57)
        self.assertTrue(result["success"])
        self.assertEqual(env._sim_step_counter, 0)
        env.action_manager.get_term.assert_not_called()

    def test_missing_startup_snapshot_cannot_be_replaced_by_damaged_scene(self):
        env = Environment()
        with self.assertRaisesRegex(RuntimeError, "startup scene was not captured"):
            prepare_battery_test_scene(env, 1.57)
        self.assertEqual(env.operations, [])

    def test_proxy_prepares_scene_and_resets_box_without_extra_controls(self):
        proxy = object.__new__(EnvProxy)
        proxy._simulator = Mock()
        proxy.clear_observation_buffer = Mock()
        proxy._simulator._send_command_and_recv.return_value = {"success": False}
        self.assertFalse(proxy.prepare_battery_test_scene(1.57))
        proxy._simulator._send_command_and_recv.return_value = {"success": True}
        self.assertTrue(proxy.prepare_battery_test_scene(1.57))
        proxy._simulator._send_command_and_recv.return_value = {"success": False}
        self.assertFalse(proxy.reset_battery_box())
        proxy._simulator._send_command_and_recv.return_value["success"] = True
        self.assertTrue(proxy.reset_battery_box())
        command = proxy._simulator._send_command_and_recv.call_args.args[0]
        self.assertEqual(command, {
            "command": "set_box_joint", "box_name": "box",
            "target_joint_pos": 1.57, "reset_root_pose": True,
        })
        self.assertNotIn("stabilize", command)


if __name__ == "__main__":
    unittest.main()
