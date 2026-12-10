"""Regression coverage for spawn-frame versus measured world-root box poses."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from robot_brain_system.core.env_proxy import EnvProxy
from robot_brain_system.core.system import RobotBrainSystem
from robot_brain_system.launcher.isaac_lab_server_shm import (
    capture_battery_box_root_pose,
    reset_battery_box_root,
)

try:
    from pxr import Gf, Usd, UsdGeom
except ImportError:
    Usd = None


class FakeScene(dict):
    pass


class BatteryBoxResetTests(unittest.TestCase):
    def make_env(self, world_pose=None):
        if world_pose is None:
            world_pose = torch.tensor([
                [1.10, -3.22819, 2.79818, 0.7071068, -0.7071068, 0.0, 0.0],
                [11.10, -3.22819, 2.79818, 0.7071068, -0.7071068, 0.0, 0.0],
            ])
        box = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=world_pose[:, :3].clone(),
                root_quat_w=world_pose[:, 3:].clone(),
                default_root_state=torch.tensor(
                    [[1.10, -4.90, 3.74, 1.0, 0.0, 0.0, 0.0] + [0.0] * 6]
                ).repeat(world_pose.shape[0], 1),
            ),
            write_root_pose_to_sim=Mock(),
            write_root_velocity_to_sim=Mock(),
        )
        scene = FakeScene(box=box, battery=Mock(), robot=Mock())
        # These offsets are already reflected in the measured world pose.
        scene.env_origins = torch.full((world_pose.shape[0], 3), 10.0)
        env = SimpleNamespace(scene=scene, num_envs=world_pose.shape[0], device="cpu")
        return env, box, world_pose.clone()

    def test_restore_measured_position_and_orientation_without_adding_origins(self):
        env, box, expected = self.make_env()
        capture_battery_box_root_pose(env)
        box.data.root_pos_w.add_(100.0)
        box.data.root_quat_w.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        reset_battery_box_root(env)
        torch.testing.assert_close(box.write_root_pose_to_sim.call_args.args[0], expected)
        torch.testing.assert_close(
            box.write_root_velocity_to_sim.call_args.args[0], torch.zeros(env.num_envs, 6)
        )
        torch.testing.assert_close(
            box.write_root_pose_to_sim.call_args.kwargs["env_ids"], torch.arange(env.num_envs)
        )
        self.assertEqual(env.scene["battery"].mock_calls, [])
        self.assertEqual(env.scene["robot"].mock_calls, [])

    def test_capture_is_immutable_and_not_overwritten_after_box_moves(self):
        env, box, expected = self.make_env()
        returned = capture_battery_box_root_pose(env)
        returned.fill_(999.0)
        box.data.root_pos_w.fill_(-100.0)
        torch.testing.assert_close(capture_battery_box_root_pose(env), expected)
        reset_battery_box_root(env)
        # A writer that mutates its input must not corrupt the saved baseline.
        box.write_root_pose_to_sim.call_args.args[0].fill_(123.0)
        reset_battery_box_root(env)
        torch.testing.assert_close(box.write_root_pose_to_sim.call_args.args[0], expected)

    def test_missing_baseline_never_saves_displaced_box_or_uses_spawn_coordinates(self):
        env, box, _ = self.make_env()
        with self.assertRaisesRegex(RuntimeError, "startup root pose was not captured"):
            reset_battery_box_root(env)
        box.write_root_pose_to_sim.assert_not_called()
        box.write_root_velocity_to_sim.assert_not_called()

    def test_nonfinite_initial_pose_is_rejected(self):
        env, box, _ = self.make_env()
        box.data.root_pos_w[0, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Invalid measured"):
            capture_battery_box_root_pose(env)
        self.assertFalse(hasattr(env, "_battery_box_initial_root_pose_w"))

    def test_trial_scene_preparation_restores_root_for_both_lid_states(self):
        for lid in (0.0, 1.57):
            with self.subTest(lid=lid):
                system = SimpleNamespace(
                    console=Mock(), reset_simulation=Mock(return_value=True), env_proxy=Mock(),
                )
                self.assertTrue(RobotBrainSystem._prepare_battery_phase_environment(system, lid, "test"))
                system.env_proxy.set_box_joint.assert_called_once_with(lid, reset_root_pose=True)

    def test_proxy_requests_root_restore_only_when_requested(self):
        proxy = object.__new__(EnvProxy)
        proxy._simulator = Mock()
        proxy._simulator._send_command_and_recv.return_value = {"success": True}
        proxy.clear_observation_buffer = Mock()
        self.assertTrue(proxy.set_box_joint(0.0, reset_root_pose=True))
        self.assertEqual(proxy._simulator._send_command_and_recv.call_args.args[0], {
            "command": "set_box_joint", "box_name": "box",
            "target_joint_pos": 0.0, "reset_root_pose": True,
        })
        self.assertTrue(proxy.set_box_joint(1.57))
        self.assertNotIn("reset_root_pose", proxy._simulator._send_command_and_recv.call_args.args[0])

    @unittest.skipUnless(Usd is not None, "USD Python bindings are required for the real-asset check")
    def test_actual_toolbox_usd_internal_transform_is_preserved(self):
        # Read the real asset/config, without starting Isaac Sim or changing USD files.
        root = Path(__file__).resolve().parents[2]
        cfg_path = root / "source/isaaclab_assets/isaaclab_assets/robots/box.py"
        tree = ast.parse(cfg_path.read_text())
        cfg = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "BOX_CFG" for t in n.targets))
        init = next(k.value for k in cfg.keywords if k.arg == "init_state")
        spawn = next(k.value for k in cfg.keywords if k.arg == "spawn")
        asset = ast.literal_eval(next(k.value for k in spawn.keywords if k.arg == "usd_path"))
        if not Path(asset).exists():
            self.skipTest(f"Toolbox asset is not available: {asset}")
        position = ast.literal_eval(next(k.value for k in init.keywords if k.arg == "pos"))
        origin = Gf.Vec3d(7.0, -2.0, 1.5)
        stage = Usd.Stage.CreateInMemory()
        prim = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Box")
        prim.GetPrim().GetReferences().AddReference(asset)
        prim.AddTranslateOp().Set(Gf.Vec3d(*position) + origin)
        articulation_root = next(p for p in stage.Traverse()
                                 if "PhysicsArticulationRootAPI" in p.GetAppliedSchemas())
        world = UsdGeom.XformCache().GetLocalToWorldTransform(articulation_root)
        xyz = world.ExtractTranslation()
        quat = Gf.Transform(world).GetRotation().GetQuat()
        measured = torch.tensor([[*xyz, quat.GetReal(), *quat.GetImaginary()]], dtype=torch.float32)
        self.assertFalse(torch.allclose(measured[0, :3], torch.tensor(position) + torch.tensor(list(origin))))
        env, box, expected = self.make_env(measured)
        capture_battery_box_root_pose(env)
        box.data.root_pos_w.fill_(100.0)
        reset_battery_box_root(env)
        torch.testing.assert_close(box.write_root_pose_to_sim.call_args.args[0], expected)


if __name__ == "__main__":
    unittest.main()
