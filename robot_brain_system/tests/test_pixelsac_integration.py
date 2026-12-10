"""CPU contract tests for the real exported actor, VLA transport, and noise injection."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import msgpack
import msgpack_numpy
import numpy as np
import torch
from hydra import compose, initialize_config_dir

from robot_brain_system.policies.battery_pixelsac_policy import (
    BatteryPixelSACPolicy, FrozenVLAClient, REPO_ROOT, build_vla_payload, pixel_observation,
)


def observation():
    return {"policy": {"camera_top": np.zeros((1, 224, 224, 3), np.uint8),
                        "camera_side": np.zeros((1, 224, 224, 3), np.uint8),
                        "camera_wrist": np.zeros((1, 224, 224, 3), np.uint8),
                        "joint_pos": np.zeros((1, 14), np.float32)},
            "rl_policy": np.zeros((1, 57), np.float32)}


def extracted_method(path, class_name, method_name):
    module = ast.parse(path.read_text())
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fn], type_ignores=[])
    ast.fix_missing_locations(code)
    scope = {"torch": torch}
    exec(compile(code, str(path), "exec"), scope)
    return scope[method_name]


class ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = BatteryPixelSACPolicy()

    def test_real_training_observation_and_determinism(self):
        with np.load(REPO_ROOT / "models/battery_pixelsac/reference_observation.npz") as reference:
            obs = {"policy": {"camera_wrist": reference["pixels"][None]}, "rl_policy": reference["proprio"][None]}
            noise = self.policy.noise(obs)
            np.testing.assert_allclose(noise[:, 0], reference["expected_noise"], atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(noise, self.policy.noise(obs))
            np.testing.assert_array_equal(noise, np.repeat(noise[:, :1], 30, axis=1))
            self.assertLessEqual(np.abs(noise).max(), 1.5)

    def test_zero_baseline_and_invalid_state(self):
        zero = BatteryPixelSACPolicy(noise_mode="zero")
        np.testing.assert_array_equal(zero.noise(observation()), np.zeros((1, 30, 7), np.float32))
        obs = observation()
        obs["rl_policy"] = np.zeros((1, 56), np.float32)
        with self.assertRaises(ValueError):
            zero.noise(obs)
        obs["rl_policy"] = np.full((1, 57), np.nan, np.float32)
        with self.assertRaises(ValueError):
            zero.noise(obs)

    def test_alpha_quarter_blends_full_gaussian_chunk_without_clipping(self):
        policy = BatteryPixelSACPolicy(alpha=0.25)
        baseline = torch.linspace(-4, 4, 210).reshape(1, 30, 7)
        with np.load(REPO_ROOT / "models/battery_pixelsac/reference_observation.npz") as reference:
            obs = {"policy": {"camera_wrist": reference["pixels"][None]}, "rl_policy": reference["proprio"][None]}
            learned = np.repeat(reference["expected_noise"][:, None], 30, axis=1)
            with patch("torch.randn_like", return_value=baseline) as random_noise:
                actual = policy.noise(obs)
            random_noise.assert_called_once()
            np.testing.assert_allclose(actual, 0.75 * baseline.numpy() + 0.25 * learned, atol=1e-6)
            self.assertGreater(np.abs(actual).max(), 1.5)
            self.assertEqual(policy.last_metrics["noise_alpha"], 0.25)

    def test_alpha_endpoints_zero_mode_and_validation(self):
        baseline = torch.linspace(-3, 3, 210).reshape(1, 30, 7)
        policy = BatteryPixelSACPolicy(alpha=0.0)
        with patch("torch.randn_like", return_value=baseline):
            np.testing.assert_array_equal(policy.noise(observation()), baseline.numpy())
        zero = BatteryPixelSACPolicy(alpha=0.25, noise_mode="zero")
        with patch("torch.randn_like", side_effect=AssertionError("Zero mode must stay zero")):
            np.testing.assert_array_equal(zero.noise(observation()), np.zeros((1, 30, 7), np.float32))
        for alpha in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                BatteryPixelSACPolicy(alpha=alpha)
    def test_pixel_preprocessing_matches_training(self):
        obs = observation()
        rng = np.random.default_rng(101)
        obs["policy"]["camera_wrist"] = rng.integers(0, 256, (1, 224, 224, 3), dtype=np.uint8)
        actual, _ = pixel_observation(obs)
        expected = torch.nn.functional.interpolate(
            torch.from_numpy(obs["policy"]["camera_wrist"]).permute(0, 3, 1, 2).float(),
            (64, 64), mode="bilinear", align_corners=False).round().to(torch.uint8)
        self.assertTrue(torch.equal(actual, expected))
        payload = build_vla_payload(obs)
        self.assertEqual(payload["left"].shape, (224, 224, 3))
        self.assertEqual(payload["state"].shape, (1, 14))


class TransportTests(unittest.TestCase):
    def test_msgpack_keeps_numpy_noise_and_validates_actions(self):
        client = FrozenVLAClient(timeout=61)
        response = Mock()
        response.content = msgpack.packb(np.zeros((30, 7), np.float32), default=msgpack_numpy.encode)
        client.session.post = Mock(return_value=response)
        payload = build_vla_payload(observation())
        payload["initial_noisy_action"] = np.zeros((1, 30, 7), np.float32)
        self.assertEqual(client.predict_action(payload).shape, (1, 30, 7))
        kwargs = client.session.post.call_args.kwargs
        decoded = msgpack.unpackb(kwargs["data"], object_hook=msgpack_numpy.decode, raw=False)
        self.assertEqual(decoded["initial_noisy_action"].shape, (1, 30, 7))
        self.assertEqual(kwargs["timeout"], 61)
        response.content = msgpack.packb([[float("nan")]])
        with self.assertRaises(ValueError):
            client.predict_action(payload)

    def test_capability_check_rejects_unmodified_service(self):
        client = FrozenVLAClient()
        response = Mock()
        response.json.return_value = {"initial_noisy_action": False}
        client.session.get = Mock(return_value=response)
        with self.assertRaises(RuntimeError):
            client.check_shared_noise_support()


class ServiceModelTests(unittest.TestCase):
    def test_sampler_consumes_external_noise_without_random_sampling(self):
        method = extracted_method(REPO_ROOT / "integrations/agibot/go1/modeling_go1.py", "GO1Model", "condition_sample")
        scheduler = SimpleNamespace(timesteps=[], set_timesteps=Mock())
        model = SimpleNamespace(state_adaptor=lambda x: x, action_chunk_size=30, action_dim=7,
                                noise_scheduler_sample=scheduler, num_inference_timesteps=5)
        noise = torch.linspace(-1.5, 1.5, 210).reshape(1, 30, 7)
        with patch("torch.randn", side_effect=AssertionError("External noise was ignored")):
            result = method(model, torch.zeros(1, 1, 14), [], None, initial_noisy_action=noise)
        self.assertTrue(torch.equal(result, noise))
        self.assertNotEqual(result.data_ptr(), noise.data_ptr())
        with self.assertRaises(ValueError):
            method(model, torch.zeros(1, 1, 14), [], None, initial_noisy_action=torch.zeros(1, 7))

    def test_forward_passes_noise_to_sampler(self):
        method = extracted_method(REPO_ROOT / "integrations/agibot/go1/modeling_go1.py", "GO1Model", "forward")
        noise = torch.ones(1, 30, 7)
        sampler = Mock(return_value=noise)
        model = SimpleNamespace(common_process=Mock(return_value=SimpleNamespace(past_key_values=[])),
                                k_proj_layers=[], v_proj_layers=[], enable_lam=False, training=False,
                                condition_sample=sampler)
        output = method(model, torch.empty(0), input_ids=torch.zeros(1, 2, dtype=torch.long),
                        state=torch.zeros(1, 1, 14), return_dict=False, initial_noisy_action=noise)
        self.assertIs(output[1], noise)
        self.assertIs(sampler.call_args.kwargs["initial_noisy_action"], noise)


class ConfigurationTests(unittest.TestCase):
    def test_default_and_legacy_profiles(self):
        from robot_brain_system.utils.config_utils import hydra_context_base

        with hydra_context_base(), initialize_config_dir(
            config_dir=str(REPO_ROOT / "robot_brain_system/conf"), version_base=None
        ):
            cfg = compose(config_name="config")
            self.assertEqual(cfg.skills.assemble_battery.backend, "pixelsac_vla")
            success_path = "isaaclab_tasks.manager_based.manipulation.move_battery.mdp.pixelsac_terminations.battery_placed_stable_no_velocity"
            self.assertEqual(cfg.skills.assemble_battery.success_item, success_path)
            self.assertEqual(cfg.skills.assemble_battery.pixelsac.alpha, 0.25)
            self.assertEqual(cfg.simulator.task, "Isaac-Move-Battery-UR5-IK-Rel-PixelSAC")
            overridden = compose(config_name="config", overrides=["skills.assemble_battery.port=2001"])
            self.assertEqual(overridden.skills.assemble_battery.port, 2001)
            vla = compose(config_name="config", overrides=["skills.assemble_battery.backend=vla"])
            self.assertEqual(vla.skills.assemble_battery.success_item, success_path)
            legacy = compose(config_name="config", overrides=["deployment=legacy"])
            self.assertEqual(legacy.skills.assemble_battery.backend, "vla")
            self.assertEqual(legacy.simulator.task, "Isaac-Move-Battery-UR5-IK-Rel")

    def test_skill_uses_resolved_config_and_clips_chunk_to_fifteen(self):
        source = REPO_ROOT / "robot_brain_system/skills/manipulation_skills.py"
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_BatteryVLAPolicySkill")

        class Base:
            def __init__(self):
                self.cfg = {}
                self.full_cfg = {"skills": {"assemble_battery": {"port": 2000}}}

        scope = {"BaseSkill": Base, "GO1Client": Mock(), "global_console": SimpleNamespace(log=Mock()),
                 "np": np, "torch": torch, "Action": lambda data, metadata: SimpleNamespace(data=data, metadata=metadata)}
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
        ast.fix_missing_locations(code)
        exec(compile(code, str(source), "exec"), scope)
        skill_class = scope["_BatteryVLAPolicySkill"]
        skill_class.instruction = "assemblebattery"
        skill = skill_class(_skill_config={"backend": "vla", "port": 2001, "request_timeout": 61})
        self.assertEqual(scope["GO1Client"].call_args.kwargs["port"], 2001)
        self.assertEqual(scope["GO1Client"].call_args.kwargs["timeout"], 61)
        skill.action_client.predict_action.return_value = np.zeros((30, 7), np.float32)
        self.assertEqual(tuple(skill.select_action(observation()).data.shape), (1, 15, 7))


class SuccessCounterTests(unittest.TestCase):
    def placement_scope(self):
        path = REPO_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/move_battery/mdp/pixelsac_terminations.py"
        tree = ast.parse(path.read_text())
        names = {"_controlled_gripper_joint_pos", "battery_in_placement_region", "battery_in_place_region",
                 "_training_battery_placed_stable", "reset_pixelsac_episode_state", "battery_placed_stable",
                 "battery_placed_stable_no_velocity"}
        nodes = [n for n in tree.body if
                 (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                  ("BATTERY_SUCCESS_CENTER_W", "BATTERY_SUCCESS_BOX_SIZE") for t in n.targets))
                 or (isinstance(n, ast.FunctionDef) and n.name in names)]
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
        ast.fix_missing_locations(code)
        scope = {"torch": torch, "SceneEntityCfg": lambda name: SimpleNamespace(name=name)}
        exec(compile(code, str(path), "exec"), scope)
        robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[0.7, 0.0, 0.7, 0.0]])),
                                find_joints=Mock(return_value=([3, 1], ["finger_joint_1", "finger_joint_2"])))
        # Deliberately no velocity attributes: the new predicate must not read them.
        battery = SimpleNamespace(data=SimpleNamespace(root_com_pos_w=torch.tensor([[1.435, -3.257, 2.858]])))
        env = SimpleNamespace(scene={"robot": robot, "battery": battery}, num_envs=1,
                              device="cpu", common_step_counter=0, episode_length_buf=torch.tensor([2]))
        return scope, env

    def test_no_velocity_success_needs_ten_distinct_steps_and_named_open_fingers(self):
        scope, env = self.placement_scope()
        for step in range(1, 11):
            env.common_step_counter = step
            actual = scope["battery_placed_stable_no_velocity"](env)
            self.assertEqual(bool(actual[0]), step == 10)
            scope["battery_placed_stable_no_velocity"](env)
            self.assertEqual(int(env._battery_place_success_counter[0]), step)

    def test_closed_controlled_finger_or_outside_com_resets_stability(self):
        scope, env = self.placement_scope()
        for step in range(1, 6):
            env.common_step_counter = step
            scope["battery_placed_stable_no_velocity"](env)
        env.scene["robot"].data.joint_pos[0, 3] = 0.7
        env.common_step_counter = 6
        self.assertFalse(scope["battery_placed_stable_no_velocity"](env)[0])
        self.assertEqual(int(env._battery_place_success_counter[0]), 0)
        env.scene["robot"].data.joint_pos[0, 3] = 0.0
        env.scene["battery"].data.root_com_pos_w[0, 0] += 0.06
        env.common_step_counter = 7
        self.assertFalse(scope["battery_placed_stable_no_velocity"](env)[0])
        self.assertEqual(int(env._battery_place_success_counter[0]), 0)

    def test_placement_guard_uses_com_box_without_release_or_velocity_requirements(self):
        path = REPO_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/move_battery/mdp/pixelsac_terminations.py"
        tree = ast.parse(path.read_text())
        nodes = [n for n in tree.body if
                 (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                  ("BATTERY_SUCCESS_CENTER_W", "BATTERY_SUCCESS_BOX_SIZE") for t in n.targets))
                 or (isinstance(n, ast.FunctionDef) and n.name == "battery_in_placement_region")]
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
        ast.fix_missing_locations(code)
        scope = {"torch": torch, "SceneEntityCfg": lambda name: SimpleNamespace(name=name)}
        exec(compile(code, str(path), "exec"), scope)
        battery = SimpleNamespace(data=SimpleNamespace(root_com_pos_w=torch.tensor([[1.435, -3.257, 2.858]]),
                                                        root_pos_w=torch.zeros(1, 3)))
        env = SimpleNamespace(scene={"battery": battery})
        self.assertTrue(scope["battery_in_placement_region"](env)[0])
        battery.data.root_com_pos_w[0, 0] += 0.06
        self.assertFalse(scope["battery_in_placement_region"](env)[0])

    def test_repeated_success_query_counts_once_and_reset_clears_attempt(self):
        path = REPO_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/move_battery/mdp/pixelsac_terminations.py"
        tree = ast.parse(path.read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ("reset_pixelsac_episode_state", "battery_placed_stable")]
        calls = []

        def predicate(env, **kwargs):
            calls.append(env.common_step_counter)
            return torch.tensor([True])

        scope = {"_training_battery_placed_stable": predicate}
        code = ast.Module(body=functions, type_ignores=[])
        exec(compile(code, str(path), "exec"), scope)
        env = SimpleNamespace(common_step_counter=5)
        scope["battery_placed_stable"](env)
        scope["battery_placed_stable"](env)
        self.assertEqual(calls, [5])
        env.common_step_counter = 6
        scope["battery_placed_stable"](env)
        scope["reset_pixelsac_episode_state"](env)
        scope["battery_placed_stable"](env)
        self.assertEqual(calls, [5, 6, 6])


class LegacyPlacementSuccessTests(unittest.TestCase):
    def setUp(self):
        from robot_brain_system.launcher.isaac_lab_server_shm import battery_near_charger

        path = REPO_ROOT / "robot_brain_system/launcher/isaac_lab_server_shm.py"
        function = next(node for node in ast.walk(ast.parse(path.read_text()))
                        if isinstance(node, ast.FunctionDef) and node.name == "_battery_stacked_success")
        scope = {"torch": torch, "battery_near_charger": battery_near_charger}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
        self.success = scope["_battery_stacked_success"]
        self.region = battery_near_charger
        self.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[-0.1, -0.1]])))
        self.battery = SimpleNamespace(data=SimpleNamespace(
            root_pos_w=torch.tensor([[1.52645 + 0.12, -3.35, 2.79005 + 0.05]]),
            root_com_pos_w=torch.zeros(1, 3), root_lin_vel_w=torch.ones(1, 3) * 10,
            root_ang_vel_w=torch.ones(1, 3) * 10))

        class Scene(dict):
            env_origins = torch.zeros(1, 3)

        self.env = SimpleNamespace(device="cpu", scene=Scene(robot=self.robot, battery=self.battery))

    def test_original_region_accepts_without_velocity_or_stability_requirements(self):
        self.assertTrue(self.success(self.env)[0])
        self.assertFalse(hasattr(self.env, "_battery_place_success_counter"))
        self.assertTrue(self.region(self.env)[0])

    def test_gripper_and_outside_region_still_reject_success(self):
        self.robot.data.joint_pos[:] = 0.7
        self.assertTrue(self.region(self.env)[0])  # Placement guard does not declare success.
        self.assertFalse(self.success(self.env)[0])
        self.robot.data.joint_pos[:] = -0.1
        self.battery.data.root_pos_w[0, 0] = 1.52645 + 0.20
        self.assertFalse(self.success(self.env)[0])
        self.battery.data.root_pos_w[0, 0] = 1.52645
        self.battery.data.root_pos_w[0, 2] = 2.79005 + 0.09
        self.assertFalse(self.success(self.env)[0])

    def test_region_and_success_use_same_environment_origin(self):
        self.env.scene.env_origins = torch.tensor([[2.0, 3.0, 4.0]])
        self.battery.data.root_pos_w += self.env.scene.env_origins
        self.assertTrue(self.region(self.env)[0])
        self.assertTrue(self.success(self.env)[0])


if __name__ == "__main__":
    unittest.main()
