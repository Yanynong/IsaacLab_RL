# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility tests for the local IsaacLab 0.36.1 core backport."""

from isaaclab.app import AppLauncher, run_tests

simulation_app = AppLauncher(headless=True).app

import importlib
import sys
import tempfile
import torch
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import isaaclab
from isaaclab.actuators import GravityCompensationPDActuator, GravityCompensationPDActuatorCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv
from isaaclab.envs.mdp.observations import arm_joint_pos_rel
from isaaclab.recorder import EffortRecorder, IKDataRecorder
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.sim import SimulationCfg
from isaaclab.utils.types import ArticulationActions

# The full devices package imports GUI-only OpenXR modules. Load just the
# spacemouse package so this headless test exercises its optional backend.
devices_package = ModuleType("isaaclab.devices")
devices_package.__path__ = [str(Path(isaaclab.__file__).parent / "devices")]
sys.modules["isaaclab.devices"] = devices_package
from isaaclab.devices.spacemouse import se3_spacemouse


class _DummySensor(SensorBase):
    def __init__(self):
        self.cfg = SimpleNamespace(update_period=10.0, history_length=0)
        self._timestamp = torch.zeros(2)
        self._timestamp_last_update = torch.zeros(2)
        self._is_outdated = torch.zeros(2, dtype=torch.bool)
        self._is_visualizing = False
        self.updated_ids = None
        self._initialize_handle = None
        self._invalidate_initialize_handle = None
        self._debug_vis_handle = None

    @property
    def data(self):
        return None

    def _initialize_impl(self):
        pass

    def _update_buffers_impl(self, env_ids):
        self.updated_ids = env_ids.clone()


class _EventManager:
    available_modes = ("press", "touch", "move")

    def __init__(self):
        self.calls = []

    def apply(self, mode, env_ids):
        self.calls.append((mode, env_ids.cpu().tolist()))


class _ObservationManager:
    def __init__(self):
        self.values = {}

    def compute_group(self, group_name):
        if group_name != "subtask_terms":
            raise KeyError(group_name)
        return self.values


class TestCoreMigrationCompatibility(unittest.TestCase):
    def test_legacy_ik_cfg_defaults_validate(self):
        cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls")
        cfg.validate()
        self.assertFalse(cfg.gravity_compensation)
        self.assertEqual(cfg.load_mass, 0.0)
        self.assertEqual(cfg.gravity_gain, 1.0)

    def test_gravity_compensation_is_effort_and_can_be_disabled(self):
        cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            gravity_compensation=True,
            load_mass=1.0,
            dls_world_to_base_rotation=None,
        )
        controller = DifferentialIKController(cfg, num_envs=1, device="cpu")
        position = torch.zeros(1, 3)
        orientation = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        joint_position = torch.zeros(1, 6)
        jacobian = torch.eye(6).unsqueeze(0)
        controller.set_command(torch.zeros(1, 6), position, orientation)
        target = controller.compute(position, orientation, jacobian, joint_position)

        torch.testing.assert_close(target, joint_position)
        self.assertAlmostEqual(controller.gravity_compensation_effort[0, 2].item(), -9.81, places=5)

        controller.set_gravity_compensation(False)
        controller.compute(position, orientation, jacobian, joint_position)
        torch.testing.assert_close(controller.gravity_compensation_effort, torch.zeros_like(joint_position))

    def test_recorders_are_side_effect_free_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            ik_path = Path(directory) / "ik"
            effort_path = Path(directory) / "effort"
            ik_recorder = IKDataRecorder(str(ik_path))
            effort_recorder = EffortRecorder(str(effort_path))
            tensor = torch.zeros(1, 6, requires_grad=True)
            ik_recorder.record(tensor, tensor, tensor, tensor[:, :3], tensor[:, :4], tensor[:, :3], tensor[:, :4])
            effort_recorder.record(tensor, tensor)
            self.assertFalse(ik_path.exists())
            self.assertFalse(effort_path.exists())
            self.assertEqual(ik_recorder.timestamps, [])
            self.assertEqual(effort_recorder.timestamps, [])

    def test_gravity_pd_actuator_adds_before_clipping(self):
        cfg = GravityCompensationPDActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=0.0,
            damping=0.0,
            effort_limit=1.0,
            gravity_compensation_coefficients=(0.0, 10.0, 0.0, 0.0, 0.0, 0.0),
        )
        actuator = GravityCompensationPDActuator(
            cfg=cfg,
            joint_names=[f"joint_{index}" for index in range(6)],
            joint_ids=slice(None),
            num_envs=1,
            device="cpu",
        )
        joint_position = torch.zeros(1, 6)
        joint_position[0, 1] = torch.pi / 2
        action = ArticulationActions(
            joint_positions=torch.zeros(1, 6),
            joint_velocities=torch.zeros(1, 6),
            joint_efforts=torch.zeros(1, 6),
        )
        actuator.compute(action, joint_position, torch.zeros_like(joint_position))
        self.assertAlmostEqual(actuator.computed_effort[0, 1].item(), 10.0, places=5)
        self.assertAlmostEqual(actuator.applied_effort[0, 1].item(), 1.0, places=5)

    def test_legacy_simulation_cfg_is_accepted(self):
        cfg = SimulationCfg(disable_contact_processing=True)
        cfg.validate()
        self.assertTrue(cfg.disable_contact_processing)

    def test_event_modes_have_independent_rising_edges(self):
        env = SimpleNamespace(event_manager=_EventManager(), observation_manager=_ObservationManager())
        env.observation_manager.values = {
            "press": torch.tensor([True, False]),
            "lift": torch.tensor([False, True]),
        }
        ManagerBasedRLEnv._apply_rising_edge_events(env)
        ManagerBasedRLEnv._apply_rising_edge_events(env)
        env.observation_manager.values["touch"] = torch.tensor([True, False])
        ManagerBasedRLEnv._apply_rising_edge_events(env)

        self.assertEqual(
            env.event_manager.calls,
            [("press", [0]), ("move", [1]), ("touch", [0])],
        )
        self.assertTrue(hasattr(env, "_last_pressed"))
        self.assertTrue(hasattr(env, "_last_touched"))
        self.assertTrue(hasattr(env, "_last_lifted"))

    def test_sensor_force_recompute_marks_all_buffers_outdated(self):
        sensor = _DummySensor()
        sensor.update(0.01, force_recompute=True)
        self.assertEqual(sensor.updated_ids.tolist(), [0, 1])

    def test_arm_joint_observation_keeps_six_axes(self):
        data = SimpleNamespace(
            joint_pos=torch.arange(8, dtype=torch.float32).unsqueeze(0),
            default_joint_pos=torch.zeros(1, 8),
        )
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
        cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
        observation = arm_joint_pos_rel(env, cfg)
        self.assertEqual(observation.shape, (1, 6))

    def test_pyspacemouse_is_optional_and_lazy(self):
        self.assertNotIn("pyspacemouse", sys.modules)
        with mock.patch.object(importlib, "import_module", side_effect=ModuleNotFoundError("missing")):
            with self.assertRaisesRegex(ModuleNotFoundError, "not installed"):
                se3_spacemouse.Se3SpaceMouse(backend="pyspacemouse")


if __name__ == "__main__":
    run_tests()
