"""C108 actor observations; exact training coordinates and joint semantics."""
from __future__ import annotations
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer

def battery_object_obs(
    env: ManagerBasedRLEnv,
    battery_cfg: SceneEntityCfg = SceneEntityCfg("battery"),
    charger_cfg: SceneEntityCfg = SceneEntityCfg("charger_3"),
    handle_cfg: SceneEntityCfg = SceneEntityCfg("handle"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Low-dimensional object observations for RL.

    The VLA policy consumes cameras plus proprioception. RL/SAC should avoid
    image tensors and instead use compact task state and relative geometry.
    """

    battery: RigidObject = env.scene[battery_cfg.name]
    charger: RigidObject = env.scene[charger_cfg.name]
    handle: RigidObject = env.scene[handle_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    # Battery center for RL/task logic; VLA keeps its existing actor-root inputs.
    battery_com_pos_w = battery.data.root_com_pos_w
    battery_quat_w = battery.data.root_quat_w
    charger_pos_w = charger.data.root_pos_w
    charger_quat_w = charger.data.root_quat_w
    handle_pos_w = handle.data.root_pos_w
    ee_pos_w = ee_frame.data.target_pos_w[:, 0, :]

    return torch.cat(
        (
            battery_com_pos_w - env.scene.env_origins,
            battery_quat_w,
            charger_pos_w - env.scene.env_origins,
            charger_quat_w,
            handle_pos_w - env.scene.env_origins,
            battery_com_pos_w - ee_pos_w,
            charger_pos_w - battery_com_pos_w,
            handle_pos_w - ee_pos_w,
        ),
        dim=1,
    )
