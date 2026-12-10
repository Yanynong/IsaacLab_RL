"""C108 PixelSAC deployment: training assets/state, existing Brain lifecycle."""
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from ... import mdp
from ...mdp.pixelsac_observations import battery_object_obs
from ...move_env_cfg import ObservationsCfg
from .c108_scene_cfg import C108BatterySceneCfg


def handle_touch_float(env):
    return mdp.touch_handle(env, SceneEntityCfg("contact_sensor"), force_threshold=1,
                            time_threshold=1).float().unsqueeze(-1)


@configclass
class C108PolicyCfg(ObservationsCfg.PolicyCfg):
    # Deliberately unwrapped, matching the actor/VLA training input.
    joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)


@configclass
class RLPolicyCfg(ObservationGroupCfg):
    actions = ObservationTermCfg(func=mdp.last_action)
    joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)
    object = ObservationTermCfg(func=battery_object_obs)
    eef_pos = ObservationTermCfg(func=mdp.ee_frame_pos)
    eef_quat = ObservationTermCfg(func=mdp.ee_frame_quat)
    gripper_pos = ObservationTermCfg(func=mdp.gripper_pos)
    handle_touch = ObservationTermCfg(func=handle_touch_float)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class PixelSACObservationsCfg(ObservationsCfg):
    policy: C108PolicyCfg = C108PolicyCfg()
    rl_policy: RLPolicyCfg = RLPolicyCfg()


@configclass
class UR5BatteryPixelSACEnvCfg(C108BatterySceneCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations = PixelSACObservationsCfg()
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot", joint_names=["shoulder.*", "elbow.*", "wrist.*"],
            body_name="base_link_gripper",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True,
                                                  ik_method="dls", gravity_compensation=False),
            scale=0.5,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.0]),
        )
        # The Brain full task starts closed; standalone evaluation opens before reset.
        self.events.reset_boxjoint_position.params["target_joint_pos"] = 1.57
        # The server owns success/failure and preserves the scene for recovery.
        self.terminations.time_out = None
        self.decimation = 3
        self.sim.dt = 0.01
        self.sim.render_interval = 3
        self.rerender_on_reset = True
