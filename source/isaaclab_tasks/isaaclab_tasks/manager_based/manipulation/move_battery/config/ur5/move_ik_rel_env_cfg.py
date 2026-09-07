from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.controllers.operational_space_cfg import OperationalSpaceControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg, OperationalSpaceControllerActionCfg
from isaaclab.utils import configclass

from . import move_joint_pos_env_cfg

##
# Pre-defined configs
##
from isaaclab_assets.robots.universal_robots import UR5_CFG  # isort: skip
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG, FRANKA_PANDA_CFG  # isort: skip


@configclass
class UR5BoxMoveEnvCfg(move_joint_pos_env_cfg.UR5BoxMoveEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set UR5 as robot
        # We switch here to a stiffer PD controller for IK tracking to be better.
        self.scene.robot = UR5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Set actions for the specific robot type (ur5)
        # self.actions.arm_action = OperationalSpaceControllerActionCfg(
        #     asset_name="robot",
        #     joint_names=["shoulder.*", "elbow.*", "wrist.*"],
        #     body_name="base_link_gripper",
        #     task_frame_rel_path = None,
        #     # debug_vis=True,
        #     controller_cfg = OperationalSpaceControllerCfg(
        #         target_types=["pose_rel"],
        #         motion_control_axes_task=[1, 1, 1, 1, 1, 1],
        #         contact_wrench_control_axes_task=[0, 0, 0, 0, 0, 0],
        #         inertial_dynamics_decoupling=True,
        #         partial_inertial_dynamics_decoupling=False,
        #         gravity_compensation=True,
        #         impedance_mode="fixed",
        #         motion_stiffness_task=[600.0, 600.0, 600.0, 600.0, 600.0, 600.0],
        #         motion_damping_ratio_task=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        #         ),
        #     )
        

        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["shoulder.*", "elbow.*", "wrist.*"],
            body_name="base_link_gripper",
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="dls",
            ),
            scale=0.5,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.0]),
            
        )