"""Training scene copied from C108, isolated from the legacy battery task."""
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg, CameraCfg, ContactSensorCfg
from isaaclab.sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, RigidObject
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg, MassPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_tasks.manager_based.manipulation.move_battery import mdp
from isaaclab_tasks.manager_based.manipulation.move_battery.mdp import ur5_move_events
from isaaclab_tasks.manager_based.manipulation.move_battery.move_env_cfg import MoveEnvCfg

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab_assets.robots.universal_robots import UR5_CFG
from isaaclab_assets.robots.box import BOX_CFG  # isort: skip
from isaaclab_assets.c108_assets import c108_env_asset_path, c108_move_battery_asset_path



@configclass
class EventCfg:
    """Configuration for events.
    事件触发器"""

    # 随机化UR5机械臂的关节状态
    randomize_ur5_joint_state = EventTerm(
        func=ur5_move_events.randomize_joint_by_gaussian_offset,
        mode="reset",
        params={
            "mean": 0.0,
            "std": 0.02,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Keep the demonstrated x/y pickup location while placing the battery at
    # the corrected, non-penetrating height.
    randomize_object_positions = EventTerm(
        func=ur5_move_events.randomize_object_pose,
        mode="reset",
        params={
            "pose_range": {"x": (1.212, 1.212), "y": (-3.2, -3.2), "z": (2.735, 2.735)},
            "asset_cfg": SceneEntityCfg("battery"),
        }
    )

    # 重置时将箱子关节置1.57（关闭箱盖）
    reset_boxjoint_position = EventTerm(
        func=ur5_move_events.set_boxjoint_pose,
        mode="reset",
        params={
            "target_joint_pos": 0.0,
            # "target_joint_pos": 1.57,
            "asset_cfg": SceneEntityCfg("box"),
        }
    )

    # 触碰把手时触发箱盖打开
    button_pressed = EventTerm(
        func=ur5_move_events.set_boxjoint_pose,
        mode="press",
        params={
            "target_joint_pos":0.0 ,
            "asset_cfg": SceneEntityCfg("box"),
        }
    )

    view_settings = EventTerm(
        func=ur5_move_events.set_view_settings,
        mode="startup",
        params={},
    )

@configclass
class C108BatterySceneCfg(MoveEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set events
        # 事件触发器
        self.events = EventCfg()

        # Set UR5 as robot
        self.scene.robot = UR5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.usd_path = c108_env_asset_path("Collected_ur5_with_gripper_drive_fix/ur5_with_gripper_drive_fix.usd")
        self.scene.ROOM_set.spawn.usd_path = c108_env_asset_path("Collected_ROOM_set_fix_0819/ROOM_set.no.ur5.box.desk_clean_version.usd")

        self.scene.box = BOX_CFG.replace(prim_path="{ENV_REGEX_NS}/Box")
        self.scene.box.spawn.usd_path = c108_move_battery_asset_path("toolbox/toolbox.usd")

        self.scene.charger = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Charger",
            # init_state=AssetBaseCfg.InitialStateCfg(pos=[1.52645, -3.177796, 2.79005], rot=[1, 0, 0, 0]),
            init_state=AssetBaseCfg.InitialStateCfg(pos=[1.52645, -3.35, 2.79005], rot=[1, 0, 0, 0]),
            spawn=UsdFileCfg(
                    usd_path=c108_move_battery_asset_path("Collected_square_battery/square_battery.usd"),
                    scale=(0.3, 0.3, 0.3)),
        )

        self.scene.charger_1 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Charger/AAA/Group_8558888_26_121/Group_8558888_32_485/Obj3d66_8558888_220_690/Obj3d66_8558888_220_690",
        )

        self.scene.charger_2 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Charger/AAA/Group_8558888_26_121/Group_8558888_32_485/Obj3d66_8558888_221_927/Obj3d66_8558888_221_927",
        )

        self.scene.charger_3 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Charger/AAA/Group_8558888_26_121/Obj3d66_8558888_231_849/Obj3d66_8558888_231_849",
        )

        self.scene.handle = RigidObjectCfg(
            # prim_path="{ENV_REGEX_NS}/Box/box/node_f88004b_1474_4939_a382_51d08805f726/mesh_d9b7586_bd71_481d_933e_cc9c653e51b7",
            prim_path="{ENV_REGEX_NS}/Box/box/node_f88004b_1474_4939_a382_51d08805f726/mesh_f88004b_1474_4939_a382_51d08805f726",
        )

        # Set actions for the specific robot type (ur5)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["shoulder.*", "elbow.*", "wrist.*"], scale=0.5, use_default_offset=True
        )

        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["finger_joint_.*", "left_inner_finger_joint", "right_inner_finger_joint"],
            open_command_expr={"finger_joint_.*": 0.0, "left_inner_finger_joint": -0.785, "right_inner_finger_joint": -0.785},
            close_command_expr={"finger_joint_.*": 0.7, "left_inner_finger_joint": -0.785, "right_inner_finger_joint": -0.785},
        )

        battery_properties = RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
            max_angular_velocity=50.0,
            max_linear_velocity=20.0,
            max_depenetration_velocity=1.0,
            disable_gravity=False,
        )


        desk_properties = RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=True,
        )

        # Collision tuning experiment 1: change only the grasped battery mass.
        mass_properties = MassPropertiesCfg(mass=0.005)

        self.scene.battery_0 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Battery_0",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[1.0, -3.28, 2.845], rot=[0, 0, -0.70711, 0.70711]),
            # init_state=RigidObjectCfg.InitialStateCfg(pos=[1.52, -3.28, 2.845], rot=[0, 0, -0.70711, 0.70711]),
            spawn=UsdFileCfg(usd_path=c108_move_battery_asset_path("battery/battery_blue.usd"),
                             scale=(0.052, 0.052, 0.052),
                             rigid_props=battery_properties,
            ),
        )

        self.scene.battery_1 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Battery_1",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[1.53301, -2.8, 2.81], rot=[0, 0, -0.70711, 0.70711]),
            spawn=UsdFileCfg(usd_path=c108_move_battery_asset_path("battery/battery_blue.usd"),
                             scale=(0.052, 0.052, 0.052),
                             rigid_props=battery_properties,
            ),
        )

        self.scene.battery_2 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Battery_2",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[1.50, -2.9, 2.81], rot=[0, 0, -0.70711, 0.70711]),
            spawn=UsdFileCfg(usd_path=c108_move_battery_asset_path("battery/battery_blue.usd"),
                             scale=(0.052, 0.052, 0.052),
                             rigid_props=battery_properties,
            ),
        )

        self.scene.battery = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Battery",
            # init_state=RigidObjectCfg.InitialStateCfg(pos=[1.212, -3.15, 2.735], rot=[1, 0, 0, 0]),
            init_state=RigidObjectCfg.InitialStateCfg(pos=[1.212, -3.3, 2.735], rot=[1, 0, 0, 0]),
            spawn=UsdFileCfg(usd_path=c108_move_battery_asset_path("square_battery/sqr_batterty_merged.usd"),
                             scale=(0.2, 0.2, 0.3),
                             rigid_props=battery_properties,
                             mass_props=mass_properties,
            ),
        )

        self.scene.desk = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Desk",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.73461, -2.82622, 1.82532], rot=[0, 0, 0, 1]),
            spawn=UsdFileCfg(usd_path=c108_env_asset_path("Collected_Desk/Desk.usd"),
                             scale=(1, 1, 1),
                             rigid_props=desk_properties,
            ),
        )

        # 末端执行器跟踪坐标系配置
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/ur5/base_link",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/ur5/gripper/base_link_gripper",
                    name="end_effector",
                    offset=OffsetCfg(
                        pos=[0.0, 0.0, 0.0],
                    ),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/ur5/gripper/right_inner_finger",
                    name="rightfinger",
                    offset=OffsetCfg(
                        pos=(0.15, 0.0425, 0.0),
                    ),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/ur5/gripper/left_inner_finger",
                    name="leftfinger",
                    offset=OffsetCfg(
                        pos=(0.15, -0.0425, 0.0),
                    ),
                ),
            ],
        )

         # add frontcemaera
        # self.scene.topcamera = CameraCfg(
        #     prim_path="{ENV_REGEX_NS}/TopCamera",
        #     spawn=PinholeCameraCfg(vertical_aperture=None, focal_length=28),
        #     offset=CameraCfg.OffsetCfg(
        #         pos=(1.175, -3.7, 4.04),
        #         rot=(0.99027, 0.13917, 0, 0),
        #         convention="opengl",
        #     ),
        #     width=224,
        #     height=224,
        #     data_types=["rgb"],
        #     debug_vis=True,
        # )
        self.scene.topcamera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/TopCamera",
            spawn=PinholeCameraCfg(vertical_aperture=None, focal_length=28),
            offset=CameraCfg.OffsetCfg(
                pos=(1.56388, -2.98136, 3.62789),
                rot=(0.1873, -0.0163, -0.2186, -0.9577),
                convention="opengl",
            ),
            width=224,
            height=224,
            data_types=["rgb"],
            debug_vis=False,
        )

        # add sidecamera
        self.scene.sidecamera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/SideCamera",
            spawn=PinholeCameraCfg(vertical_aperture=None, focal_length=23),
            offset=CameraCfg.OffsetCfg(
                pos=(0.07763, -3.7, 3.63566),
                rot=(0.57923, 0.40558, -0.40558, -0.57923),
                convention="opengl",
            ),
            width=224,
            height=224,
            data_types=["rgb"],
            debug_vis=False,
        )

        # add wristcamera
        self.scene.wristcamera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/ur5/wrist_3_link/WristCamera",
            spawn=PinholeCameraCfg(vertical_aperture=None, focal_length=12.5),
            offset=CameraCfg.OffsetCfg(
                pos=(-0.07, 0.0, 0.0),
                rot=(0, 0.70711, -0.70711, 0),
                convention="opengl",
            ),
            width=224,
            height=224,
            data_types=["rgb"],
            debug_vis=False,
        )

        # add contact_sensor
        self.scene.contact_sensor = ContactSensorCfg(
            track_air_time=True,
            prim_path="{ENV_REGEX_NS}/Box/box/node_f88004b_1474_4939_a382_51d08805f726/mesh_f88004b_1474_4939_a382_51d08805f726",
            force_threshold=0.1,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/ur5/gripper/right_inner_finger", "{ENV_REGEX_NS}/Robot/ur5/gripper/left_inner_finger"],
            update_period=0.2,
        )
