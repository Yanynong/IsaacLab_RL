# # Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# # All rights reserved.
# #
# # SPDX-License-Identifier: BSD-3-Clause

# """Script to play and evaluate a trained policy from robomimic."""

# """Launch Isaac Sim Simulator first."""

# import argparse
# import numpy as np

# from isaaclab.app import AppLauncher

# # add argparse arguments
# parser = argparse.ArgumentParser(description="Evaluate robomimic policy for Isaac Lab environment.")
# parser.add_argument(
#     "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
# )
# parser.add_argument("--task", type=str, default=None, help="Name of the task.")
# parser.add_argument("--horizon", type=int, default=800, help="Step horizon of each rollout.")
# parser.add_argument("--num_rollouts", type=int, default=1, help="Number of rollouts.")
# parser.add_argument("--seed", type=int, default=101, help="Random seed.")

# # append AppLauncher cli args
# AppLauncher.add_app_launcher_args(parser)
# # parse the arguments
# args_cli = parser.parse_args()

# # launch omniverse app
# app_launcher = AppLauncher(args_cli)
# simulation_app = app_launcher.app

# """Rest everything follows."""

# import gymnasium as gym
# import torch

# import robomimic.utils.file_utils as FileUtils
# import robomimic.utils.torch_utils as TorchUtils

# from isaaclab_tasks.utils import parse_env_cfg

# import requests # 用于发送 HTTP 请求
# import msgpack
# import msgpack_numpy as msgnp

# msgnp.patch()


# SERVER_URL = "http://localhost:8000/act"


# def rollout(env, horizon, device):
#     obs_dict, _ = env.reset()

#     for i in range(horizon):
#         # prepare payload
#         head_image_np = obs_dict["policy"]["camera_wrist"]      # 期望是 (H, W, 3) 的 numpy.uint8 数组
#         right_wrist_image_np = obs_dict["policy"]["camera_side"] # 期望是 (H, W, 3) 的 numpy.uint8 数组
#         proprio_state_np = obs_dict["policy"]["joint_pos"]       # 期望是 (N,) 的 numpy.float32 数组, N是状态维度
#         task_instruction = "Grasp the spanner inside the box"
#         control_frequency = np.array([10.0], dtype=np.float32)
        
#         payload = {
#             "top": head_image_np.detach().cpu().numpy().squeeze(),  # 转换为 numpy 数组
#             "right": right_wrist_image_np.detach().cpu().numpy().squeeze(),
#             "instruction": task_instruction,
#             "state": proprio_state_np.detach().cpu().numpy()[:,0:7],
#             "ctrl_freqs": control_frequency,
#         }
        
#         # pack the payload using msgpack
#         packed_payload = msgpack.packb(payload, use_bin_type=True)
        
#         # send the request to the server
#         response = requests.post(SERVER_URL, data=packed_payload, headers={'Content-Type': 'application/msgpack'})
        
#         # check if the request was successful
#         if response.status_code == 200:
#             actions = msgpack.unpackb(response.content, raw=False)
#             actions_tensor = torch.from_numpy(actions).to(device)
#         else:
#             print("Error from server:", response.json())
#             break

#         # Apply actions
#         obs_dict, _, terminated, truncated, _ = env.step(actions_tensor)

#         if terminated:
#             return True
#         elif truncated:
#             return False

#     return False


# def main():
#     """Run a trained policy from robomimic with Isaac Lab environment."""
    
#     # parse configuration
#     env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=not args_cli.disable_fabric)
            
#     # Set observations to dictionary mode for Robomimic
#     env_cfg.observations.policy.concatenate_terms = False

#     # Set termination conditions
#     env_cfg.terminations.time_out = None

#     # Disable recorder
#     env_cfg.recorders = None

#     # Create environment
#     env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

#     # Set seed
#     torch.manual_seed(args_cli.seed)
#     env.seed(args_cli.seed)

#     # Acquire device
#     device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    
#     # Run policy
#     results = []
#     for trial in range(args_cli.num_rollouts):
#         print(f"[INFO] Starting trial {trial}")
#         terminated, traj = rollout(env, args_cli.horizon, device=device)
#         results.append(terminated)
#         print(f"[INFO] Trial {trial}: {terminated}\n")

#     print(f"\nSuccessful trials: {results.count(True)}, out of {len(results)} trials")
#     print(f"Success rate: {results.count(True) / len(results)}")
#     print(f"Trial Results: {results}\n")

#     env.close()


# if __name__ == "__main__":
#     # run the main function
#     main()
#     # close sim app
#     simulation_app.close()


# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play and evaluate a trained policy from robomimic."""

"""Launch Isaac Sim Simulator first."""

import argparse
import numpy as np

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Evaluate robomimic policy for Isaac Lab environment.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=101, help="Random seed.")
parser.add_argument("--num_rollouts", type=int, default=10, help="Number of automatic rollout trials. Set <= 0 to run forever.")
parser.add_argument("--action_chunk_size", type=int, default=30, help="Action chunk size for prediction.")
parser.add_argument("--replan_interval", type=int, default=15, help="Replan interval in steps.")
parser.add_argument(
    "--reset_after_steps",
    type=int,
    default=1200,
    help="Reset the environment and start a new trial after this many steps. Set <= 0 to disable.",
)
parser.add_argument(
    "--simulate_battery_slip",
    action="store_true",
    default=True,
    help="Enable the battery reset-and-regrasp validation after the battery has been lifted. Enabled by default in this script.",
)
parser.add_argument(
    "--slip_after_lift_steps",
    type=int,
    default=60,
    help="Number of lifted steps to wait before injecting the slip.",
)
parser.add_argument(
    "--slip_min_lift",
    type=float,
    default=0.05,
    help="Minimum battery lift height above reset pose before the slip timer starts.",
)
parser.add_argument(
    "--success_hold_steps",
    type=int,
    default=10,
    help="Number of consecutive battery_stacked steps required after a simulated slip.",
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import robomimic.utils.torch_utils as TorchUtils

from isaaclab_tasks.utils import parse_env_cfg

import requests # 用于发送 HTTP 请求
import msgpack
import msgpack_numpy as msgnp

msgnp.patch()


SERVER_URL = "http://0.0.0.0:2000/act"


class ActionBuffer:
    """Buffer to manage predicted action sequences with sliding window."""
    
    def __init__(self, action_chunk_size, replan_interval):
        self.action_chunk_size = action_chunk_size
        self.replan_interval = replan_interval
        self.buffer = None
        self.current_idx = 0
        
    def is_empty(self):
        """Check if buffer is empty or exhausted."""
        return self.buffer is None or self.current_idx >= len(self.buffer)
    
    def needs_replan(self, step):
        """Check if it's time to replan based on step count."""
        return step % self.replan_interval == 0 or self.is_empty()
    
    def update(self, new_actions):
        """Update buffer with new action sequence."""
        self.buffer = new_actions
        self.current_idx = 0

    def clear(self):
        """Clear any buffered actions so the next step replans."""
        self.buffer = None
        self.current_idx = 0
    
    def get_current_action(self):
        """Get current action and advance pointer."""
        if self.is_empty():
            return None
        action = self.buffer[self.current_idx]
        self.current_idx += 1
        return action
    
    def get_remaining_steps(self):
        """Get remaining steps in current buffer."""
        if self.buffer is None:
            return 0
        return len(self.buffer) - self.current_idx


class BatterySlipRecoveryMonitor:
    """Inject one deterministic battery slip and detect recovery success."""

    def __init__(self, enabled, slip_after_lift_steps, slip_min_lift, success_hold_steps):
        self.enabled = enabled
        self.slip_after_lift_steps = max(0, slip_after_lift_steps)
        self.slip_min_lift = slip_min_lift
        self.success_hold_steps = max(1, success_hold_steps)
        self.initial_battery_z = None
        self.initial_battery_pose = None
        self.initial_robot_joint_pos = None
        self.initial_robot_joint_vel = None
        self.lifted_steps = 0
        self.slip_triggered = False
        self.success_steps = 0

    def reset(self, env):
        if not self.enabled:
            return
        # Capture the baseline after the first post-reset physics step, when scene tensors are fresh.
        self.initial_battery_z = None
        self.initial_battery_pose = None
        self.initial_robot_joint_pos = None
        self.initial_robot_joint_vel = None
        self.lifted_steps = 0
        self.slip_triggered = False
        self.success_steps = 0

    def maybe_trigger_slip(self, env, step):
        if not self.enabled or self.slip_triggered:
            return False

        battery = env.scene["battery"]
        robot = env.scene["robot"]
        battery_pos = battery.data.root_pos_w
        if self.initial_battery_z is None:
            self.initial_battery_z = battery_pos[:, 2].clone()
            self.initial_battery_pose = torch.cat((battery_pos.clone(), battery.data.root_quat_w.clone()), dim=-1)
            self.initial_robot_joint_pos = robot.data.joint_pos.clone()
            self.initial_robot_joint_vel = robot.data.joint_vel.clone()
            return False

        ee_frame = env.scene["ee_frame"]
        lifted = battery_pos[:, 2] > self.initial_battery_z + self.slip_min_lift

        target_pos_w = ee_frame.data.target_pos_w
        ee_pos = target_pos_w[:, 0, :]
        dist_to_ee = torch.linalg.norm(battery_pos - ee_pos, dim=1)
        if target_pos_w.shape[1] >= 3:
            finger_pos = target_pos_w[:, 1:3, :]
            dist_to_fingers = torch.linalg.norm(finger_pos - battery_pos[:, None, :], dim=2).min(dim=1).values
        else:
            dist_to_fingers = dist_to_ee

        near_gripper = (dist_to_ee < 0.20) | (dist_to_fingers < 0.16)
        grasp_lifted = lifted & near_gripper
        if bool(torch.any(grasp_lifted)):
            self.lifted_steps += 1
            if self.lifted_steps == 1:
                print(f"[SLIP] Lifted grasp detected at step {step}; waiting {self.slip_after_lift_steps} steps")
        else:
            self.lifted_steps = 0

        if self.lifted_steps < self.slip_after_lift_steps:
            return False

        pose = self.initial_battery_pose.clone()

        velocity = torch.zeros((pose.shape[0], 6), device=env.device)

        battery.write_root_pose_to_sim(pose)
        battery.write_root_velocity_to_sim(velocity)

        if self.initial_robot_joint_pos is not None and self.initial_robot_joint_vel is not None:
            robot.write_joint_state_to_sim(self.initial_robot_joint_pos.clone(), self.initial_robot_joint_vel.clone())
            robot.set_joint_position_target(self.initial_robot_joint_pos.clone())
            env.action_manager.reset()
            env.scene.write_data_to_sim()
            env.sim.forward()
            if env.sim.has_rtx_sensors():
                env.sim.render()

        self.slip_triggered = True
        self.success_steps = 0
        print(f"[SLIP] Triggered at step {step}; battery reset to initial pose")
        return True

    def check_success(self, env, step):
        if not self.enabled or not self.slip_triggered:
            return False

        stacked = self._battery_stacked(env)
        if bool(torch.all(stacked)):
            self.success_steps += 1
        else:
            self.success_steps = 0

        if self.success_steps >= self.success_hold_steps:
            print(f"[SUCCESS] Battery placed in toolbox after reset-and-regrasp at step {step}")
            return True
        return False

    def _battery_stacked(self, env):
        robot = env.scene["robot"]
        battery = env.scene["battery"]

        charger_pos_local = torch.tensor([1.52645, -3.35, 2.79005], device=env.device)
        charger_pos_w = env.scene.env_origins[:, :3] + charger_pos_local
        pos_diff = battery.data.root_pos_w - charger_pos_w

        x_aligned = torch.abs(pos_diff[:, 0] - (-0.0522)) < 0.005
        y_aligned = torch.abs(pos_diff[:, 1] - (-0.0553)) < 0.005
        z_aligned = torch.abs(pos_diff[:, 2] - (-0.0008)) < 0.005
        stacked = x_aligned & y_aligned & z_aligned

        gripper_open_val = torch.tensor([-0.03], device=env.device)
        gripper1_open = robot.data.joint_pos[:, -1] - gripper_open_val < 0.005
        gripper2_open = robot.data.joint_pos[:, -2] - gripper_open_val < 0.005
        stacked = stacked & gripper1_open & gripper2_open

        if torch.any(stacked):
            print("Battery stacked")
        return stacked


# def send_action_request(obs_dict, task_instruction="openbox"):
def send_action_request(obs_dict, task_instruction="assemblebattery"):
    """Send observation to server and get action prediction."""
    # prepare payload - 3 cameras matching training config space_repack:
    #   cam_head_color      -> observation.images.camera_top   -> server key "top"
    #   cam_hand_right_color -> observation.images.camera_side  -> server key "right"
    #   cam_hand_left_color  -> observation.images.camera_wrist -> server key "left"
    camera_top_np = obs_dict["policy"]["camera_top"]
    camera_side_np = obs_dict["policy"]["camera_side"]
    camera_wrist_np = obs_dict["policy"]["camera_wrist"]
    proprio_state_np = obs_dict["policy"]["joint_pos"]       # 14维: 全部关节位置
    control_frequency = np.array([30.0], dtype=np.float32)
    
    payload = {
        "top": camera_top_np.detach().cpu().numpy().squeeze(),
        "right": camera_side_np.detach().cpu().numpy().squeeze(),
        "left": camera_wrist_np.detach().cpu().numpy().squeeze(),
        "instruction": task_instruction,
        "state": proprio_state_np.detach().cpu().numpy().reshape(1, -1),  # 14维 state，保持 batch 维度
        "ctrl_freqs": control_frequency,
    }
    
    # pack the payload using msgpack
    packed_payload = msgpack.packb(payload, use_bin_type=True)
    
    # send the request to the server
    response = requests.post(SERVER_URL, data=packed_payload, headers={'Content-Type': 'application/msgpack'})
    
    if response.status_code != 200:
        print(f"HTTP 状态码: {response.status_code}")
        print(f"服务器返回的原始内容: {response.text}") # 关键：看这里打印了什么
        return None
    
    # check if the request was successful
    if response.status_code == 200:
        actions = msgpack.unpackb(response.content, raw=False)
        return actions
    else:
        print("Error from server:", response.json())
        return None


def rollout(env, device, action_chunk_size, replan_interval, reset_after_steps, slip_monitor):
    """Run rollout with sliding window action prediction."""
    obs_dict, _ = env.reset()
    
    # Initialize action buffer
    action_buffer = ActionBuffer(action_chunk_size, replan_interval)
    slip_monitor.reset(env)
    step = 0
    
    while True:
        if reset_after_steps > 0 and step >= reset_after_steps:
            print(f"[INFO] Reached reset_after_steps={reset_after_steps}. Resetting for next trial.")
            return "step_limit"

        # Check if we need to replan
        if action_buffer.needs_replan(step):
            print(f"[DEBUG] Step {step}: Replanning - buffer remaining: {action_buffer.get_remaining_steps()}")
            
            # Get new action sequence from server
            actions_np = send_action_request(obs_dict)
            if actions_np is None:
                print("[ERROR] Failed to get actions from server")
                return "server_error"
                
            # Convert to tensor and update buffer
            actions_tensor = torch.from_numpy(actions_np.copy()).to(device)
            action_buffer.update(actions_tensor)
        
        # Get current action from buffer
        action = action_buffer.get_current_action()
        if action is None:
            print("[ERROR] No action available from buffer")
            return "empty_buffer"
        
        # Apply action
        obs_dict, _, terminated, truncated, _ = env.step(action.unsqueeze(0))

        if slip_monitor.maybe_trigger_slip(env, step):
            action_buffer.clear()
            obs_dict = env.observation_manager.compute()
            print("[SLIP] Refreshed observations after reset")
            print("[SLIP] Cleared action buffer for replan")

        if slip_monitor.check_success(env, step):
            return "success_after_slip"
        
        # Print debug info periodically
        if step % 50 == 0:
            buffer_len = 0 if action_buffer.buffer is None else len(action_buffer.buffer)
            print(f"[DEBUG] Step {step}: Using action {action_buffer.current_idx-1}/{buffer_len} from buffer")

        step += 1


def main():
    """Run a trained policy from robomimic with Isaac Lab environment."""
    
    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=not args_cli.disable_fabric)
            
    # Set observations to dictionary mode for Robomimic
    env_cfg.observations.policy.concatenate_terms = False

    # Set termination conditions
    env_cfg.terminations.time_out = None

    # Disable recorder
    env_cfg.recorders = None

    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # Set seed
    torch.manual_seed(args_cli.seed)
    env.seed(args_cli.seed)

    # Acquire device
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    
    # Print configuration
    print(f"[CONFIG] Action chunk size: {args_cli.action_chunk_size}")
    print(f"[CONFIG] Replan interval: {args_cli.replan_interval}")
    print(f"[CONFIG] Reset after steps: {args_cli.reset_after_steps}")
    print(f"[CONFIG] Num rollouts: {args_cli.num_rollouts}")
    print(f"[CONFIG] Simulate battery reset-and-regrasp: {args_cli.simulate_battery_slip}")
    if args_cli.simulate_battery_slip:
        print(f"[CONFIG] Slip after lifted steps: {args_cli.slip_after_lift_steps}")
        print(f"[CONFIG] Slip min lift: {args_cli.slip_min_lift}")
        print(f"[CONFIG] Success hold steps: {args_cli.success_hold_steps}")
    if args_cli.reset_after_steps > 0:
        print("[CONFIG] Automatic reset is enabled. Press Ctrl+C to stop.")

    slip_monitor = BatterySlipRecoveryMonitor(
        enabled=args_cli.simulate_battery_slip,
        slip_after_lift_steps=args_cli.slip_after_lift_steps,
        slip_min_lift=args_cli.slip_min_lift,
        success_hold_steps=args_cli.success_hold_steps,
    )
    
    # Run automatic policy trials and collect success statistics.
    trial = 0
    success_count = 0
    finish_reason_counts = {}
    target_trials = args_cli.num_rollouts

    try:
        while target_trials <= 0 or trial < target_trials:
            print(f"\n[INFO] Starting trial {trial}")
            finish_reason = rollout(
                env,
                device,
                args_cli.action_chunk_size,
                args_cli.replan_interval,
                args_cli.reset_after_steps,
                slip_monitor,
            )

            trial += 1
            finish_reason_counts[finish_reason] = finish_reason_counts.get(finish_reason, 0) + 1
            if finish_reason == "success_after_slip":
                success_count += 1

            success_rate = success_count / trial if trial > 0 else 0.0
            target_text = "inf" if target_trials <= 0 else str(target_trials)
            print(f"[INFO] Trial {trial - 1} finished. Reason: {finish_reason}")
            print(
                f"[STATS] success={success_count}/{trial} "
                f"rate={success_rate:.3f} target_trials={target_text} reasons={finish_reason_counts}"
            )
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user; printing final statistics.")

    final_rate = success_count / trial if trial > 0 else 0.0
    print(f"\n[INFO] Total trials run: {trial}")
    print(f"[INFO] Successful trials: {success_count}")
    print(f"[INFO] Success rate: {final_rate:.3f}")
    print(f"[INFO] Finish reasons: {finish_reason_counts}")

    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()