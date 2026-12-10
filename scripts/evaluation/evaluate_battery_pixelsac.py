#!/usr/bin/env python3
"""Smoke test or matched single-attempt PixelSAC/VLA evaluation without Brain retries."""
from pathlib import Path
import argparse
from datetime import datetime
import json
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from robot_brain_system.bootstrap import activate_local_extensions

activate_local_extensions()
from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "zero", "learned", "both"), default="smoke")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=3, help="Control steps for smoke mode")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--alpha", type=float, default=0.25, help="Learned-noise weight; 1 restores the unblended actor")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "logs/pixelsac_evaluation" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, enable_cameras=True)
    args = parser.parse_args()
    if args.episodes <= 0 or args.steps <= 0:
        parser.error("episodes and steps must be positive")
    if not 0 <= args.alpha <= 1:
        parser.error("alpha must be within [0,1]")
    if args.gui:
        args.headless = False
    launcher = AppLauncher(args)
    app = launcher.app
    env = None
    client = None
    try:
        import gymnasium as gym
        import numpy as np
        import torch
        import isaaclab
        import isaaclab_tasks
        from isaaclab_tasks.utils import parse_env_cfg
        from isaaclab_tasks.manager_based.manipulation.move_battery.mdp.pixelsac_terminations import (
            battery_placed_stable_no_velocity, battery_far_from_closed_gripper, battery_release_failed,
            reset_pixelsac_episode_state,
        )
        from robot_brain_system.policies.battery_pixelsac_policy import (
            BatteryPixelSACPolicy, FrozenVLAClient, build_vla_payload, pixel_observation,
        )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.mode != "smoke" and (args.output_dir / "episodes.jsonl").exists():
            raise FileExistsError("Choose a new output directory to keep evaluation runs separate")
        config = parse_env_cfg("Isaac-Move-Battery-UR5-IK-Rel-PixelSAC", device=args.device, num_envs=1)
        config.seed = args.seed
        config.events.reset_boxjoint_position.params["target_joint_pos"] = 0.0
        env = gym.make("Isaac-Move-Battery-UR5-IK-Rel-PixelSAC", cfg=config)
        base = env.unwrapped
        print(f"[IMPORT] isaaclab={isaaclab.__file__}; tasks={isaaclab_tasks.__file__}", flush=True)

        def reset(seed):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            obs, _ = env.reset(seed=seed)
            reset_pixelsac_episode_state(base)
            pixel_observation(obs)
            return obs

        obs = reset(args.seed)
        payload = build_vla_payload(obs)
        np.savez_compressed(args.output_dir / "vla_observation.npz", **{
            key: payload[key] for key in ("top", "right", "left", "state", "ctrl_freqs")})
        if args.mode == "smoke":
            actor = BatteryPixelSACPolicy(alpha=args.alpha)
            for _ in range(args.steps):
                actor.noise(obs)
                obs, _, terminated, truncated, _ = env.step(torch.zeros((1, 7), device=base.device))
                if bool(terminated[0]) or bool(truncated[0]):
                    raise RuntimeError("Deployment environment unexpectedly auto-reset")
                pixel_observation(obs)
            result = {"mode": "smoke", "control_steps": args.steps,
                      "noise_alpha": args.alpha,
                      "rl_policy_shape": list(obs["rl_policy"].shape),
                      "joint_names": base.scene["robot"].joint_names,
                      "actor_sha256": actor.actor_sha256,
                      "local_isaaclab": isaaclab.__file__, "local_tasks": isaaclab_tasks.__file__}
            print(json.dumps(result, indent=2), flush=True)
        else:
            client = FrozenVLAClient(args.host, args.port)
            capabilities = client.check_shared_noise_support()
            modes = ("zero", "learned") if args.mode == "both" else (args.mode,)
            rows = []
            policies = {mode: BatteryPixelSACPolicy(noise_mode=mode, alpha=args.alpha) for mode in modes}
            max_steps = round(30.0 / base.step_dt)
            for mode in modes:
                for episode in range(args.episodes):
                    obs = reset(args.seed + episode)
                    started = time.monotonic()
                    steps = queries = 0
                    reason = "time_out"
                    done = False
                    latencies = []
                    while not done and steps < max_steps:
                        if not app.is_running():
                            raise RuntimeError("Simulation closed before evaluation completed")
                        payload = build_vla_payload(obs)
                        payload["initial_noisy_action"] = policies[mode].noise(obs)
                        # Match noise/sampler reproducibility across the two conditions.
                        payload["seed"] = args.seed + episode
                        chunk = client.predict_action(payload)
                        latencies.append(client.last_latency_ms)
                        queries += 1
                        for index in range(min(15, max_steps - steps)):
                            obs, _, _, _, _ = env.step(torch.as_tensor(chunk[:, index], device=base.device))
                            steps += 1
                            if bool(battery_placed_stable_no_velocity(base)[0]):
                                reason, done = "success", True
                            elif bool(battery_far_from_closed_gripper(base)[0]):
                                reason, done = "battery_dropped", True
                            elif bool(battery_release_failed(base)[0]):
                                reason, done = "battery_release_failed", True
                            if done:
                                break
                    row = {"condition": mode, "episode": episode + 1, "seed": args.seed + episode,
                           "success": reason == "success", "reason": reason, "steps": steps,
                           "queries": queries, "wall_seconds": time.monotonic() - started,
                           "mean_vla_ms": float(np.mean(latencies))}
                    rows.append(row)
                    with (args.output_dir / "episodes.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
            summaries = {mode: {"episodes": args.episodes,
                                "success_rate": sum(r["success"] for r in rows if r["condition"] == mode) / args.episodes}
                         for mode in modes}
            result = {"seed": args.seed, "episodes_per_condition": args.episodes,
                      "noise_alpha": args.alpha, "success_predicate": "COM_in_training_box_and_open_gripper_10_steps_no_velocity",
                      "single_attempt": True, "simulation_limit_seconds": 30,
                      "vla": capabilities, "summaries": summaries,
                      "actor_sha256": next(iter(policies.values())).actor_sha256}
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        if client is not None:
            client.close()
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
