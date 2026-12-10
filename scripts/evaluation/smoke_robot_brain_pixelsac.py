#!/usr/bin/env python3
"""Exercise the actual shared-memory server and battery skill without Brain planning."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from robot_brain_system.bootstrap import activate_local_extensions

activate_local_extensions()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "logs/pixelsac_server_smoke.json")
    args = parser.parse_args()
    if not 1 <= args.steps <= 15:
        parser.error("steps must be between 1 and 15")
    if (Path(sys.prefix) / "conda-meta").is_dir():
        os.environ["CONDA_PREFIX"] = sys.prefix
    from robot_brain_system.utils.config_utils import load_config
    from robot_brain_system.core.isaac_simulator import IsaacSimulator
    from robot_brain_system.core.types import Action
    from robot_brain_system.skills.manipulation_skills import AssembleBattery
    from robot_brain_system.ui.console import global_console

    # This CLI has no GUI event loop to display the console's queued messages.
    global_console.log = lambda category, message, *a, **kw: print(f"[{category}] {message}", flush=True)

    cfg = load_config(config_path=ROOT / "robot_brain_system/conf/config.yaml", return_dict=True,
                      overrides=["simulator.headless=true", f"skills.assemble_battery.port={args.port}"])
    sim_cfg = cfg["simulator"]
    sim_cfg["skills"] = cfg["skills"]
    simulator = IsaacSimulator(sim_config=sim_cfg)
    skill = None
    try:
        if not simulator.initialize():
            raise RuntimeError("Shared-memory simulator initialization failed")
        for command in ({"command": "set_box_joint", "box_name": "box", "target_joint_pos": 0.0},
                        {"command": "reset_battery_drop_detector"}):
            response = simulator._send_command_and_recv(command)
            if not response or not response.get("success"):
                raise RuntimeError(f"Server preparation failed: {response}")
        observation = simulator.get_current_observation()
        if observation is None or tuple(observation.data["rl_policy"].shape) != (1, 57):
            raise RuntimeError("Server did not return the 57D actor observation")
        if observation.data["rl_policy"].device.type != "cpu":
            raise RuntimeError("Shared-memory actor observations must be CPU tensors")
        skill = AssembleBattery(policy_device="cpu", _skill_config=cfg["skills"]["assemble_battery"])
        skill.initialize(simulator)
        action = skill.select_action(observation.data)
        if tuple(action.data.shape) != (1, 15, 7):
            raise RuntimeError("Battery skill did not return a 15-step action chunk")
        for index in range(args.steps):
            result = simulator.step_env(Action(action.data[:, index], metadata={"skill_name": "assemble_battery"}))
            if result is None:
                raise RuntimeError("Server step failed")
        report = {"ready": True, "backend": skill.backend, "steps": args.steps,
                  "rl_policy_shape": list(result[0].data["rl_policy"].shape),
                  "policy_metrics": action.metadata["policy_metrics"], "last_info": result[-1]}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        if skill is not None:
            skill.cleanup()
        simulator.shutdown()


if __name__ == "__main__":
    main()
