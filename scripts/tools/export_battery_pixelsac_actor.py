#!/usr/bin/env python3
"""Extract a small, weights_only-compatible inference artifact from a trusted local checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The source is a trusted local training checkpoint containing numpy replay state.
    payload = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    actor = {key: value.detach().cpu().clone() for key, value in payload["learner"]["actor"].items()}
    config = payload["config"]
    assert actor["trunk.0.weight"].shape[1] - 50 == 57, "Unexpected proprio dimension"
    assert actor["mean.weight"].shape[0] == 7
    assert config["shared_noise"]["noise_bound"] == 1.5
    assert config["shared_noise"]["execute_steps"] == 15
    assert config["pixel_sac"]["image_key"] == "camera_wrist"
    metadata = {"format_version": 1, "proprio_dim": 57, "noise_dim": 7,
                "noise_horizon": 30, "execute_steps": 15, "noise_bound": 1.5,
                "image_key": "camera_wrist", "image_size": 64,
                "source_checkpoint": str(args.checkpoint.resolve()), "counts": payload["counts"],
                "proprio_terms": [["actions", 7], ["joint_pos", 14], ["object", 26],
                                   ["eef_pos", 3], ["eef_quat", 4], ["gripper_pos", 2], ["handle_touch", 1]],
                "vla_model_path": "/home/yyn/AgiBot-World/go1_air_0417_battery/checkpoint-7000",
                "vla_stats_path": "/home/yyn/AgiBot-World/go1_air_0417_battery/dataset_stats.json",
                "training_vla_identity_verified": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor, "metadata": metadata}, args.output)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from robot_brain_system.policies.pixelsac_actor import SquashedGaussianActor

    network = SquashedGaussianActor(57, 7, 1.5).eval()
    network.load_state_dict(actor, strict=True)
    observation = payload["replay"]["items"][0][0]
    with torch.inference_mode():
        expected = network.sample(torch.as_tensor(observation["pixels"])[None],
                                  torch.as_tensor(observation["proprio"])[None], deterministic=True)[0]
    np.savez_compressed(args.output.with_name("reference_observation.npz"),
                        pixels=observation["pixels"], proprio=observation["proprio"],
                        expected_noise=expected.numpy())
    manifest = dict(metadata, actor_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_name("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {args.output} ({args.output.stat().st_size / 1024**2:.2f} MiB)")


if __name__ == "__main__":
    main()
