#!/usr/bin/env python3
"""CPU preflight for the local actor, training assets, and optional VLA service."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from robot_brain_system.policies.battery_pixelsac_policy import BatteryPixelSACPolicy, FrozenVLAClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--verify-assets", action="store_true")
    args = parser.parse_args()
    policy = BatteryPixelSACPolicy()
    with np.load(ROOT / "models/battery_pixelsac/reference_observation.npz", allow_pickle=False) as reference:
        obs = {"policy": {"camera_wrist": reference["pixels"][None]}, "rl_policy": reference["proprio"][None]}
        noise = policy.noise(obs)
        np.testing.assert_allclose(noise[:, 0, :], reference["expected_noise"], atol=1e-6, rtol=1e-6)
    print(f"Actor OK: {policy.checkpoint}, output={noise.shape}, sha256={policy.actor_sha256}")
    assets = ROOT / "source/isaaclab_assets/data/c108_battery"
    manifest = json.loads((assets / "manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        path = assets / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        if args.verify_assets and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Asset changed: {path}")
    print(f"Assets OK: {len(manifest['files'])} files (hash verification={args.verify_assets})")
    if args.service:
        client = FrozenVLAClient(args.host, args.port)
        try:
            print(json.dumps(client.check_shared_noise_support(), indent=2))
        finally:
            client.close()


if __name__ == "__main__":
    main()
