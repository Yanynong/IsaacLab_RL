#!/usr/bin/env python3
"""Check noise transport against a running VLA using a saved real observation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from robot_brain_system.policies.battery_pixelsac_policy import FrozenVLAClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True, help="vla_observation.npz from the simulator smoke test")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    args = parser.parse_args()
    client = FrozenVLAClient(args.host, args.port)
    try:
        print(client.check_shared_noise_support())
        with np.load(args.observation, allow_pickle=False) as saved:
            payload = {key: saved[key].copy() for key in ("top", "right", "left", "state", "ctrl_freqs")}
        payload.update(instruction="assemblebattery", seed=101)
        zero = np.zeros((1, 30, 7), np.float32)
        payload["initial_noisy_action"] = zero
        first = client.predict_action(payload)
        second = client.predict_action(payload)
        np.testing.assert_allclose(first, second, atol=1e-5, rtol=1e-5)
        payload["initial_noisy_action"] = np.full_like(zero, 0.75)
        different = client.predict_action(payload)
        if np.allclose(first, different, atol=1e-6, rtol=1e-6):
            raise AssertionError("Different noise did not change actions; inspect noise injection")
        payload.pop("initial_noisy_action")
        client.predict_action(payload)
        for invalid in (np.zeros((1, 7), np.float32), np.full_like(zero, np.nan)):
            payload["initial_noisy_action"] = invalid
            try:
                client.predict_action(payload)
            except Exception as error:
                if getattr(getattr(error, "response", None), "status_code", None) != 422:
                    raise
            else:
                raise AssertionError("Invalid noise was accepted")
        print("VLA noise interface OK: deterministic, sensitive to noise, legacy and validation checked")
    finally:
        client.close()


if __name__ == "__main__":
    main()
