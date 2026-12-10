"""C108 actor/Gaussian noise mixing and the existing MsgPack VLA protocol."""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
import time

import msgpack
import msgpack_numpy
import numpy as np
import requests
import torch
import torch.nn.functional as F

from .pixelsac_actor import SquashedGaussianActor

REPO_ROOT = Path(__file__).resolve().parents[2]
PROPRIO_TERMS = (("actions", 7), ("joint_pos", 14), ("object", 26),
                ("eef_pos", 3), ("eef_quat", 4), ("gripper_pos", 2), ("handle_touch", 1))


def resolve_repo_path(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def pixel_observation(observations, *, image_key="camera_wrist"):
    """Match evaluate.py: bilinear -> round -> uint8, without augmentation."""
    image = torch.as_tensor(observations["policy"][image_key])
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4:
        raise ValueError(f"Expected batched RGB image, got {tuple(image.shape)}")
    if image.shape[-1] in (3, 4):
        image = image[..., :3].permute(0, 3, 1, 2)
    elif image.shape[1] != 3:
        raise ValueError(f"Expected RGB channels, got {tuple(image.shape)}")
    if image.shape[0] != 1:
        raise ValueError("Battery deployment supports exactly one environment")
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        raise ValueError("Camera pixels must be finite RGB values in [0,255]")
    pixels = F.interpolate(image.float(), (64, 64), mode="bilinear", align_corners=False).round().to(torch.uint8)
    proprio = torch.as_tensor(observations["rl_policy"], dtype=torch.float32)
    if proprio.ndim == 1:
        proprio = proprio.unsqueeze(0)
    if tuple(proprio.shape) != (1, 57) or not torch.isfinite(proprio).all():
        raise ValueError(f"Expected finite rl_policy [1,57], got {tuple(proprio.shape)}")
    return pixels, proprio


def build_vla_payload(observations, *, instruction="assemblebattery", ctrl_freq=30.0):
    group = observations["policy"]
    result = {}
    for key, remote_key in (("camera_top", "top"), ("camera_side", "right"), ("camera_wrist", "left")):
        value = torch.as_tensor(group[key]).detach().cpu().numpy()
        if value.ndim == 4 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
            raise ValueError(f"{key} must be uint8 HWC RGB, got {value.shape}/{value.dtype}")
        result[remote_key] = np.ascontiguousarray(value)
    state = torch.as_tensor(group["joint_pos"]).detach().cpu().numpy().astype(np.float32)
    if state.size != 14 or not np.isfinite(state).all():
        raise ValueError("VLA state must contain exactly 14 finite joint deltas")
    result.update(state=state.reshape(1, 14), instruction=instruction,
                  ctrl_freqs=np.array([ctrl_freq], dtype=np.float32))
    return result


class BatteryPixelSACPolicy:
    def __init__(self, checkpoint="models/battery_pixelsac/actor.pt", *, device="cpu", noise_mode="learned", alpha=1.0):
        if noise_mode not in ("learned", "zero"):
            raise ValueError("noise_mode must be learned or zero")
        self.device, self.noise_mode = torch.device(device), noise_mode
        self.alpha = float(alpha)
        if not math.isfinite(self.alpha) or not 0.0 <= self.alpha <= 1.0:
            raise ValueError("PixelSAC alpha must be finite and within [0,1]")
        self.checkpoint = resolve_repo_path(checkpoint)
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        expected = {"proprio_dim": 57, "noise_dim": 7, "noise_horizon": 30,
                    "execute_steps": 15, "noise_bound": 1.5, "image_key": "camera_wrist", "image_size": 64}
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"Actor metadata {key}: expected {value!r}, got {metadata.get(key)!r}")
        self.actor = SquashedGaussianActor(57, 7, 1.5).to(self.device)
        self.actor.load_state_dict(payload["actor"], strict=True)
        self.actor.eval()
        self.actor.requires_grad_(False)
        self.metadata = metadata
        self.actor_sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.last_metrics = {}

    def noise(self, observations):
        started = time.perf_counter()
        pixels, proprio = pixel_observation(observations)
        with torch.inference_mode():
            if self.noise_mode == "zero":
                noise = torch.zeros((1, 7), device=self.device)
            else:
                noise = self.actor.sample(pixels.to(self.device), proprio.to(self.device), deterministic=True)[0]
        if not torch.isfinite(noise).all() or torch.any(noise.abs() > 1.5):
            raise ValueError("Actor produced invalid shared noise")
        repeated = noise[:, None, :].repeat(1, 30, 1)
        if self.noise_mode == "learned" and self.alpha < 1.0:
            # Baseline VLA uses independent Gaussian noise over the full chunk.
            # Do not clip the mixture: Gaussian baseline noise has no 1.5 bound.
            baseline_noise = torch.randn_like(repeated)
            repeated = (1.0 - self.alpha) * baseline_noise + self.alpha * repeated
        self.last_metrics = {"actor_ms": (time.perf_counter() - started) * 1000,
                             "noise_mean": float(repeated.mean()), "noise_std": float(repeated.std()),
                             "rl_noise_mean": float(noise.mean()), "rl_noise_std": float(noise.std()),
                             "noise_mode": self.noise_mode, "noise_alpha": self.alpha}
        return repeated.cpu().numpy().astype(np.float32)


class FrozenVLAClient:
    def __init__(self, host="127.0.0.1", port=2000, *, timeout=60.0):
        self.url = f"http://{host}:{int(port)}/act"
        self.timeout = float(timeout)
        self.session = requests.Session()
        self.last_latency_ms = None

    def check_shared_noise_support(self):
        response = self.session.get(self.url.rsplit("/", 1)[0] + "/capabilities", timeout=self.timeout)
        response.raise_for_status()
        result = response.json()
        if result.get("initial_noisy_action") is not True or result.get("noise_shape") != [1, 30, 7]:
            raise RuntimeError("VLA server does not advertise compatible shared-noise support")
        return result

    def predict_action(self, payload):
        started = time.perf_counter()
        body = msgpack.packb(payload, default=msgpack_numpy.encode, use_bin_type=True)
        response = self.session.post(self.url, data=body,
                                     headers={"Content-Type": "application/msgpack"}, timeout=self.timeout)
        response.raise_for_status()
        action = msgpack.unpackb(response.content, object_hook=msgpack_numpy.decode, raw=False)
        action = np.asarray(action, dtype=np.float32)
        if action.shape == (30, 7):
            action = action[None]
        if action.shape != (1, 30, 7) or not np.isfinite(action).all():
            raise ValueError(f"Expected finite VLA action [1,30,7], got {action.shape}")
        self.last_latency_ms = (time.perf_counter() - started) * 1000
        return action

    def close(self):
        self.session.close()


@lru_cache(maxsize=4)
def cached_battery_policy(checkpoint, device="cpu", noise_mode="learned", alpha=1.0):
    """Reuse loaded inference weights across skill attempts."""
    return BatteryPixelSACPolicy(checkpoint, device=device, noise_mode=noise_mode, alpha=alpha)
