"""Inference networks copied from C108 PixelSAC; parameter names are checkpoint compatible.

Source: IsaacLab_C108/source/isaaclab_rl/isaaclab_rl/pixel_sac.py
SPDX-License-Identifier: BSD-3-Clause
"""
import torch
from torch import nn
from torch.distributions import Normal
import torch.nn.functional as F


class PixelEncoder(nn.Module):
    """The small JAXRL encoder: uint8 RGB -> four VALID 3x3 convs -> 50D."""
    def __init__(self, proprio_dim: int, latent_dim: int = 50):
        super().__init__()
        channels = (3, 32, 32, 32, 32)
        strides = (2, 1, 1, 1)
        self.convs = nn.ModuleList(
            nn.Conv2d(channels[i], channels[i + 1], 3, stride=strides[i], padding=0)
            for i in range(4)
        )
        # 64 -> 31 -> 29 -> 27 -> 25, hence 32*25*25.
        self.bottleneck = nn.Linear(32 * 25 * 25, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.proprio_dim = int(proprio_dim)
        self.output_dim = latent_dim + self.proprio_dim

    def forward(self, pixels: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        if pixels.ndim != 4 or pixels.shape[1] != 3:
            raise ValueError(f"pixels must be [B,3,H,W], got {tuple(pixels.shape)}")
        if proprio.ndim != 2 or proprio.shape[1] != self.proprio_dim:
            raise ValueError(f"proprio must be [B,{self.proprio_dim}], got {tuple(proprio.shape)}")
        x = pixels.float().div(255.0)
        for conv in self.convs:
            x = F.relu(conv(x))
        x = torch.tanh(self.norm(self.bottleneck(x.flatten(1))))
        return torch.cat((x, proprio.float()), dim=-1)


class SquashedGaussianActor(nn.Module):
    def __init__(self, proprio_dim: int, noise_dim: int, noise_bound: float, hidden_dims=(128, 128, 128)):
        super().__init__()
        self.encoder = PixelEncoder(proprio_dim)
        layers: list[nn.Module] = []
        last = self.encoder.output_dim
        for width in hidden_dims:
            layers += [nn.Linear(last, width), nn.ReLU()]
            last = width
        self.trunk = nn.Sequential(*layers)
        self.mean = nn.Linear(last, noise_dim)
        self.log_std = nn.Linear(last, noise_dim)
        self.noise_bound = float(noise_bound)

    def forward(self, pixels: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(self.encoder(pixels, proprio))
        return self.mean(h), self.log_std(h).clamp(-20, 2)

    def sample(self, pixels: torch.Tensor, proprio: torch.Tensor, deterministic=False) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(pixels, proprio)
        raw = mean if deterministic else mean + log_std.exp() * torch.randn_like(mean)
        action = torch.tanh(raw)
        # Change-of-variables correction includes the configured output scale.
        log_prob = Normal(mean, log_std.exp()).log_prob(raw).sum(-1, keepdim=True)
        log_prob -= torch.log(self.noise_bound * (1 - action.square()) + 1e-6).sum(-1, keepdim=True)
        return action * self.noise_bound, log_prob
