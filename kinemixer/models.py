"""KineMixer, the TSMixer controls and constant-velocity / constant-acceleration extrapolation.

Every network maps a standardized position history [B, 60, 3] to the standardized positions of the next H seconds [B, H, 3].
"""
import numpy as np
import torch
from torch import nn

HISTORY = 60
INPUTS = {"position": (), "relative": ("relative",), "velocity": ("velocity",), "relative+velocity": ("relative", "velocity")}


class MixerBlock(nn.Module):
    """Two residual MLPs: one along the 60 time steps, one along the channels."""

    def __init__(self, channels, d_model):
        super().__init__()
        self.temporal = nn.Sequential(nn.Linear(HISTORY, d_model), nn.ReLU(), nn.Linear(d_model, HISTORY))
        self.channel = nn.Sequential(nn.Linear(channels, d_model), nn.ReLU(), nn.Linear(d_model, channels))

    def forward(self, x):
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return x + self.channel(x)


class KineMixer(nn.Module):
    """Position and position relative to the last observation, embedded in C channels and mixed by L blocks.

    ``inputs`` selects the channel groups of the ablation; the proposed model uses "relative". The scales are the
    standard deviations of the added channels over the training histories (set_scales) and are stored in the checkpoint.
    """

    def __init__(self, horizon, inputs="relative", channels=32, d_model=128, layers=3):
        super().__init__()
        self.groups = INPUTS[inputs]
        self.register_buffer("relative_scale", torch.ones(3))
        self.register_buffer("velocity_scale", torch.ones(3))
        self.embed = nn.Linear(3 * (1 + len(self.groups)), channels)
        self.blocks = nn.ModuleList(MixerBlock(channels, d_model) for _ in range(layers))
        self.time = nn.Linear(HISTORY, horizon)
        self.out = nn.Linear(channels, 3)

    def set_scales(self, relative, velocity):
        self.relative_scale.copy_(torch.as_tensor(relative))
        self.velocity_scale.copy_(torch.as_tensor(velocity))

    def forward(self, x):
        last = x[:, -1:]
        added = dict(relative=(x - last) / self.relative_scale,
                     velocity=torch.diff(x, dim=1, prepend=x[:, :1]) / self.velocity_scale)
        z = self.embed(torch.cat([x, *(added[g] for g in self.groups)], dim=-1))
        for block in self.blocks:
            z = block(z)
        return self.out(self.time(z.transpose(1, 2)).transpose(1, 2)) + last


class TSMixer(nn.Module):
    """TSMixer on the three position channels; the output is added to the last observation."""

    def __init__(self, horizon, d_model=128, layers=3):
        super().__init__()
        self.blocks = nn.ModuleList(MixerBlock(3, d_model) for _ in range(layers))
        self.time = nn.Linear(HISTORY, horizon)

    def forward(self, x):
        z = x
        for block in self.blocks:
            z = block(z)
        return self.time(z.transpose(1, 2)).transpose(1, 2) + x[:, -1:]


def build(name, horizon, **settings):
    return dict(KineMixer=KineMixer, TSMixer=TSMixer)[name](horizon, **settings)


def extrapolate(history, horizon, order, window):
    """Least-squares constant velocity (order 1) or acceleration (order 2) through the last observation, in metres."""
    basis = lambda t: np.stack([t, .5 * t * t][:order], axis=1)
    fit = np.linalg.pinv(basis(np.arange(1. - window, 1.)))
    coefficients = np.einsum("ak,nkd->nad", fit, history[:, -window:] - history[:, -1:])
    return history[:, -1:] + np.einsum("ha,nad->nhd", basis(np.arange(1., horizon + 1)), coefficients)
