"""
Res-MLP models with and without RMSNorm for studying
Hessian top eigenvalue scaling with width and depth on MNIST.

Residual block (with RMSNorm):  x = x + relu(W @ rmsnorm(x))
Residual block (without):       x = x + relu(W @ x)
"""

import math

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-8, trainable_scale: bool = True):
        super().__init__()
        self.eps = eps
        if trainable_scale:
            self.scale = nn.Parameter(torch.ones(dim))
        else:
            # Fixed scale of 1 — normalise only, no learnable gain
            self.register_buffer("scale", torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, dim)
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return self.scale * (x / rms)


class ResMLPBlock(nn.Module):
    """Single residual MLP block: x = x + relu(W @ norm(x))."""

    def __init__(self, width: int, trainable_rmsnorm_scale: bool = True):
        super().__init__()
        self.linear = nn.Linear(width, width, bias=False)
        self.norm = RMSNorm(width, trainable_scale=trainable_rmsnorm_scale)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.linear(self.norm(x)))
        # return x + self.linear2(self.act(self.linear(self.norm(x))))


class ResMLP(nn.Module):
    """
    Res-MLP for MNIST classification.

    Architecture:
        1. Flatten 1x28x28 -> 784
        2. Project 784 -> width
        3. `depth` residual blocks
        4. Project width -> 10 (logits)

    Args:
        width:                    Hidden dimension of residual blocks.
        depth:                    Number of residual blocks.
        trainable_rmsnorm_scale:  If True, RMSNorm scale is a learnable parameter.
                                  If False, RMSNorm still normalises but scale is fixed to 1.
        input_dim:                Flattened input size (1*28*28 = 784 for MNIST).
        num_classes:              Number of output classes.
    """

    def __init__(
        self,
        width: int = 256,
        depth: int = 4,
        trainable_rmsnorm_scale: bool = True,
        input_dim: int = 784,
        num_classes: int = 10,
    ):
        super().__init__()
        self.width = width
        self.depth = depth
        self.trainable_rmsnorm_scale = trainable_rmsnorm_scale

        self.embed = nn.Linear(input_dim, width, bias=False)
        self.blocks = nn.Sequential(
            *[
                ResMLPBlock(width, trainable_rmsnorm_scale=trainable_rmsnorm_scale)
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(width, num_classes, bias=False)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with appropriate scaling."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Standard He init scaled by 1/sqrt(depth) for residual blocks
                fan_in = m.weight.shape[1]
                std = math.sqrt(2.0 / fan_in)
                nn.init.normal_(m.weight, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 28, 28)
        x = x.flatten(1)  # (batch, 784)
        x = self.embed(x)  # (batch, width)
        x = self.blocks(x)  # (batch, width)
        x = self.head(x)  # (batch, 10)
        return x

    def __repr__(self):
        norm_str = (
            "RMSNorm(trainable)" if self.trainable_rmsnorm_scale else "RMSNorm(fixed)"
        )
        return (
            f"ResMLP(width={self.width}, depth={self.depth}, "
            f"norm={norm_str}, params={sum(p.numel() for p in self.parameters()):,})"
        )
