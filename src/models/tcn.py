"""
Temporal Convolutional Network (TCN) for sign language landmark classification.

Input:  (B, T, D) — expects channel-first internally via permute
Output: (B, num_classes) logits
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _TCNBlock(nn.Module):
    """Dilated causal conv block with residual connection."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel - 1) * dilation

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, padding=pad, dilation=dilation)

        self.net = nn.Sequential(
            self.conv1,
            nn.ReLU(),
            nn.Dropout(dropout),
            self.conv2,
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        # Trim to match input length (causal padding)
        out = out[..., : x.shape[-1]]
        return self.relu(out + self.downsample(x))


class TCN(nn.Module):
    def __init__(
        self,
        input_dim: int = 294,
        num_channels: list[int] | None = None,
        kernel_size: int = 5,
        num_classes: int = 30,
        dropout: float = 0.3,
    ):
        super().__init__()
        if num_channels is None:
            num_channels = [128, 128, 128, 128]

        layers = []
        in_ch = input_dim
        for i, ch in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(_TCNBlock(in_ch, ch, kernel_size, dilation, dropout))
            in_ch = ch

        self.tcn = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(num_channels[-1], num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, D) -> (B, D, T)
        x = x.permute(0, 2, 1)
        x = self.tcn(x)
        return self.classifier(x)
