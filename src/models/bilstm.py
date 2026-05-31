"""
BiLSTM model for sign language landmark sequence classification.

Input:  (B, T, D) where T=64 frames, D=294 features
Output: (B, num_classes) logits

Architecture:
  Input → Projection(294→256) → 3×BiLSTM(256) → ConcatPool(max, mean, last)
  → Classifier(256×6 → 512 → 256 → num_classes)

Key design decisions:
  - Concat pooling (max + mean + last hidden): max captures distinctive hand
    positions, mean captures overall gesture shape, last gives final state.
  - Larger hidden dim (256) for enough capacity on 1000+ classes.
  - 3 LSTM layers for deeper temporal modeling.
  - No input dropout before LSTM — let the LSTM's own dropout handle it.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = 294,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_classes: int = 30,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_directions = 2

        # Input projection with residual-friendly dimensions
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )

        # Multi-layer BiLSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Concat pooling: max (peak gestures) + mean (overall shape)
        # + last_hidden (final state). Each is hidden_dim * 2 (bidirectional).
        lstm_out_dim = hidden_dim * self.num_directions  # 512
        pooled_dim = lstm_out_dim * 3                     # 1536

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(pooled_dim),
            nn.Linear(pooled_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        # LSTM weights
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                n = p.size(0)
                p.data.zero_()
                # Set forget gate bias to 1 for better long-range gradient flow
                p.data[n // 4: n // 2].fill_(1.0)

        # Classifier
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Input projection
        for m in self.input_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # Input projection: (B, T, D) → (B, T, H)
        # BatchNorm1d expects (B, D, T) so we permute temporarily
        x = self.input_proj[0](x)              # Linear: (B, T, H)
        x = x.permute(0, 2, 1)                 # (B, H, T) for BatchNorm1d
        x = self.input_proj[1](x)              # BatchNorm1d
        x = x.permute(0, 2, 1)                 # (B, T, H)
        x = self.input_proj[2](x)              # ReLU

        # BiLSTM: (B, T, H) → (B, T, 2H)
        out, (h_n, _) = self.lstm(x)

        # Concat pooling
        # max: peak activations (key hand positions)
        out_max = out.max(dim=1).values                     # (B, 2H)
        # mean: overall gesture shape
        out_mean = out.mean(dim=1)                          # (B, 2H)
        # last hidden state from final layer, both directions
        h_last = h_n[-2:].permute(1, 0, 2).reshape(B, -1)  # (B, 2H)

        pooled = torch.cat([out_max, out_mean, h_last], dim=1)  # (B, 6H)

        return self.classifier(pooled)
