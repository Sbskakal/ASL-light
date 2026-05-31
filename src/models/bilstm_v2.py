"""
BiLSTM v2 — fixes for large-class training (1000+ classes).

Changes from v1:
  - LayerNorm replaces BatchNorm1d: preserves temporal dynamics in input_proj,
    gives stable per-sample normalization in classifier.
  - Mean-only pooling instead of concat(max, mean, last): max pooling and
    last hidden state let the model memorize specific frames/videos.
  - 2 LSTM layers instead of 3: enough temporal depth for sign gestures.
  - Hidden dim 192 instead of 256: fewer features = less memorization surface,
    closer to TCN's 128-channel output.
  - Dropout on LSTM output before pooling: noise injected directly into the
    features that get pooled, preventing the model from relying on any
    single timestep's output.
  - Higher dropout (0.4 default): needed when training on ~50 samples/class
    from limited original video diversity.

Input:  (B, T, D) where T=64 frames, D=294 features
Output: (B, num_classes) logits

Architecture:
  Input -> Projection(294->192) -> LayerNorm -> ReLU ->
  2xBiLSTM(192) -> Dropout -> MeanPool ->
  LayerNorm -> 512 -> 256 -> num_classes
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMv2(nn.Module):
    def __init__(
        self,
        input_dim: int = 294,
        hidden_dim: int = 192,
        num_layers: int = 2,
        num_classes: int = 30,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_directions = 2

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_dim * self.num_directions   # 384 (for hidden=192)

        # Dropout on LSTM output — applied per-timestep before pooling,
        # so the model can't rely on a single frame's features.
        self.output_dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Linear(lstm_out_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                n = p.size(0)
                p.data.zero_()
                p.data[n // 4: n // 2].fill_(1.0)

        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        for m in self.input_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # Input projection: (B, T, D) -> (B, T, H)
        x = self.input_proj(x)

        # BiLSTM: (B, T, H) -> (B, T, 2H)
        out, _ = self.lstm(x)

        # Dropout applied independently to each timestep's features,
        # then mean pool. This prevents memorization of specific frames.
        out = self.output_dropout(out)

        # Mean pooling over time: (B, T, 2H) -> (B, 2H)
        pooled = out.mean(dim=1)

        return self.classifier(pooled)


class BiLSTMv2Cosine(nn.Module):
    """BiLSTMv2 with cosine-similarity classifier head for few-shot transfer.

    The backbone (input_proj + LSTM) is identical to BiLSTMv2.
    Only the classifier is replaced with a cosine-similarity layer:
    logits = scale * normalize(features) @ normalize(weights).T

    Better for few-shot because it compares feature direction, not magnitude.
    """
    def __init__(
        self,
        input_dim: int = 294,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 30,
        dropout: float = 0.5,
        cos_scale: float = 16.0,
    ):
        super().__init__()
        self.cos_scale = cos_scale

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=hidden_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out = hidden_dim * 2
        self.output_dropout = nn.Dropout(dropout)

        self.projection = nn.Sequential(
            nn.LayerNorm(lstm_out),
            nn.Linear(lstm_out, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
        )

        self.weight = nn.Parameter(torch.empty(num_classes, 256))
        nn.init.xavier_uniform_(self.weight)

        self._init_lstm()

    def _init_lstm(self):
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                n = p.size(0)
                p.data.zero_()
                p.data[n // 4: n // 2].fill_(1.0)
        for m in self.input_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.projection.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        x = self.input_proj(x)
        out, _ = self.lstm(x)
        out = self.output_dropout(out)
        pooled = out.mean(dim=1)          # (B, 2H)
        features = self.projection(pooled) # (B, 256)
        features = F.normalize(features, dim=1)
        weight_norm = F.normalize(self.weight, dim=1)
        return self.cos_scale * (features @ weight_norm.T)

    def load_backbone_from(self, source: nn.Module) -> None:
        """Copy input_proj and LSTM weights from a trained BiLSTMv2 or BiLSTMv2Cosine."""
        for name, p in source.named_parameters():
            if "classifier" not in name and "weight" not in name and "projection" not in name:
                if name in dict(self.named_parameters()):
                    dict(self.named_parameters())[name].data.copy_(p.data)
