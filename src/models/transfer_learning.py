"""
Transfer learning utilities for adapting ASL-pretrained models to Arabic signs.

Typical workflow:
  1. Load a pretrained BiLSTM or TCN checkpoint (trained on 30 ASL classes)
  2. Replace the classifier head for the new Arabic classes
  3. Phase 1: freeze backbone, train only classifier (few epochs)
  4. Phase 2: unfreeze, fine-tune full model with low LR
"""
from __future__ import annotations

import copy
import torch
import torch.nn as nn
from pathlib import Path


def replace_classifier_head(
    model: nn.Module,
    new_num_classes: int,
    hidden_dim: int | None = None,
) -> nn.Module:
    """
    Replace the final linear layer of model.classifier with a new one
    that outputs new_num_classes. Preserves the rest of the classifier stack.
    Returns the modified model.
    """
    classifier = model.classifier
    if isinstance(classifier, nn.Sequential):
        *body, last = classifier
        if isinstance(last, nn.Linear):
            in_features = last.in_features
            new_last = nn.Linear(in_features, new_num_classes)
            nn.init.xavier_uniform_(new_last.weight)
            nn.init.zeros_(new_last.bias)
            model.classifier = nn.Sequential(*body, new_last)
            return model
    # Fallback: replace the whole classifier
    raise ValueError(
        f"Cannot replace head: classifier is {type(classifier)}, expected nn.Sequential ending in nn.Linear"
    )


def freeze_backbone(model: nn.Module) -> list[str]:
    """Freeze all parameters. Returns list of frozen param names."""
    frozen = []
    for name, p in model.named_parameters():
        if "classifier" not in name:
            p.requires_grad = False
            frozen.append(name)
    return frozen


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all parameters."""
    for p in model.parameters():
        p.requires_grad = True


def count_trainable(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def load_pretrained(
    checkpoint_path: Path | str,
    model_builder,
    new_num_classes: int,
    device: torch.device,
    freeze: bool = True,
) -> nn.Module:
    """
    Load a pretrained model, replace its head for new_num_classes,
    and optionally freeze the backbone.

    Args:
        checkpoint_path: path to .pt checkpoint with 'state_dict'.
        model_builder: callable that returns a fresh model instance
                       (e.g. lambda: BiLSTM(num_classes=old_n)).
        new_num_classes: number of output classes for the new task.
        device: torch device.
        freeze: if True, freeze backbone (only classifier trained).

    Returns the adapted model on the target device.
    """
    model = model_builder()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    # Replace classifier head
    model = replace_classifier_head(model, new_num_classes)

    if freeze:
        freeze_backbone(model)

    model = model.to(device)
    trainable, total = count_trainable(model)
    print(f"  Loaded: {checkpoint_path}")
    print(f"  New classes: {new_num_classes} | Trainable: {trainable:,} / {total:,}")

    return model
