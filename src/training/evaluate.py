"""
Load a trained model and evaluate on the test set.
"""
from __future__ import annotations

import sys
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data.dataset import LandmarkDataset
from src.training.metrics import compute_metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    model = model.to(device)

    all_preds = []
    all_labels = []

    for x, y in test_loader:
        x = x.to(device)
        logits = model(x)
        preds = logits.argmax(1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.numpy())

    return np.concatenate(all_preds), np.concatenate(all_labels)


def test_model(
    checkpoint_path: Path | str,
    model: torch.nn.Module,
    test_loader: DataLoader,
    class_names: list[str],
    device: torch.device | None = None,
) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    y_pred, y_true = evaluate(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)

    print(f"\n{'=' * 55}")
    print(f"Test Results — {checkpoint_path}")
    print(f"  Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  F1 (macro):   {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted):{metrics['f1_weighted']:.4f}")
    print(f"{'=' * 55}")

    # Per-class top/bottom
    per_class = metrics["per_class"]
    f1_scores = []
    for c in class_names:
        if c in per_class:
            f1_scores.append((c, per_class[c]["f1-score"], per_class[c]["support"]))

    f1_scores.sort(key=lambda x: x[1])
    print("\nBottom 5 classes:")
    for name, f1, support in f1_scores[:5]:
        try:
            print(f"  {name:<10s}  f1={f1:.3f}  support={int(support)}")
        except UnicodeEncodeError:
            print(f"  {name.encode('ascii', 'replace').decode():<10s}  f1={f1:.3f}  support={int(support)}")
    print("\nTop 5 classes:")
    for name, f1, support in f1_scores[-5:]:
        try:
            print(f"  {name:<10s}  f1={f1:.3f}  support={int(support)}")
        except UnicodeEncodeError:
            print(f"  {name.encode('ascii', 'replace').decode():<10s}  f1={f1:.3f}  support={int(support)}")

    return metrics
