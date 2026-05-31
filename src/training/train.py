"""
Training loop with validation, early stopping, and checkpointing.
"""
from __future__ import annotations

import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data.dataset import LandmarkDataset
from src.training.metrics import compute_metrics


def mixup_batch(
    x: torch.Tensor, y: torch.Tensor, alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Blend pairs of samples: x_mixed = lam * x + (1-lam) * x_shuffled."""
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    lam = max(lam, 1.0 - lam)  # enforce lam >= 0.5
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    mixup_alpha: float = 0.0,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        if mixup_alpha > 0:
            x, y_a, y_b, lam = mixup_batch(x, y, mixup_alpha)
            optimizer.zero_grad()
            logits = model(x)
            loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
            correct += (logits.argmax(1) == y_a).sum().item()
        else:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            correct += (logits.argmax(1) == y).sum().item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total += x.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        _, top3_idx = logits.topk(3, dim=1)
        top1_correct += (top3_idx[:, 0] == y).sum().item()
        top3_correct += (top3_idx == y.unsqueeze(1)).sum().item()
        total += x.size(0)
        all_preds.append(top3_idx[:, 0].cpu().numpy())
        all_labels.append(y.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    return total_loss / total, top1_correct / total, top3_correct / total, y_pred, y_true


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_names: list[str],
    *,
    epochs: int = 80,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    label_smoothing: float = 0.05,
    mixup_alpha: float = 0.0,
    device: torch.device | None = None,
    checkpoint_dir: Path | str | None = None,
    model_name: str = "model",
    scheduler_type: str = "cosine",
    warmup_epochs: int = 0,
) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    val_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=max(patience // 3, 3),
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    checkpoint_path = None
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"{model_name}_best.pt"

    print(f"\n{'=' * 55}")
    print(f"Training: {model_name}")
    print(f"  Device: {device}  |  Epochs: {epochs}  |  Patience: {patience}")
    print(f"  Scheduler: {scheduler_type}" + (f"  |  Warmup: {warmup_epochs} ep" if warmup_epochs else ""))
    print(f"  Mixup: {mixup_alpha}" + (f"  |  Label smooth: {label_smoothing}" if mixup_alpha > 0 else ""))
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'=' * 55}")

    t0 = time.time()
    base_lr = optimizer.param_groups[0]["lr"]

    for epoch in range(epochs):
        # Linear warmup
        if warmup_epochs > 0 and epoch < warmup_epochs:
            scale = (epoch + 1) / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr * scale

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, mixup_alpha,
        )
        val_loss, val_acc, val_top3, _, _ = eval_epoch(model, val_loader, val_criterion, device)

        if scheduler_type == "plateau":
            scheduler.step(val_acc)
        else:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        lr_now = optimizer.param_groups[0]["lr"]

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            if checkpoint_path is not None:
                torch.save(
                    {"state_dict": model.state_dict(), "epoch": epoch, "val_acc": val_acc},
                    checkpoint_path,
                )
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch + 1:3d}/{epochs} | "
            f"train loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.3f} top3={val_top3:.3f} | "
            f"lr={lr_now:.2e}"
            + (" *" if patience_counter == 0 else f" ({patience_counter}/{patience})")
        )

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

    elapsed = time.time() - t0
    print(f"\nTraining finished in {elapsed:.0f}s | best val acc: {best_val_acc:.4f}")

    # Load best weights
    model.load_state_dict(best_state)

    # Final validation metrics
    _, _, _, y_pred, y_true = eval_epoch(model, val_loader, val_criterion, device)
    val_metrics = compute_metrics(y_true, y_pred, class_names)

    return {
        "best_val_acc": best_val_acc,
        "history": history,
        "val_metrics": val_metrics,
        "elapsed_s": elapsed,
    }
