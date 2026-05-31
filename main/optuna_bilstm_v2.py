"""
Optuna v2 — BiLSTM optimization WITH Mixup on 1000-class English ASL.

Adds mixup_alpha as a hyperparameter alongside dropout, weight_decay,
label_smoothing, lr, and hidden_dim. Mixup blends pairs of training samples
to directly combat memorization.

Usage:
  python tests/eng_1000/optuna_bilstm_v2.py
"""
from __future__ import annotations

import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import optuna
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from push.src.data.dataset import LandmarkDataset
from push.src.models.bilstm_v2 import BiLSTMv2

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"
SPLITS_DIR = BASE_DIR / "splits"
DB_PATH = str(BASE_DIR / "optuna_bilstm_v2.db")

BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_LOADERS_CACHE: dict | None = None


def get_loaders() -> dict:
    global _LOADERS_CACHE
    if _LOADERS_CACHE is not None:
        return _LOADERS_CACHE

    train_ds = LandmarkDataset(SPLITS_DIR / "train")
    val_ds = LandmarkDataset(SPLITS_DIR / "val")

    nw = min(8, max(1, torch.get_num_threads() // 2))
    _LOADERS_CACHE = {
        "train": DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                            drop_last=True, num_workers=nw, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=nw, pin_memory=True),
        "num_classes": train_ds.num_classes,
        "feature_dim": train_ds.feature_dim,
    }
    return _LOADERS_CACHE


def mixup_batch(x, y, alpha):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    lam = max(lam, 1.0 - lam)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def train_epoch(model, loader, optimizer, criterion, device, mixup_alpha):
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
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        _, top3_idx = logits.topk(3, dim=1)
        top1_correct += (top3_idx[:, 0] == y).sum().item()
        top3_correct += (top3_idx == y.unsqueeze(1)).sum().item()
        total += x.size(0)
    return total_loss / total, top1_correct / total, top3_correct / total


def objective(trial: optuna.Trial) -> float:
    # ── Hyperparameters ──────────────────────────────────────────────
    dropout = trial.suggest_float("dropout", 0.35, 0.55, step=0.05)
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 5e-4, log=True)
    label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.10, step=0.025)
    lr = trial.suggest_float("lr", 8e-5, 5e-4, log=True)
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 160, 192])
    mixup_alpha = trial.suggest_float("mixup_alpha", 0.0, 1.0, step=0.1)

    loaders = get_loaders()
    num_classes = loaders["num_classes"]
    feature_dim = loaders["feature_dim"]

    print(f"\n{'='*50}")
    print(f"Trial {trial.number}: dropout={dropout}, wd={weight_decay:.1e}, "
          f"ls={label_smoothing}, lr={lr:.1e}, hidden={hidden_dim}, "
          f"mixup={mixup_alpha}")
    print(f"{'='*50}")

    model = BiLSTMv2(
        input_dim=feature_dim, hidden_dim=hidden_dim,
        num_classes=num_classes, dropout=dropout,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    val_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = 0.0
    best_top3 = 0.0
    overfit_streak = 0
    start_time = time.time()

    for epoch in range(20):
        train_loss, train_acc = train_epoch(
            model, loaders["train"], optimizer, criterion, DEVICE, mixup_alpha,
        )
        val_loss, val_acc, val_top3 = eval_epoch(
            model, loaders["val"], val_criterion, DEVICE,
        )

        lr_now = optimizer.param_groups[0]["lr"]
        gap = train_acc - val_acc

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_top3 = val_top3

        # Report from epoch 5 onward (skip noisy early epochs)
        if epoch >= 5:
            trial.report(val_acc, epoch)

        # ── Pruning (only after epoch 6) ──────────────────────────
        if epoch >= 6 and trial.should_prune():
            print(f"  [PRUNED] Optuna MedianPruner at epoch {epoch}")
            raise optuna.TrialPruned()

        if epoch >= 8 and train_acc > 0.70 and gap > 0.25:
            overfit_streak += 1
        else:
            overfit_streak = max(0, overfit_streak - 1)

        if overfit_streak >= 3:
            print(f"  [PRUNED] Overfitting (gap={gap:.3f}) at epoch {epoch}")
            raise optuna.TrialPruned()

        if epoch >= 8 and val_acc < 0.15:
            print(f"  [PRUNED] Not learning (val={val_acc:.4f}) at epoch {epoch}")
            raise optuna.TrialPruned()

        if epoch >= 5 and val_loss > 5.0:
            print(f"  [PRUNED] Val loss exploding ({val_loss:.1f}) at epoch {epoch}")
            raise optuna.TrialPruned()

        print(
            f"  Epoch {epoch + 1:2d}/20 | "
            f"tr_loss={train_loss:.4f} tr_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} top3={val_top3:.3f} | "
            f"gap={gap:.3f} | lr={lr_now:.1e}"
        )

    elapsed = time.time() - start_time
    print(f"  Trial {trial.number} done: best_val={best_val_acc:.4f} best_top3={best_top3:.4f} ({elapsed:.0f}s)")

    trial.set_user_attr("best_top3", float(best_top3))
    trial.set_user_attr("train_gap", float(train_acc - val_acc))

    return best_val_acc


def main():
    print("=" * 60)
    print("Optuna BiLSTM v2 — WITH MIXUP — 1000-Class English ASL")
    print(f"  Device:  {DEVICE}")
    print(f"  DB:      {DB_PATH}")
    print("=" * 60)

    if not (SPLITS_DIR / "train").exists():
        print("[ERROR] Splits don't exist. Run train.py first.")
        return

    loaders = get_loaders()
    print(f"  Classes:     {loaders['num_classes']}")
    print(f"  Feature dim: {loaders['feature_dim']}")
    print(f"  Train:       {len(loaders['train'].dataset)} samples")
    print(f"  Val:         {len(loaders['val'].dataset)} samples")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=8,
            n_warmup_steps=5,
            interval_steps=3,
        ),
        study_name="bilstm_1000_mixup",
        storage=f"sqlite:///{DB_PATH}",
        load_if_exists=True,
    )

    print(f"\n  Existing trials: {len(study.trials)}")
    if study.trials:
        print(f"  Best so far: {study.best_value:.4f}")

    print(f"\nStarting optimization (40 trials, 20ep each, 2.5h timeout)...\n")

    try:
        study.optimize(objective, n_trials=40, timeout=3600 * 2.5, show_progress_bar=False)
    except KeyboardInterrupt:
        print("\n\nInterrupted. Saving progress...")

    print("\n" + "=" * 60)
    print("OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"  Trials: {len(study.trials)}")
    print(f"  Pruned: {len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])}")

    if study.best_trial is not None:
        print(f"\n  Best val acc: {study.best_value:.4f}")
        for k, v in study.best_params.items():
            print(f"    {k}: {v}")

        best_results = {
            "best_val_acc": float(study.best_value),
            "best_params": study.best_params,
            "n_trials": len(study.trials),
        }
        with open(MODELS_DIR / "optuna_v2_best_params.json", "w") as f:
            json.dump(best_results, f, indent=2)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value, reverse=True)
    print(f"\n  Top 5:")
    for i, t in enumerate(completed[:5]):
        print(f"  {i+1}. val={t.value:.4f} | params={t.params}")


if __name__ == "__main__":
    main()
