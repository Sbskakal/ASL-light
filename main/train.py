"""
Train BiLSTM + TCN on ~1000 sentence-formable English ASL classes.

Strategy (same as tests/eng_model1/train.py):
  1. Read selected class list from class_names.json
  2. Filter augmented data to only those classes
  3. Split train/val/test grouped by video ID (no leakage across splits)
  4. Train BiLSTM + TCN, save checkpoints + results

Output (all in models/):
  splits/{train,val,test}/  — split data (in main/)
  bilstm_1000_best.pt        — best BiLSTM checkpoint
  tcn_1000_best.pt           — best TCN checkpoint
  results.json               — training results
  class_names.json           — class list for inference (already created)

Usage:
  python tests/eng_1000/train.py
"""
from __future__ import annotations

import sys
import json
import shutil
import random
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from push.src.data.dataset import LandmarkDataset
from push.src.models.bilstm_v2 import BiLSTMv2
from push.src.models.tcn import TCN
from push.src.training.train import train_model
from push.src.training.evaluate import test_model

# ── Config ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"
AUGMENTED_DIR = Path("experiments/exp_1000_classes/english/augmented")
SPLITS_DIR = BASE_DIR / "splits"

TRAIN_PER_CLASS = 50
SEED = 42
BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
PATIENCE = 12

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_selected_classes() -> list[str]:
    path = BASE_DIR / "class_names.json"
    with open(path, "r") as f:
        return json.load(f)


def split_data(selected_classes: list[str]) -> None:
    """Split augmented data into train/val/test for the selected classes."""
    print("=" * 60)
    print("STEP 1: Split data -> train/val/test")
    print(f"  Classes:  {len(selected_classes)}")
    print(f"  Train target: {TRAIN_PER_CLASS}/class")
    print(f"  Input:   {AUGMENTED_DIR}")
    print(f"  Output:  {SPLITS_DIR}")
    print("=" * 60)

    if SPLITS_DIR.exists():
        print("  Splits already exist. Delete manually to re-split.")
        return

    rng = random.Random(SEED)

    total_train = 0
    total_val = 0
    total_test = 0
    skipped = 0

    for ci, cname in enumerate(selected_classes):
        class_dir = AUGMENTED_DIR / cname
        if not class_dir.exists():
            skipped += 1
            if skipped <= 10:
                print(f"  [WARN] No data for: {cname}")
            continue

        all_files = sorted(class_dir.glob("*.npy"))
        if not all_files:
            skipped += 1
            continue

        # Group by original video ID (augmented variants stay together)
        groups: dict[str, list[Path]] = defaultdict(list)
        for f in all_files:
            base = f.stem.rsplit("_aug", 1)[0]
            groups[base].append(f)

        group_ids = sorted(groups.keys())
        rng.shuffle(group_ids)

        # Greedy: assign groups to train until >= TRAIN_PER_CLASS files
        train_set: set[str] = set()
        train_count = 0
        remaining: list[str] = []
        for gid in group_ids:
            if train_count < TRAIN_PER_CLASS:
                train_set.add(gid)
                train_count += len(groups[gid])
            else:
                remaining.append(gid)

        # Remaining groups: 50/50 val/test
        rng.shuffle(remaining)
        n_val = len(remaining) // 2
        val_set = set(remaining[:n_val])
        test_set = set(remaining[n_val:])

        for gid, files in groups.items():
            if gid in train_set:
                dst_dir = SPLITS_DIR / "train" / cname
            elif gid in val_set:
                dst_dir = SPLITS_DIR / "val" / cname
            else:
                dst_dir = SPLITS_DIR / "test" / cname

            dst_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dst_dir / f.name)

        val_count = sum(len(groups[g]) for g in val_set)
        test_count = sum(len(groups[g]) for g in test_set)
        total_train += train_count
        total_val += val_count
        total_test += test_count

        if (ci + 1) % 200 == 0:
            print(f"  {ci + 1:4d}/{len(selected_classes)} classes split ...")

    total = total_train + total_val + total_test
    print(f"\n  Classes with data: {len(selected_classes) - skipped}")
    print(f"  Skipped (no data):  {skipped}")
    if total > 0:
        print(f"  Train: {total_train} ({total_train / total:.1%})")
        print(f"  Val:   {total_val} ({total_val / total:.1%})")
        print(f"  Test:  {total_test} ({total_test / total:.1%})")
        print(f"  Total: {total}")
    print(f"  Output: {SPLITS_DIR.resolve()}")


def get_loaders() -> dict:
    train_ds = LandmarkDataset(SPLITS_DIR / "train")
    val_ds = LandmarkDataset(SPLITS_DIR / "val")
    test_ds = LandmarkDataset(SPLITS_DIR / "test")

    assert train_ds.classes == val_ds.classes == test_ds.classes, \
        "Class mismatch across splits"

    nw = min(8, torch.get_num_threads())
    return {
        "train": DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                            drop_last=True, num_workers=nw, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=nw, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                           num_workers=nw, pin_memory=True),
        "class_names": train_ds.classes,
        "num_classes": train_ds.num_classes,
        "feature_dim": train_ds.feature_dim,
    }


def main() -> None:
    print("=" * 60)
    print("English ASL Training — ~1000 Sentence Classes")
    print(f"  Device:  {DEVICE}")
    print(f"  Output:  {BASE_DIR}")
    print("=" * 60)

    selected_classes = load_selected_classes()
    print(f"  Selected class names: {len(selected_classes)}")

    # Step 1: Split
    split_data(selected_classes)

    # Step 2: Load data
    loaders = get_loaders()
    class_names = loaders["class_names"]
    num_classes = loaders["num_classes"]
    feature_dim = loaders["feature_dim"]

    print(f"\n  Classes:     {num_classes}")
    print(f"  Feature dim: {feature_dim}")
    print(f"  Train:       {len(loaders['train'].dataset)} samples")
    print(f"  Val:         {len(loaders['val'].dataset)} samples")
    print(f"  Test:        {len(loaders['test'].dataset)} samples")
    print(f"  Batch size:  {BATCH_SIZE}")
    print(f"  Device:      {DEVICE}")

    results = {}

    # ── BiLSTM v2 ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Training BiLSTMv2 ({num_classes} classes)")
    print("=" * 60)

    bilstm = BiLSTMv2(
        input_dim=feature_dim, hidden_dim=128,
        num_classes=num_classes, dropout=0.5,
    )
    bilstm_result = train_model(
        bilstm, loaders["train"], loaders["val"], class_names,
        epochs=EPOCHS, lr=2e-4, weight_decay=4e-4, patience=25,
        label_smoothing=0.075, mixup_alpha=0.8,
        device=DEVICE, checkpoint_dir=MODELS_DIR,
        model_name="bilstm_1000",
        scheduler_type="plateau", warmup_epochs=5,
    )
    results["bilstm"] = {"best_val_acc": bilstm_result["best_val_acc"]}

    bilstm_test = test_model(
        MODELS_DIR / "bilstm_1000_best.pt",
        bilstm, loaders["test"], class_names, device=DEVICE,
    )
    results["bilstm"]["test"] = {
        "accuracy": bilstm_test["accuracy"],
        "f1_macro": bilstm_test["f1_macro"],
        "f1_weighted": bilstm_test["f1_weighted"],
    }

    # ── TCN ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"Training TCN ({num_classes} classes)")
    print("=" * 60)

    tcn = TCN(
        input_dim=feature_dim, num_channels=[128, 128, 128, 128],
        kernel_size=5, num_classes=num_classes, dropout=0.3,
    )
    tcn_result = train_model(
        tcn, loaders["train"], loaders["val"], class_names,
        epochs=EPOCHS, lr=LR, patience=PATIENCE, device=DEVICE,
        checkpoint_dir=MODELS_DIR, model_name="tcn_1000",
    )
    results["tcn"] = {"best_val_acc": tcn_result["best_val_acc"]}

    tcn_test = test_model(
        MODELS_DIR / "tcn_1000_best.pt",
        tcn, loaders["test"], class_names, device=DEVICE,
    )
    results["tcn"]["test"] = {
        "accuracy": tcn_test["accuracy"],
        "f1_macro": tcn_test["f1_macro"],
        "f1_weighted": tcn_test["f1_weighted"],
    }

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY — 1000-Class English ASL")
    print("=" * 60)
    for name in ["bilstm", "tcn"]:
        r = results[name]
        print(f"\n{name.upper()}:")
        print(f"  Best val acc: {r['best_val_acc']:.4f}")
        print(f"  Test acc:     {r['test']['accuracy']:.4f}")
        print(f"  Test F1 (w):  {r['test']['f1_weighted']:.4f}")

    # Save results
    json_safe = {}
    for mn, r in results.items():
        json_safe[mn] = {
            "best_val_acc": float(r["best_val_acc"]),
            "test_accuracy": float(r["test"]["accuracy"]),
            "test_f1_macro": float(r["test"]["f1_macro"]),
            "test_f1_weighted": float(r["test"]["f1_weighted"]),
        }

    with open(MODELS_DIR / "results.json", "w") as f:
        json.dump(json_safe, f, indent=2)
    print(f"\nResults saved to {MODELS_DIR / 'results.json'}")

    # Update class names (from dataset, preserving order)
    with open(MODELS_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    print(f"Class names saved to {MODELS_DIR / 'class_names.json'}")


if __name__ == "__main__":
    main()
