# Training

## Overview

The training pipeline handles 1,000+ classes using two complementary approaches:
1. **Standard training** (`train.py`) — BiLSTMv2 + TCN with fixed hyperparameters
2. **Hyperparameter optimization** (`optuna_bilstm_v2.py`) — Optuna-driven search for BiLSTMv2

---

## Standard Training

**Script**: `main/train.py`

```bash
python main/train.py
```

### Training Configuration

#### BiLSTMv2

| Hyperparameter | Value | Rationale |
|---------------|-------|-----------|
| Optimizer | AdamW | Decoupled weight decay |
| Learning rate | 2e-4 | Low LR for stable training on small dataset |
| Weight decay | 4e-4 | Strong regularization |
| Batch size | 64 | Balance between gradient stability and memory |
| Epochs | 100 | Early stopping at patience=25 |
| Label smoothing | 0.075 | Soften targets for 1K-class discrimination |
| Mixup α | 0.8 | Blend samples to combat memorization |
| Scheduler | ReduceLROnPlateau | Reduce LR when validation plateaus |
| Warmup epochs | 5 | Linear LR warmup to avoid early instability |
| Gradient clipping | 2.0 | Prevent exploding gradients in LSTM |

```python
bilstm_result = train_model(
    bilstm,
    train_loader, val_loader, class_names,
    epochs=100,
    lr=2e-4,
    weight_decay=4e-4,
    patience=25,
    label_smoothing=0.075,
    mixup_alpha=0.8,
    device=device,
    checkpoint_dir=MODELS_DIR,
    model_name="bilstm_1000",
    scheduler_type="plateau",
    warmup_epochs=5,
)
```

#### TCN

| Hyperparameter | Value |
|---------------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Patience | 12 epochs |
| Batch size | 64 |
| Epochs | 100 |

### Mixup Explained

Mixup creates synthetic training samples by linearly interpolating pairs:

```python
def mixup_batch(x, y, alpha):
    lam = np.random.beta(alpha, alpha)  # Mixing coefficient
    lam = max(lam, 1 - lam)             # Ensure > 0.5
    
    # Shuffle batch for pairing
    idx = torch.randperm(x.size(0))
    
    # Mix inputs and compute loss against both labels
    mixed_x = lam * x + (1 - lam) * x[idx]
    loss = lam * criterion(logits, y) + (1 - lam) * criterion(logits, y[idx])
    
    return mixed_x, y, y[idx], lam
```

This forces the model to learn smooth decision boundaries rather than memorizing individual training samples.

### Training Outputs

All saved to `models/`:

| File | Contents |
|------|----------|
| `bilstm_1000_best.pt` | Best BiLSTMv2 state dict + val_acc metadata |
| `tcn_1000_best.pt` | Best TCN state dict + val_acc metadata |
| `results.json` | Final test accuracy and F1 scores |
| `class_names.json` | Ordered class list for inference |

---

## Optuna Hyperparameter Optimization

**Script**: `main/optuna_bilstm_v2.py`

```bash
python main/optuna_bilstm_v2.py
```

### Search Space

| Parameter | Range | Type |
|-----------|-------|------|
| Dropout | 0.35 – 0.55, step 0.05 | Float |
| Weight decay | 1e-4 – 5e-4, log scale | Float |
| Label smoothing | 0.0 – 0.10, step 0.025 | Float |
| Learning rate | 8e-5 – 5e-4, log scale | Float |
| Hidden dimension | {128, 160, 192} | Categorical |
| Mixup alpha | 0.0 – 1.0, step 0.1 | Float |

### Study Configuration

```python
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=8,     # Don't prune first 8 trials
        n_warmup_steps=5,        # Don't prune first 5 epochs
        interval_steps=3,        # Check every 3 epochs
    ),
    study_name="bilstm_1000_mixup",
    storage=f"sqlite:///{DB_PATH}",
    load_if_exists=True,        # Resume interrupted studies
)
```

### Pruning Strategy

Trials are aggressively pruned to avoid wasting compute on bad configurations:

| Condition | Trigger | Rationale |
|-----------|---------|-----------|
| MedianPruner | Below median at epoch ≥ 6 | Standard Optuna early stopping |
| Overfitting | train_acc > 0.70 AND gap > 0.25 for 3 consecutive epochs | Model memorizing |
| Not learning | val_acc < 0.15 at epoch ≥ 8 | Dead configuration |
| Exploding loss | val_loss > 5.0 at epoch ≥ 5 | Numerical instability |

### Budget

| Resource | Limit |
|----------|-------|
| Trials | 40 |
| Epochs per trial | 20 |
| Timeout | 2.5 hours |
| DB storage | `main/optuna_bilstm_v2.db` |

### Results

Best parameters are saved to `models/optuna_v2_best_params.json`:

```json
{
  "best_val_acc": 0.791,
  "best_params": {
    "dropout": 0.45,
    "weight_decay": 2.5e-4,
    "label_smoothing": 0.075,
    "lr": 2e-4,
    "hidden_dim": 192,
    "mixup_alpha": 0.8
  }
}
```

---

## Evaluation

**Module**: `src/training/evaluate.py`

### Metrics Computed

```python
from push.src.training.evaluate import test_model

results = test_model(
    checkpoint_path,    # Path to .pt file
    model,              # Model instance (architecture must match)
    test_loader,        # DataLoader for test set
    class_names,        # Ordered class list
    device=device,
)

# Returns:
# {
#     "accuracy":    0.743,   # Top-1 accuracy
#     "f1_macro":    0.723,   # Macro-averaged F1 (per-class average)
#     "f1_weighted": 0.729,   # Weighted F1 (by class support)
#     "per_class": { ... },   # Per-class metrics
#     "predictions": [...],   # Raw predictions
# }
```

### Training Loop

**Module**: `src/training/train.py`

Features:
- **Gradient clipping** at norm=2.0
- **Cosine annealing** or **ReduceLROnPlateau** scheduler
- **Automatic mixed precision** (AMP) when on CUDA
- **Checkpoint saving** on best validation accuracy
- **Early stopping** with configurable patience
- **Mixup** during training (optional, α-controlled)
- **Label smoothing** in loss function

---

## Results

From `results/results_1000.json`:

| Model | Val Accuracy | Test Accuracy | Test F1 (Macro) | Test F1 (Weighted) |
|-------|-------------|---------------|-----------------|-------------------|
| **BiLSTMv2** | 75.9% | 74.3% | 72.3% | 72.9% |
| TCN | 66.6% | 64.3% | 62.3% | 62.8% |

BiLSTMv2 outperforms TCN by ~10 percentage points across all metrics, confirming that bidirectional temporal context is critical for distinguishing between 1,000+ sign classes with limited training data.
