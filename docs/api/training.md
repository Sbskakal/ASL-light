# Training API

## `train_model`

::: push.src.training.train.train_model
    handler: python
    options:
      show_root_heading: true
      show_source: true

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `model` | nn.Module | Model instance to train |
| `train_loader` | DataLoader | Training data loader |
| `val_loader` | DataLoader | Validation data loader |
| `class_names` | list[str] | Ordered class name list |
| `epochs` | int | Maximum training epochs |
| `lr` | float | Initial learning rate |
| `weight_decay` | float | AdamW weight decay |
| `patience` | int | Early stopping patience |
| `label_smoothing` | float | Label smoothing factor (0=none) |
| `mixup_alpha` | float | Mixup alpha (0=disabled) |
| `device` | torch.device | Training device |
| `checkpoint_dir` | Path | Directory for saving checkpoints |
| `model_name` | str | Prefix for checkpoint filename |
| `scheduler_type` | str | "plateau" or "cosine" |
| `warmup_epochs` | int | Linear LR warmup epochs |

### Returns

```python
{
    "best_val_acc": 0.759,        # Best validation accuracy
    "best_epoch": 42,              # Epoch of best checkpoint
    "train_losses": [...],         # Per-epoch training losses
    "val_losses": [...],           # Per-epoch validation losses
    "val_accuracies": [...],       # Per-epoch validation accuracies
    "learning_rates": [...],       # Per-epoch learning rates
}
```

### Checkpoint Format

Saved as `{checkpoint_dir}/{model_name}_best.pt`:

```python
{
    "state_dict": model.state_dict(),
    "val_acc": 0.759,
    "epoch": 42,
    "class_names": class_names,
}
```

---

## `test_model`

::: push.src.training.evaluate.test_model
    handler: python
    options:
      show_root_heading: true
      show_source: true

### Returns

```python
{
    "accuracy": 0.743,             # Top-1 accuracy
    "f1_macro": 0.723,             # Macro-averaged F1
    "f1_weighted": 0.729,          # Support-weighted F1
    "per_class": {                 # Per-class breakdown
        "class_name": {
            "precision": 0.85,
            "recall": 0.72,
            "f1": 0.78,
            "support": 25,
        },
        ...
    },
    "predictions": [               # Raw prediction results
        (true_label_idx, pred_label_idx),
        ...
    ],
}
```

---

## `compute_metrics`

::: push.src.training.metrics.compute_metrics
    handler: python
    options:
      show_root_heading: true
      show_source: true

---

## Dataset

::: push.src.data.dataset.LandmarkDataset
    handler: python
    options:
      show_root_heading: true
      show_source: true
      members:
        - __init__
        - __len__
        - __getitem__

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `classes` | list[str] | Ordered class name list (from directory names) |
| `class_to_idx` | dict | Mapping from class name to integer label |
| `num_classes` | int | Number of unique classes |
| `feature_dim` | int | Feature dimension from first sample |

### Usage

```python
from push.src.data.dataset import LandmarkDataset
from torch.utils.data import DataLoader

dataset = LandmarkDataset("splits/train")
print(f"Classes: {dataset.num_classes}")   # ~1,000
print(f"Feature dim: {dataset.feature_dim}")  # 294

loader = DataLoader(dataset, batch_size=64, shuffle=True)
for x, y in loader:
    # x: (batch, 64, 294) float32 landmarks
    # y: (batch,) int64 class labels
    ...
```
