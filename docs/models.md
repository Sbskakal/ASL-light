# Model Architectures

Two architectures are implemented for ASL classification: **BiLSTMv2** (primary) and **TCN** (secondary).

---

## BiLSTMv2 — Primary Model

**File**: `src/models/bilstm_v2.py`

### Architecture

```
Input: (B, 64, 294)
│
├─ Linear Projection ───── 294 → hidden_dim (default 192)
│  └─ LayerNorm + ReLU
│
├─ 2× Bidirectional LSTM ─ hidden_dim/2 per direction → hidden_dim
│  └─ Dropout(0.4) on LSTM inter-layer connections
│
├─ Temporal Mean Pooling ─ (B, 64, hidden_dim) → (B, hidden_dim)
│  └─ Average over time dimension only
│
├─ LayerNorm
│
└─ Classifier Head
   ├─ Linear(hidden_dim → 512) + LayerNorm + ReLU + Dropout(0.4)
   ├─ Linear(512 → 256) + ReLU + Dropout(0.4)
   └─ Linear(256 → num_classes)
```

### Design Rationale

The v2 architecture was specifically designed to combat memorization when training on ~50 samples per class across 1,000+ classes:

| Design Choice | v1 | v2 | Reason |
|--------------|----|----|--------|
| Normalization | BatchNorm1d | **LayerNorm** | BatchNorm destroys temporal dynamics; LayerNorm normalizes per sample |
| Pooling | Concat(max, mean, last) | **Mean only** | Max pooling and last hidden state let the model memorize specific frames |
| LSTM layers | 3 | **2** | Fewer parameters = less memorization surface |
| Hidden dim | 256 | **192** | Closer to TCN's 128-channel output |
| Dropout position | After classifier | **After LSTM, before pooling** | Noise injected directly into pooled features |
| Dropout rate | 0.3 | **0.4–0.5** | Higher dropout needed for large-class small-sample regime |

### Parameter Count

```
Projection:     294 × 192 = 56,448
BiLSTM layers:  2 × 4 × (192×96 + 96×96 + 192×96) ≈ 368,640
Classifier:     192×512 + 512×256 + 256×1000 ≈ 488,448
─────────────────────────────────────────────
Total:          ~1.3M parameters (for 1,000 classes)
```

### Usage

```python
from push.src.models.bilstm_v2 import BiLSTMv2

model = BiLSTMv2(
    input_dim=294,        # Feature dimension (147 × 2 with velocity)
    hidden_dim=128,       # Hidden dimension (tuned via Optuna)
    num_layers=2,         # LSTM layers
    num_classes=1000,     # Number of ASL classes
    dropout=0.5,          # Dropout rate
)

# Input:  (batch_size, 64, 294)
# Output: (batch_size, num_classes) logits
logits = model(x)
```

---

## TCN — Secondary Model

**File**: `src/models/tcn.py`

### Architecture

```
Input: (B, D, T) — channel-first after permute(0,2,1)
│
├─ Stack of 4 Dilated Causal Conv Blocks
│  ├─ Block 1: channels[0] → channels[1], dilation=1
│  ├─ Block 2: channels[1] → channels[2], dilation=2
│  ├─ Block 3: channels[2] → channels[3], dilation=4
│  └─ Block 4: channels[3] → channels[3], dilation=8
│
├─ Global Average Pooling ─ (B, 128, T) → (B, 128)
│
└─ Linear(128 → num_classes)
```

### TCN Block Detail

```
x ─┬─ Conv1d(in, out, k=5, dilation=d) → ReLU → Dropout
   │  Conv1d(out, out, k=5, dilation=d) → ReLU → Dropout ─┐
   │                                                        │
   └─ 1×1 Conv (downsample if in≠out) ────────────────────[+]→ ReLU → out
```

### Design Properties

| Property | Value |
|----------|-------|
| Receptive field | 1 + 2×(5-1)×(1+2+4+8) = 121 frames |
| Parameters | ~600K (for 1,000 classes) |
| Causal | Yes — no future-frame leakage |
| Dilations | Exponential (1, 2, 4, 8) for multi-scale temporal features |

### Usage

```python
from push.src.models.tcn import TCN

model = TCN(
    input_dim=294,
    num_channels=[128, 128, 128, 128],
    kernel_size=5,
    num_classes=1000,
    dropout=0.3,
)

# Input must be channel-first: (batch_size, 294, 64)
logits = model(x.permute(0, 2, 1))
```

---

## Model Comparison

| Aspect | BiLSTMv2 | TCN |
|--------|----------|-----|
| Type | Recurrent (LSTM) | Convolutional (1D) |
| Temporal modeling | Bidirectional, full sequence | Causal, dilated receptive field |
| Parameter count | ~1.3M | ~600K |
| Val accuracy (1K classes) | **75.9%** | 66.6% |
| Test accuracy | **74.3%** | 64.3% |
| Inference speed | ~3ms on GPU | ~2ms on GPU |
| Best for | Accuracy | Speed / smaller model size |

---

## Other Models

### BiLSTM v1 (`src/models/bilstm.py`)

Original version with 3 LSTM layers, 256 hidden dim, BatchNorm, and concat(max, mean, last) pooling. Superseded by v2 for large-class training.

### Siamese Network (`src/models/siamese.py`)

Used for similarity learning — can compare two sign sequences to determine if they're the same word. Useful for verification and few-shot learning.

### Transfer Learning (`src/models/transfer_learning.py`)

Utilities for fine-tuning a model pre-trained on a larger dataset to a smaller target vocabulary.
