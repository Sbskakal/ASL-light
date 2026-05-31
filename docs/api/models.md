# Models API

## BiLSTMv2

::: push.src.models.bilstm_v2.BiLSTMv2
    handler: python
    options:
      show_root_heading: true
      show_source: true
      members:
        - __init__
        - forward

### Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_dim` | int | 294 | Input feature dimension (147 × 2 with velocity) |
| `hidden_dim` | int | 192 | LSTM hidden dimension |
| `num_layers` | int | 2 | Number of BiLSTM layers |
| `num_classes` | int | 30 | Number of output classes |
| `dropout` | float | 0.4 | Dropout rate applied after LSTM and in classifier |

### Input / Output

```
Input:  (batch_size, 64, 294)  — 64 frames of 294-dim features
Output: (batch_size, num_classes) — unnormalized logits
```

### Usage

```python
from push.src.models.bilstm_v2 import BiLSTMv2
import torch

model = BiLSTMv2(
    input_dim=294,
    hidden_dim=128,
    num_classes=1000,
    dropout=0.5,
)

x = torch.randn(32, 64, 294)  # (batch, frames, features)
logits = model(x)               # (32, 1000)
probs = logits.softmax(dim=-1)
```

---

## TCN

::: push.src.models.tcn.TCN
    handler: python
    options:
      show_root_heading: true
      show_source: true
      members:
        - __init__
        - forward

### Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_dim` | int | 294 | Input feature dimension |
| `num_channels` | list[int] | [128,128,128,128] | Channel sizes per TCN block |
| `kernel_size` | int | 5 | Convolution kernel size |
| `num_classes` | int | 30 | Number of output classes |
| `dropout` | float | 0.3 | Dropout rate |

### Input / Output

```
Input:  (batch_size, 294, 64)  — channel-first! Use x.permute(0,2,1)
Output: (batch_size, num_classes) — unnormalized logits
```

### Usage

```python
from push.src.models.tcn import TCN
import torch

model = TCN(
    input_dim=294,
    num_channels=[128, 128, 128, 128],
    kernel_size=5,
    num_classes=1000,
    dropout=0.3,
)

x = torch.randn(32, 64, 294)         # (batch, frames, features)
logits = model(x.permute(0, 2, 1))   # Permute to channel-first
probs = logits.softmax(dim=-1)
```

---

## BiLSTM (v1)

::: push.src.models.bilstm

Original version with 3 LSTM layers, 256 hidden dim, BatchNorm, and concat pooling. Superseded by BiLSTMv2 for large-class training.

---

## Siamese Network

::: push.src.models.siamese

---

## Transfer Learning

::: push.src.models.transfer_learning
