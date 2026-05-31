# Preprocessing API

## `normalize_sequence`

::: push.src.preprocessing.normalize
    handler: python
    options:
      show_root_heading: true
      show_source: true
      members:
        - normalize_sequence
        - spatial_normalize

---

## Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `P_DIM` | 21 | Pose dimension (7 keypoints × 3) |
| `H_DIM` | 126 | Hand dimension (21 × 2 hands × 3) |
| `FEATURE_DIM` | 147 | Raw feature dimension |
| `T_FIXED` | 64 | Target sequence length after resampling |
| `SMOOTH_WINDOW` | 5 | Savitzky-Golay filter window |
| `SMOOTH_ORDER` | 2 | Savitzky-Golay polynomial order |

---

## Pipeline Steps

### 1. Spatial Normalization

```python
from push.src.preprocessing.normalize import spatial_normalize

# Input:  (T, 147) raw landmarks
# Output: (T, 147) translation + scale invariant
normalized = spatial_normalize(landmarks)

# Internally:
#   center = (left_shoulder + right_shoulder) / 2
#   scale  = distance(left_shoulder, right_shoulder) + 1e-8
#   return (landmarks - center) / scale
```

### 2. Full Normalization Pipeline

```python
from push.src.preprocessing.normalize import normalize_sequence

# Input:  (T, 147) — variable length
# Output: (64, 294) — fixed length with velocity
normalized = normalize_sequence(
    sequence,
    target_frames=64,            # Fixed temporal resolution
    include_velocity=True,       # Add frame-to-frame velocity
)

# Pipeline:
#   1. spatial_normalize()
#   2. savgol_filter(window=5, order=2)
#   3. Linear interpolation to target_frames
#   4. Compute velocity (if include_velocity)
#   5. Concatenate [position, velocity]
```

---

## Segmentation

::: push.src.preprocessing.segmentation

---

## Augmentation

::: push.src.preprocessing.augmentation
