# Data Preparation

## Overview

The data pipeline takes raw ASL videos and produces normalized, augmented landmark sequences ready for model training.

---

## Step 1: Class Selection

**Script**: `main/select_1000_classes.py`

From the full 2,731-class ASL dataset, we select approximately 1,000 classes whose words can be combined into meaningful English sentences.

### Selection Strategy

A curated vocabulary is organized into categories:

| Category | Example Words | Count |
|----------|--------------|-------|
| Pronouns / People | I, YOU, HE, SHE, WE, THEY, PERSON, FRIEND, FAMILY... | ~45 |
| Question Words | WHAT, WHEN, WHERE, WHO, WHY, HOW | 7 |
| Verbs | WANT, NEED, GO, COME, EAT, DRINK, SLEEP, KNOW... | ~120 |
| Nouns | HOME, SCHOOL, CAR, FOOD, WATER, MONEY, TIME... | ~115 |
| Adjectives | GOOD, BAD, BIG, SMALL, HAPPY, SAD, HOT, COLD... | ~105 |
| Prepositions / Conjunctions | AND, BUT, FOR, WITH, FROM, TO, IN, ON, IF... | ~35 |
| Numbers / Time | ONE, TWO, THREE, TODAY, TOMORROW, NOW, ALWAYS... | ~55 |
| Phrases / Greetings | HELLO, YES, NO, PLEASE, THANKYOU, SORRY, BYE... | ~20 |
| Extra | EXAMPLE, REASON, WAY, NAME, AGE, ADDRESS, POWER... | ~50 |

### Matching Algorithm

ASL class names use naming conventions like `WANT1`, `WANT2`, `DONTWANT`. The matcher handles these:

```python
def match_class(cls_name, search_terms):
    cls_upper = cls_name.upper()
    
    # 1. Exact match
    if cls_upper in search_terms:
        return True
    
    # 2. Prefix match: "WANT" matches "WANT1", "WANT2"
    for term in search_terms:
        if cls_upper.startswith(term):
            remainder = cls_upper[len(term):]
            if remainder == '' or remainder[0].isdigit():
                return True
    
    # 3. Substring match: "WANT" in "DONTWANT"
    for term in search_terms:
        if len(term) >= 4 and term in cls_upper:
            return True
    
    return False
```

**Output**: `class_names.json` with ~1,000 selected classes.

---

## Step 2: Landmark Extraction

**Module**: `src/extraction/mediapipe_extractor.py`

### MediaPipe Configuration

Uses Google's MediaPipe Tasks API with two landmarker models:

```python
# Pose Landmarker — upper body only (7 keypoints)
UPPER_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16]
# 0: Nose, 11/12: Shoulders, 13/14: Elbows, 15/16: Wrists

# Hand Landmarker — both hands, 21 landmarks each
num_hands = 2
```

### Feature Vector Layout

```
Position  0-2:   Nose (x, y, z)
Position  3-5:   Left Shoulder
Position  6-8:   Right Shoulder
Position  9-11:  Left Elbow
Position 12-14:  Right Elbow
Position 15-17:  Left Wrist
Position 18-20:  Right Wrist
Position 21-83:  Left Hand (21 landmarks × 3)
Position 84-146: Right Hand (21 landmarks × 3)
```

### Processing Modes

```python
extractor = MediaPipeExtractor()

# Single frame
vec = extractor.extract_frame(rgb_image)  # → (147,)

# Full video
landmarks = extractor.extract_video(video_path)  # → (T, 147)

# Batch directory
processed, skipped = extractor.process_directory(
    input_dir, output_dir
)
```

---

## Step 3: Normalization

**Module**: `src/preprocessing/normalize.py`

### Core Function

```python
from push.src.preprocessing.normalize import normalize_sequence

# Raw sequence: (T, 147) — variable length
# Output:        (64, 294) — fixed length with velocity
normalized = normalize_sequence(
    sequence,
    target_frames=64,        # Target temporal resolution
    include_velocity=True,   # Add frame-to-frame velocity
)
```

### Processing Details

#### Spatial Normalization
```python
def spatial_normalize(landmarks):
    center = shoulder_midpoint(landmarks)  # Translation origin
    scale = shoulder_distance(landmarks)   # Scale factor
    return (landmarks - center) / scale
```

This makes the model invariant to:
- **Position**: Where the person stands in the frame
- **Scale**: How close/far from the camera
- **Body size**: Different arm lengths

#### Savitzky-Golay Filter

A 2nd-order polynomial fit over a 5-frame sliding window:

```python
from scipy.signal import savgol_filter
smoothed = savgol_filter(landmarks, window_length=5, polyorder=2, axis=0)
```

#### Temporal Resampling

Linear interpolation to exactly 64 frames, normalizing for:
- Different signing speeds (fast vs. slow)
- Different video lengths / frame rates

```python
from scipy.interpolate import interp1d
resampled = interp1d(old_time_axis, sequence, axis=0)(new_time_axis)
```

---

## Step 4: Augmentation

**Module**: `src/preprocessing/augmentation.py`

Applied during training only. Each original video produces ~60 augmented variants:

| Technique | Parameters | Purpose |
|-----------|-----------|---------|
| Time warping | Stretch/squash ±20% | Simulate different signing speeds |
| Gaussian noise | σ=0.01 per dimension | Robustness to MediaPipe jitter |
| Horizontal mirroring | 50% probability | Handedness invariance |

---

## Step 5: Dataset Loading

**Module**: `src/data/dataset.py`

```python
from push.src.data.dataset import LandmarkDataset

dataset = LandmarkDataset("splits/train")
# Automatically:
#   - Reads class names from subdirectory names
#   - Loads all .npy files per class
#   - Assigns integer labels alphabetically
#   - Filters empty/corrupt files

print(dataset.num_classes)   # ~1,000
print(dataset.feature_dim)   # 294 (from first sample)
```

### Data Split Strategy

**Grouped by video ID** — the most important anti-leakage measure:

```python
# Group files by original video ID (strip _augN suffix)
groups = defaultdict(list)
for f in class_files:
    base = f.stem.rsplit("_aug", 1)[0]  # Remove augmentation marker
    groups[base].append(f)

# Assign whole groups to splits — never split a group
train_groups, val_groups, test_groups = split_groups(groups)
```

This ensures augmented variants of the same original video always stay **in the same split**, preventing the model from cheating by memorizing specific videos.

### Split Ratios

| Split | Target per class | Notes |
|-------|-----------------|-------|
| Train | ~50 files | Greedy group assignment |
| Validation | ~50% of remaining groups | |
| Test | ~50% of remaining groups | |

---

## Full Pipeline Script

**Script**: `main/process_1000_pipeline.py`

Runs the complete data preparation pipeline with resume support:

```bash
python main/process_1000_pipeline.py
```

```
Output Structure:
experiments/exp_1000_classes/english/
├── videos/{class}/       # Original .mp4 per class
├── landmarks/{class}/    # Raw .npy per video (T, 147)
├── normalized/{class}/   # Normalized .npy (64, 294)
└── augmented/{class}/    # Augmented .npy (60 variants per video)
```
