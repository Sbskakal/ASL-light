# Pipeline Overview

This document explains the complete data flow from raw video to a reconstructed English sentence.

---

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Training["🎓 Training Phase"]
        A1[Raw Videos<br/>.mp4 files] --> A2[MediaPipe<br/>Landmark Extraction]
        A2 --> A3[Raw Landmarks<br/>T × 147 .npy]
        A3 --> A4[Normalization<br/>+ Augmentation]
        A4 --> A5[Training Dataset<br/>64 × 294 per sample]
        A5 --> A6{Model Training}
        A6 --> A7[BiLSTMv2<br/>best checkpoint]
        A6 --> A8[TCN<br/>best checkpoint]
        A7 --> A9[models/]
        A8 --> A9
    end

    subgraph Inference["🔮 Inference Phase"]
        B1[Webcam] --> B2[MediaPipe<br/>Per-frame extraction]
        B2 --> B3[Gesture Buffer<br/>T × 147 frame stack]
        B3 --> B4[Normalization<br/>→ 64 × 294]
        B4 --> B5[BiLSTMv2<br/>Inference]
        B5 --> B6[Top-K Predictions<br/>with confidence scores]
        B6 --> B7[Word Queue<br/>cooldown-filtered]
    end

    subgraph Post["🤖 Post-Processing"]
        B7 --> C1[LLM<br/>DeepSeek / Gemini]
        C1 --> C2[Grammatical English<br/>Sentence]
        C2 --> C3[ElevenLabs TTS<br/>optional]
        C3 --> C4[🎵 Audio Output]
    end

    A9 -.-> B5
```

---

## Feature Vector: The 147-Dimensional Landmark

Every video frame is converted to a compact 147-dimensional vector:

```
┌──────────────┬──────────────────┬──────────────────┐
│   Pose (21)  │  Left Hand (63)   │  Right Hand (63)  │
├──────────────┼──────────────────┼──────────────────┤
│ Nose    (3)  │ Wrist       (3)   │ Wrist       (3)   │
│ LShoulder(3) │ ThumbCMC    (3)   │ ThumbCMC    (3)   │
│ RShoulder(3) │ ThumbMCP    (3)   │ ThumbMCP    (3)   │
│ LElbow  (3)  │ ...         ...   │ ...         ...   │
│ RElbow  (3)  │ PinkyTIP    (3)   │ PinkyTIP    (3)   │
│ LWrist  (3)  │            21 lmks │            21 lmks │
│ RWrist  (3)  │ × 3 = 63 dims     │ × 3 = 63 dims     │
└──────────────┴──────────────────┴──────────────────┘
            7 keypoints × 3 = 21 dims
```

**Why 147?** Face mesh and lower body are intentionally excluded — they add noise without contributing to sign discrimination. Left and right hands are mapped to fixed offsets based on MediaPipe's handedness classification.

---

## Normalization Pipeline

Raw `(T, 147)` sequences are transformed into `(64, 294)` model-ready inputs through five steps:

### Step 1: Spatial Normalization
```
center = (left_shoulder + right_shoulder) / 2   ← Translation invariant
scale  = distance(left_shoulder, right_shoulder) ← Scale invariant
landmarks = (landmarks - center) / scale
```

### Step 2: Savitzky-Golay Smoothing
- Window size: 5 frames
- Polynomial order: 2
- Reduces MediaPipe jitter while preserving motion edges

### Step 3: Temporal Resampling
- Target: **64 frames** via linear interpolation
- Normalizes across different signing speeds
- Sequences shorter than 64 are interpolated up; longer are interpolated down

### Step 4: Velocity Computation
```
velocity[t] = landmarks[t] - landmarks[t-1]
output[t] = concat(landmarks[t], velocity[t])  → 294 dims
```

### Step 5: Augmentation (Training Only)
- Random time warping (±20% speed)
- Gaussian noise (σ=0.01)
- Horizontal mirroring (50% probability)
- Generates ~60 variants per original video

---

## Inference Pipeline: Gesture Detection

The real-time system uses a **hands-present heuristic** for gesture boundary detection:

```mermaid
stateDiagram-v2
    [*] --> Ready: Start
    Ready --> Recording: Hands detected
    Recording --> Recording: Hands still present<br/>(accumulate frames)
    Recording --> FullBuffer: ≥200 frames
    FullBuffer --> Ready: Predict + clear
    Recording --> GracePeriod: Hands disappear
    GracePeriod --> GracePeriod: Absent < 10 frames<br/>(continue accumulating)
    GracePeriod --> Predict: Absent ≥ 10 frames<br/>AND ≥ 12 frames total
    GracePeriod --> Ready: Absent ≥ 10 frames<br/>AND < 12 frames total (discard)
    Predict --> Ready: Emit prediction + cooldown
```

- **Min frames**: 12 (discard too-short gestures)
- **Max frames**: 200 (force-predict long gestures)
- **Grace period**: 10 frames (allow momentary hand tracking loss)
- **Cooldown**: 1.5s between accepted predictions (avoid duplicates)

---

## Component Interactions

```mermaid
sequenceDiagram
    participant Cam as 📷 Camera
    participant MP as MediaPipe
    participant Buf as Gesture Buffer
    participant Model as BiLSTMv2
    participant Q as Word Queue
    participant LLM as LLM API
    participant UI as UI

    Cam->>MP: RGB frame (30fps)
    MP->>Buf: 147-dim vector
    Note over Buf: Accumulate while<br/>hands detected
    Buf->>Model: (T, 147) → normalize → (64, 294)
    Model->>Q: Top-5 word + confidence
    Q->>UI: Display detected word
    UI->>LLM: Send all words
    LLM->>UI: Grammatical sentence
```
