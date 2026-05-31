# Extraction API

## `MediaPipeExtractor`

::: push.src.extraction.mediapipe_extractor.MediaPipeExtractor
    handler: python
    options:
      show_root_heading: true
      show_source: true
      members:
        - __init__
        - extract_frame
        - extract_video
        - process_directory
        - close

---

## Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `UPPER_POSE_INDICES` | `[0, 11, 12, 13, 14, 15, 16]` | MediaPipe pose landmark indices used |
| `N_POSE_KEYPOINTS` | 7 | Number of upper-body keypoints |
| `N_HAND_LANDMARKS` | 21 | Landmarks per hand |
| `POSE_DIM` | 21 | Pose feature dimensions (7 × 3) |
| `HAND_DIM` | 126 | Hand feature dimensions (21 × 2 × 3) |
| `FEATURE_DIM` | 147 | Total feature vector dimension |

---

## Feature Vector Layout

```
Index Range    │ Component          │ MediaPipe Source
───────────────┼────────────────────┼──────────────────
0–2            │ Nose (x, y, z)     │ Pose idx 0
3–5            │ Left Shoulder      │ Pose idx 11
6–8            │ Right Shoulder     │ Pose idx 12
9–11           │ Left Elbow         │ Pose idx 13
12–14          │ Right Elbow        │ Pose idx 14
15–17          │ Left Wrist         │ Pose idx 15
18–20          │ Right Wrist        │ Pose idx 16
21–83          │ Left Hand (21×3)   │ Hand, handedness="Left"
84–146         │ Right Hand (21×3)  │ Hand, handedness="Right"
```

---

## Usage Examples

### Single Frame Extraction

```python
from push.src.extraction.mediapipe_extractor import MediaPipeExtractor
import cv2

extractor = MediaPipeExtractor()

# Read a frame from webcam
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# Extract 147-dim vector
landmarks = extractor.extract_frame(frame_rgb)
print(landmarks.shape)  # (147,)

extractor.close()
```

### Video File Processing

```python
from pathlib import Path

with MediaPipeExtractor() as extractor:
    # Extract all frames from a video
    landmarks = extractor.extract_video(
        Path("signs/hello.mp4"),
        stride=1,           # Process every frame
    )
    print(landmarks.shape)  # (num_frames, 147)
```

### Batch Directory Processing

```python
with MediaPipeExtractor() as extractor:
    processed, skipped = extractor.process_directory(
        input_dir=Path("videos/hello/"),
        output_dir=Path("landmarks/hello/"),
        extensions=(".mp4", ".avi", ".mov"),
    )
    print(f"Processed: {processed}, Skipped: {skipped}")
```

### Context Manager Support

```python
# Automatically closes MediaPipe resources on exit
with MediaPipeExtractor(
    min_pose_confidence=0.6,
    min_hand_confidence=0.6,
) as extractor:
    landmarks = extractor.extract_video(Path("video.mp4"))
```
