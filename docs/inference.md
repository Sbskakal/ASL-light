# Live Inference

Two inference modes are available: a standalone OpenCV window and a WebSocket server for browser-based UIs.

---

## Standalone Inference

**Script**: `main/live_inference.py`

```bash
# Run with BiLSTMv2 (recommended)
python main/live_inference.py --model bilstm

# Run with TCN
python main/live_inference.py --model tcn

# Run both — press M to switch during inference
python main/live_inference.py --model both

# Custom camera and confidence threshold
python main/live_inference.py --model bilstm --camera 1 --confidence 0.20
```

### Command-Line Arguments

| Argument | Default | Choices | Description |
|----------|---------|---------|-------------|
| `--model` | `bilstm` | `tcn`, `bilstm`, `both` | Model to use for inference |
| `--camera` | `0` | Any integer | Camera device index |
| `--confidence` | `0.15` | 0.0 – 1.0 | Minimum confidence to display prediction |

### Gesture Detection Algorithm

```
Frame Loop (30 FPS):
│
├─ Extract 147-dim landmark per frame
├─ Check: are hands detected?
│
├─ YES → accumulate frame to buffer
│  └─ If buffer ≥ 200 frames: force-predict, clear buffer
│
├─ NO (but was in gesture) → grace counter++
│  └─ Still accumulate frames
│  └─ If grace ≥ 10 frames:
│     ├─ If buffer ≥ 12 frames: normalize → model → predict
│     └─ If buffer < 12 frames: discard (too short)
│     └─ Clear buffer, reset grace
│
└─ Draw HUD overlay:
   ├─ Status (Ready / Recording / Prediction)
   ├─ Current prediction + confidence
   ├─ Top-5 results with scores
   ├─ Gesture buffer progress bar
   └─ FPS counter
```

### Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `M` | Switch model (only in `--model both` mode) |

### HUD Layout

```
┌────────────────────────────────────────┐
│  [bilstm] hello        82%     FPS: 28 │  ← Status + prediction
│                                        │
│                📷 Camera Feed           │
│          (with landmark overlay)        │
│                                        │
├────────────────────────────────────────┤
│  hello                           82%   │  ← Large prediction text
│  help                            11%   │
│  how                              5%   │  ← Top-5 candidates
│  hi                               2%   │
│                                        │
│  ════════════════░░░░░░░░░░░░░░░░░░   │  ← Buffer progress bar
└────────────────────────────────────────┘
```

---

## WebSocket Server

**Script**: `main/live_inference_react.py`

```bash
# Start WebSocket server on default port 8765
python main/live_inference_react.py

# Custom port
python main/live_inference_react.py --port 9000
```

### Protocol

The server emits JSON messages for each detected sign:

```json
{
  "type": "prediction",
  "time": 3,
  "candidates": [
    ["hello", 0.82],
    ["help", 0.11],
    ["how", 0.05],
    ["hi", 0.02],
    ["hey", 0.01]
  ],
  "model": "bilstm",
  "confidence": 0.82,
  "above_threshold": true
}
```

### Architecture

```
┌──────────────────┐     WebSocket      ┌──────────────────┐
│  Camera Thread    │ ←─────────────── → │  React App        │
│  (OpenCV +        │    ws://localhost  │  (Browser)        │
│   MediaPipe +     │        :8765       │                   │
│   BiLSTMv2)       │                    │                   │
└──────────────────┘                    └──────────────────┘
```

The camera loop runs in a **daemon thread** while the main thread serves WebSocket connections. A thread-safe queue buffers predictions between the camera thread and WebSocket handler.

### WebSocket Client Example

```javascript
const ws = new WebSocket("ws://localhost:8765");

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === "prediction" && data.above_threshold) {
    console.log(`Detected: ${data.candidates[0][0]} (${(data.confidence * 100).toFixed(0)}%)`);
    console.log(`Top-3: ${data.candidates.slice(0,3).map(c => c[0]).join(", ")}`);
  }
};
```

---

## Inference Configuration

### Tuning for Your Environment

| Parameter | Location | Default | Tuning Advice |
|-----------|----------|---------|---------------|
| `CONFIDENCE_THR` | `live_inference.py:39` | 0.15 | Lower = more detections (more noise). Raise for fewer but higher-quality |
| `MIN_GESTURE_FRAMES` | `live_inference.py:36` | 12 | Minimum gesture duration. Increase if getting too many false positives |
| `MAX_GESTURE_FRAMES` | `live_inference.py:37` | 200 | Maximum gesture duration. Decrease for faster response |
| `GRACE_FRAMES` | `live_inference.py:38` | 10 | Frames to wait after hands disappear. Increase if signs are being cut off |
| `TARGET_FRAMES` | `live_inference.py:40` | 64 | Must match training (do not change) |
| `TOP_K` | `live_inference.py:41` | 5 | Number of top predictions to display |
| `COOLDOWN` | `live_inference_react.py:32` | 1.5 | Seconds between accepted predictions. Increase to reduce duplicates |

### Performance

Typical inference latency on consumer hardware:

| Hardware | Per-frame Extraction | Model Inference | End-to-end (gesture) |
|----------|---------------------|-----------------|---------------------|
| NVIDIA RTX 3060 | ~8ms | ~3ms | ~45ms |
| Apple M1 | ~12ms | ~8ms | ~65ms |
| CPU (i7-12700H) | ~15ms | ~25ms | ~120ms |

The pipeline runs comfortably at 30 FPS on GPU and 20+ FPS on modern CPUs.
