# Inference API

## Realtime Predict

::: push.src.inference.realtime_predict

Real-time prediction pipeline that combines MediaPipe extraction, normalization, and model inference.

---

## LLM Post-Processing

::: push.src.inference.llm_postprocessing

Integration with Large Language Models (DeepSeek, Gemini, GPT) for sentence reconstruction from ASL word sequences.

### Prompt Structure

The LLM post-processor sends the following prompt:

```
System: You are a helpful assistant. I will give you a sequence of ASL
sign detections in order. For each gesture I provide the TOP-3 predictions
with confidence scores. Pick the most likely word from each set to
construct a grammatically correct English sentence. Fill in missing words
like 'the', 'is', 'a' as needed. Only output the final sentence, nothing else.

User: ASL signs detected (in order), with top-3 per gesture:
  Gesture 1: hello (82%) | help (11%) | how (5%)
  Gesture 2: world (74%) | word (15%) | work (8%)
```

---

## TTS (Text-to-Speech)

::: push.src.inference.tts

ElevenLabs integration for converting reconstructed sentences to speech audio.

---

## Visualization

::: push.src.visualization.plot_landmarks

---

## Live Inference Flow

```python
# The complete inference pipeline, end to end:

from push.src.extraction.mediapipe_extractor import MediaPipeExtractor
from push.src.preprocessing.normalize import normalize_sequence
from push.src.models.bilstm_v2 import BiLSTMv2
import torch
import json
from pathlib import Path

# 1. Load model and class names
models_dir = Path("models")
classes = json.loads((models_dir / "class_names.json").read_text())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BiLSTMv2(
    input_dim=294, hidden_dim=128,
    num_classes=len(classes), dropout=0.5,
)
ckpt = torch.load(models_dir / "bilstm_1000_best.pt", map_location=device)
model.load_state_dict(ckpt["state_dict"])
model.to(device).eval()

# 2. Initialize extractor
extractor = MediaPipeExtractor()

# 3. Inference loop (simplified)
import cv2
cap = cv2.VideoCapture(0)

buffer = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    landmarks = extractor.extract_frame(frame_rgb)  # (147,)
    buffer.append(landmarks)
    
    # Predict when buffer is full or hands disappear
    if len(buffer) >= 64:
        seq = np.stack(buffer)                              # (T, 147)
        norm = normalize_sequence(seq, target_frames=64,
                                  include_velocity=True)    # (64, 294)
        tensor = torch.from_numpy(norm).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits = model(tensor)
        
        probs = logits.softmax(dim=-1).squeeze(0)
        top_k = probs.topk(5)
        
        for idx, conf in zip(top_k.indices, top_k.values):
            print(f"  {classes[idx]}: {conf:.2%}")
        
        buffer.clear()

extractor.close()
cap.release()
```
