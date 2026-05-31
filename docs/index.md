# 🤟 ASL Sign Language → LLM Pipeline

**End-to-end American Sign Language (ASL) recognition system** that captures hand and body gestures from a camera, classifies them using deep learning models, and reconstructs grammatically correct English sentences using Large Language Models.

---

## What This Project Does

```mermaid
graph LR
    A[📷 Camera] --> B[🧠 MediaPipe<br/>147-dim landmarks]
    B --> C[📐 Normalization<br/>64 frames × 294 dims]
    C --> D[🔮 BiLSTMv2<br/>1,000+ classes]
    D --> E[📝 Word Queue]
    E --> F[🤖 LLM<br/>Sentence Reconstruction]
    F --> G[💬 English Sentence]
```

1. **Capture** — Webcam records your ASL signs in real time
2. **Extract** — MediaPipe extracts 147-dimensional landmark vectors (pose + both hands) per frame
3. **Normalize** — Spatial normalization + velocity computation → fixed-length sequences (64 frames × 294 dims)
4. **Classify** — BiLSTMv2 deep learning model predicts the word from 1,000+ ASL classes
5. **Reconstruct** — LLM (DeepSeek/Gemini) converts the word sequence into a grammatically correct sentence
6. **Speak** — Optional TTS (ElevenLabs) reads the sentence aloud

---

## Performance

| Model | Val Accuracy | Test Accuracy | Test F1 (Weighted) |
|-------|-------------|---------------|-------------------|
| **BiLSTMv2** | 75.9% | 74.3% | 72.9% |
| TCN | 66.6% | 64.3% | 62.8% |

*Trained on ~1,000 sentence-formable English ASL classes with ~50 samples per class.*

---

## Project Structure at a Glance

| Directory | Purpose |
|-----------|---------|
| `src/` | Core library — models, preprocessing, training, extraction |
| `main/` | Pipeline scripts — training, inference, class selection, Optuna |
| `models/` | Trained checkpoints (`.pt`) and class lists |
| `streamlit_app/` | Browser-based UI with live camera + LLM integration |
| `react_app/` | Alternative React front-end with WebSocket |
| `docs/` | This documentation |

---

## Quick Start

```bash
# 1. Install dependencies
pip install torch numpy opencv-python mediapipe optuna streamlit websockets

# 2. Start the Streamlit UI (with built-in camera + LLM)
streamlit run streamlit_app/streamlit_app_1000.py

# 3. Or run the OpenCV live inference directly
python main/live_inference.py --model bilstm

# 3. Or run the react app
python main/live_inference_react.py --model bilstm
cd c:\Users\Nitro5\Desktop\push\react_app\app
npm run dev
# 4. Build and serve this documentation
mkdocs serve
```

---

## Key Design Decisions

- **BiLSTM over Transformer** — Better for small datasets (~50 samples/class); transformers need more data
- **Mean pooling only** — No max pooling or last hidden state, which encourage memorization
- **Video-ID grouped splits** — Augmented variants of the same source video stay in the same split to prevent data leakage
- **Multi-process GUI architecture** — Camera daemon runs in a separate process so Streamlit's rerun loop can't interfere with OpenCV
- **Heavy regularization** — Mixup (α=0.8), label smoothing (0.075), dropout (0.4–0.5), weight decay — critical for large-class small-sample regimes
