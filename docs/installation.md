# Installation

## Prerequisites

- **Python** 3.10 or later
- **pip** package manager
- **CUDA-capable GPU** (optional, but strongly recommended for training)
- **Webcam** for live inference

## Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd push
```

### 2. Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Core ML dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy

# MediaPipe for landmark extraction
pip install mediapipe opencv-python

# Training utilities
pip install optuna

# Streamlit UI
pip install streamlit requests

# React WebSocket backend
pip install websockets

# Documentation
pip install mkdocs mkdocs-material mkdocstrings-python
```

### 4. Download MediaPipe Model Files

The following `.task` files must be present in `src/extraction/`:

| File | Purpose | Size |
|------|---------|------|
| `pose_landmarker.task` | Upper-body pose detection | ~5 MB |
| `hand_landmarker.task` | Hand landmark detection | ~10 MB |
| `pose_landmarker_heavy.task` | Higher-accuracy pose (optional) | ~10 MB |

These are downloaded automatically by MediaPipe on first use. The `_resolve_model()` function in `mediapipe_extractor.py` checks for the `_heavy` variant first.

### 5. Verify Installation

```bash
# Check that the core imports work
python -c "from push.src.models.bilstm_v2 import BiLSTMv2; print('✓ BiLSTMv2 loaded')"
python -c "from push.src.extraction.mediapipe_extractor import MediaPipeExtractor; print('✓ MediaPipe loaded')"

# Check that models directory exists with checkpoints
ls models/
```

### 6. (Optional) GPU Setup

```bash
# Verify CUDA is available to PyTorch
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
```

For training 1,000+ classes, a GPU with at least 8 GB VRAM is recommended. Inference-only mode works fine on CPU.
