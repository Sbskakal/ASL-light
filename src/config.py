"""
Central configuration for the sign language recognition pipeline.
Import from here instead of hardcoding constants across modules.
"""
from pathlib import Path

# ── Landmark extraction ───────────────────────────────────────────────
N_HAND_LANDMARKS = 21          # MediaPipe hands per hand
N_POSE_KEYPOINTS = 7           # upper-body only (nose, shoulders, elbows, wrists)
UPPER_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16]

POSE_DIM = N_POSE_KEYPOINTS * 3           # 21
HAND_DIM = N_HAND_LANDMARKS * 3 * 2       # 126
FEATURE_DIM = POSE_DIM + HAND_DIM         # 147

# Feature vector layout
LEFT_HAND_OFFSET = POSE_DIM               # 21
RIGHT_HAND_OFFSET = POSE_DIM + HAND_DIM // 2  # 84
L_SHOULDER_IDX = 3
R_SHOULDER_IDX = 6

# With dynamics
FEATURE_DIM_VEL = FEATURE_DIM * 2         # 294
FEATURE_DIM_ACC = FEATURE_DIM * 3         # 441

# ── Temporal processing ───────────────────────────────────────────────
T_FIXED = 64                  # target frames after resampling
WINDOW_SIZE = 64              # sliding window for real-time inference
STEP_SIZE = 16                # stride for sliding window
SMOOTH_WINDOW = 5             # Savitzky-Golay window
SMOOTH_ORDER = 2              # SG polynomial order

# ── Model ─────────────────────────────────────────────────────────────
HIDDEN_DIM = 256
DROPOUT = 0.3
TOP_K = 3

# ── Training ──────────────────────────────────────────────────────────
BATCH_SIZE = 32
LR_PRETRAIN = 1e-3
LR_FINETUNE = 1e-4
MAX_EPOCHS = 100
LABEL_SMOOTHING = 0.1

# ── Paths ─────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"

# Experiment-specific
EXP_30_CLASSES = EXPERIMENTS_DIR / "exp_30_classes"
EXP_100_CLASSES = EXPERIMENTS_DIR / "exp_100_classes"
EXP_1000_CLASSES = EXPERIMENTS_DIR / "exp_1000_classes"
