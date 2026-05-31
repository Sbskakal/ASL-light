"""
Spatial + temporal normalization for sign language landmark sequences.

Pipeline per sequence:
  1. Center at shoulder midpoint → translation-invariant
  2. Scale by shoulder distance  → scale-invariant
  3. Savitzky-Golay smoothing    → reduce jitter
  4. Resample to T_fixed frames  → fixed-length input for model
  5. Compute velocity + optional acceleration → capture motion dynamics

Final dimension with velocity: FEATURE_DIM * 2 = 294
Final dimension with velocity + acceleration: FEATURE_DIM * 3 = 441
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d

# ── Constants (synced with mediapipe_extractor.py) ──
P_DIM = 21       # pose dimension (7 keypoints x 3)
H_DIM = 126      # hand dimension (21 x 2 hands x 3)
FEATURE_DIM = P_DIM + H_DIM  # 147

L_SHOULDER_START = 3   # indices 3,4,5 in feature vector
R_SHOULDER_START = 6   # indices 6,7,8

T_FIXED = 64           # target sequence length
SMOOTH_WINDOW = 5      # Savitzky-Golay window
SMOOTH_ORDER = 2       # polynomial order


# ── Spatial normalization ─────────────────────────────────────────────

def _shoulder_center(landmarks: np.ndarray) -> np.ndarray:
    """Midpoint between left and right shoulders."""
    ls = landmarks[..., L_SHOULDER_START:L_SHOULDER_START + 3]
    rs = landmarks[..., R_SHOULDER_START:R_SHOULDER_START + 3]
    return (ls + rs) / 2.0


def _shoulder_dist(landmarks: np.ndarray) -> np.ndarray:
    """Euclidean distance between left and right shoulders."""
    ls = landmarks[..., L_SHOULDER_START:L_SHOULDER_START + 3]
    rs = landmarks[..., R_SHOULDER_START:R_SHOULDER_START + 3]
    return np.linalg.norm(ls - rs, axis=-1) + 1e-8


def spatial_normalize(landmarks: np.ndarray) -> np.ndarray:
    """
    Center at shoulder midpoint, scale by shoulder width.

        p_norm = (p - center) / scale

    Args:
        landmarks: (T, FEATURE_DIM) or (FEATURE_DIM,)
    Returns same shape, normalized.
    """
    center = _shoulder_center(landmarks)
    scale = _shoulder_dist(landmarks)

    out = landmarks.copy()
    D = out.shape[-1]
    n_kp = D // 3

    if out.ndim == 1:
        out = out[np.newaxis, :]
        center = np.atleast_2d(center)
        scale = np.atleast_1d(scale)
        for k in range(n_kp):
            s = k * 3
            out[:, s:s + 3] = (out[:, s:s + 3] - center) / scale[:, np.newaxis]
        return out[0]

    for k in range(n_kp):
        s = k * 3
        out[:, s:s + 3] = (landmarks[:, s:s + 3] - center) / scale[:, np.newaxis]
    return out


# ── Temporal normalization ────────────────────────────────────────────

def temporal_smooth(
    landmarks: np.ndarray,
    window: int = SMOOTH_WINDOW,
    order: int = SMOOTH_ORDER,
) -> np.ndarray:
    """Savitzky-Golay smoothing along the time axis."""
    if landmarks.shape[0] < window:
        return landmarks
    return savgol_filter(landmarks, window, order, axis=0)


def resample_temporal(
    landmarks: np.ndarray,
    target_frames: int = T_FIXED,
) -> np.ndarray:
    """Resample sequence to fixed length via linear interpolation."""
    T = landmarks.shape[0]
    if T == 0:
        return np.zeros((target_frames, landmarks.shape[1]), dtype=np.float32)
    if T == 1:
        return np.tile(landmarks, (target_frames, 1))
    if T == target_frames:
        return landmarks.copy()

    old_t = np.linspace(0, 1, T)
    new_t = np.linspace(0, 1, target_frames)
    f = interp1d(old_t, landmarks, axis=0, kind="linear", fill_value="extrapolate")
    return f(new_t).astype(np.float32)


# ── Motion dynamics ───────────────────────────────────────────────────

def compute_velocity(landmarks: np.ndarray) -> np.ndarray:
    """Frame-to-frame velocity (first discrete difference)."""
    vel = np.zeros_like(landmarks)
    vel[1:] = landmarks[1:] - landmarks[:-1]
    return vel


def compute_acceleration(velocity: np.ndarray) -> np.ndarray:
    """Frame-to-frame acceleration from velocity."""
    acc = np.zeros_like(velocity)
    acc[1:] = velocity[1:] - velocity[:-1]
    return acc


# ── Full pipeline ─────────────────────────────────────────────────────

def normalize_sequence(
    landmarks: np.ndarray,
    target_frames: int = T_FIXED,
    smooth_window: int = SMOOTH_WINDOW,
    include_velocity: bool = True,
    include_acceleration: bool = False,
) -> np.ndarray:
    """
    Full normalization + dynamics pipeline for one sequence.

    Args:
        landmarks: (T, FEATURE_DIM) raw extracted landmarks.
        target_frames: fixed length after temporal resampling.
        smooth_window: Savitzky-Golay window (set < 3 to skip smoothing).
        include_velocity: append velocity features.
        include_acceleration: append acceleration features (requires velocity=True).

    Returns:
        (target_frames, out_dim) where out_dim is:
          147  positions only
          294  positions + velocity
          441  positions + velocity + acceleration
    """
    if landmarks.shape[0] == 0:
        empty = np.zeros((target_frames, FEATURE_DIM), dtype=np.float32)
        mult = 1 + int(include_velocity) + int(include_acceleration)
        if mult > 1:
            empty = np.tile(empty, (1, mult))
        return empty

    # 1. Spatial: center + scale
    norm = spatial_normalize(landmarks)

    # 2. Temporal smoothing
    if smooth_window >= 3:
        norm = temporal_smooth(norm, window=smooth_window)

    # 3. Resample to fixed length
    norm = resample_temporal(norm, target_frames=target_frames)

    # 4. Append dynamics
    parts = [norm]
    if include_velocity:
        vel = compute_velocity(norm)
        parts.append(vel)
        if include_acceleration:
            acc = compute_acceleration(vel)
            parts.append(acc)

    return np.concatenate(parts, axis=-1).astype(np.float32)


def get_output_dim(
    include_velocity: bool = True,
    include_acceleration: bool = False,
) -> int:
    """Return the feature dimension after normalization."""
    mult = 1 + int(include_velocity) + int(include_acceleration)
    return FEATURE_DIM * mult
