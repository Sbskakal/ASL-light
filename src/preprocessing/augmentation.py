"""
Data augmentation for sign language landmark sequences.

Works on normalized (T, D) arrays where D = 147 (positions only),
294 (positions + velocity), or 441 (positions + velocity + acceleration).
All transforms correctly handle the velocity/acceleration portions.

Critical for few-shot scenarios (Moroccan dataset may have as few as
1 example per class).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d

# Feature layout constants (synced with normalize.py)
_P_DIM = 147          # position dimension
_V_OFFSET = _P_DIM    # velocity starts here
_A_OFFSET = _P_DIM * 2  # acceleration starts here


def time_warp(landmarks: np.ndarray, sigma: float = 0.18) -> np.ndarray:
    """
    Non-linear time stretching.
    Randomly warps the time axis while preserving overall duration.
    """
    T = landmarks.shape[0]
    if T < 3:
        return landmarks

    t = np.arange(T, dtype=np.float32)
    warp = np.cumsum(np.abs(np.random.randn(T).astype(np.float32) * sigma + 1.0))
    warp = (warp - warp[0]) / (warp[-1] - warp[0]) * (T - 1)
    indices = np.clip(np.round(warp).astype(int), 0, T - 1)
    return landmarks[indices]


def spatial_jitter(landmarks: np.ndarray, sigma: float = 0.01) -> np.ndarray:
    """Add small Gaussian noise to all landmark coordinates."""
    noise = np.random.randn(*landmarks.shape).astype(np.float32) * sigma
    return landmarks + noise


def _mirror_half(arr: np.ndarray) -> np.ndarray:
    """Swap left/right pose and hands within one feature half (position or velocity)."""
    flipped = arr.copy()
    # Swap pose pairs: (L_shoulder,R_shoulder), (L_elbow,R_elbow), (L_wrist,R_wrist)
    # Indices: 3, 6, 9, 12, 15, 18
    for ls, rs in [(3, 6), (9, 12), (15, 18)]:
        tmp = flipped[:, ls:ls + 3].copy()
        flipped[:, ls:ls + 3] = flipped[:, rs:rs + 3]
        flipped[:, rs:rs + 3] = tmp
    # Swap hands: left(21:84) <-> right(84:147)
    lh = flipped[:, 21:84].copy()
    flipped[:, 21:84] = flipped[:, 84:147]
    flipped[:, 84:147] = lh
    return flipped


def mirror_flip(landmarks: np.ndarray) -> np.ndarray:
    """
    Swap left and right hands + pose to simulate left-handed signers.
    Works on (T, 147), (T, 294), or (T, 441) — velocity and acceleration
    halves are also mirrored.
    """
    D = landmarks.shape[1]
    flipped = landmarks.copy()

    # Mirror position half (always present)
    flipped[:, :_P_DIM] = _mirror_half(landmarks[:, :_P_DIM])

    # Mirror velocity half if present
    if D >= _P_DIM * 2:
        flipped[:, _V_OFFSET:_V_OFFSET + _P_DIM] = _mirror_half(
            landmarks[:, _V_OFFSET:_V_OFFSET + _P_DIM]
        )

    # Mirror acceleration half if present
    if D >= _P_DIM * 3:
        flipped[:, _A_OFFSET:_A_OFFSET + _P_DIM] = _mirror_half(
            landmarks[:, _A_OFFSET:_A_OFFSET + _P_DIM]
        )

    return flipped


def speed_perturbation(
    landmarks: np.ndarray,
    factor_range: tuple[float, float] = (0.8, 1.2),
) -> np.ndarray:
    """
    Resample at a modified speed (stretch or compress time axis).
    Preserves the original number of frames.
    """
    T = landmarks.shape[0]
    if T < 2:
        return landmarks

    factor = np.random.uniform(*factor_range)
    new_T = int(np.round(T * factor))
    new_T = max(2, new_T)

    old_t = np.linspace(0, 1, T)
    stretch_t = np.linspace(0, 1, new_T)
    f = interp1d(old_t, landmarks, axis=0, kind="linear")

    # Resample back to original length
    back_t = np.linspace(0, 1, T)
    f2 = interp1d(stretch_t, f(stretch_t), axis=0, kind="linear", fill_value="extrapolate")
    return f2(back_t).astype(np.float32)


def frame_dropout(landmarks: np.ndarray, drop_prob: float = 0.15) -> np.ndarray:
    """
    Randomly drop frames and interpolate them back.
    Simulates camera frame drops and improves robustness to missing data.
    """
    T = landmarks.shape[0]
    if T < 5:
        return landmarks

    mask = np.random.rand(T) > drop_prob
    kept_count = mask.sum()
    if kept_count < 3:
        return landmarks

    kept = landmarks[mask]
    old_t = np.linspace(0, 1, kept_count)
    new_t = np.linspace(0, 1, T)
    f = interp1d(old_t, kept, axis=0, kind="linear", fill_value="extrapolate")
    return f(new_t).astype(np.float32)


def rotation_2d(landmarks: np.ndarray, max_angle_deg: float = 20.0) -> np.ndarray:
    """
    Apply random 2D rotation in the image plane (x, y only).
    Simulates slight camera tilt or body lean.
    """
    angle_rad = np.radians(np.random.uniform(-max_angle_deg, max_angle_deg))
    c, s = np.cos(angle_rad), np.sin(angle_rad)

    rotated = landmarks.copy()
    D = landmarks.shape[1]
    n_kp = D // 3
    for k in range(n_kp):
        start = k * 3
        x = landmarks[:, start].copy()
        y = landmarks[:, start + 1].copy()
        rotated[:, start] = x * c - y * s
        rotated[:, start + 1] = x * s + y * c

    return rotated


def apply_augmentations(
    landmarks: np.ndarray,
    augments: list[str] | None = None,
    min_transforms: int = 2,
) -> np.ndarray:
    """
    Apply a random subset of augmentations.
    Each augmentation has 50% probability. At least min_transforms are always applied.

    Args:
        landmarks: (T, D) normalized sequence.
        augments: list of transform names, or None for all six.
        min_transforms: guarantee at least this many transforms are applied.

    Returns augmented copy (original is not modified).
    """
    if augments is None:
        augments = ["time_warp", "jitter", "mirror", "speed", "dropout", "rotate"]

    _MAP = {
        "time_warp": time_warp,
        "jitter": spatial_jitter,
        "mirror": mirror_flip,
        "speed": speed_perturbation,
        "dropout": frame_dropout,
        "rotate": rotation_2d,
    }

    out = landmarks.copy()

    # Shuffle so the "guaranteed" transforms are random, not always the first ones
    names = list(augments)
    np.random.shuffle(names)

    applied = 0
    for name in names:
        if name not in _MAP:
            continue
        # Once we've hit min_transforms, 50% chance per remaining transform
        if applied >= min_transforms and np.random.rand() > 0.5:
            continue
        out = _MAP[name](out)
        applied += 1

    return out


# ── Strong augmentations for simulating different signers ────────────────

def hand_scale(landmarks: np.ndarray, factor_range: tuple[float, float] = (0.85, 1.15)) -> np.ndarray:
    """Scale hand landmarks to simulate different hand sizes."""
    out = landmarks.copy()
    D = landmarks.shape[1]
    factor = np.random.uniform(*factor_range)
    n_kp = D // 3
    for k in range(7, n_kp):  # skip pose (indices 0-6), scale hands only
        start = k * 3
        out[:, start:start + 3] *= factor
    return out


def strong_jitter(landmarks: np.ndarray, sigma: float = 0.04) -> np.ndarray:
    """4x stronger noise than spatial_jitter — simulates different finger proportions."""
    noise = np.random.randn(*landmarks.shape).astype(np.float32) * sigma
    return landmarks + noise


def arm_shift(landmarks: np.ndarray, shift_range: tuple[float, float] = (0.03, 0.08)) -> np.ndarray:
    """Shift hand positions relative to shoulders to simulate different arm lengths."""
    out = landmarks.copy()
    shift = np.random.uniform(*shift_range)
    direction = np.random.choice([-1, 1])
    n_kp = landmarks.shape[1] // 3
    for k in range(7, n_kp):  # hands only
        start = k * 3
        out[:, start] += direction * shift   # x
        out[:, start + 1] += direction * shift * 0.7  # y
    return out


def apply_strong_augmentations(landmarks: np.ndarray) -> np.ndarray:
    """Apply aggressive augmentations simulating different signers. 3+ transforms guaranteed."""
    augs = ["time_warp", "mirror", "speed", "rotate", "dropout"]
    out = landmarks.copy()
    names = list(augs)
    np.random.shuffle(names)

    # Always apply hand_scale and strong_jitter
    out = hand_scale(out)
    out = strong_jitter(out)

    # Randomly apply arm_shift (50%)
    if np.random.rand() > 0.5:
        out = arm_shift(out)

    # Apply 2-3 of the original transforms
    applied = 0
    min_t = np.random.choice([2, 3])
    for name in names:
        if applied >= min_t and np.random.rand() > 0.5:
            continue
        fn = {"time_warp": time_warp, "mirror": mirror_flip, "speed": speed_perturbation,
              "rotate": rotation_2d, "dropout": frame_dropout}[name]
        out = fn(out)
        applied += 1

    return out
