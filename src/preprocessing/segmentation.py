"""
Motion-energy based sign segmentation.

Detects boundaries between individual signs in a continuous landmark stream
by thresholding motion energy, without requiring a fixed window size.

Core idea: frame-to-frame landmark displacement spikes during a sign and
drops to near-zero during transitions / rest poses.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d


def motion_energy(
    landmarks: np.ndarray,
    hand_weight: float = 1.5,
) -> np.ndarray:
    """
    Compute weighted motion energy per frame.

    Hands contribute more movement during signing than pose, so they
    get a higher weight in the energy calculation.

    Args:
        landmarks: (T, FEATURE_DIM) raw or normalized landmarks.
        hand_weight: multiplier for hand landmark contribution.
    Returns:
        (T,) motion energy per frame (first frame is always 0).
    """
    if landmarks.shape[0] < 2:
        return np.zeros(landmarks.shape[0], dtype=np.float32)

    vel = np.diff(landmarks, axis=0)
    D = vel.shape[1]

    # Pose dims: 0..20, Hand dims: 21..146
    pose_vel = vel[:, :21] if D >= 21 else vel
    hand_vel = vel[:, 21:] if D >= 21 else None

    energy = np.sum(pose_vel ** 2, axis=-1)
    if hand_vel is not None and hand_vel.shape[1] > 0:
        energy += hand_weight * np.sum(hand_vel ** 2, axis=-1)

    return np.concatenate([np.zeros(1, dtype=np.float32), energy.astype(np.float32)])


def detect_motion_segments(
    energy: np.ndarray,
    threshold: float | None = None,
    min_frames: int = 8,
    smooth_frames: int = 5,
    merge_gap: int = 5,
) -> list[tuple[int, int]]:
    """
    Find contiguous motion segments above a threshold.

    Args:
        energy: (T,) motion energy values.
        threshold: minimum energy to be considered "in motion".
                   Auto-computed as mean + 0.5*std if None.
        min_frames: discard segments shorter than this.
        smooth_frames: uniform filter width for energy smoothing.
        merge_gap: merge segments separated by <= this many frames.

    Returns:
        List of (start_frame, end_frame) inclusive-exclusive.
    """
    T = len(energy)
    if T == 0:
        return []

    # Smooth to reduce jitter
    smoothed = uniform_filter1d(energy.astype(np.float64), size=smooth_frames)

    # Auto-threshold
    if threshold is None:
        threshold = float(np.mean(smoothed) + 0.5 * np.std(smoothed))
    threshold = max(threshold, 1e-6)

    # Binary segmentation
    moving = smoothed > threshold

    # Find runs
    segments: list[tuple[int, int]] = []
    i = 0
    while i < T:
        if moving[i]:
            start = i
            while i < T and moving[i]:
                i += 1
            end = i
            if end - start >= min_frames:
                segments.append((start, end))
        else:
            i += 1

    # Merge nearby segments
    if merge_gap > 0 and len(segments) > 1:
        merged = [segments[0]]
        for seg in segments[1:]:
            prev = merged[-1]
            if seg[0] - prev[1] <= merge_gap:
                merged[-1] = (prev[0], seg[1])
            else:
                merged.append(seg)
        segments = merged

    return segments


def segment_sequence(
    landmarks: np.ndarray,
    threshold: float | None = None,
    min_frames: int = 8,
) -> list[np.ndarray]:
    """
    Split a continuous landmark sequence into individual sign segments.

    Args:
        landmarks: (T, FEATURE_DIM) landmark sequence.
        threshold: motion energy threshold (auto if None).
        min_frames: minimum segment length.

    Returns:
        List of (T_i, FEATURE_DIM) arrays, one per detected sign gesture.
    """
    energy = motion_energy(landmarks)
    segments = detect_motion_segments(energy, threshold=threshold, min_frames=min_frames)
    return [landmarks[s:e] for s, e in segments]


def sliding_window_generator(
    landmarks: np.ndarray,
    window_size: int = 64,
    stride: int = 16,
) -> list[np.ndarray]:
    """
    Generate overlapping windows from a sequence (for real-time inference).
    Each window is a candidate for prediction.

    Args:
        landmarks: (T, FEATURE_DIM) normalized sequence.
        window_size: frames per window.
        stride: frames between window starts.

    Returns:
        List of (window_size, FEATURE_DIM) arrays.
    """
    T = landmarks.shape[0]
    if T <= window_size:
        return [landmarks] if T > 0 else []

    windows = []
    for start in range(0, T - window_size + 1, stride):
        windows.append(landmarks[start:start + window_size])
    return windows
