"""
MediaPipe landmark extractor for sign language videos (Tasks API).

Reduced feature set (147 dims per frame):
  - Upper-body pose: 7 keypoints x 3 (x,y,z) = 21  (nose, shoulders, elbows, wrists)
  - Hands: 21 landmarks x 2 hands x 3 (x,y,z) = 126
  - No face mesh, no lower body

Velocity and acceleration are computed downstream in normalize.py.
"""
from __future__ import annotations

import cv2
import numpy as np
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as bo
from pathlib import Path

# ── Landmark indices (MediaPipe Pose) ──
UPPER_POSE_INDICES = [
    0,   # NOSE
    11,  # LEFT_SHOULDER
    12,  # RIGHT_SHOULDER
    13,  # LEFT_ELBOW
    14,  # RIGHT_ELBOW
    15,  # LEFT_WRIST
    16,  # RIGHT_WRIST
]

N_POSE_KEYPOINTS = len(UPPER_POSE_INDICES)  # 7
N_HAND_LANDMARKS = 21

POSE_DIM = N_POSE_KEYPOINTS * 3        # 21
HAND_DIM = N_HAND_LANDMARKS * 3 * 2    # 126
FEATURE_DIM = POSE_DIM + HAND_DIM      # 147

LEFT_HAND_OFFSET = POSE_DIM            # 21
RIGHT_HAND_OFFSET = POSE_DIM + HAND_DIM // 2  # 84

L_SHOULDER_IDX = 1 * 3
R_SHOULDER_IDX = 2 * 3

# Default model paths (relative to this file or project root)
_MODEL_DIR = Path(__file__).resolve().parent
_POSE_MODEL = _MODEL_DIR / "pose_landmarker.task"
_HAND_MODEL = _MODEL_DIR / "hand_landmarker.task"


def _resolve_model(path: Path) -> Path:
    """Resolve model path: use heavy variant if available, fallback to light."""
    heavy = path.with_name(path.stem + "_heavy.task")
    return heavy if heavy.exists() else path


class MediaPipeExtractor:
    """Extracts reduced landmark set from video frames using MediaPipe Tasks API."""

    def __init__(
        self,
        pose_model_path: Path | None = None,
        hand_model_path: Path | None = None,
        min_pose_confidence: float = 0.5,
        min_hand_confidence: float = 0.5,
    ):
        # Resolve model paths
        pose_path = str(_resolve_model(pose_model_path or _POSE_MODEL))
        hand_path = str(_resolve_model(hand_model_path or _HAND_MODEL))

        # Pose landmarker
        pose_options = vision.PoseLandmarkerOptions(
            base_options=bo.BaseOptions(model_asset_path=pose_path),
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=min_pose_confidence,
            min_tracking_confidence=0.5,
        )
        self._pose = vision.PoseLandmarker.create_from_options(pose_options)

        # Hand landmarker
        hand_options = vision.HandLandmarkerOptions(
            base_options=bo.BaseOptions(model_asset_path=hand_path),
            running_mode=vision.RunningMode.IMAGE,
            min_hand_detection_confidence=min_hand_confidence,
            min_tracking_confidence=0.5,
            num_hands=2,
        )
        self._hand = vision.HandLandmarker.create_from_options(hand_options)

    # ── Single-frame extraction ───────────────────────────────────────

    def extract_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Extract landmarks from a single RGB frame → (FEATURE_DIM,)."""
        h, w = frame_rgb.shape[:2]
        mp_image = Image(image_format=ImageFormat.SRGB, data=frame_rgb)
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)

        # Pose — upper body only
        pose_result = self._pose.detect(mp_image)
        if pose_result.pose_landmarks:
            for i, idx in enumerate(UPPER_POSE_INDICES):
                lm = pose_result.pose_landmarks[0][idx]
                vec[i * 3] = lm.x
                vec[i * 3 + 1] = lm.y
                vec[i * 3 + 2] = lm.z

        # Hands — map by handedness
        hand_result = self._hand.detect(mp_image)
        if hand_result.hand_landmarks:
            for i, hand_lms in enumerate(hand_result.hand_landmarks):
                handedness = hand_result.handedness[i][0].category_name
                offset = LEFT_HAND_OFFSET if handedness == "Left" else RIGHT_HAND_OFFSET
                for j, lm in enumerate(hand_lms):
                    idx = offset + j * 3
                    vec[idx] = lm.x
                    vec[idx + 1] = lm.y
                    vec[idx + 2] = lm.z

        return vec

    # ── Video extraction ──────────────────────────────────────────────

    def extract_video(
        self,
        video_path: Path,
        max_frames: int | None = None,
        stride: int = 1,
    ) -> np.ndarray:
        """Extract landmarks from video file → (T, FEATURE_DIM).

        stride: process every Nth frame (default 1 = all frames).
                stride=2 gives ~2x speedup, normalization resamples to 64 anyway.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        frames: list[np.ndarray] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % stride == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(self.extract_frame(frame_rgb))
            frame_idx += 1
            if max_frames and len(frames) >= max_frames:
                break

        cap.release()

        if not frames:
            return np.empty((0, FEATURE_DIM), dtype=np.float32)
        return np.stack(frames).astype(np.float32)

    # ── Batch processing ──────────────────────────────────────────────

    def process_directory(
        self,
        input_dir: Path,
        output_dir: Path,
        extensions: tuple[str, ...] = (".mp4", ".avi", ".mov", ".webm"),
    ) -> tuple[int, int]:
        """
        Process all videos in a class folder, saving .npy files.
        Returns (processed, skipped).
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        processed = 0
        skipped = 0

        for video_path in sorted(input_dir.iterdir()):
            if video_path.suffix.lower() not in extensions:
                continue

            npy_path = output_dir / f"{video_path.stem}.npy"
            if npy_path.exists():
                skipped += 1
                continue

            try:
                landmarks = self.extract_video(video_path)
                np.save(npy_path, landmarks)
                processed += 1
            except Exception as e:
                print(f"  [ERROR] {video_path.name}: {e}")
                skipped += 1

        return processed, skipped

    def close(self) -> None:
        self._pose.close()
        self._hand.close()

    def __enter__(self) -> "MediaPipeExtractor":
        return self

    def __exit__(self, *args) -> None:
        self.close()
