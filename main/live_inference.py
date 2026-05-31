"""
Real-time English ASL recognition using the 1000-class sentence-formable model.

Pipeline per gesture:
  Camera -> MediaPipe (147-dim) -> accumulate frames ->
  normalize_sequence (64, 294) -> BiLSTM/TCN -> top-5 prediction

Usage:
  python tests/eng_1000/live_inference.py                 # TCN (default)
  python tests/eng_1000/live_inference.py --model bilstm  # BiLSTM
  python tests/eng_1000/live_inference.py --model both    # press M to switch
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from push.src.extraction.mediapipe_extractor import MediaPipeExtractor
from push.src.preprocessing.normalize import normalize_sequence
from push.src.models.bilstm_v2 import BiLSTMv2
from push.src.models.tcn import TCN

# ── Config ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"

MIN_GESTURE_FRAMES = 12
MAX_GESTURE_FRAMES = 200
GRACE_FRAMES = 10
CONFIDENCE_THR = 0.15  # lower threshold for 1000+ classes
TARGET_FRAMES = 64
TOP_K = 5

# UI colors (BGR)
CLR_READY = (200, 200, 200)
CLR_RECORDING = (0, 255, 255)
CLR_PREDICTION = (0, 255, 0)
CLR_LOW_CONF = (0, 165, 255)
PANEL_BG = (30, 30, 30)


def load_class_names() -> list[str]:
    path = MODELS_DIR / "class_names.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    # Fallback: scan test split directory
    splits = BASE_DIR / "splits" / "test"
    if splits.exists():
        return sorted(d.name for d in splits.iterdir() if d.is_dir())
    raise FileNotFoundError(
        "No class_names.json or splits/test/ found. Run train.py first."
    )


def build_model(model_name: str, num_classes: int, device: torch.device) -> torch.nn.Module:
    if model_name == "bilstm":
        model = BiLSTMv2(
            input_dim=294, hidden_dim=128,
            num_classes=num_classes, dropout=0.5,
        )
        ckpt = MODELS_DIR / "bilstm_1000_best.pt"
    else:
        model = TCN(
            input_dim=294, num_channels=[128, 128, 128, 128],
            kernel_size=5, num_classes=num_classes, dropout=0.3,
        )
        ckpt = MODELS_DIR / "tcn_1000_best.pt"

    if ckpt.exists():
        data = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(data["state_dict"])
        print(f"  Loaded: {ckpt.name} (val_acc={data.get('val_acc', 0):.3f})")
    else:
        print(f"  WARNING: {ckpt.name} not found, using random weights.")

    return model.to(device).eval()


def draw_landmarks(frame: np.ndarray, pose_result, hand_result) -> None:
    h, w = frame.shape[:2]
    if pose_result and pose_result.pose_landmarks:
        lms = pose_result.pose_landmarks[0]
        ls, rs = lms[11], lms[12]
        cx = int((ls.x + rs.x) / 2 * w)
        cy = int((ls.y + rs.y) / 2 * h)
        cv2.circle(frame, (cx, cy), 8, (0, 0, 255), 2)
        cv2.line(
            frame,
            (int(ls.x * w), int(ls.y * h)),
            (int(rs.x * w), int(rs.y * h)),
            (255, 0, 0), 2,
        )
    if hand_result and hand_result.hand_landmarks:
        for hand_lms in hand_result.hand_landmarks:
            for lm in hand_lms:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 2, (0, 255, 0), -1)


def draw_hud(
    frame: np.ndarray,
    state: str,
    prediction: str,
    topk_text: str,
    buffer_len: int,
    confidence: float,
    model_name: str,
) -> None:
    h, w = frame.shape[:2]
    panel_h = 160
    cv2.rectangle(frame, (0, h - panel_h), (w, h), PANEL_BG, -1)

    # Status line
    if state == "recording":
        status = f"[{model_name}] Recording... {buffer_len} frames"
        color = CLR_RECORDING
    elif state == "prediction":
        if confidence >= CONFIDENCE_THR:
            status = f"[{model_name}] {prediction}  ({confidence * 100:.0f}%)"
            color = CLR_PREDICTION
        else:
            status = f"[{model_name}] Low confidence ({confidence * 100:.0f}%)"
            color = CLR_LOW_CONF
    else:
        status = f"[{model_name}] Ready — make a sign"
        color = CLR_READY

    cv2.putText(frame, status, (20, h - panel_h + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Prediction (large)
    if state == "prediction" and prediction:
        cv2.putText(frame, prediction, (20, h - panel_h + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Top-K results
    if topk_text:
        for li, line in enumerate(topk_text.split("\n")[:4]):
            cv2.putText(frame, line, (20, h - panel_h + 95 + li * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    # Progress bar
    fill = min(buffer_len / MAX_GESTURE_FRAMES, 1.0)
    bar_w = int(w * fill)
    bar_c = CLR_RECORDING if state == "recording" else (80, 80, 80)
    cv2.rectangle(frame, (0, h - panel_h), (bar_w, h - panel_h + 4), bar_c, -1)


def predict(
    sequence: np.ndarray,
    model: torch.nn.Module,
    classes: list[str],
    device: torch.device,
) -> tuple[str, float, str]:
    """Normalize raw (T, 147) sequence, run model, return (best_word, conf, topk_str)."""
    norm = normalize_sequence(
        sequence, target_frames=TARGET_FRAMES, include_velocity=True,
    )
    tensor = torch.from_numpy(norm).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
    probs = logits.softmax(dim=-1).squeeze(0)
    topk_conf, topk_idx = probs.topk(min(TOP_K, len(classes)))
    best = classes[topk_idx[0].item()]
    conf = topk_conf[0].item()

    lines = []
    for i, c in zip(topk_idx, topk_conf):
        lines.append(f"{classes[i.item()]}  {c.item() * 100:.0f}%")
    topk_text = "\n".join(lines)
    return best, conf, topk_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tcn", "bilstm", "both"], default="bilstm")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THR)
    args = parser.parse_args()

    print("=" * 60)
    print("  English ASL — Live Recognition (~1000 classes)")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    classes = load_class_names()
    print(f"  Classes: {len(classes)}")

    # Load model(s)
    models: dict[str, torch.nn.Module] = {}
    model_list = ["bilstm", "tcn"] if args.model == "both" else [args.model]
    for name in model_list:
        models[name] = build_model(name, len(classes), device)
    active_model = model_list[0]

    # MediaPipe
    extractor = MediaPipeExtractor()
    print("  Camera starting... (Q=quit, M=switch model)\n")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("  ERROR: Webcam not found.")
        return

    # Gesture state
    gesture_buffer: list[np.ndarray] = []
    hands_absent = 0
    in_gesture = False
    prediction = ""
    confidence = 0.0
    topk_text = ""
    state = "ready"
    fps = 0.0
    t_last = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Extract landmarks (147-dim)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        pose_res = extractor._pose.detect(mp_image)
        hand_res = extractor._hand.detect(mp_image)

        feat = np.zeros(147, dtype=np.float32)
        if pose_res.pose_landmarks:
            for i, idx in enumerate([0, 11, 12, 13, 14, 15, 16]):
                lm = pose_res.pose_landmarks[0][idx]
                feat[i * 3] = lm.x
                feat[i * 3 + 1] = lm.y
                feat[i * 3 + 2] = lm.z
        if hand_res.hand_landmarks:
            for i, hand_lms in enumerate(hand_res.hand_landmarks):
                handedness = hand_res.handedness[i][0].category_name
                offset = 21 if handedness == "Left" else 84
                for j, lm in enumerate(hand_lms):
                    idx = offset + j * 3
                    feat[idx] = lm.x
                    feat[idx + 1] = lm.y
                    feat[idx + 2] = lm.z

        draw_landmarks(frame, pose_res, hand_res)

        hands_detected = False
        if hand_res and hand_res.hand_landmarks and hand_res.handedness:
            for handedness in hand_res.handedness:
                if handedness[0].score >= 0.5:
                    hands_detected = True
                    break

        if hands_detected:
            hands_absent = 0
            in_gesture = True
            state = "recording"
            gesture_buffer.append(feat)

            if len(gesture_buffer) >= MAX_GESTURE_FRAMES:
                seq = np.stack(gesture_buffer)
                for mname, model in models.items():
                    p, c, t = predict(seq, model, classes, device)
                    if mname == active_model or args.model == "both":
                        prediction, confidence, topk_text = p, c, t
                state = "prediction"
                if confidence >= args.confidence:
                    print(f"\n  [{active_model}] {prediction} ({confidence * 100:.0f}%)")
                gesture_buffer.clear()
                in_gesture = False

        elif in_gesture:
            hands_absent += 1
            gesture_buffer.append(feat)

            if hands_absent >= GRACE_FRAMES:
                if len(gesture_buffer) >= MIN_GESTURE_FRAMES:
                    seq = np.stack(gesture_buffer)
                    for mname, model in models.items():
                        p, c, t = predict(seq, model, classes, device)
                        if mname == active_model or args.model == "both":
                            prediction, confidence, topk_text = p, c, t
                    state = "prediction"
                    if confidence >= args.confidence:
                        print(f"\n  [{active_model}] {prediction} ({confidence * 100:.0f}%)")
                gesture_buffer.clear()
                in_gesture = False
                hands_absent = 0

        # FPS counter
        now = time.time()
        fps = 0.9 * fps + 0.1 / (now - t_last + 1e-8)
        t_last = now
        cv2.putText(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 100, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        draw_hud(frame, state, prediction, topk_text,
                 len(gesture_buffer), confidence, active_model)

        cv2.imshow("English ASL — 1000 classes", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m') and args.model == "both":
            active_model = "tcn" if active_model == "bilstm" else "bilstm"
            print(f"\n  Switched to {active_model.upper()}")

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print("  Done.")


if __name__ == "__main__":
    main()
