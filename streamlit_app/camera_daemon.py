"""
Camera daemon — runs in a separate process so Streamlit can't interfere.

Read by streamlit_app.py via a JSON file. No threading, no webrtc, no
Streamlit rerun loops — just a plain OpenCV loop writing results to disk.
"""
import json, sys, time, signal
from pathlib import Path

import cv2, mediapipe as mp, numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from push.src.extraction.mediapipe_extractor import MediaPipeExtractor
from push.src.preprocessing.normalize import normalize_sequence
from push.src.models.bilstm_v2 import BiLSTMv2

BASE_DIR    = Path(__file__).resolve().parent
MODELS_DIR  = BASE_DIR.parent / "models"
STATE_FILE  = BASE_DIR / "_camera_state.json"
JPEG_A = BASE_DIR / "_cam_a.jpg"
JPEG_B = BASE_DIR / "_cam_b.jpg"
_slot   = 0  # 0 or 1, which slot to write next

MIN_FRAMES = 15
MAX_FRAMES = 200
GRACE      = 15
TARGET     = 64

# Read settings passed from Streamlit
_settings = {"conf": 0.15, "cooldown": 1.5, "running": True}


def load_model():
    classes = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiLSTMv2(input_dim=294, hidden_dim=128, num_classes=len(classes), dropout=0.5)
    ckpt = torch.load(MODELS_DIR / "bilstm_1000_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, classes, device


def write_state(**kw):
    STATE_FILE.write_text(json.dumps(kw), encoding="utf-8")


def main():
    write_state(status="Loading model...", words=[], predictions=[])
    model, classes, device = load_model()
    write_state(status="Opening camera...", words=[], predictions=[])
    extractor = MediaPipeExtractor()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        write_state(status="ERROR: Cannot open camera", words=[], predictions=[])
        return

    buf, absent, in_gesture = [], 0, False
    last_t = 0.0
    words, predictions = [], []

    while True:
        # Reload settings
        if STATE_FILE.exists():
            try:
                s = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                _settings.update({k: s[k] for k in ("conf", "cooldown", "running") if k in s})
            except Exception:
                pass
        if not _settings.get("running", True):
            break

        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipe
        mi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pr = extractor._pose.detect(mi)
        hr = extractor._hand.detect(mi)

        feat = np.zeros(147, dtype=np.float32)
        if pr.pose_landmarks:
            for i, idx in enumerate([0, 11, 12, 13, 14, 15, 16]):
                lm = pr.pose_landmarks[0][idx]
                feat[i*3], feat[i*3+1], feat[i*3+2] = lm.x, lm.y, lm.z
        hands_ok = False
        if hr.hand_landmarks:
            for i, hlm in enumerate(hr.hand_landmarks):
                off = 21 if hr.handedness[i][0].category_name == "Left" else 84
                for j, lm in enumerate(hlm):
                    k = off + j*3
                    feat[k], feat[k+1], feat[k+2] = lm.x, lm.y, lm.z
            for h in hr.handedness:
                if h[0].score >= 0.5:
                    hands_ok = True; break

        status = "Ready"
        if hands_ok:
            absent = 0; in_gesture = True
            status = f"Recording ({len(buf)} fr)"
            buf.append(feat)
            if len(buf) >= MAX_FRAMES:
                w, c, t3 = _predict(np.stack(buf), model, classes, device)
                _add(w, c, t3, words, predictions, last_t)
                last_t = time.time()
                buf.clear(); in_gesture = False
        elif in_gesture:
            absent += 1; buf.append(feat)
            status = f"Grace ({absent}/{GRACE})"
            if absent >= GRACE:
                if len(buf) >= MIN_FRAMES:
                    w, c, t3 = _predict(np.stack(buf), model, classes, device)
                    _add(w, c, t3, words, predictions, last_t)
                    last_t = time.time()
                buf.clear(); in_gesture = False; absent = 0
                status = "Ready"

        # HUD
        h, w = frame.shape[:2]
        clr = (0, 255, 255) if in_gesture else (200, 200, 200)
        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, clr, 2)
        bar_w = int(w * min(len(buf) / MAX_FRAMES, 1.0))
        cv2.rectangle(frame, (0, h-6), (bar_w, h), (0, 255, 255), -1)

        # Ping-pong: write to slot not being read by Streamlit
        global _slot
        _slot = 1 - _slot
        target = JPEG_A if _slot == 0 else JPEG_B
        cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        write_state(status=status, buf_len=len(buf),
                    words=words, predictions=predictions,
                    current_slot=_slot)

        time.sleep(0.03)

    cap.release()
    write_state(status="Stopped", buf_len=0, words=words, predictions=predictions)


def _predict(seq, model, classes, device):
    norm = normalize_sequence(seq, target_frames=TARGET, include_velocity=True)
    t = torch.from_numpy(norm).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(t)
    probs = logits.softmax(-1).squeeze(0)
    top_c, top_i = probs.topk(3)
    top3 = [(classes[top_i[i].item()], float(top_c[i])) for i in range(3)]
    return top3[0][0], top3[0][1], top3


def _add(word, conf, top3, words, predictions, last_t):
    now = time.time()
    if conf >= _settings["conf"] and (now - last_t) > _settings["cooldown"]:
        words.append(word)
        predictions.append(top3)


if __name__ == "__main__":
    main()
