"""
WebSocket server for English ASL 1000-class BiLSTMv2.

Protocol — each prediction emits:
  {"type":"prediction","time":<int>,"candidates":[["word",conf],...],
   "model":"bilstm","confidence":0.82,"above_threshold":true}

Usage:
  python tests/eng_1000/live_inference_ws.py
  python tests/eng_1000/live_inference_ws.py --port 8765
"""
from __future__ import annotations

import argparse, asyncio, json, sys, time, threading
from pathlib import Path

import cv2, mediapipe as mp, numpy as np, torch, websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from push.src.extraction.mediapipe_extractor import MediaPipeExtractor
from push.src.preprocessing.normalize import normalize_sequence
from push.src.models.bilstm_v2 import BiLSTMv2

BASE_DIR   = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"
MIN_FRAMES = 15
MAX_FRAMES = 200
GRACE      = 15
TARGET     = 64
TOP_K      = 5
CONF_THR   = 0.15
COOLDOWN   = 1.5

# ── Shared state (camera thread → WS) ───────────────────────────────────
_lock   = threading.Lock()
_queue: list[dict] = []  # prediction messages waiting to be sent


def load_model():
    classes = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiLSTMv2(input_dim=294, hidden_dim=128, num_classes=len(classes), dropout=0.5)
    ckpt = torch.load(MODELS_DIR / "bilstm_1000_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, classes, device


def camera_loop():
    model, classes, device = load_model()
    extractor = MediaPipeExtractor()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[WS] Cannot open camera")
        return

    buf, absent, ing = [], 0, False
    last_t, sign_idx = 0.0, 0

    cv2.namedWindow("ASL Camera (Q=quit)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ASL Camera (Q=quit)", 640, 480)
    print("[WS] Camera running — WebSocket on ws://localhost:8765")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        display = frame.copy()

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

        if hands_ok:
            absent = 0; ing = True; buf.append(feat)
            if len(buf) >= MAX_FRAMES:
                _emit(np.stack(buf), model, classes, device, sign_idx, last_t)
                sign_idx += 1; last_t = time.time()
                buf.clear(); ing = False
        elif ing:
            absent += 1; buf.append(feat)
            if absent >= GRACE:
                if len(buf) >= MIN_FRAMES:
                    _emit(np.stack(buf), model, classes, device, sign_idx, last_t)
                    sign_idx += 1; last_t = time.time()
                buf.clear(); ing = False; absent = 0
        # HUD on display frame
        h, w = display.shape[:2]
        cv2.putText(display, "ASL 1000 | BiLSTMv2", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        bar_w = int(w * min(len(buf) / MAX_FRAMES, 1.0))
        cv2.rectangle(display, (0, h - 6), (bar_w, h), (0, 255, 255), -1)

        cv2.imshow("ASL Camera (Q=quit)", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(0.03)

    cap.release()
    cv2.destroyAllWindows()


def _emit(seq, model, classes, device, sign_idx, last_t):
    norm = normalize_sequence(seq, target_frames=TARGET, include_velocity=True)
    t = torch.from_numpy(norm).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(t)
    probs = logits.softmax(-1).squeeze(0)
    top_c, top_i = probs.topk(TOP_K)
    candidates = [[classes[top_i[i].item()], float(top_c[i])] for i in range(TOP_K)]

    now = time.time()
    if float(top_c[0]) < CONF_THR or (now - last_t) < COOLDOWN:
        return  # skip low-conf or too-fast detections

    msg = {
        "type": "prediction", "time": sign_idx, "candidates": candidates,
        "model": "bilstm", "confidence": float(top_c[0]),
        "above_threshold": float(top_c[0]) >= CONF_THR,
    }
    with _lock:
        _queue.append(msg)


async def ws_handler(websocket):
    """Send queued predictions to connected client."""
    print("[WS] Client connected")
    last_sent = 0
    try:
        while True:
            with _lock:
                pending = _queue[last_sent:]
                last_sent = len(_queue)
            for msg in pending:
                await websocket.send(json.dumps(msg))
            await asyncio.sleep(0.05)
    except websockets.exceptions.ConnectionClosed:
        print("[WS] Client disconnected")


async def main_async(port: int):
    threading.Thread(target=camera_loop, daemon=True).start()
    print(f"[WS] WebSocket server on ws://localhost:{port}")
    async with websockets.serve(ws_handler, "localhost", port):
        await asyncio.Future()  # run forever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    asyncio.run(main_async(args.port))


if __name__ == "__main__":
    main()
