"""
ASL -> LLM — Streamlit UI.

Camera runs in a SEPARATE process (camera_daemon.py) and writes state
to a JSON file. Streamlit just reads the file and renders the UI.

This architecture is bulletproof — the camera process has no idea
Streamlit exists, so nothing can interfere with it.
"""
from __future__ import annotations

import json, sys, time, subprocess, requests
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# ── Config ──────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
STATE_FILE    = BASE_DIR / "_camera_state.json"
FRAME_A = BASE_DIR / "_cam_a.jpg"
FRAME_B = BASE_DIR / "_cam_b.jpg"
DAEMON_SCRIPT = BASE_DIR / "camera_daemon.py"

DEEPSEEK_KEY  = "sk-e731ba7e359a4709b7f0cfbefd28b4e2"
DEEPSEEK_URL  = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"

# ── Page ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="ASL -> Text", layout="wide", page_icon="🤟")
st.title("🤟 ASL Sign Language → LLM")

# ── Sidebar ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ LLM Config")
    api_key      = st.text_input("API Key",      type="password", value=DEEPSEEK_KEY)
    api_base     = st.text_input("API Base URL", value=DEEPSEEK_URL)
    llm_model    = st.text_input("Model",        value=DEFAULT_MODEL)
    system_prompt = st.text_area(
        "System Prompt",
        value=(
            "You are a helpful assistant. I will give you a sequence of ASL sign "
            "detections in order. For each gesture I provide the TOP-3 predictions "
            "with confidence scores. Pick the most likely word from each set to "
            "construct a grammatically correct English sentence. Fill in missing "
            "words like 'the', 'is', 'a' as needed. Only output the final sentence, "
            "nothing else."
        ),
        height=160,
    )
    st.divider()
    st.header("🎯 Detection")
    confidence_thr = st.slider("Confidence threshold", 0.05, 0.95, 0.15, 0.05)
    cooldown_s     = st.slider("Cooldown between words (s)", 0.5, 5.0, 1.5, 0.5)

# ── Session state ───────────────────────────────────────────────────────
if "words" not in st.session_state:
    st.session_state.words = []
if "predictions" not in st.session_state:
    st.session_state.predictions = []
if "llm_response" not in st.session_state:
    st.session_state.llm_response = ""
if "daemon" not in st.session_state:
    st.session_state.daemon = None
if "camera_active" not in st.session_state:
    st.session_state.camera_active = False
if "status_text" not in st.session_state:
    st.session_state.status_text = "Idle"
if "buf_len" not in st.session_state:
    st.session_state.buf_len = 0


def _read_state():
    """Read camera state from disk. Returns dict or None."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return None


def _write_settings():
    """Push sidebar settings to the daemon."""
    STATE_FILE.write_text(json.dumps({
        "conf": confidence_thr, "cooldown": cooldown_s, "running": True,
    }), encoding="utf-8")


def start_camera():
    """Launch camera daemon process."""
    _write_settings()
    st.session_state.daemon = subprocess.Popen(
        [sys.executable, str(DAEMON_SCRIPT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(BASE_DIR.parent.parent),  # project root
    )
    st.session_state.camera_active = True


def stop_camera():
    """Signal daemon to stop and clean up."""
    if st.session_state.daemon is not None:
        STATE_FILE.write_text(json.dumps({"running": False}))
        try:
            st.session_state.daemon.wait(timeout=3)
        except subprocess.TimeoutExpired:
            st.session_state.daemon.kill()
        st.session_state.daemon = None
    st.session_state.camera_active = False
    # Clean up state files
    for f in (STATE_FILE, FRAME_A, FRAME_B):
        if f.exists():
            f.unlink(missing_ok=True)


# ── LLM ─────────────────────────────────────────────────────────────────
def send_to_llm(words, preds):
    if not api_key:
        return "Please provide an API key."
    lines = []
    for i, top3 in enumerate(preds):
        parts = [f"{w} ({c*100:.0f}%)" for w, c in top3]
        lines.append(f"  Gesture {i+1}: {' | '.join(parts)}")
    msg = "ASL signs detected (in order), with top-3 per gesture:\n" + "\n".join(lines)
    try:
        r = requests.post(
            f"{api_base}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": llm_model,
                  "messages": [{"role": "system", "content": system_prompt},
                               {"role": "user",   "content": msg}],
                  "temperature": 0.3, "max_tokens": 200},
            timeout=20,
        )
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"].strip()
        return f"API error ({r.status_code}): {r.text[:200]}"
    except Exception as e:
        return f"Request failed: {e}"


# ── Check daemon health ─────────────────────────────────────────────────
if st.session_state.camera_active and st.session_state.daemon is not None:
    rc = st.session_state.daemon.poll()
    if rc is not None:
        stderr_out = st.session_state.daemon.stderr.read() if st.session_state.daemon.stderr else ""
        st.error(f"Camera process died (exit code {rc}).\n\n```\n{stderr_out[-500:]}\n```")
        st.session_state.camera_active = False
        st.session_state.daemon = None

# ── Read current state from daemon ──────────────────────────────────────
state = _read_state()
if state:
    st.session_state.status_text = state.get("status", "?")
    st.session_state.buf_len     = state.get("buf_len", 0)
    # New words from daemon
    daemon_words = state.get("words", [])
    daemon_preds = state.get("predictions", [])
    if len(daemon_words) > len(st.session_state.words):
        st.session_state.words = daemon_words
        st.session_state.predictions = daemon_preds

MAX_FRAMES = 200  # from camera_daemon

# ── UI ───────────────────────────────────────────────────────────────────
col_cam, col_words = st.columns([3, 2])

with col_cam:
    st.subheader("📷 Camera")
    cam_placeholder = st.empty()

    c1, c2 = st.columns(2)
    with c1:
        if st.button("▶ Start Camera", disabled=st.session_state.camera_active,
                     use_container_width=True):
            start_camera()
            st.rerun()
    with c2:
        if st.button("⏹ Stop Camera", disabled=not st.session_state.camera_active,
                     use_container_width=True):
            stop_camera()
            st.rerun()

    # Show camera frame from the slot the daemon is NOT writing to
    frame_shown = False
    read_slot = 1 - state.get("current_slot", 0) if state else 0
    frame_file = FRAME_A if read_slot == 0 else FRAME_B
    if frame_file.exists():
        try:
            cam_placeholder.image(str(frame_file), use_container_width=True)
            frame_shown = True
        except Exception:
            pass
    if not frame_shown:
        if st.session_state.camera_active:
            cam_placeholder.info("Waiting for first frame...")
        else:
            cam_placeholder.info("Click 'Start Camera' to begin.")

    # Status line
    st.caption(
        f"Status: {st.session_state.status_text} | "
        f"Words: {len(st.session_state.words)}"
    )

    # Gesture buffer progress
    if st.session_state.buf_len > 0:
        st.progress(
            min(st.session_state.buf_len / MAX_FRAMES, 1.0),
            text=f"Gesture buffer: {st.session_state.buf_len}/{MAX_FRAMES} frames",
        )

with col_words:
    st.subheader("📝 Detected Words")

    if st.session_state.words:
        for i, (w, top3) in enumerate(
            zip(st.session_state.words, st.session_state.predictions)
        ):
            with st.expander(f"{i+1}. **{w}**", expanded=False):
                for rank, (cw, cc) in enumerate(top3, 1):
                    st.write(f"  {rank}. {cw} — {cc*100:.1f}%")
    else:
        st.info("No words yet. Make a sign in front of the camera.")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🤖 Send to LLM", type="primary",
                     disabled=len(st.session_state.words) == 0):
            with st.spinner("DeepSeek thinking..."):
                st.session_state.llm_response = send_to_llm(
                    st.session_state.words, st.session_state.predictions
                )
    with col_b:
        if st.button("🗑️ Clear All"):
            st.session_state.words = []
            st.session_state.predictions = []
            st.session_state.llm_response = ""
            st.rerun()

    st.divider()
    st.subheader("💬 LLM Response")
    if st.session_state.llm_response:
        st.success(st.session_state.llm_response)
    else:
        st.caption("Click 'Send to LLM' to construct a sentence from your signs.")

# ── Auto-refresh ─────────────────────────────────────────────────────────
if st.session_state.camera_active:
    time.sleep(0.08)
    st.rerun()
