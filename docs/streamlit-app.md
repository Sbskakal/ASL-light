# Streamlit App

The Streamlit UI provides a browser-based interface with live camera feed, word detection history, and LLM integration.

---

## Architecture

The app uses a **two-process design** to avoid Streamlit's notorious OpenCV threading issues:

```
┌─────────────────────┐         JSON file          ┌──────────────────────┐
│  camera_daemon.py    │ ←──────────────────────── → │  streamlit_app.py     │
│  (separate process)  │    _camera_state.json       │  (Streamlit UI)       │
│                      │                             │                       │
│  • OpenCV loop       │    JPEG files               │  • Reads state file    │
│  • MediaPipe extract │ ←──────────────────────── → │  • Displays camera     │
│  • BiLSTM inference  │    _cam_a.jpg / _cam_b.jpg  │  • Manages word queue  │
│  • Writes state/     │                             │  • Calls LLM API       │
│    frames to disk    │                             │  • Auto-refresh loop   │
└─────────────────────┘                             └──────────────────────┘
```

### Why Two Processes?

Streamlit re-runs the entire script on every interaction (button click, slider change, auto-refresh). This re-run would:

- **Re-initialize the camera** on every frame → black flicker
- **Re-load the model** → 2–3 second freeze every refresh
- **Interfere with the OpenCV event loop** → crashes

By running the camera + inference in a **completely separate Python process** that communicates via the filesystem, the camera is immune to Streamlit's lifecycle.

### Ping-Pong Frame Buffer

The daemon writes JPEG frames to two alternating files (`_cam_a.jpg`, `_cam_b.jpg`). Streamlit reads from the slot the daemon is **not** currently writing to, avoiding read-write races:

```
Time →
Daemon:   [write A]        [write B]        [write A]        [write B]
Streamlit:         [read B]         [read A]         [read B]         [read A]
```

---

## Running the Streamlit App

### Prerequisites

```bash
pip install streamlit requests
```

### Start

```bash
# From the project root directory (push/)
streamlit run streamlit_app/streamlit_app_1000.py
```

This will:
1. Open a browser tab at `http://localhost:8501`
2. Display the ASL → LLM interface

### Usage

1. **Configure LLM** in the sidebar:
   - Enter your DeepSeek API key (or any OpenAI-compatible API)
   - Adjust the system prompt if desired
   - Set confidence threshold and cooldown

2. **Start Camera** — click the ▶ Start Camera button
   - This launches `camera_daemon.py` as a subprocess
   - The camera feed appears in the left panel

3. **Make Signs** in front of your webcam
   - Detected words appear in the right panel automatically
   - Each word shows expandable top-3 predictions with confidence scores

4. **Send to LLM** — click 🤖 Send to LLM when done
   - The word queue is sent to the LLM with system prompt instructions
   - The reconstructed English sentence appears below

5. **Stop Camera** — click ⏹ Stop Camera to clean up

### UI Layout

```
┌──────────────────────────────────────────────────────────┐
│  🤟 ASL Sign Language → LLM                              │
├──────────────────────────┬───────────────────────────────┤
│                          │  ⚙️ Sidebar                    │
│  📷 Camera               │  ─────────                    │
│  ┌────────────────────┐  │  API Key: [············]      │
│  │                    │  │  API Base: [deepseek...]       │
│  │   Live Feed        │  │  Model: [deepseek-chat]        │
│  │                    │  │  System Prompt: [........]     │
│  └────────────────────┘  │                               │
│  [▶ Start] [⏹ Stop]     │  Confidence: [====●====] 0.15 │
│                          │  Cooldown: [====●====] 1.5s   │
│  Status: Recording | 3   │                               │
│  words detected           │                               │
│  ═══════════░░░░░░░░░░   │                               │
│                          │                               │
├──────────────────────────┤                               │
│  📝 Detected Words       │                               │
│  1. hello    ▸            │                               │
│  2. world    ▸            │                               │
│  3. how      ▸            │                               │
│                          │                               │
│  [🤖 Send to LLM] [🗑️ Clear] │                            │
│  ─────────────────────── │                               │
│  💬 LLM Response          │                               │
│  "Hello, how are you?"   │                               │
└──────────────────────────┴───────────────────────────────┘
```

---

## LLM Integration

The app sends detected words to an OpenAI-compatible chat API:

### Request Format

```json
{
  "model": "deepseek-chat",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant. I will give you a sequence of ASL sign detections in order. For each gesture I provide the TOP-3 predictions with confidence scores. Pick the most likely word from each set to construct a grammatically correct English sentence. Fill in missing words like 'the', 'is', 'a' as needed. Only output the final sentence, nothing else."
    },
    {
      "role": "user",
      "content": "ASL signs detected (in order), with top-3 per gesture:\n  Gesture 1: hello (82%) | help (11%) | how (5%)\n  Gesture 2: world (74%) | word (15%) | work (8%)\n  Gesture 3: how (68%) | who (20%) | what (9%)\n  Gesture 4: you (88%) | your (7%) | yes (4%)"
    }
  ],
  "temperature": 0.3,
  "max_tokens": 200
}
```

### Supported LLM Providers

Any OpenAI-compatible API works:

| Provider | API Base URL | Model Example |
|----------|-------------|---------------|
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| Gemini (via OpenAI compat) | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-2.0-flash` |
| Local (Ollama) | `http://localhost:11434/v1` | `llama3` |

---

## Camera Daemon Internals

**Script**: `streamlit_app/camera_daemon.py`

The daemon runs a plain OpenCV loop with no Streamlit dependencies:

```python
def main():
    # 1. Load BiLSTMv2 model from models/
    model, classes, device = load_model()
    
    # 2. Initialize MediaPipe extractor
    extractor = MediaPipeExtractor()
    
    # 3. Open default webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    # 4. Main loop
    while True:
        # Read settings from Streamlit (confidence, cooldown, kill signal)
        settings = read_state_file()
        if not settings["running"]:
            break
        
        # Extract landmarks → gesture detection → prediction
        frame = cap.read()
        feat = extract_features(frame)
        # ... gesture buffer logic ...
        word, confidence, top3 = predict(buffer)
        
        # Write state + JPEG frame for Streamlit to read
        write_state(status=..., words=..., predictions=..., slot=...)
        write_jpeg(frame, slot)
```

### State File Schema

`_camera_state.json` (written by daemon, read by Streamlit):

```json
{
  "status": "Recording (32 fr)",
  "buf_len": 32,
  "words": ["hello", "world"],
  "predictions": [
    [["hello", 0.82], ["help", 0.11], ["how", 0.05]],
    [["world", 0.74], ["word", 0.15], ["work", 0.08]]
  ],
  "current_slot": 1
}
```

Settings (written by Streamlit, read by daemon):

```json
{
  "conf": 0.15,
  "cooldown": 1.5,
  "running": true
}
```
