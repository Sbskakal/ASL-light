# React App

The React front-end provides an alternative, more polished UI with a cyberpunk/dark theme, designed to connect to the WebSocket inference server.

---

## Architecture

```
┌──────────────────────┐   WebSocket    ┌──────────────────────┐
│ live_inference_react  │ ←─────────── → │  React App            │
│ (Python WebSocket     │  ws://local-   │  (Vite + React)       │
│  server, port 8765)   │  host:8765     │                       │
│                       │               │  • Sign capture feed   │
│  • Camera loop        │               │  • Top-K cards         │
│  • MediaPipe          │               │  • Gemini LLM call     │
│  • BiLSTMv2 inference │               │  • ElevenLabs TTS      │
│  • WebSocket emitter  │               │  • Audio playback      │
└──────────────────────┘               └──────────────────────┘
```

---

## Running the React App

### Prerequisites

- **Node.js** 18+ and npm
- Python WebSocket server running (see below)

### Setup (First Time)

```bash
# Navigate to the React app directory
cd react_app/app

# Install dependencies
npm install
```

### Start the Full Stack

You need **two terminals**:

**Terminal 1 — WebSocket Server (Python backend):**

```bash
# From the project root (push/)
python main/live_inference_react.py --port 8765
```

This starts:
- The camera + MediaPipe + BiLSTMv2 loop
- A WebSocket server on `ws://localhost:8765`
- An OpenCV preview window titled "ASL Camera (Q=quit)"

**Terminal 2 — React Dev Server (frontend):**

```bash
# From react_app/app/
npm run dev
```

This starts:
- Vite dev server on `http://localhost:5173`
- Hot module replacement for live editing

### Usage

1. Open `http://localhost:5173` in your browser
2. **Start the WebSocket server first** (Terminal 1) — the model takes a few seconds to load
3. The React app connects and displays real-time sign predictions
4. Enter your Gemini and ElevenLabs API keys (optional — app runs in demo mode without them)
5. Click **▶ CAPTURE SIGNS** to start the inference pipeline
6. Signs appear as Top-K prediction cards with animated confidence bars
7. Click **Send to LLM** to reconstruct a sentence via Gemini Flash 2.0
8. Audio is generated via ElevenLabs TTS and played automatically

---

## Component Structure

### Main App (`sign_language_demo.jsx`)

The standalone script at `react_app/sign_language_demo.jsx` contains the complete UI:

```
Appa
├── Header — Phase indicator, Settings toggle, Reset button
├── API Key Panel — Gemini + ElevenLabs key inputs
├── Main Grid
│   ├── Left Column
│   │   ├── Camera Mock Area — Webcam placeholder, Capture/Stop controls
│   │   ├── Signs Stream — Horizontally scrolling Top-K prediction cards
│   │   └── Raw JSON View — Collapsible debug payload
│   └── Right Column
│       ├── Pipeline Status — 3-step progress indicator
│       ├── Sentence Output — LLM reconstructed sentence
│       ├── Audio Output — Waveform + audio player
│       └── Console — Timestamped log output
└── Footer — Integration notes
```

### Sub-Components

#### `SignCard`
Displays a single sign's predictions:
- Neon green top border on active card (currently being detected)
- Main prediction in large monospace font
- Top-3 candidates with animated confidence bars (green → yellow → red)

#### `ConfBar`
Animated horizontal bar showing prediction confidence:
- Width proportional to confidence (0–100%)
- Color codes: green (rank 1), yellow (rank 2), red (rank 3)

#### `Waveform`
16-bar audio visualization:
- Bars animate with sine-wave motion when audio is playing
- Static/dimmed when no audio

---

## Mock Data (Demo Mode)

The current React app uses **mock sign data** instead of a live WebSocket connection:

```javascript
const MOCK_SIGNS = [
  { label: "je", candidates: [["je", 0.82], ["tu", 0.11], ["nous", 0.05]] },
  { label: "vouloir", candidates: [["vouloir", 0.71], ["manger", 0.18], ["aller", 0.08]] },
  { label: "manger", candidates: [["manger", 0.79], ["boire", 0.14], ["dormir", 0.05]] },
  { label: "avec", candidates: [["avec", 0.66], ["pour", 0.22], ["et", 0.09]] },
  { label: "toi", candidates: [["toi", 0.88], ["lui", 0.07], ["eux", 0.04]] },
];
```

These are French ASL (LSF) signs for demonstration. The mock signs are fed one-by-one with 1.2-second intervals, simulating the real inference pipeline.

### Connecting Real Inference

To replace mock data with the real WebSocket feed:

```javascript
// Replace startCapture() with WebSocket connection:
const startCapture = useCallback(() => {
  const ws = new WebSocket("ws://localhost:8765");
  
  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === "prediction" && data.above_threshold) {
      setSigns(prev => [...prev, {
        label: data.candidates[0][0],
        candidates: data.candidates,
      }]);
    }
  };
}, []);
```

---

## Gemini + ElevenLabs Integration

### LLM: Gemini Flash 2.0

The app sends the accumulated sign predictions to Gemini for sentence reconstruction:

```javascript
async function callGemini(candidates, apiKey) {
  const prompt = `You are a linguistic assistant. Given a sequence of sign 
language word predictions (each with a ranked list of candidates and 
confidence scores), reconstruct the single most natural and grammatically 
correct French sentence. [...]`;

  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${apiKey}`,
    { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }) }
  );
  
  const data = await res.json();
  return data.candidates?.[0]?.content?.parts?.[0]?.text?.trim() || "";
}
```

### TTS: ElevenLabs

The reconstructed sentence is converted to speech:

```javascript
async function callElevenLabs(text, apiKey, voiceId) {
  const res = await fetch(
    `https://api.elevenlabs.io/v1/text-to-speech/${voiceId}`,
    {
      method: "POST",
      headers: { "xi-api-key": apiKey, "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        model_id: "eleven_multilingual_v2",
        voice_settings: { stability: 0.5, similarity_boost: 0.75 },
      }),
    }
  );
  const blob = await res.blob();
  return URL.createObjectURL(blob); // Playable audio URL
}
```

Default voice: **Sarah** (`EXAVITQu4vr4xnSDxMaL`) — change the `ELEVENLABS_VOICE_ID` constant to use a different voice.

### Demo Mode

Without API keys, the app operates in **demo mode**:
- Gemini is bypassed — uses a hardcoded mock sentence: *"Je veux manger avec toi."*
- ElevenLabs is skipped — no audio is generated
- Console logs indicate when demo mode is active

---

## Vite + React Setup

The `react_app/app/` directory contains a standard Vite + React project:

```
react_app/app/
├── package.json          # Dependencies: react, react-dom, vite, rolldown
├── vite.config.js        # Vite configuration
├── index.html            # Entry HTML
├── eslint.config.js      # ESLint configuration
├── public/
│   ├── favicon.svg
│   └── icons.svg
└── src/
    ├── main.jsx          # React entry point
    ├── App.jsx            # Main app component
    ├── App.css            # App styles
    ├── index.css          # Global styles
    └── assets/
        ├── hero.png
        ├── react.svg
        └── vite.svg
```

### Available Scripts

```bash
npm run dev       # Start dev server (http://localhost:5173)
npm run build     # Production build → dist/
npm run preview   # Preview production build
npm run lint      # Run ESLint
```

---

## Comparison: Streamlit vs React

| Aspect | Streamlit | React |
|--------|-----------|-------|
| Language | Python | JavaScript (JSX) |
| Setup | `pip install streamlit` | Node.js + npm |
| Live inference | Built-in (camera daemon) | Requires WebSocket server |
| UI polish | Functional | Cyberpunk dark theme, animations |
| Customization | Limited to Streamlit widgets | Full CSS + JS control |
| Deployment | `streamlit run` | Static build + any web server |
| Best for | Quick prototyping, data apps | Polished demos, production UI |
