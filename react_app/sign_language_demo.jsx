import { useState, useRef, useCallback, useEffect } from "react";

// ─── MOCK DATA — replace with real live_inference.py WebSocket feed ───────────
const MOCK_SIGNS = [
  { label: "je", candidates: [["je", 0.82], ["tu", 0.11], ["nous", 0.05]] },
  { label: "vouloir", candidates: [["vouloir", 0.71], ["manger", 0.18], ["aller", 0.08]] },
  { label: "manger", candidates: [["manger", 0.79], ["boire", 0.14], ["dormir", 0.05]] },
  { label: "avec", candidates: [["avec", 0.66], ["pour", 0.22], ["et", 0.09]] },
  { label: "toi", candidates: [["toi", 0.88], ["lui", 0.07], ["eux", 0.04]] },
];

const GEMINI_API_KEY = ""; // Set via UI
const ELEVENLABS_API_KEY = ""; // Set via UI
const ELEVENLABS_VOICE_ID = "EXAVITQu4vr4xnSDxMaL"; // Sarah — change as needed

// ─── GEMINI CALL ──────────────────────────────────────────────────────────────
async function callGemini(candidates, apiKey) {
  const payload = candidates.map((c, i) => ({
    time: i,
    candidates: c.candidates,
  }));

  const prompt = `You are a linguistic assistant. Given a sequence of sign language word predictions (each with a ranked list of candidates and confidence scores), reconstruct the single most natural and grammatically correct French sentence.

Predictions:
${JSON.stringify(payload, null, 2)}

Rules:
- Use only the provided candidate words (pick the most likely based on context, not just confidence)
- Output ONLY the final sentence, no explanation, no punctuation except natural sentence punctuation
- Keep it concise and natural`;

  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${apiKey}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
    }
  );
  if (!res.ok) throw new Error(`Gemini error: ${res.status}`);
  const data = await res.json();
  return data.candidates?.[0]?.content?.parts?.[0]?.text?.trim() || "";
}

// ─── ELEVENLABS CALL ──────────────────────────────────────────────────────────
async function callElevenLabs(text, apiKey, voiceId) {
  const res = await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${voiceId}`, {
    method: "POST",
    headers: {
      "xi-api-key": apiKey,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      text,
      model_id: "eleven_multilingual_v2",
      voice_settings: { stability: 0.5, similarity_boost: 0.75 },
    }),
  });
  if (!res.ok) throw new Error(`ElevenLabs error: ${res.status}`);
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

// ─── CONFIDENCE BAR ───────────────────────────────────────────────────────────
function ConfBar({ value, rank }) {
  const colors = ["#00ff88", "#ffcc00", "#ff6644"];
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
      <div style={{
        flex: 1, height: 6, background: "#1a1a2e", borderRadius: 3, overflow: "hidden"
      }}>
        <div style={{
          width: `${value * 100}%`, height: "100%",
          background: colors[rank] || "#555",
          borderRadius: 3,
          transition: "width 0.5s ease",
          boxShadow: `0 0 8px ${colors[rank]}88`,
        }} />
      </div>
      <span style={{ fontFamily: "monospace", fontSize: 12, color: colors[rank], minWidth: 38, textAlign: "right" }}>
        {(value * 100).toFixed(0)}%
      </span>
    </div>
  );
}

// ─── SIGN CARD ────────────────────────────────────────────────────────────────
function SignCard({ data, index, active }) {
  return (
    <div style={{
      background: active ? "#0d0d1f" : "#09090f",
      border: `1px solid ${active ? "#00ff88" : "#1e1e3a"}`,
      borderRadius: 12,
      padding: "14px 16px",
      minWidth: 160,
      flex: "0 0 auto",
      transition: "all 0.3s ease",
      boxShadow: active ? "0 0 20px #00ff8830" : "none",
      position: "relative",
      overflow: "hidden",
    }}>
      {active && (
        <div style={{
          position: "absolute", top: 0, left: 0, right: 0, height: 2,
          background: "linear-gradient(90deg, #00ff88, #00ccff)",
          animation: "scanline 1.5s ease-in-out infinite",
        }} />
      )}
      <div style={{ fontSize: 11, color: "#555", marginBottom: 6, letterSpacing: 2 }}>
        SIGN #{index + 1}
      </div>
      <div style={{
        fontSize: 20, fontWeight: 700, color: "#fff",
        fontFamily: "'Space Mono', monospace",
        marginBottom: 10,
      }}>
        {data.candidates[0][0]}
      </div>
      <div>
        {data.candidates.map(([word, conf], i) => (
          <div key={i}>
            <div style={{ fontSize: 11, color: "#666", marginBottom: 2 }}>{word}</div>
            <ConfBar value={conf} rank={i} />
          </div>
        ))}
      </div>
    </div>
  );
}

// ─── WAVEFORM ANIMATION ───────────────────────────────────────────────────────
function Waveform({ playing }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 3, height: 32 }}>
      {[...Array(16)].map((_, i) => (
        <div key={i} style={{
          width: 3, borderRadius: 2,
          background: "#00ff88",
          height: playing ? `${12 + Math.sin(i * 0.8) * 10}px` : "3px",
          animation: playing ? `wave ${0.6 + i * 0.05}s ease-in-out infinite alternate` : "none",
          opacity: playing ? 1 : 0.3,
          transition: "height 0.3s ease",
        }} />
      ))}
    </div>
  );
}

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
export default function Appa() {
  const [geminiKey, setGeminiKey] = useState("");
  const [elevenKey, setElevenKey] = useState("");
  const [signs, setSigns] = useState([]);
  const [activeSignIdx, setActiveSignIdx] = useState(-1);
  const [isCapturing, setIsCapturing] = useState(false);
  const [llmSentence, setLlmSentence] = useState("");
  const [audioUrl, setAudioUrl] = useState(null);
  const [phase, setPhase] = useState("idle"); // idle | capturing | llm | tts | done
  const [showSettings, setShowSettings] = useState(false);
  const [playingAudio, setPlayingAudio] = useState(false);
  const [logs, setLogs] = useState([]);
  const audioRef = useRef(null);
  const captureTimer = useRef(null);

  const addLog = (msg, type = "info") => {
    setLogs(prev => [...prev.slice(-20), { msg, type, t: Date.now() }]);
  };

  // ─── SIMULATE live_inference.py output (replace with WebSocket) ───────────
  const startCapture = useCallback(() => {
    setSigns([]);
    setLlmSentence("");
    setAudioUrl(null);
    setPhase("capturing");
    setIsCapturing(true);
    setActiveSignIdx(-1);
    addLog("live_inference.py → capturing signs...", "info");

    let idx = 0;
    const feed = () => {
      if (idx >= MOCK_SIGNS.length) {
        setIsCapturing(false);
        setActiveSignIdx(-1);
        setPhase("llm");
        addLog(`Captured ${MOCK_SIGNS.length} signs → sending to Gemini`, "success");
        return;
      }
      setSigns(prev => [...prev, MOCK_SIGNS[idx]]);
      setActiveSignIdx(idx);
      addLog(`Sign ${idx + 1}: "${MOCK_SIGNS[idx].candidates[0][0]}" (${(MOCK_SIGNS[idx].candidates[0][1] * 100).toFixed(0)}%)`, "info");
      idx++;
      captureTimer.current = setTimeout(feed, 1200);
    };
    captureTimer.current = setTimeout(feed, 400);
  }, []);

  // ─── LLM + TTS PIPELINE ──────────────────────────────────────────────────
  useEffect(() => {
    if (phase !== "llm") return;
    const run = async () => {
      addLog("Calling Gemini Flash 2.0...", "info");
      try {
        const key = geminiKey || "DEMO_MODE";
        let sentence;

        if (!geminiKey) {
          // Demo mode — fake it
          await new Promise(r => setTimeout(r, 1500));
          sentence = "Je veux manger avec toi.";
          addLog("DEMO MODE — no Gemini key (using mock sentence)", "warn");
        } else {
          sentence = await callGemini(signs, geminiKey);
          addLog(`Gemini → "${sentence}"`, "success");
        }

        setLlmSentence(sentence);
        setPhase("tts");

        if (!elevenKey) {
          addLog("DEMO MODE — no ElevenLabs key (skipping audio)", "warn");
          setPhase("done");
          return;
        }

        addLog("Calling ElevenLabs TTS...", "info");
        const url = await callElevenLabs(sentence, elevenKey, ELEVENLABS_VOICE_ID);
        setAudioUrl(url);
        addLog("Audio ready ✓", "success");
        setPhase("done");
      } catch (err) {
        addLog(`Error: ${err.message}`, "error");
        setPhase("done");
      }
    };
    run();
  }, [phase]);

  useEffect(() => {
    if (audioUrl && audioRef.current) {
      audioRef.current.src = audioUrl;
      audioRef.current.play();
      setPlayingAudio(true);
    }
  }, [audioUrl]);

  const stopCapture = () => {
    clearTimeout(captureTimer.current);
    setIsCapturing(false);
    setPhase("done");
    addLog("Capture stopped manually", "warn");
  };

  const reset = () => {
    clearTimeout(captureTimer.current);
    setSigns([]);
    setLlmSentence("");
    setAudioUrl(null);
    setPhase("idle");
    setActiveSignIdx(-1);
    setIsCapturing(false);
    setPlayingAudio(false);
    setLogs([]);
    if (audioRef.current) { audioRef.current.pause(); audioRef.current.src = ""; }
  };

  const phaseLabel = {
    idle: "READY",
    capturing: "CAPTURING SIGNS",
    llm: "LLM PROCESSING",
    tts: "GENERATING AUDIO",
    done: "COMPLETE",
  }[phase];

  const phaseColor = {
    idle: "#555",
    capturing: "#00ff88",
    llm: "#ffcc00",
    tts: "#00ccff",
    done: "#aa88ff",
  }[phase];

  return (
    <div style={{
      minHeight: "100vh",
      background: "#050508",
      color: "#fff",
      fontFamily: "'Space Mono', 'Courier New', monospace",
      padding: 24,
      boxSizing: "border-box",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
        @keyframes wave { from { transform: scaleY(0.4); } to { transform: scaleY(1.2); } }
        @keyframes scanline { 0%,100% { opacity:1 } 50% { opacity:0.3 } }
        @keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 #00ff8840 } 50% { box-shadow: 0 0 0 12px #00ff8800 } }
        @keyframes fadeUp { from { opacity:0; transform:translateY(8px) } to { opacity:1; transform:translateY(0) } }
        .btn { cursor:pointer; border:none; border-radius:8px; font-family:'Space Mono',monospace; font-size:13px; font-weight:700; letter-spacing:1px; transition:all 0.2s ease; }
        .btn:active { transform: scale(0.96); }
        .btn-primary { background: #00ff88; color: #050508; padding: 12px 28px; }
        .btn-primary:hover { background: #00ffaa; box-shadow: 0 0 20px #00ff8866; }
        .btn-danger { background: transparent; color: #ff6644; padding: 12px 20px; border: 1px solid #ff664466; }
        .btn-danger:hover { background: #ff664411; }
        .btn-ghost { background: transparent; color: #666; padding: 8px 14px; border: 1px solid #222; font-size:11px; }
        .btn-ghost:hover { color: #aaa; border-color: #444; }
        .log-info { color: #888; }
        .log-success { color: #00ff88; }
        .log-warn { color: #ffcc00; }
        .log-error { color: #ff6644; }
        input { background: #0d0d1f; border: 1px solid #1e1e3a; color: #ccc; border-radius: 6px; padding: 8px 12px; font-family: 'Space Mono', monospace; font-size: 12px; width: 100%; box-sizing: border-box; outline: none; }
        input:focus { border-color: #00ff8866; }
        ::-webkit-scrollbar { width: 4px; } ::-webkit-scrollbar-track { background: #0a0a15; } ::-webkit-scrollbar-thumb { background: #222; border-radius: 2px; }
      `}</style>

      {/* ── HEADER ── */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 32 }}>
        <div>
          <div style={{ fontSize: 11, color: "#00ff88", letterSpacing: 4, marginBottom: 6 }}>MSL PIPELINE v0.1</div>
          <div style={{ fontFamily: "'Syne', sans-serif", fontSize: 28, fontWeight: 800, lineHeight: 1.1 }}>
            Sign Language<br />
            <span style={{ color: "#00ff88" }}>→ Darija Audio</span>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <div style={{
            padding: "6px 14px", borderRadius: 20,
            border: `1px solid ${phaseColor}44`,
            background: `${phaseColor}11`,
            color: phaseColor, fontSize: 11, letterSpacing: 2,
            animation: phase === "capturing" ? "pulse 1.5s infinite" : "none",
          }}>
            ● {phaseLabel}
          </div>
          <button className="btn btn-ghost" onClick={() => setShowSettings(s => !s)}>⚙ KEYS</button>
          <button className="btn btn-ghost" onClick={reset}>↺ RESET</button>
        </div>
      </div>

      {/* ── API KEY PANEL ── */}
      {showSettings && (
        <div style={{
          background: "#0a0a15", border: "1px solid #1e1e3a", borderRadius: 12,
          padding: 20, marginBottom: 24, animation: "fadeUp 0.2s ease",
        }}>
          <div style={{ fontSize: 11, color: "#555", letterSpacing: 2, marginBottom: 12 }}>API CONFIGURATION</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            <div>
              <div style={{ fontSize: 11, color: "#888", marginBottom: 6 }}>GEMINI API KEY</div>
              <input type="password" placeholder="AIza..." value={geminiKey} onChange={e => setGeminiKey(e.target.value)} />
            </div>
            <div>
              <div style={{ fontSize: 11, color: "#888", marginBottom: 6 }}>ELEVENLABS API KEY</div>
              <input type="password" placeholder="sk_..." value={elevenKey} onChange={e => setElevenKey(e.target.value)} />
            </div>
          </div>
          <div style={{ fontSize: 11, color: "#444", marginTop: 10 }}>
            Without keys, app runs in DEMO MODE with mock outputs.
          </div>
        </div>
      )}

      {/* ── MAIN GRID ── */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 340px", gap: 20, alignItems: "start" }}>

        {/* LEFT COLUMN */}
        <div>
          {/* ── CAMERA MOCK / CAPTURE AREA ── */}
          <div style={{
            background: "#0a0a15", border: "1px solid #1e1e3a", borderRadius: 16,
            padding: 24, marginBottom: 20,
          }}>
            <div style={{ fontSize: 11, color: "#555", letterSpacing: 3, marginBottom: 16 }}>CAMERA FEED (live_inference.py)</div>

            {/* Webcam placeholder */}
            <div style={{
              background: "#050508", borderRadius: 12, height: 200,
              display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center",
              border: `1px dashed ${isCapturing ? "#00ff8844" : "#1e1e3a"}`,
              marginBottom: 20, position: "relative", overflow: "hidden",
            }}>
              {isCapturing ? (
                <>
                  <div style={{ fontSize: 40, marginBottom: 8, animation: "wave 0.8s ease-in-out infinite alternate" }}>🤲</div>
                  <div style={{ fontSize: 12, color: "#00ff88" }}>Detecting landmarks…</div>
                  <div style={{
                    position: "absolute", top: 10, right: 10,
                    background: "#ff000033", border: "1px solid #ff000066",
                    padding: "2px 8px", borderRadius: 4, fontSize: 10, color: "#ff4444",
                  }}>● REC</div>
                  {/* fake landmark dots */}
                  {[...Array(8)].map((_, i) => (
                    <div key={i} style={{
                      position: "absolute",
                      left: `${20 + i * 8}%`, top: `${40 + Math.sin(i) * 20}%`,
                      width: 6, height: 6, borderRadius: "50%",
                      background: "#00ff88", opacity: 0.6,
                      boxShadow: "0 0 6px #00ff88",
                      animation: `wave ${0.5 + i * 0.1}s ease-in-out infinite alternate`,
                    }} />
                  ))}
                </>
              ) : (
                <>
                  <div style={{ fontSize: 36, marginBottom: 8, opacity: 0.3 }}>📷</div>
                  <div style={{ fontSize: 12, color: "#333" }}>Connect your webcam via live_inference.py</div>
                </>
              )}
            </div>

            {/* Controls */}
            <div style={{ display: "flex", gap: 10 }}>
              {!isCapturing ? (
                <button className="btn btn-primary" onClick={startCapture} disabled={phase === "llm" || phase === "tts"}>
                  ▶ CAPTURE SIGNS
                </button>
              ) : (
                <button className="btn btn-danger" onClick={stopCapture}>■ STOP</button>
              )}
              <div style={{ fontSize: 11, color: "#444", alignSelf: "center", lineHeight: 1.6 }}>
                {isCapturing ? `Captured ${signs.length} / ${MOCK_SIGNS.length} signs` : "Press to start mock inference"}
              </div>
            </div>
          </div>

          {/* ── SIGNS STREAM ── */}
          <div style={{
            background: "#0a0a15", border: "1px solid #1e1e3a", borderRadius: 16, padding: 24, marginBottom: 20,
          }}>
            <div style={{ fontSize: 11, color: "#555", letterSpacing: 3, marginBottom: 16 }}>
              TOP-K PREDICTIONS — {signs.length} signs
            </div>
            <div style={{
              display: "flex", gap: 12, overflowX: "auto", paddingBottom: 8,
              minHeight: 120, alignItems: signs.length ? "stretch" : "center",
            }}>
              {signs.length === 0 ? (
                <div style={{ color: "#333", fontSize: 12, width: "100%", textAlign: "center" }}>
                  No signs captured yet
                </div>
              ) : (
                signs.map((s, i) => (
                  <div key={i} style={{ animation: "fadeUp 0.3s ease" }}>
                    <SignCard data={s} index={i} active={i === activeSignIdx} />
                  </div>
                ))
              )}
            </div>
          </div>

          {/* ── RAW JSON VIEW ── */}
          {signs.length > 0 && (
            <details style={{ marginBottom: 20 }}>
              <summary style={{ cursor: "pointer", fontSize: 11, color: "#444", letterSpacing: 2, marginBottom: 8 }}>
                RAW JSON PAYLOAD
              </summary>
              <pre style={{
                background: "#0a0a15", border: "1px solid #1e1e3a", borderRadius: 10,
                padding: 16, fontSize: 11, color: "#556", overflowX: "auto", margin: 0,
              }}>
                {JSON.stringify(signs.map((s, i) => ({
                  time: i,
                  candidates: s.candidates,
                })), null, 2)}
              </pre>
            </details>
          )}
        </div>

        {/* RIGHT COLUMN */}
        <div>
          {/* ── PIPELINE STATUS ── */}
          <div style={{
            background: "#0a0a15", border: "1px solid #1e1e3a", borderRadius: 16, padding: 20, marginBottom: 16,
          }}>
            <div style={{ fontSize: 11, color: "#555", letterSpacing: 3, marginBottom: 16 }}>PIPELINE</div>
            {[
              { id: "capture", label: "Sign Capture", icon: "🤲", active: phase === "capturing", done: ["llm","tts","done"].includes(phase) },
              { id: "llm", label: "Gemini Flash 2.0", icon: "🧠", active: phase === "llm", done: ["tts","done"].includes(phase) },
              { id: "tts", label: "ElevenLabs TTS", icon: "🔊", active: phase === "tts", done: phase === "done" && !!audioUrl },
            ].map((step, i) => (
              <div key={step.id} style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 12 }}>
                <div style={{
                  width: 32, height: 32, borderRadius: "50%", flexShrink: 0,
                  display: "flex", alignItems: "center", justifyContent: "center",
                  background: step.done ? "#00ff8820" : step.active ? "#00ff8810" : "#0d0d1f",
                  border: `1px solid ${step.done ? "#00ff88" : step.active ? "#00ff8866" : "#1e1e3a"}`,
                  fontSize: 14,
                  animation: step.active ? "pulse 1.2s infinite" : "none",
                }}>
                  {step.done ? "✓" : step.icon}
                </div>
                <div>
                  <div style={{ fontSize: 12, color: step.done ? "#00ff88" : step.active ? "#fff" : "#555" }}>
                    {step.label}
                  </div>
                  {step.active && (
                    <div style={{ fontSize: 10, color: "#00ff8888", animation: "fadeUp 0.3s ease" }}>processing…</div>
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* ── LLM OUTPUT ── */}
          <div style={{
            background: "#0a0a15", border: `1px solid ${llmSentence ? "#aa88ff44" : "#1e1e3a"}`,
            borderRadius: 16, padding: 20, marginBottom: 16,
            transition: "border-color 0.4s ease",
          }}>
            <div style={{ fontSize: 11, color: "#555", letterSpacing: 3, marginBottom: 12 }}>SENTENCE OUTPUT</div>
            {llmSentence ? (
              <div style={{
                fontFamily: "'Syne', sans-serif", fontSize: 22, fontWeight: 700,
                color: "#fff", lineHeight: 1.3, animation: "fadeUp 0.4s ease",
              }}>
                {llmSentence}
              </div>
            ) : (
              <div style={{ fontSize: 13, color: "#333" }}>Waiting for LLM…</div>
            )}
          </div>

          {/* ── AUDIO OUTPUT ── */}
          <div style={{
            background: "#0a0a15", border: `1px solid ${audioUrl ? "#00ccff44" : "#1e1e3a"}`,
            borderRadius: 16, padding: 20, marginBottom: 16,
            transition: "border-color 0.4s ease",
          }}>
            <div style={{ fontSize: 11, color: "#555", letterSpacing: 3, marginBottom: 12 }}>AUDIO OUTPUT</div>
            {audioUrl ? (
              <div style={{ animation: "fadeUp 0.3s ease" }}>
                <Waveform playing={playingAudio} />
                <audio
                  ref={audioRef}
                  controls
                  style={{ width: "100%", marginTop: 12, filter: "invert(1) hue-rotate(180deg)", borderRadius: 4 }}
                  onPlay={() => setPlayingAudio(true)}
                  onPause={() => setPlayingAudio(false)}
                  onEnded={() => setPlayingAudio(false)}
                />
              </div>
            ) : phase === "tts" ? (
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <Waveform playing={true} />
                <span style={{ fontSize: 11, color: "#00ccff" }}>Generating…</span>
              </div>
            ) : (
              <Waveform playing={false} />
            )}
          </div>

          {/* ── LOG CONSOLE ── */}
          <div style={{
            background: "#050508", border: "1px solid #111", borderRadius: 12, padding: 14,
            maxHeight: 180, overflowY: "auto",
          }}>
            <div style={{ fontSize: 10, color: "#333", letterSpacing: 2, marginBottom: 8 }}>CONSOLE</div>
            {logs.length === 0 ? (
              <div style={{ fontSize: 11, color: "#222" }}>No logs yet</div>
            ) : (
              logs.map((l, i) => (
                <div key={i} className={`log-${l.type}`} style={{ fontSize: 11, marginBottom: 3, lineHeight: 1.5 }}>
                  <span style={{ color: "#333", marginRight: 6 }}>{new Date(l.t).toLocaleTimeString()}</span>
                  {l.msg}
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* ── FOOTER NOTE ── */}
      <div style={{
        marginTop: 32, paddingTop: 16, borderTop: "1px solid #111",
        fontSize: 10, color: "#333", lineHeight: 1.8, letterSpacing: 1,
      }}>
        INTEGRATION NOTE — Replace the mock MOCK_SIGNS feed with a WebSocket connection to your live_inference.py process.
        Each sign emission should match the schema: {"{ time, candidates: [[word, confidence], ...] }"}
      </div>
    </div>
  );
}
