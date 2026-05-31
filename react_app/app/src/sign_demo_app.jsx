import { useState, useRef, useCallback, useEffect } from "react";

/* ─────────────────────────────────────────────────────────────────────
   INTEGRATION
   1. Run:  python tests/eng_1000/live_inference_ws.py
   2. Set DEEPSEEK_API_KEY via the config panel
   3. Click "▶ NEW SENTENCE" — make signs in front of the camera
   4. Click "✓ BUILD SENTENCE" to send top-3 to DeepSeek
   ──────────────────────────────────────────────────────────────────── */

const WS_URL = "ws://localhost:8765";
const DEEPSEEK_URL = "https://api.deepseek.com/v1";
const DEEPSEEK_MODEL = "deepseek-chat";
const DEEPSEEK_DEFAULT_KEY = "sk-e731ba7e359a4709b7f0cfbefd28b4e2";

async function callDeepSeek(signs, apiKey) {
  const payload = signs.map((s, i) => ({ time: i, candidates: s.candidates }));
  const prompt = `You are a helpful assistant. I will give you a sequence of ASL sign detections in order. For each gesture, I provide the TOP-3 predictions with confidence scores. Pick the most likely word from each set to construct a grammatically correct English sentence. Fill in missing words like 'the', 'is', 'a' as needed. Only output the final sentence, nothing else.

Predictions (JSON):
${JSON.stringify(payload, null, 2)}`;

  const res = await fetch(`${DEEPSEEK_URL}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({
      model: DEEPSEEK_MODEL,
      messages: [
        { role: "system", content: "You are a helpful assistant." },
        { role: "user", content: prompt },
      ],
      temperature: 0.3,
      max_tokens: 200,
    }),
  });
  if (!res.ok) throw new Error(`DeepSeek ${res.status}: ${await res.text()}`);
  const data = await res.json();
  return data.choices?.[0]?.message?.content?.trim() ?? "";
}

const CONF_COLORS = ["#00ffaa", "#ffd166", "#ef476f"];

function ConfBar({ value, rank }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 7, marginBottom: 5 }}>
      <div style={{ flex: 1, height: 5, background: "#111", borderRadius: 3, overflow: "hidden" }}>
        <div style={{
          width: `${Math.round(value * 100)}%`, height: "100%",
          background: CONF_COLORS[rank] ?? "#444", borderRadius: 3,
          transition: "width 0.4s cubic-bezier(.4,0,.2,1)",
          boxShadow: `0 0 6px ${CONF_COLORS[rank]}99`,
        }} />
      </div>
      <span style={{ fontFamily: "monospace", fontSize: 11, color: CONF_COLORS[rank], minWidth: 34, textAlign: "right" }}>
        {Math.round(value * 100)}%
      </span>
    </div>
  );
}

function SignCard({ sign, index, isLatest, onRemove }) {
  return (
    <div style={{
      background: isLatest ? "#0b1020" : "#070710",
      border: `1px solid ${isLatest ? "#00ffaa55" : "#161630"}`,
      borderRadius: 14, padding: "14px 16px", minWidth: 164, flexShrink: 0,
      transition: "all 0.35s ease", boxShadow: isLatest ? "0 0 24px #00ffaa18" : "none",
      position: "relative", overflow: "hidden", animation: "fadeUp .3s ease",
    }}>
      {isLatest && <div style={{ position: "absolute", top: 0, left: 0, right: 0, height: 2, background: "linear-gradient(90deg,#00ffaa,#00c8ff)" }} />}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ fontSize: 10, color: "#333", letterSpacing: 3, marginBottom: 6 }}>SIGN {index + 1}</div>
        <button onClick={() => onRemove(index)} title="Remove this sign" style={{ background: "transparent", border: "1px solid #ef476f33", color: "#ef476f88", borderRadius: 4, cursor: "pointer", fontSize: 14, padding: "2px 7px", lineHeight: 1 }}>×</button>
      </div>
      <div style={{ fontFamily: "'Space Mono',monospace", fontWeight: 700, fontSize: 19, color: "#e8e8ff", marginBottom: 10, lineHeight: 1.1 }}>
        {sign.candidates[0]?.[0] ?? "—"}
      </div>
      {sign.candidates.slice(0, 3).map(([word, conf], i) => (
        <div key={i}>
          <div style={{ fontSize: 10, color: "#444", marginBottom: 2 }}>{word}</div>
          <ConfBar value={conf} rank={i} />
        </div>
      ))}
    </div>
  );
}

function Dot({ on, color = "#00ffaa" }) {
  return <div style={{ width: 8, height: 8, borderRadius: "50%", background: on ? color : "#222", boxShadow: on ? `0 0 8px ${color}` : "none", transition: "all 0.3s", flexShrink: 0 }} />;
}

function StatusPill({ label, active, color }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 7, padding: "5px 12px", borderRadius: 20, border: `1px solid ${active ? color + "55" : "#1a1a35"}`, background: active ? color + "11" : "transparent", color: active ? color : "#444", fontSize: 11, letterSpacing: 1.5, transition: "all 0.3s" }}>
      <Dot on={active} color={color} />{label}
    </div>
  );
}

function LogLine({ entry }) {
  const colors = { info: "#444", success: "#00ffaa", warn: "#ffd166", error: "#ef476f" };
  return (
    <div style={{ fontSize: 11, marginBottom: 3, color: colors[entry.type], lineHeight: 1.6, fontFamily: "monospace" }}>
      <span style={{ color: "#2a2a4a", marginRight: 8 }}>{new Date(entry.ts).toLocaleTimeString()}</span>
      {entry.msg}
    </div>
  );
}

export default function Appa() {
  const [apiKey, setApiKey] = useState(DEEPSEEK_DEFAULT_KEY);
  const [showCfg, setShowCfg] = useState(false);

  const [wsStatus, setWsStatus] = useState("disconnected");
  const [collecting, setCollecting] = useState(false);
  const [signs, setSigns] = useState([]);

  const [phase, setPhase] = useState("idle");
  const [sentence, setSentence] = useState("");
  const [logs, setLogs] = useState([]);

  const wsRef = useRef(null);
  const signBuf = useRef([]);

  const log = useCallback((msg, type = "info") => setLogs((prev) => [...prev.slice(-30), { msg, type, ts: Date.now() }]), []);

  const connect = useCallback(() => {
    if (wsRef.current) wsRef.current.close();
    setWsStatus("connecting");
    log("Connecting to WebSocket...", "info");
    const ws = new WebSocket(WS_URL);
    ws.onopen = () => { setWsStatus("connected"); log("WebSocket connected", "success"); };
    ws.onmessage = (e) => {
      try {
        const msg = JSON.parse(e.data);
        if (msg.type !== "prediction") return;
        const sign = { time: msg.time, candidates: msg.candidates || [], model: msg.model, confidence: msg.confidence, above: msg.above_threshold };
        if (signBuf.current._collecting && sign.candidates.length > 0) {
          signBuf.current.push(sign);
          setSigns([...signBuf.current]);
          log(`Sign ${sign.time + 1}: "${sign.candidates[0]?.[0]}" (${Math.round(sign.confidence * 100)}%) ${sign.above ? "✓" : "⚠ low-conf"}`, sign.above ? "success" : "warn");
        }
      } catch { /* ignore */ }
    };
    ws.onclose = () => { setWsStatus("disconnected"); log("WebSocket disconnected", "warn"); };
    ws.onerror = () => { setWsStatus("disconnected"); log("WebSocket error — run: python tests/eng_1000/live_inference_ws.py", "error"); };
    wsRef.current = ws;
  }, [log]);

  const disconnect = useCallback(() => { wsRef.current?.close(); setWsStatus("disconnected"); }, []);

  const startCollecting = () => {
    setSigns([]); setSentence(""); setPhase("idle");
    signBuf.current = []; signBuf.current._collecting = true;
    setCollecting(true);
    log("Collecting signs — make your gestures now", "info");
  };

  const stopCollecting = () => {
    signBuf.current._collecting = false;
    setCollecting(false);
    log(`Stopped. ${signBuf.current.length} sign(s) captured.`, "info");
  };

  const buildSentence = useCallback(async () => {
    const captured = signBuf.current;
    if (captured.length === 0) { log("No signs captured yet.", "warn"); return; }
    stopCollecting();
    setPhase("llm");
    log("Sending to DeepSeek...", "info");
    try {
      const key = apiKey.trim();
      if (!key) {
        log("No API key — using demo mode", "warn");
        setSentence(`[DEMO] ${captured.map((s) => s.candidates[0]?.[0]).join(" ")}`);
      } else {
        const text = await callDeepSeek(captured, key);
        log(`DeepSeek → "${text}"`, "success");
        setSentence(text);
      }
      setPhase("done");
    } catch (err) {
      log(`Error: ${err.message}`, "error");
      setPhase("done");
    }
  }, [apiKey, log]);

  const removeSign = (index) => {
    signBuf.current.splice(index, 1);
    setSigns([...signBuf.current]);
    setSentence("");
    log(`Removed sign ${index + 1}.`, "info");
  };

  const reset = () => {
    signBuf.current = []; signBuf.current._collecting = false;
    setSigns([]); setSentence(""); setPhase("idle"); setCollecting(false);
    setLogs([]); log("Reset.", "info");
  };

  const phaseColor = { idle: "#334", llm: "#ffd166", done: "#00ffaa" }[phase];
  const phaseLabel = { idle: "IDLE", llm: "DEEPSEEK", done: "DONE" }[phase];

  return (
    <div style={{ minHeight: "100vh", background: "#04040e", color: "#ccd", fontFamily: "'Space Mono','Courier New',monospace", padding: "28px 24px", boxSizing: "border-box" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@700;800&display=swap');
        @keyframes fadeUp { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:translateY(0)} }
        @keyframes glow { 0%,100%{box-shadow:0 0 0 0 #00ffaa22} 50%{box-shadow:0 0 0 10px #00ffaa00} }
        .btn{ cursor:pointer;border:none;border-radius:9px;font-family:inherit;font-weight:700;letter-spacing:1px;transition:all .2s }
        .btn:active{ transform:scale(.96) }
        .btn-green{ background:#00ffaa;color:#04040e;padding:11px 26px;font-size:12px }
        .btn-green:hover{ background:#00ffcc;box-shadow:0 0 18px #00ffaa55 }
        .btn-green:disabled{ background:#0d2a1f;color:#1a4030;cursor:not-allowed }
        .btn-red{ background:transparent;color:#ef476f;padding:11px 20px;font-size:12px;border:1px solid #ef476f44 }
        .btn-red:hover{ background:#ef476f11 }
        .btn-ghost{ background:transparent;color:#555;padding:7px 14px;font-size:11px;border:1px solid #1a1a35 }
        .btn-ghost:hover{ color:#aaa;border-color:#333 }
        .btn-blue{ background:transparent;color:#00c8ff;padding:11px 20px;font-size:12px;border:1px solid #00c8ff44 }
        .btn-blue:hover{ background:#00c8ff11 }
        input{ background:#080818;border:1px solid #1a1a35;color:#aab;border-radius:7px;padding:8px 12px;font-family:inherit;font-size:12px;width:100%;box-sizing:border-box;outline:none }
        input:focus{ border-color:#00ffaa44 }
        ::-webkit-scrollbar{width:3px} ::-webkit-scrollbar-thumb{background:#1a1a35;border-radius:2px}
      `}</style>

      {/* HEADER */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 30 }}>
        <div>
          <div style={{ fontSize: 10, color: "#00ffaa", letterSpacing: 5, marginBottom: 6 }}>ENGLISH ASL — 1000 CLASSES</div>
          <div style={{ fontFamily: "'Syne',sans-serif", fontSize: 26, fontWeight: 800, lineHeight: 1.15, color: "#e8e8ff" }}>
            Sign Language
            <br /><span style={{ color: "#00ffaa" }}>→ DeepSeek → Sentence</span>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "flex-end" }}>
          <StatusPill label={phaseLabel} active={phase !== "idle"} color={phaseColor} />
          <button className="btn btn-ghost" onClick={() => setShowCfg((s) => !s)}>⚙ CONFIG</button>
          <button className="btn btn-ghost" onClick={reset}>↺ RESET</button>
        </div>
      </div>

      {/* CONFIG PANEL */}
      {showCfg && (
        <div style={{ background: "#06060f", border: "1px solid #1a1a35", borderRadius: 14, padding: 20, marginBottom: 22, animation: "fadeUp .2s ease" }}>
          <div style={{ fontSize: 10, color: "#333", letterSpacing: 3, marginBottom: 14 }}>CONFIGURATION</div>
          <div>
            <div style={{ fontSize: 10, color: "#666", marginBottom: 5 }}>DEEPSEEK API KEY</div>
            <input type="password" placeholder="sk-..." value={apiKey} onChange={(e) => setApiKey(e.target.value)} />
          </div>
          <div style={{ fontSize: 10, color: "#2a2a4a", marginTop: 10 }}>
            Model: {DEEPSEEK_MODEL} | Endpoint: {DEEPSEEK_URL}
          </div>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "1fr 320px", gap: 20, alignItems: "start" }}>
        {/* LEFT */}
        <div>
          <div style={{ background: "#06060f", border: "1px solid #1a1a35", borderRadius: 14, padding: 20, marginBottom: 18 }}>
            <div style={{ fontSize: 10, color: "#333", letterSpacing: 3, marginBottom: 14 }}>WEBSOCKET · live_inference_ws.py</div>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center", marginBottom: 14 }}>
              <StatusPill label={wsStatus === "connected" ? "CONNECTED" : wsStatus === "connecting" ? "CONNECTING..." : "DISCONNECTED"} active={wsStatus === "connected"} color={wsStatus === "connected" ? "#00ffaa" : wsStatus === "connecting" ? "#ffd166" : "#ef476f"} />
              {wsStatus !== "connected" ? <button className="btn btn-green" onClick={connect}>⟳ CONNECT</button> : <button className="btn btn-red" onClick={disconnect}>✕ DISCONNECT</button>}
            </div>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
              <button className="btn btn-green" onClick={startCollecting} disabled={wsStatus !== "connected" || collecting || phase === "llm"}>▶ NEW SENTENCE</button>
              {collecting && <button className="btn btn-red" onClick={stopCollecting}>■ STOP</button>}
              {signs.length > 0 && !collecting && phase === "idle" && <button className="btn btn-blue" onClick={buildSentence}>✓ BUILD SENTENCE ({signs.length} signs)</button>}
              {collecting && <div style={{ fontSize: 11, color: "#00ffaa", alignSelf: "center", animation: "glow 1.2s infinite" }}>● {signs.length} sign{signs.length !== 1 ? "s" : ""} captured</div>}
            </div>
            {wsStatus !== "connected" && (
              <div style={{ marginTop: 14, padding: "10px 14px", background: "#0a0005", border: "1px solid #ef476f22", borderRadius: 8, fontSize: 11, color: "#555" }}>
                Start the server first:<br />
                <span style={{ color: "#00ffaa88", fontFamily: "monospace" }}>
                  python tests/eng_1000/live_inference_ws.py
                </span>
              </div>
            )}
          </div>

          {/* Signs stream */}
          <div style={{ background: "#06060f", border: "1px solid #1a1a35", borderRadius: 14, padding: 20, marginBottom: 18 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "#333", letterSpacing: 3, marginBottom: 14 }}>
              <span>TOP-3 SIGN PREDICTIONS (BiLSTMv2)</span>
              <span style={{ color: "#1a1a55" }}>{signs.length} sign{signs.length !== 1 ? "s" : ""}</span>
            </div>
            <div style={{ display: "flex", gap: 12, overflowX: "auto", minHeight: 130, alignItems: signs.length ? "stretch" : "center", paddingBottom: 6 }}>
              {signs.length === 0 ? (
                <div style={{ color: "#1a1a40", fontSize: 12, width: "100%", textAlign: "center" }}>
                  {collecting ? "Waiting for first sign..." : "Connect and start a new sentence"}
                </div>
              ) : (
                signs.map((s, i) => <SignCard key={i} sign={s} index={i} isLatest={i === signs.length - 1} onRemove={removeSign} />)
              )}
            </div>
          </div>

          {/* Raw JSON */}
          {signs.length > 0 && (
            <details style={{ marginBottom: 18 }}>
              <summary style={{ cursor: "pointer", fontSize: 10, color: "#2a2a55", letterSpacing: 2, marginBottom: 6 }}>RAW JSON PAYLOAD</summary>
              <pre style={{ background: "#06060f", border: "1px solid #1a1a35", borderRadius: 10, padding: 14, fontSize: 10, color: "#2a2a55", overflowX: "auto", margin: 0 }}>
                {JSON.stringify(signs.map((s, i) => ({ time: i, candidates: s.candidates })), null, 2)}
              </pre>
            </details>
          )}
        </div>

        {/* RIGHT */}
        <div>
          <div style={{ background: "#06060f", border: "1px solid #1a1a35", borderRadius: 14, padding: 18, marginBottom: 14 }}>
            <div style={{ fontSize: 10, color: "#333", letterSpacing: 3, marginBottom: 14 }}>PIPELINE</div>
            {[
              { id: "collect", label: "Sign Collection", sub: "live_inference_ws.py + BiLSTMv2", icon: "🤲", active: collecting, done: signs.length > 0 && !collecting },
              { id: "llm", label: "DeepSeek", sub: "sentence reconstruction", icon: "🧠", active: phase === "llm", done: !!sentence },
            ].map((step) => (
              <div key={step.id} style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 14 }}>
                <div style={{ width: 34, height: 34, borderRadius: "50%", flexShrink: 0, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 15, background: step.done ? "#00ffaa15" : step.active ? "#00ffaa08" : "#0a0a18", border: `1px solid ${step.done ? "#00ffaa" : step.active ? "#00ffaa55" : "#1a1a35"}`, animation: step.active ? "glow 1.4s infinite" : "none" }}>
                  {step.done ? "✓" : step.icon}
                </div>
                <div>
                  <div style={{ fontSize: 12, color: step.done ? "#00ffaa" : step.active ? "#e8e8ff" : "#444" }}>{step.label}</div>
                  <div style={{ fontSize: 10, color: "#2a2a45" }}>{step.sub}</div>
                  {step.active && <div style={{ fontSize: 10, color: "#00ffaa88", animation: "fadeUp .3s ease" }}>processing...</div>}
                </div>
              </div>
            ))}
          </div>

          {/* Sentence */}
          <div style={{ background: "#06060f", border: `1px solid ${sentence ? "#00ffaa44" : "#1a1a35"}`, borderRadius: 14, padding: 18, marginBottom: 14, minHeight: 80 }}>
            <div style={{ fontSize: 10, color: "#333", letterSpacing: 3, marginBottom: 10 }}>SENTENCE</div>
            {sentence ? (
              <div style={{ fontFamily: "'Syne',sans-serif", fontSize: 20, fontWeight: 700, color: "#e8e8ff", lineHeight: 1.35, animation: "fadeUp .4s ease" }}>{sentence}</div>
            ) : (
              <div style={{ fontSize: 12, color: "#1a1a40" }}>Waiting for DeepSeek...</div>
            )}
          </div>

          {/* Console */}
          <div style={{ background: "#020208", border: "1px solid #0e0e1e", borderRadius: 12, padding: 14, maxHeight: 200, overflowY: "auto" }}>
            <div style={{ fontSize: 9, color: "#1a1a35", letterSpacing: 3, marginBottom: 8 }}>CONSOLE</div>
            {logs.length === 0 ? <div style={{ fontSize: 11, color: "#1a1a35" }}>No logs</div> : logs.map((l, i) => <LogLine key={i} entry={l} />)}
          </div>
        </div>
      </div>

      <div style={{ marginTop: 28, paddingTop: 14, borderTop: "1px solid #0e0e1e", fontSize: 9, color: "#1a1a35", letterSpacing: 1, lineHeight: 2 }}>
        DEEPSEEK: {DEEPSEEK_URL} | Model: {DEEPSEEK_MODEL} | BiLSTMv2 1000-class English ASL
      </div>
    </div>
  );
}
