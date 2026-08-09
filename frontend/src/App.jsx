import { useCallback, useEffect, useRef, useState } from 'react';
import { apiGet, apiPost } from './api.js';
import { useHandTracker } from './hooks/useHandTracker.js';
import { useWebSocket } from './hooks/useWebSocket.js';
import { WS_URL } from './api.js';

import HealthBar from './components/HealthBar.jsx';
import CameraFeed from './components/CameraFeed.jsx';
import GestureDisplay from './components/GestureDisplay.jsx';
import LatencyMeter from './components/LatencyMeter.jsx';
import SpeechPanel from './components/SpeechPanel.jsx';
import BenchmarkPanel from './components/BenchmarkPanel.jsx';
import HistoryPanel from './components/HistoryPanel.jsx';
import VocabularyPanel from './components/VocabularyPanel.jsx';

const CONF_THRESHOLD = 0.6;   // minimum confidence to accept a gesture
const STABLE_FRAMES = 8;      // consecutive frames a gesture must persist
const REST_FALLBACK_MS = 100; // throttle for POST fallback when WS is down

function timeNow() {
  return new Date().toLocaleTimeString('en-GB', { hour12: false });
}

export default function App() {
  // ---- DOM refs -------------------------------------------------------
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  // ---- backend state --------------------------------------------------
  const [health, setHealth] = useState({ status: 'loading' });
  const [vocabulary, setVocabulary] = useState(null);
  const [cameraError, setCameraError] = useState(null);

  // ---- recognition state ----------------------------------------------
  const [gesture, setGesture] = useState(null);
  const [phrase, setPhrase] = useState('');
  const [confidence, setConfidence] = useState(0);
  const [windowFill, setWindowFill] = useState(0);
  const [history, setHistory] = useState([]);

  // ---- latency (Module 6) ---------------------------------------------
  const [latestMs, setLatestMs] = useState(null);
  const [avgMs, setAvgMs] = useState(null);
  const [p95Ms, setP95Ms] = useState(null);

  // ---- speech / haptics -----------------------------------------------
  const [speechMode, setSpeechMode] = useState('browser');
  const [serverTts, setServerTts] = useState('—');
  const [lastSpoken, setLastSpoken] = useState('');
  const [speechLog, setSpeechLog] = useState([]);
  const haptic = typeof navigator !== 'undefined' && 'vibrate' in navigator;

  // ---- refs used by the frame loop -------------------------------------
  const ws = useWebSocket(WS_URL);
  const seqRef = useRef(0);
  const sentAtRef = useRef(new Map());
  const latencyBufRef = useRef([]);
  const lastLatencyPushRef = useRef(0);
  const spokenRef = useRef(null);
  const candidateRef = useRef(0);
  const lastRestFallbackRef = useRef(0);

  // ---- haptic + speech -------------------------------------------------
  const announce = useCallback(
    (data) => {
      const g = data.gesture;
      const text = data.phrase || g;
      setGesture(g);
      setPhrase(text);
      setConfidence(data.confidence || 0);

      const entry = { gesture: g, phrase: text, confidence: data.confidence || 0, time: timeNow() };
      setHistory((prev) => [entry, ...prev].slice(0, 30));
      setLastSpoken(text);
      setSpeechLog((prev) => [entry, ...prev].slice(0, 30));

      // Module 5: haptic confirmation (simulated via Web Vibration API)
      try {
        navigator.vibrate?.(80);
      } catch {
        /* not supported */
      }

      // Module 4: text -> speech
      if (speechMode === 'browser' && 'speechSynthesis' in window) {
        const u = new SpeechSynthesisUtterance(text);
        u.rate = 1.05;
        u.pitch = 1.0;
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(u);
      } else if (speechMode === 'server') {
        apiPost('/api/speak', { text }).catch(() => {});
      }
    },
    [speechMode],
  );

  // ---- WS responses ----------------------------------------------------
  const handleDetection = useCallback(
    (data) => {
      if (data.type !== 'detection') return;

      // round-trip latency: time from send (seq) to this response
      const seq = data.seq;
      const sentAt = sentAtRef.current.get(seq);
      let rtt = Number.isFinite(data.latency_ms) ? data.latency_ms : null;
      if (sentAt) {
        rtt = performance.now() - sentAt;
        sentAtRef.current.delete(seq);
      }
      if (Number.isFinite(rtt)) {
        latencyBufRef.current.push(rtt);
        if (latencyBufRef.current.length > 60) latencyBufRef.current.shift();
        const now = performance.now();
        if (now - lastLatencyPushRef.current > 200) {
          lastLatencyPushRef.current = now;
          const arr = latencyBufRef.current;
          const sorted = [...arr].sort((a, b) => a - b);
          setLatestMs(arr[arr.length - 1]);
          setAvgMs(arr.reduce((s, v) => s + v, 0) / arr.length);
          setP95Ms(sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))]);
        }
      }

      setWindowFill(data.window_fill ?? 0);

      const g = data.gesture;
      const conf = data.confidence || 0;
      if (g && conf >= CONF_THRESHOLD) {
        if (g !== spokenRef.current) {
          candidateRef.current += 1;
          if (candidateRef.current >= STABLE_FRAMES) {
            candidateRef.current = 0;
            spokenRef.current = g;
            announce(data);
          }
        } else {
          candidateRef.current = 0;
        }
      } else {
        candidateRef.current = 0;
      }
    },
    [announce],
  );

  useEffect(() => ws.onMessage(handleDetection), [ws, handleDetection]);

  // ---- frame -> backend (every captured frame) --------------------------
  const handleFrame = useCallback(
    (feature) => {
      if (!feature) return;
      const seq = seqRef.current;
      seqRef.current += 1;
      sentAtRef.current.set(seq, performance.now());
      const sent = ws.send({ feature, seq });
      if (!sent) {
        // WebSocket down -> throttled REST fallback
        const now = performance.now();
        if (now - lastRestFallbackRef.current >= REST_FALLBACK_MS) {
          lastRestFallbackRef.current = now;
          apiPost('/api/detect', { frame: feature })
            .then((res) => handleDetection({ type: 'detection', ...res }))
            .catch(() => {});
        }
      }
    },
    [ws.send, handleDetection],
  );

  const tracker = useHandTracker({ videoRef, canvasRef, onFrame: handleFrame });

  // ---- health / vocabulary polling -------------------------------------
  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const h = await apiGet('/api/health');
        if (active) {
          setHealth(h);
          setServerTts(h.tts_backend || '—');
        }
      } catch {
        if (active) setHealth({ status: 'offline' });
      }
      try {
        const v = await apiGet('/api/vocabulary');
        if (active) setVocabulary(v.vocabulary);
      } catch {
        /* ignore */
      }
    };
    load();
    const t = setInterval(load, 5000);
    return () => {
      active = false;
      clearInterval(t);
    };
  }, []);

  const reset = useCallback(() => {
    spokenRef.current = null;
    candidateRef.current = 0;
    latencyBufRef.current = [];
    setGesture(null);
    setPhrase('');
    setConfidence(0);
    setWindowFill(0);
    setLatestMs(null);
    setAvgMs(null);
    setP95Ms(null);
    ws.send({ type: 'reset' });
    apiPost('/api/reset', {}).catch(() => {});
  }, [ws.send]);

  const runBenchmark = useCallback(
    () => apiPost('/api/benchmark', { samples: 30, sequence_length: health?.sequence_length || 30 }),
    [health],
  );

  const serverSpeak = useCallback(async (text) => {
    const res = await apiPost('/api/speak', { text });
    if (!res?.ok) throw new Error(res?.error || 'Server TTS failed');
    return res;
  }, []);

  const modelMissing = health?.status === 'ok' && !health?.model_loaded;
  const backendOffline = health?.status === 'offline';
  const backendLoading = health?.status === 'loading';

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>Sign Language Translator</h1>
          <div className="subtitle">
            Edge-AI wearable · MediaPipe → LSTM (TFLite) → TTS · Modules 1–6
          </div>
        </div>
        <div className="header-right">
          <HealthBar
            health={health}
            wsState={ws.state}
            trackerStatus={tracker.status}
            cameraError={cameraError}
          />
          <button className="btn" onClick={reset}>
            Reset window
          </button>
        </div>
      </header>

      {backendOffline && (
        <div className="banner critical">
          Backend unreachable. Start it with{' '}
          <span className="ws-pill">start.bat</span> (uvicorn on port 8000).
        </div>
      )}
      {backendLoading && (
        <div className="banner" style={{ background: 'var(--surface-2)', color: 'var(--ink-2)' }}>
          Connecting to the backend on port 8000…
        </div>
      )}
      {modelMissing && (
        <div className="banner">
          No trained model found. Create one with{' '}
          <span className="ws-pill">python server/scripts/train_model.py --synthetic</span>,
          then restart the server.
        </div>
      )}

      <div className="dashboard-grid">
        <CameraFeed
          videoRef={videoRef}
          canvasRef={canvasRef}
          handCount={tracker.handCount}
          onCameraError={setCameraError}
        />
        <div className="side-col">
          <GestureDisplay
            gesture={gesture}
            phrase={phrase}
            confidence={confidence}
            windowFill={windowFill}
            backend={health?.model_backend}
          />
          <LatencyMeter
            latestMs={latestMs}
            avgMs={avgMs}
            p95Ms={p95Ms}
            fps={tracker.fps}
            modelFps={latestMs ? Math.round(1000 / latestMs) : null}
          />
        </div>
      </div>

      <div className="bottom-grid">
        <SpeechPanel
          lastSpoken={lastSpoken}
          log={speechLog}
          mode={speechMode}
          onModeChange={setSpeechMode}
          serverTts={serverTts}
          onServerSpeak={serverSpeak}
        />
        <BenchmarkPanel onRun={runBenchmark} disabled={!health?.model_loaded} />
      </div>

      <div className="bottom-grid">
        <HistoryPanel history={history} haptic={haptic} />
        <VocabularyPanel vocabulary={vocabulary} />
      </div>
    </div>
  );
}
