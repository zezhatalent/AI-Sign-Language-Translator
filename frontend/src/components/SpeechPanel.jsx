import { useState } from 'react';
import HudCard from './HudCard.jsx';

const MODES = [
  { id: 'browser', label: 'Browser TTS' },
  { id: 'server', label: 'Server TTS' },
  { id: 'off', label: 'Off' },
];

export default function SpeechPanel({
  lastSpoken,
  log,
  mode,
  onModeChange,
  serverTts,
  onServerSpeak,
}) {
  const [testText, setTestText] = useState('');
  const [speaking, setSpeaking] = useState(false);
  const browserTts = 'speechSynthesis' in window;

  const speakTest = async () => {
    const text = testText.trim() || 'Sign language translator test';
    if (mode === 'server') {
      setSpeaking(true);
      try {
        await onServerSpeak(text);
      } catch {
        /* surfaced by caller */
      } finally {
        setSpeaking(false);
      }
    } else if (mode === 'browser' && browserTts) {
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    }
  };

  return (
    <HudCard
      title="Speech Output (Module 4)"
      right={
        <span className={`chip ${mode === 'off' ? 'warning' : 'good'}`}>
          <span className="dot" />
          {mode === 'browser' ? (browserTts ? 'Web Speech' : 'unavailable') : mode}
        </span>
      }
    >
      <div className="seg" style={{ marginBottom: 12 }}>
        {MODES.map((m) => (
          <button
            key={m.id}
            className={mode === m.id ? 'active' : ''}
            onClick={() => onModeChange(m.id)}
          >
            {m.label}
          </button>
        ))}
      </div>

      <div className="key-value" style={{ marginBottom: 12 }}>
        <span className="k">last spoken</span>
        <span className="v">“{lastSpoken || '—'}”</span>
        <span className="k">server engine</span>
        <span className="v">{serverTts || '—'}</span>
      </div>

      {mode === 'server' && (
        <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
          <input
            value={testText}
            onChange={(e) => setTestText(e.target.value)}
            placeholder="Test the server speaker…"
            onKeyDown={(e) => e.key === 'Enter' && speakTest()}
            style={{
              flex: 1,
              background: 'var(--surface-2)',
              border: '1px solid var(--border)',
              borderRadius: 8,
              color: 'var(--ink-1)',
              padding: '8px 10px',
              fontSize: 13,
              fontFamily: 'var(--sans)',
            }}
          />
          <button className="btn" onClick={speakTest} disabled={speaking}>
            {speaking ? '…' : 'Speak'}
          </button>
        </div>
      )}

      <ul className="speech-log">
        {log.length === 0 && (
          <li style={{ color: 'var(--ink-3)' }}>Recognized phrases will appear here.</li>
        )}
        {log.map((entry, i) => (
          <li key={i}>
            <span className="spoken">{entry.phrase}</span>
            <span style={{ float: 'right', color: 'var(--ink-3)' }}>{entry.time}</span>
          </li>
        ))}
      </ul>
    </HudCard>
  );
}
