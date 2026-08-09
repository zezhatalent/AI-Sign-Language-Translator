import HudCard from './HudCard.jsx';

export default function HistoryPanel({ history, haptic }) {
  return (
    <HudCard
      title="Recognition History"
      right={
        <span className={`chip ${haptic ? 'good' : 'warning'}`}>
          <span className="dot" />
          {haptic ? 'haptic: on' : 'haptic: n/a'}
        </span>
      }
    >
      <ul className="history-list">
        {history.length === 0 && (
          <li style={{ color: 'var(--ink-3)' }}>No gestures recognized yet.</li>
        )}
        {history.slice(0, 12).map((h, i) => (
          <li key={i}>
            <span>
              <span className="history-word">{h.gesture}</span>{' '}
              <span style={{ color: 'var(--ink-3)' }}>
                {Math.round(h.confidence * 100)}%
              </span>
            </span>
            <span className="history-time">{h.time}</span>
          </li>
        ))}
      </ul>
      {haptic && (
        <div style={{ marginTop: 10, fontSize: 12, color: 'var(--ink-3)' }}>
          Vibration confirmed via the Web Vibration API on each new gesture
          (Module 5 — simulated in the browser).
        </div>
      )}
    </HudCard>
  );
}
