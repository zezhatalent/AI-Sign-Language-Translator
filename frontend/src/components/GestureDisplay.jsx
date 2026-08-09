import HudCard from './HudCard.jsx';

export default function GestureDisplay({ gesture, phrase, confidence, windowFill, backend }) {
  const active = Boolean(gesture);
  const pct = Math.round((confidence || 0) * 100);
  const winPct = Math.round((windowFill || 0) * 100);

  return (
    <HudCard
      title="Recognized Gesture"
      right={
        backend && (
          <span className="chip good">
            <span className="dot" />
            {backend} · edge
          </span>
        )
      }
    >
      <div className="gesture-main">
        <div className={`gesture-word ${active ? 'active' : 'gesture-empty'}`}>
          {gesture || '—'}
        </div>
        <div className="gesture-phrase">
          {active ? phrase || gesture : 'Hold a sign in front of the camera'}
        </div>
      </div>

      <div className="conf-bar">
        <div className="conf-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="conf-label">
        <span>confidence</span>
        <span>{active ? `${pct}%` : '—'}</span>
      </div>

      <div className="window-fill">
        <span>model window</span>
        <div className="window-track">
          <div className="window-fillbar" style={{ width: `${winPct}%` }} />
        </div>
        <span className="ws-pill">{winPct}%</span>
      </div>
    </HudCard>
  );
}
