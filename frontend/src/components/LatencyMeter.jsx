import HudCard from './HudCard.jsx';

// Latency thresholds (perceived quality for a real-time wearable).
function latencyStatus(ms) {
  if (ms < 0) return { cls: 'good', label: '—' };
  if (ms < 120) return { cls: 'good', label: 'good — real-time' };
  if (ms < 250) return { cls: 'warning', label: 'acceptable' };
  if (ms < 500) return { cls: 'serious', label: 'slow — optimize' };
  return { cls: 'critical', label: 'too slow' };
}

export default function LatencyMeter({ latestMs, avgMs, p95Ms, fps, modelFps }) {
  const st = latencyStatus(latestMs ?? -1);
  return (
    <HudCard title="End-to-End Latency (Module 6)">
      <div className="latency-now" style={{ color: `var(--st-${st.cls})` }}>
        {latestMs == null ? '—' : Math.round(latestMs)}
        <small> ms</small>
      </div>
      <div className="latency-msg">
        <span className="ic">●</span>
        {st.label}
        {fps ? ` · capture ${fps} fps` : ''}
      </div>

      <div className="tile-row" style={{ marginTop: 12 }}>
        <div className="stat-tile">
          <div className="value">{avgMs == null ? '—' : Math.round(avgMs)}</div>
          <div className="label">avg round-trip</div>
        </div>
        <div className="stat-tile">
          <div className="value">{p95Ms == null ? '—' : Math.round(p95Ms)}</div>
          <div className="label">p95 round-trip</div>
        </div>
        <div className="stat-tile">
          <div className="value">{modelFps == null ? '—' : modelFps}</div>
          <div className="label">model fps</div>
        </div>
      </div>
    </HudCard>
  );
}
