import { useState } from 'react';
import HudCard from './HudCard.jsx';

export default function BenchmarkPanel({ onRun, disabled }) {
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await onRun();
      setResult(res);
    } catch (err) {
      setError(err?.message || String(err));
      setResult(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <HudCard
      title="Latency & Accuracy Benchmark (Module 6)"
      right={
        <button className="btn primary" onClick={run} disabled={busy || disabled}>
          {busy ? 'Running…' : 'Run benchmark'}
        </button>
      }
    >
      {error && <div className="banner critical">{error}</div>}
      {!result && !error && (
        <div style={{ color: 'var(--ink-3)', fontSize: 13 }}>
          Measures end-to-end model latency (mean / median / p95 / p99) and
          throughput (fps) over synthetic landmark sequences. The training
          script also logs validation accuracy into{' '}
          <span className="ws-pill">models/training_report.json</span>.
        </div>
      )}
      {result && (
        <div className="bench-results">
          <div className="tile-row">
            <div className="stat-tile">
              <div className="value">{result.mean_total_ms ?? '—'}</div>
              <div className="label">mean · ms</div>
            </div>
            <div className="stat-tile">
              <div className="value">{result.median_ms ?? '—'}</div>
              <div className="label">median · ms</div>
            </div>
            <div className="stat-tile">
              <div className="value">{result.p95_ms ?? '—'}</div>
              <div className="label">p95 · ms</div>
            </div>
            <div className="stat-tile">
              <div className="value">{result.p99_ms ?? '—'}</div>
              <div className="label">p99 · ms</div>
            </div>
            <div className="stat-tile">
              <div className="value">{result.mean_fps ?? '—'}</div>
              <div className="label">throughput · fps</div>
            </div>
          </div>
          <div className="key-value" style={{ marginTop: 12 }}>
            <span className="k">samples</span>
            <span className="v">{result.samples} sequences × {result.sequence_length} frames</span>
            <span className="k">inference backend</span>
            <span className="v">{result.backend}</span>
          </div>
        </div>
      )}
    </HudCard>
  );
}
