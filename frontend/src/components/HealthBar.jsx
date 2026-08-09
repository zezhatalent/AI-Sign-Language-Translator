export default function HealthBar({ health, wsState, trackerStatus, cameraError }) {
  const modelOk = health?.model_loaded;
  const backendOk = Boolean(health?.status);
  const mediapipeOk = health?.mediapipe;
  const ttsOk = health?.tts_backend && health.tts_backend !== 'none';
  const wsOk = wsState === 'open';
  const trackerOk = trackerStatus === 'ready';

  const items = [
    {
      label: 'backend',
      ok: backendOk,
      note: health?.status === 'ok' ? 'online' : health?.status === 'loading' ? 'connecting…' : 'offline',
    },
    { label: 'model', ok: modelOk, note: health?.model_backend || 'untrained' },
    { label: 'mediapipe', ok: !!mediapipeOk, note: mediapipeOk ? 'ready' : 'server-side off' },
    { label: 'ws stream', ok: wsOk, note: wsState },
    { label: 'hand tracker', ok: trackerOk, note: trackerStatus },
    { label: 'tts', ok: ttsOk, note: health?.tts_backend || '—' },
  ];

  return (
    <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
      {items.map((it) => (
        <span
          key={it.label}
          className={`chip ${it.ok ? 'good' : 'warning'}`}
          title={it.note}
        >
          <span className="dot" />
          {it.label}: {it.note}
        </span>
      ))}
      {cameraError && (
        <span className="chip critical" title={cameraError}>
          <span className="dot" />
          camera error
        </span>
      )}
    </div>
  );
}
