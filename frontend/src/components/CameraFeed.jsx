import { useEffect, useState } from 'react';
import HudCard from './HudCard.jsx';

export default function CameraFeed({ videoRef, canvasRef, handCount, onCameraError }) {
  const [cameraState, setCameraState] = useState('starting'); // starting | active | error

  useEffect(() => {
    let stream = null;
    let cancelled = false;
    (async () => {
      try {
        const media = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720, facingMode: 'user' },
          audio: false,
        });
        if (cancelled) return;
        stream = media;
        if (videoRef.current) {
          videoRef.current.srcObject = media;
          await videoRef.current.play();
        }
        setCameraState('active');
      } catch (err) {
        if (cancelled) return;
        setCameraState('error');
        onCameraError?.(err?.message || String(err));
      }
    })();
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((t) => t.stop());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <HudCard
      title="Live Webcam Feed"
      right={
        <span className={`chip ${cameraState === 'active' ? 'good' : 'warning'}`}>
          <span className="dot" />
          {cameraState === 'active'
            ? `hand${handCount === 1 ? '' : 's'}: ${handCount}`
            : cameraState}
        </span>
      }
      footer="MediaPipe HandLandmarker overlay drawn in the browser · features stream to the edge model"
    >
      <div className="camera-stage">
        <video ref={videoRef} playsInline muted className="camera-video" />
        <canvas ref={canvasRef} className="camera-canvas" />
        {cameraState !== 'active' && (
          <div className="camera-overlay">
            {cameraState === 'error'
              ? 'Camera unavailable - allow camera permission and reload.'
              : 'Starting camera…'}
          </div>
        )}
      </div>
    </HudCard>
  );
}
