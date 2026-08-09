import { useEffect, useRef, useState } from 'react';
import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils,
} from '@mediapipe/tasks-vision';
import { normalizeLandmarks } from '../utils/landmarks';

// The browser hand-landmarker task file: try the locally downloaded copy
// first, fall back to the Google-hosted CDN.
const MODEL_URLS = [
  '/models/hand_landmarker.task',
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
];

const WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';

const OVERLAY_STYLE = {
  connectors: { color: '#3987e5', lineWidth: 2 },
  landmarks: { color: '#9ec5f4', fillColor: '#184f95', lineWidth: 1, radius: 3 },
};

async function createLandmarker(fileset) {
  let lastError = null;
  for (const url of MODEL_URLS) {
    try {
      return await HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: url, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError || new Error('Could not load hand landmarker model');
}

/**
 * Drives MediaPipe HandLandmarker over a <video> element and draws the
 * skeleton onto a <canvas> overlay. Calls `onFrame(feature | null)` with the
 * 63-dim normalized feature vector of the primary hand (or null) on every
 * processed video frame.
 */
export function useHandTracker({ videoRef, canvasRef, onFrame, enabled = true }) {
  const landmarkerRef = useRef(null);
  const drawingUtilsRef = useRef(null);
  const rafRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);
  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;

  const [status, setStatus] = useState('loading'); // loading | ready | error
  const [error, setError] = useState(null);
  const [handCount, setHandCount] = useState(0);
  const [fps, setFps] = useState(0);

  // FPS bookkeeping
  const fpsRef = useRef({ frames: 0, t0: performance.now() });

  // ---- init ------------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    let landmarker = null;

    (async () => {
      try {
        const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
        landmarker = await createLandmarker(fileset);
        if (cancelled) return;
        landmarkerRef.current = landmarker;
        setStatus('ready');
        startLoop();
      } catch (err) {
        if (cancelled) return;
        setError(err?.message || String(err));
        setStatus('error');
      }
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
      try {
        landmarker?.close();
      } catch {
        /* noop */
      }
      landmarkerRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---- main loop -------------------------------------------------------
  function startLoop() {
    const loop = (now) => {
      rafRef.current = requestAnimationFrame(loop);
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || video.readyState < 2) return;

      if (video.currentTime === lastVideoTimeRef.current) return;
      lastVideoTimeRef.current = video.currentTime;

      const lm = landmarkerRef.current;
      if (!lm) return;

      try {
        const results = lm.detectForVideo(video, now);
        drawOverlay(canvas, results.landmarks || []);

        setHandCount((prev) => {
          const n = results.landmarks?.length ?? 0;
          return n === prev ? prev : n;
        });

        updateFps(now);

        if (enabled) {
          const landmarks = results.landmarks && results.landmarks[0];
          const feature = landmarks ? normalizeLandmarks(landmarks) : null;
          onFrameRef.current?.(feature);
        }
      } catch {
        /* per-frame detection failures are ignored */
      }
    };
    rafRef.current = requestAnimationFrame(loop);
  }

  function drawOverlay(canvas, landmarkSets) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    canvas.width = videoRef.current?.videoWidth || canvas.width;
    canvas.height = videoRef.current?.videoHeight || canvas.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!landmarkSets.length) return;

    if (!drawingUtilsRef.current) {
      drawingUtilsRef.current = new DrawingUtils(ctx);
    }
    const du = drawingUtilsRef.current;
    for (const landmarks of landmarkSets) {
      du.drawConnectors(
        landmarks,
        HandLandmarker.HAND_CONNECTIONS,
        OVERLAY_STYLE.connectors,
      );
      du.drawLandmarks(landmarks, OVERLAY_STYLE.landmarks);
    }
  }

  function updateFps(now) {
    const st = fpsRef.current;
    st.frames += 1;
    if (now - st.t0 >= 500) {
      const dt = (now - st.t0) / 1000;
      setFps(Math.round(st.frames / dt));
      st.frames = 0;
      st.t0 = now;
    }
  }

  return { status, error, handCount, fps };
}
