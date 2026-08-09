"""
main.py

FastAPI backend for the Edge-AI Sign Language Translator.

Endpoints
---------
GET  /                  service info
GET  /api/health        runtime status (model, mediapipe, tts, latency)
GET  /api/vocabulary    sign -> phrase mapping
GET  /api/model         model summary
POST /api/detect        classify a sequence (or a single frame) of landmarks
POST /api/frame         classify a raw webcam frame (server-side MediaPipe)
POST /api/speak         speak a phrase via TTS
POST /api/reset         clear the classification buffer
POST /api/benchmark     run an end-to-end latency benchmark
WS   /ws/detect         streaming landmark classification

Run with:  uvicorn server.app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import models as model_defs
from .gesture_classifier import GestureClassifier
from .sign_detector import FEATURE_DIM, SignDetector
from .tts_engine import TTSEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("server")

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
SERVER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # server/
ROOT_DIR = os.path.dirname(SERVER_DIR)                                     # project root
MODEL_DIR = os.path.join(ROOT_DIR, "models")
VOCAB_PATH = os.path.join(ROOT_DIR, "vocabulary.json")
FRONTEND_DIST = os.path.join(ROOT_DIR, "frontend", "dist")

DEFAULT_SEQUENCE_LENGTH = int(os.environ.get("SEQ_LEN", model_defs.DEFAULT_SEQUENCE_LENGTH))
CLASSIFY_EVERY_N_FRAMES = 1  # predict on every buffered frame in real-time mode


# --------------------------------------------------------------------------- #
# Runtime singletons
# --------------------------------------------------------------------------- #
class Runtime:
    """Holds the shared detector / classifier / TTS instances."""

    def __init__(self) -> None:
        self.detector = SignDetector()
        self.classifier = GestureClassifier(model_dir=MODEL_DIR,
                                            sequence_length=DEFAULT_SEQUENCE_LENGTH)
        self.tts = TTSEngine(engine=os.environ.get("TTS_ENGINE", "auto"))
        self.vocabulary: dict = {}
        self.last_detection: Optional[dict] = None
        self.detection_log: List[dict] = []
        self.latency_history: List[float] = []

    def load_vocabulary(self) -> None:
        try:
            with open(VOCAB_PATH, "r", encoding="utf-8") as fh:
                self.vocabulary = json.load(fh)
            logger.info("Loaded %d vocabulary entries.", len(self.vocabulary))
        except FileNotFoundError:
            logger.error("vocabulary.json missing at %s", VOCAB_PATH)
            self.vocabulary = {}


RUNTIME = Runtime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    RUNTIME.load_vocabulary()
    RUNTIME.detector.ensure_initialized()
    logger.info("Backend ready. Model loaded=%s backend=%s",
                RUNTIME.classifier.loaded, RUNTIME.classifier.backend)
    yield
    RUNTIME.detector.close()
    RUNTIME.tts.shutdown()


app = FastAPI(
    title="Edge-AI Sign Language Translator",
    description="Real-time sign language gesture recognition -> speech.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Optional: serve the built React app from frontend/dist when present.
if os.path.isdir(FRONTEND_DIST):
    app.mount("/app", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    logger.info("Serving built frontend from %s", FRONTEND_DIST)


# --------------------------------------------------------------------------- #
# Pydantic schemas
# --------------------------------------------------------------------------- #
class DetectRequest(BaseModel):
    sequence: Optional[List[List[float]]] = None   # full (seq_len, 63) window
    frame: Optional[List[float]] = None            # single (63,) feature
    frames: Optional[List[List[float]]] = None     # raw (n, 63) to buffer


class FrameRequest(BaseModel):
    image_b64: str = Field(..., description="Base64 JPEG/PNG image")


class SpeakRequest(BaseModel):
    text: str = ""
    phrase: Optional[str] = None


class BenchmarkRequest(BaseModel):
    samples: int = 20
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _log_detection(gesture: Optional[str], confidence: float, latency_ms: float) -> None:
    entry = {
        "gesture": gesture,
        "confidence": round(confidence, 4),
        "latency_ms": round(latency_ms, 2),
        "timestamp": time.time(),
    }
    RUNTIME.last_detection = entry
    RUNTIME.detection_log.append(entry)
    RUNTIME.detection_log = RUNTIME.detection_log[-100:]
    RUNTIME.latency_history.append(latency_ms)
    RUNTIME.latency_history = RUNTIME.latency_history[-200:]


def _validate_feature(feature: List[float]) -> bool:
    return (
        len(feature) == FEATURE_DIM
        and all(isinstance(v, (int, float)) for v in feature)
    )


def _phrase_for(gesture: Optional[str]) -> str:
    if not gesture:
        return ""
    entry = RUNTIME.vocabulary.get(gesture)
    return entry.get("phrase", gesture.replace("_", " ").title()) if entry else gesture


# --------------------------------------------------------------------------- #
# Basic endpoints
# --------------------------------------------------------------------------- #
@app.get("/")
def index() -> dict:
    return {
        "service": "Edge-AI Sign Language Translator",
        "docs": "/docs",
        "api": {
            "health": "/api/health",
            "vocabulary": "/api/vocabulary",
            "detect": "/api/detect",
            "frame": "/api/frame",
            "speak": "/api/speak",
            "benchmark": "/api/benchmark",
            "websocket": "/ws/detect",
        },
    }


@app.get("/api/health")
def health() -> dict:
    classifier = RUNTIME.classifier
    latencies = RUNTIME.latency_history[-50:]
    return {
        "status": "ok" if classifier.loaded else "model_missing",
        "model_loaded": classifier.loaded,
        "model_backend": classifier.backend,
        "num_classes": len(classifier.labels()) if hasattr(classifier, "labels") else 0,
        "sequence_length": classifier.sequence_length,
        "mediapipe": RUNTIME.detector.available,
        "tts_backend": RUNTIME.tts.backend,
        "vocabulary_size": len(RUNTIME.vocabulary),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "detections_count": len(RUNTIME.detection_log),
    }


@app.get("/api/vocabulary")
def vocabulary() -> dict:
    return {"vocabulary": RUNTIME.vocabulary}


@app.get("/api/model")
def model_summary() -> dict:
    clf = RUNTIME.classifier
    labels = [f"{i}: {lbl}" for i, lbl in enumerate(clf.labels())]
    return {
        "loaded": clf.loaded,
        "backend": clf.backend,
        "sequence_length": clf.sequence_length,
        "feature_dim": FEATURE_DIM,
        "num_classes": len(clf.labels()),
        "labels": labels,
        "model_dir": MODEL_DIR,
    }


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
@app.post("/api/detect")
def detect(req: DetectRequest) -> dict:
    """
    Classify a sequence of 63-dim landmark features.

    Accepted bodies:
      * ``{"sequence": [[...63 floats], ... x seq_len]}``  - full window
      * ``{"frame": [ ...63 floats ]}``                    - single frame, buffered
      * ``{"frames": [[...], [...]]}``                     - append many frames
    """
    clf = RUNTIME.classifier
    if not clf.loaded:
        return {"error": "Model not trained. Run `python server/scripts/train_model.py`."}

    if req.sequence is not None:
        if len(req.sequence) != clf.sequence_length:
            return {"error": f"sequence must have {clf.sequence_length} frames, got {len(req.sequence)}"}
        for feat in req.sequence:
            if not _validate_feature(feat):
                return {"error": f"each frame must have exactly {FEATURE_DIM} features"}
        clf.reset()
        for feat in req.sequence:
            clf.add_frame(feat)
        gesture, confidence, latency_ms = clf.predict()
    elif req.frames is not None:
        for feat in req.frames:
            if not _validate_feature(feat):
                return {"error": f"each frame must have exactly {FEATURE_DIM} features"}
            clf.add_frame(feat)
        gesture, confidence, latency_ms = clf.predict()
    elif req.frame is not None:
        if not _validate_feature(req.frame):
            return {"error": f"frame must have exactly {FEATURE_DIM} features"}
        gesture, confidence, latency_ms = clf.add_and_predict(req.frame)
    else:
        return {"error": "Provide 'sequence', 'frames', or 'frame'."}

    _log_detection(gesture, confidence, latency_ms)
    return {
        "gesture": gesture,
        "phrase": _phrase_for(gesture),
        "confidence": round(confidence, 4),
        "latency_ms": round(latency_ms, 2),
        "backend": clf.backend,
        "window_fill": round(clf.window_fill(), 2),
        "detections": len(RUNTIME.detection_log),
    }


@app.post("/api/frame")
async def classify_frame(req: FrameRequest) -> dict:
    """Decode a base64 image, extract landmarks with MediaPipe, classify."""
    clf = RUNTIME.classifier
    if not clf.loaded:
        return {"error": "Model not trained. Run `python server/scripts/train_model.py`."}

    try:
        import cv2  # type: ignore

        raw = base64.b64decode(req.image_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "Could not decode image."}
    except Exception as exc:  # pragma: no cover
        return {"error": f"Image decode failed: {exc}"}

    t0 = time.perf_counter()
    raw_lms, feats, handedness = RUNTIME.detector.extract_landmarks(frame)
    detect_ms = RUNTIME.detector.last_inference_ms
    gesture = confidence = None
    if feats:
        gesture, confidence, infer_ms = clf.add_and_predict(feats[0])
    else:
        infer_ms = 0.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    _log_detection(gesture, confidence or 0.0, total_ms)
    return {
        "hands_detected": len(feats),
        "gesture": gesture,
        "phrase": _phrase_for(gesture),
        "confidence": round(confidence or 0.0, 4),
        "mediapipe_ms": round(detect_ms, 2),
        "inference_ms": round(infer_ms, 2),
        "total_ms": round(total_ms, 2),
        "window_fill": round(clf.window_fill(), 2),
    }


# --------------------------------------------------------------------------- #
# TTS
# --------------------------------------------------------------------------- #
@app.post("/api/speak")
def speak(req: SpeakRequest) -> dict:
    text = (req.text or req.phrase or "").strip()
    if not text:
        return {"ok": False, "error": "Empty text."}
    result = RUNTIME.tts.speak(text)
    return result


# --------------------------------------------------------------------------- #
# Control
# --------------------------------------------------------------------------- #
@app.post("/api/reset")
def reset() -> dict:
    RUNTIME.classifier.reset()
    return {"ok": True, "window_fill": 0.0}


@app.post("/api/benchmark")
def benchmark(req: BenchmarkRequest) -> dict:
    """
    End-to-end latency benchmark. Runs the classifier over synthetic landmark
    sequences and reports mean / p95 / p99 inference latency and throughput.
    """
    clf = RUNTIME.classifier
    if not clf.loaded:
        return {"error": "Model not trained. Run `python server/scripts/train_model.py`."}

    n = max(1, min(req.samples, 200))
    seq_len = req.sequence_length
    # Synthetic frames: random features are fine for latency (shape is fixed).
    latencies = []
    fps_list = []
    for _ in range(n):
        clf.reset()
        t0 = time.perf_counter()
        for _ in range(seq_len):
            feat = np.random.randn(FEATURE_DIM).astype(np.float32)
            clf.add_frame(feat)
        clf.predict()
        total = (time.perf_counter() - t0) * 1000.0
        latencies.append(total)
        fps_list.append(1000.0 / total if total > 0 else 0.0)

    lat = np.array(latencies)
    return {
        "samples": n,
        "sequence_length": seq_len,
        "mean_total_ms": round(float(lat.mean()), 2),
        "median_ms": round(float(np.median(lat)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "p99_ms": round(float(np.percentile(lat, 99)), 2),
        "mean_fps": round(float(np.mean(fps_list)), 2),
        "backend": clf.backend,
    }


# --------------------------------------------------------------------------- #
# WebSocket streaming
# --------------------------------------------------------------------------- #
@app.websocket("/ws/detect")
async def ws_detect(ws: WebSocket) -> None:
    await ws.accept()
    clf = RUNTIME.classifier
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "reset":
                clf.reset()
                await ws.send_json({"type": "reset", "ok": True})
                continue

            feature = msg.get("feature")
            if feature and _validate_feature(feature):
                gesture, confidence, latency_ms = clf.add_and_predict(feature)
                _log_detection(gesture, confidence, latency_ms)
                await ws.send_json({
                    "type": "detection",
                    "gesture": gesture,
                    "phrase": _phrase_for(gesture),
                    "confidence": round(confidence, 4),
                    "latency_ms": round(latency_ms, 2),
                    "window_fill": round(clf.window_fill(), 2),
                    "seq": msg.get("seq"),
                })
            else:
                await ws.send_json({
                    "type": "error",
                    "error": "invalid feature",
                    "seq": msg.get("seq"),
                })
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as exc:  # pragma: no cover
        logger.warning("WebSocket error: %s", exc)
    finally:
        try:
            await ws.close()
        except Exception:  # pragma: no cover
            pass


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #
def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server.app.main:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
