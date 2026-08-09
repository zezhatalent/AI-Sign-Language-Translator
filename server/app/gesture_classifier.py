"""
gesture_classifier.py

Real-time inference for the trained gesture model.

Supports two inference backends:
    * Keras  (.keras / .h5)  - development
    * TFLite (.tflite)       - edge deployment (preferred, mimics the wearable)

The classifier maintains a sliding window of normalized landmark features and
applies a lightweight temporal smoothing stage (majority vote over the last N
predictions above a confidence threshold) to suppress flicker between
consecutive gestures.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import models as model_defs
from .sign_detector import FEATURE_DIM

logger = logging.getLogger("gesture_classifier")


class GestureClassifier:
    """
    End-to-end gesture classifier with a frame buffer and prediction smoothing.

    Typical usage::

        clf = GestureClassifier(model_dir="models")
        for frame in webcam_frames:
            raw, feats, _ = detector.extract_landmarks(frame)
            if feats:
                result = clf.add_and_predict(feats[0])   # one hand per frame
                if result:
                    label, confidence, latency_ms = result
    """

    def __init__(
        self,
        model_dir: str = "models",
        sequence_length: int = model_defs.DEFAULT_SEQUENCE_LENGTH,
        smooth_window: int = 15,
        min_confidence: float = 0.60,
        min_votes: int = 9,
        backend: str = "auto",  # "auto" | "tflite" | "keras"
    ) -> None:
        self.model_dir = model_dir
        self.sequence_length = sequence_length
        self.smooth_window = smooth_window
        self.min_confidence = min_confidence
        self.min_votes = min_votes

        self._labels: List[str] = []
        self._labels_map: Dict[str, int] = {}
        self._interpreter = None
        self._keras_model = None
        self._input_details = None
        self._output_details = None
        self.backend: str = "none"
        self.loaded = False
        self.accuracy_report: Optional[dict] = None

        self._buffer: deque = deque(maxlen=sequence_length)
        self._history: deque = deque(maxlen=smooth_window)

        self._load_model(backend)

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _load_model(self, backend: str) -> None:
        labels_path = os.path.join(self.model_dir, "gesture_labels.json")
        if not os.path.exists(labels_path):
            logger.warning("No labels file found at %s", labels_path)
        else:
            with open(labels_path, "r", encoding="utf-8") as fh:
                self._labels_map = json.load(fh)
            # keep insertion order, sorted by class index when stored as ints
            items = sorted(
                self._labels_map.items(), key=lambda kv: int(kv[1])
                if str(kv[1]).isdigit() else 0
            )
            self._labels = [k for k, _ in items]
            logger.info("Loaded %d class labels: %s", len(self._labels), self._labels)

        tflite_path = os.path.join(self.model_dir, "gesture_model.tflite")
        keras_path = os.path.join(self.model_dir, "gesture_model.keras")
        alt_keras_path = os.path.join(self.model_dir, "gesture_model.h5")

        if backend in ("auto", "tflite") and os.path.exists(tflite_path):
            try:
                self._load_tflite(tflite_path)
                return
            except Exception as exc:  # pragma: no cover - env dependent
                logger.warning("TFLite load failed (%s); falling back to Keras.", exc)

        if backend in ("auto", "keras"):
            for p in (keras_path, alt_keras_path):
                if os.path.exists(p):
                    self._keras_model = model_defs.load_keras_model(p, compile=False)
                    if self._keras_model is not None:
                        self.backend = "keras"
                        self.loaded = True
                        logger.info("Keras model loaded from %s", p)
                        return

        self.loaded = False
        logger.error(
            "No gesture model found in %s. Run `python server/scripts/train_model.py`.",
            self.model_dir,
        )

    def _load_tflite(self, path: str) -> None:
        import tensorflow as tf  # type: ignore

        self._interpreter = tf.lite.Interpreter(model_path=str(path))
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()[0]
        self._output_details = self._interpreter.get_output_details()[0]
        self.backend = "tflite"
        self.loaded = True
        logger.info("TFLite interpreter loaded from %s", path)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self._buffer.clear()
        self._history.clear()

    def add_frame(self, feature: np.ndarray) -> None:
        """Append one (63,) feature vector to the sliding window."""
        f = np.asarray(feature, dtype=np.float32).reshape(-1)
        if f.shape[0] != FEATURE_DIM:
            raise ValueError(
                f"Expected feature dim {FEATURE_DIM}, got {f.shape[0]}"
            )
        self._buffer.append(f)

    def predict(self, feature: Optional[np.ndarray] = None) -> Tuple[Optional[str], float, float]:
        """
        Run inference on the current window.

        When ``feature`` is given it is appended first (convenience for the
        server handlers). Returns ``(label, confidence, latency_ms)``, or
        ``(None, 0.0, latency_ms)`` when the window is not yet full / no model.
        """
        if feature is not None:
            self.add_frame(feature)

        start = time.perf_counter()
        if not self.loaded or len(self._buffer) < self.sequence_length:
            return None, 0.0, 0.0

        window = np.array(self._buffer, dtype=np.float32)[np.newaxis, :, :]

        if self.backend == "tflite":
            self._interpreter.set_tensor(self._input_details["index"], window)
            self._interpreter.invoke()
            probs = self._interpreter.get_tensor(self._output_details["index"])[0]
        else:
            probs = self._keras_model.predict(window, verbose=0)[0]

        latency_ms = (time.perf_counter() - start) * 1000.0
        return self._post_process(probs, latency_ms)

    def add_and_predict(self, feature: np.ndarray) -> Tuple[Optional[str], float, float]:
        return self.predict(feature)

    # ------------------------------------------------------------------ #
    # Smoothing
    # ------------------------------------------------------------------ #
    def _post_process(self, probs: np.ndarray, latency_ms: float) -> Tuple[Optional[str], float, float]:
        probs = np.asarray(probs, dtype=np.float32).ravel()
        if self._labels:
            idx = int(np.argmax(probs))
            label = self._labels[idx] if idx < len(self._labels) else None
            confidence = float(probs[idx])
        else:
            label, confidence = None, 0.0

        self._history.append((label, confidence))
        smoothed = self._smooth()
        return smoothed, confidence, latency_ms

    def _smooth(self) -> Optional[str]:
        """Majority vote over recent predictions, requiring a clear winner."""
        if len(self._history) < min(self.min_votes, self.smooth_window):
            return None
        votes: Dict[str, int] = {}
        for label, _ in self._history:
            if label:
                votes[label] = votes.get(label, 0) + 1
        if not votes:
            return None
        best_label, best_count = max(votes.items(), key=lambda kv: kv[1])
        # Winner must be a strict majority of the voted frames and we must
        # have seen a high-confidence frame for it in the window.
        if best_count < self.min_votes:
            return None
        best_conf = max(
            (conf for lbl, conf in self._history if lbl == best_label),
            default=0.0,
        )
        if best_conf < self.min_confidence:
            return None
        return best_label

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def labels(self) -> List[str]:
        """Return the ordered class label names."""
        return list(self._labels)

    def window_fill(self) -> float:
        return len(self._buffer) / self.sequence_length

    def summary(self) -> dict:
        return {
            "loaded": self.loaded,
            "backend": self.backend,
            "num_classes": len(self._labels),
            "labels": self._labels,
            "sequence_length": self.sequence_length,
            "model_dir": self.model_dir,
        }


def score_model(
    classifier: "GestureClassifier", X: np.ndarray, y: np.ndarray
) -> dict:
    """Evaluate the trained model on a dataset; returns a metrics dict."""
    y_true = list(y)
    y_pred: List[str] = []
    probs_ok: List[float] = []
    for sample in X:
        classifier.reset()
        for frame in sample:
            classifier.add_frame(frame)
        label, conf, _ = classifier.predict()
        y_pred.append(label if label else "none")
        probs_ok.append(conf)

    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    accuracy = correct / len(y_true) if y_true else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "samples": len(y_true),
        "correct": correct,
        "predictions": y_pred,
    }
