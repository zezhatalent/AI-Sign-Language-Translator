"""
sign_detector.py

MediaPipe Hands based landmark extraction module.

Extracts 21 3D hand landmarks from a video frame and normalizes them into a
translation/scale invariant 63-dimensional feature vector that is fed to the
LSTM gesture classifier. Also draws the skeleton overlay for visualisation.

Landmark convention (MediaPipe Hands):
    - 21 landmarks per hand, each with normalized (x, y, z) coordinates
      in the range [0, 1] (x, y relative to frame, z relative to wrist depth).
    - Feature vector = flatten(21 x 3) = 63 values, normalized relative to the
      wrist (landmark 0) and scaled by the hand span (distance 0 -> 9).
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("sign_detector")

# MediaPipe HandModelConstants
NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
FEATURE_DIM = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63
WRIST = 0
MIDDLE_MCP = 9  # used as the scale reference point


def normalize_landmarks(landmarks: np.ndarray) -> Optional[np.ndarray]:
    """
    Normalize a raw 21x3 landmark array so the model is invariant to
    hand position in the frame and to hand size / distance from camera.

    Steps:
        1. Subtract the wrist (landmark 0) position -> translation invariant.
        2. Divide by the wrist-to-middle-MCP distance -> scale invariant.
        3. Flatten to (63,).

    Returns None when the landmarks are invalid or the scale is degenerate
    (zero-sized hand), so the caller can simply skip the frame.
    """
    lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, COORDS_PER_LANDMARK)
    if lm.shape[0] != NUM_LANDMARKS:
        return None

    wrist = lm[WRIST]
    # Translation invariance
    relative = lm - wrist
    # Scale reference: distance between wrist and middle-finger MCP
    span = np.linalg.norm(relative[MIDDLE_MCP])
    if span < 1e-6:
        return None

    normalized = (relative / span).astype(np.float32)
    return normalized.flatten()


class SignDetector:
    """
    Thin wrapper around MediaPipe Hands.

    The detector is lazy: MediaPipe is only imported / instantiated on the
    first call to ``ensure_initialized()`` so that the server can boot even on
    machines without the heavy dependencies installed.
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self._hands = None
        self._mp_drawing = None
        self._mp_styles = None
        self._mp_hands_module = None
        self.available = False
        self.last_inference_ms: float = 0.0
        self._last_annotate_time: float = 0.0

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def ensure_initialized(self) -> None:
        """Import MediaPipe and create the Hands pipeline (once)."""
        if self._hands is not None:
            return
        try:
            import mediapipe as mp  # type: ignore

            self._mp_hands_module = mp
            self._mp_drawing = mp.solutions.drawing_utils
            self._mp_styles = mp.solutions.drawing_styles
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_num_hands,
                model_complexity=1,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self.available = True
            logger.info("MediaPipe Hands pipeline initialized.")
        except Exception as exc:  # pragma: no cover - env dependent
            logger.error("MediaPipe could not be initialized: %s", exc)
            self.available = False
            self._hands = None

    def close(self) -> None:
        if self._hands is not None:
            try:
                self._hands.close()
            except Exception:  # pragma: no cover
                pass
            self._hands = None
            self.available = False

    # ------------------------------------------------------------------ #
    # Core extraction
    # ------------------------------------------------------------------ #
    def extract_landmarks(
        self, frame: np.ndarray
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
        """
        Run MediaPipe Hands on one BGR frame.

        Returns a tuple ``(raw_landmarks, normalized_features, handedness)``:
            raw_landmarks       : list of (21, 3) float arrays, one per hand
            normalized_features : list of (63,) float arrays, one per hand
            handedness          : list of int (0 = Right, 1 = Left) labels
        """
        self.ensure_initialized()
        if not self.available:
            return [], [], []

        if frame is None:
            return [], [], []

        start = time.perf_counter()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        try:
            results = self._hands.process(rgb)
        finally:
            rgb.flags.writeable = True

        raw: List[np.ndarray] = []
        normalized: List[np.ndarray] = []
        handedness: List[int] = []

        if results and results.multi_hand_landmarks:
            for hand_lms, handed in zip(
                results.multi_hand_landmarks, results.multi_handedness or []
            ):
                pts = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
                    dtype=np.float32,
                )
                feat = normalize_landmarks(pts)
                if feat is None:
                    continue
                raw.append(pts)
                normalized.append(feat)
                label = 0
                if handed and handed.classification:
                    label = 1 if handed.classification[0].label.lower() == "left" else 0
                handedness.append(label)

        self.last_inference_ms = (time.perf_counter() - start) * 1000.0
        return raw, normalized, handedness

    # ------------------------------------------------------------------ #
    # Drawing / visualisation
    # ------------------------------------------------------------------ #
    def annotate_frame(
        self, frame: np.ndarray, raw_landmarks: List[np.ndarray]
    ) -> np.ndarray:
        """Draw the hand skeleton and landmark dots onto a copy of the frame."""
        self.ensure_initialized()
        annotated = frame.copy()
        if not self.available or not raw_landmarks:
            return annotated
        try:
            for pts in raw_landmarks:
                landmark_list = _as_mediapipe_landmarks(pts)
                self._mp_drawing.draw_landmarks(
                    annotated,
                    landmark_list,
                    self._mp_hands_module.solutions.hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )
        except Exception as exc:  # pragma: no cover - drawing must never crash
            logger.debug("Landmark drawing failed: %s", exc)
        return annotated

    # ------------------------------------------------------------------ #
    # Video utilities
    # ------------------------------------------------------------------ #
    @staticmethod
    def open_camera(camera_index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
        """Open a webcam capture with a sensible resolution."""
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap


def _as_mediapipe_landmarks(pts: np.ndarray):
    """Build a MediaPipe NormalizedLandmarkList from a (21, 3) array."""
    from mediapipe.framework.formats import landmark_pb2  # type: ignore

    lm_list = landmark_pb2.NormalizedLandmarkList()
    for x, y, z in np.asarray(pts, dtype=np.float32):
        lm_list.landmark.add(x=float(x), y=float(y), z=float(z))
    return lm_list
