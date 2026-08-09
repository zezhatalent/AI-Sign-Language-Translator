"""
synthetic_data.py

Synthetic gesture sequence generator.

Real sign-language data requires a webcam and a human performer. To let students
test the *entire* pipeline (collect -> train -> convert -> serve -> dashboard)
without hardware, this module produces plausible-looking landmark sequences.

Each gesture gets a deterministic, gesture-specific random base pose plus a
temporal motion pattern (finger-tip dominant, sinusoidal) with noise. The
output is processed with the same wrist-normalization used by the real
pipeline, so synthetic and real data are interchangeable for training.

NOTE: Synthetic data is for pipeline smoke-testing only. Real-world accuracy
requires the data captured with ``collect_data.py``.
"""

from __future__ import annotations

import hashlib
from typing import List

import numpy as np

from .sign_detector import FEATURE_DIM, NUM_LANDMARKS, normalize_landmarks

# Landmark groups (MediaPipe Hands indexing)
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_MID = [3, 7, 11, 15, 19]
FINGER_MCP = [1, 5, 9, 13, 17]
FINGER_IP = [2, 6, 10, 14, 18]


def _rng(seed: str) -> np.random.RandomState:
    digest = hashlib.md5(seed.encode("utf-8")).hexdigest()
    return np.random.RandomState(int(digest[:8], 16))


def _normalize_sequence(arr: np.ndarray) -> np.ndarray:
    """Apply the same wrist/scale normalization the real detector uses."""
    out = np.zeros((arr.shape[0], FEATURE_DIM), dtype=np.float32)
    for i in range(arr.shape[0]):
        n = normalize_landmarks(arr[i])
        if n is not None:
            out[i] = n
    return out


def generate_synthetic_sample(
    gesture: str,
    sequence_length: int = 30,
    seed: int = 0,
) -> np.ndarray:
    """
    Generate one (sequence_length, 63) synthetic landmark sequence for a
    gesture. Passing different ``seed`` values produces different samples.
    """
    rng = _rng(f"{gesture}:{seed}")

    # Base pose: gesture-specific random 63-vector.
    base = rng.normal(0.0, 0.6, size=FEATURE_DIM)

    # Temporal motion direction: tips move more than the palm/wrist, so the
    # sequence looks like an actual hand performing a gesture.
    motion = rng.normal(0.0, 1.0, size=FEATURE_DIM)
    for idx in FINGER_TIPS + FINGER_MID + FINGER_IP:
        motion[idx * 3:(idx + 1) * 3] *= 2.2
        base[idx * 3:(idx + 1) * 3] *= 1.7
    for idx in FINGER_MCP:
        motion[idx * 3:(idx + 1) * 3] *= 0.6

    freq = rng.uniform(0.8, 2.4)
    phase = rng.uniform(0.0, 2 * np.pi)
    amplitude = rng.uniform(0.35, 0.75)

    frames = []
    denom = max(sequence_length - 1, 1)
    for t in range(sequence_length):
        drive = np.sin(2 * np.pi * freq * (t / denom) + phase)
        frame = base + amplitude * drive * motion + rng.normal(0.0, 0.04, FEATURE_DIM)
        frames.append(frame)

    seq = np.stack(frames).reshape(sequence_length, NUM_LANDMARKS, 3)
    return _normalize_sequence(seq)


def ensure_synthetic_dataset(
    gestures: List[str],
    data_root: str,
    samples_per_gesture: int = 40,
    sequence_length: int = 30,
    overwrite: bool = False,
) -> dict:
    """
    Fill ``data_root/<gesture>/*.npy`` with synthetic samples when the folder
    is empty. Returns per-gesture sample counts.
    """
    import os

    counts: dict = {}
    for gesture in gestures:
        out_dir = os.path.join(data_root, gesture)
        os.makedirs(out_dir, exist_ok=True)
        existing = [f for f in os.listdir(out_dir) if f.endswith(".npy")]
        needed = samples_per_gesture - len(existing)
        if needed <= 0 and not overwrite:
            counts[gesture] = len(existing)
            continue
        start = 0 if overwrite else len(existing)
        for i in range(max(needed, 0) if not overwrite else samples_per_gesture):
            sample = generate_synthetic_sample(gesture, sequence_length, seed=start + i)
            np.save(os.path.join(out_dir, f"{start + i:04d}.npy"), sample)
        counts[gesture] = samples_per_gesture if overwrite else len(existing) + needed
    return counts
