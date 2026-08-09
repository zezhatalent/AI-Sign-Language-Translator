"""
collect_data.py - Module 1: gesture landmark data collection.

Records hand-landmark sequences from your webcam for the vocabulary in
``vocabulary.json`` and stores them as ``.npy`` files under ``data/gestures/``.

Each saved sample is a ``(sequence_length, 63)`` float array: 30 frames of 63
wrist-normalized features (21 MediaPipe landmarks x 3 coordinates).

Usage
-----
    python server/scripts/collect_data.py                  # all gestures
    python server/scripts/collect_data.py --gesture hello  # one gesture
    python server/scripts/collect_data.py --sequences 50   # 50 samples each
    python server/scripts/collect_data.py --synthetic      # no webcam required

Controls (webcam window)
------------------------
    S  start recording the current gesture
    R  restart / discard the in-progress recording
    N  skip to the next gesture
    Q  quit

The script waits for a clean single-hand capture. If the hand disappears
mid-recording the sequence is discarded and recording restarts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

# Allow `from server.app...` imports when running from the project root.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server.app.sign_detector import SignDetector
from server.app.synthetic_data import ensure_synthetic_dataset

DEFAULT_SEQ_LEN = 30
LOST_FRAME_LIMIT = 12  # consecutive no-hand frames before recording aborts


def load_vocabulary(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_labels(data_root: str, gestures: list) -> str:
    """Write a stable gesture->index mapping used by training/inference."""
    labels = {g: i for i, g in enumerate(sorted(gestures))}
    labels_path = os.path.join(data_root, "labels.json")
    with open(labels_path, "w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=2)
    return labels_path


def existing_count(gesture_dir: str) -> int:
    if not os.path.isdir(gesture_dir):
        return 0
    return sum(1 for f in os.listdir(gesture_dir) if f.endswith(".npy"))


def draw_ui(frame, text_lines, progress, hand_count, state, hue_color):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 150), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    y = 28
    for line in text_lines:
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (220, 220, 220), 2, cv2.LINE_AA)
        y += 30
    # progress bar
    bar_w = int((w - 32) * max(0.0, min(1.0, progress)))
    cv2.rectangle(frame, (16, y + 4), (w - 16, y + 20), (70, 70, 70), -1)
    cv2.rectangle(frame, (16, y + 4), (16 + bar_w, y + 20), (0, 200, 120), -1)
    cv2.putText(frame, state, (16, y + 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, hue_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"hands: {hand_count}", (w - 180, y + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 200, 255), 2, cv2.LINE_AA)
    return frame


def collect_webcam(
    gestures: list,
    data_root: str,
    sequences: int,
    seq_len: int,
    camera: int,
    preview: bool,
) -> dict:
    """Interactive webcam collection loop. Returns per-gesture counts."""
    detector = SignDetector()
    detector.ensure_initialized()
    if not detector.available:
        print("FATAL: MediaPipe Hands unavailable. Install `mediapipe` "
              "(see README).")
        sys.exit(1)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"FATAL: could not open webcam index {camera}.")
        sys.exit(1)

    counts: dict = {}
    for gesture in gestures:
        gesture_dir = os.path.join(data_root, gesture)
        os.makedirs(gesture_dir, exist_ok=True)
        saved = existing_count(gesture_dir)
        target = saved + sequences
        print(f"\n=== Gesture: '{gesture}' -> {saved} saved, target {target} ===")
        print("Press S to record, R to restart, N to skip, Q to quit.")

        buffer: list = []
        lost_counter = 0
        state = "idle"
        next_index = saved

        while saved < target:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.03)
                continue

            raw_lms, feats, _ = detector.extract_landmarks(frame)
            hand_count = len(feats)

            if state == "recording":
                if feats:
                    lost_counter = 0
                    buffer.append(feats[0])
                    if len(buffer) >= seq_len:
                        np.save(os.path.join(gesture_dir, f"{next_index:04d}.npy"),
                                np.array(buffer, dtype=np.float32))
                        saved += 1
                        next_index += 1
                        buffer = []
                        state = "idle"
                        print(f"  saved #{saved:03d}/{target} "
                              f"({'done' if saved >= target else 'press S to record next'})")
                        if preview:
                            time.sleep(0.6)  # brief pause to reset the hand
                else:
                    lost_counter += 1
                    if lost_counter > LOST_FRAME_LIMIT:
                        buffer = []
                        state = "idle"
                        print("  hand lost - recording discarded, press S to retry")

            progress = len(buffer) / seq_len if state == "recording" else 0.0
            if preview:
                annotated = detector.annotate_frame(frame, raw_lms)
                text = [
                    f"Gesture: {gesture}   ({saved}/{target} saved)",
                    f"Camera {camera} | seq_len {seq_len} | samples saved so far: {saved}",
                ]
                color = (0, 200, 120) if state == "recording" else (200, 200, 200)
                disp = draw_ui(annotated, text, progress, hand_count,
                               f"RECORDING" if state == "recording" else "IDLE - press S",
                               color)
                cv2.imshow("Sign data collection", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    write_labels(data_root, gestures)
                    return counts
                elif key == ord("n"):
                    buffer = []
                    state = "idle"
                    print(f"  skipped '{gesture}' at {saved} saved.")
                    break
                elif key == ord("r"):
                    buffer = []
                    state = "idle"
                    print("  recording discarded.")
                elif key == ord("s") and state == "idle":
                    buffer = []
                    state = "recording"
                    print("  recording... (hold the gesture steady)")
        counts[gesture] = saved

    cap.release()
    cv2.destroyAllWindows()
    return counts


def collect_synthetic(gestures: list, data_root: str, sequences: int,
                      seq_len: int) -> dict:
    print(f"Generating {sequences} synthetic samples per gesture "
          f"(no webcam needed)...")
    counts = ensure_synthetic_dataset(
        gestures, data_root,
        samples_per_gesture=sequences,
        sequence_length=seq_len,
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--gesture", help="collect only this gesture")
    parser.add_argument("--sequences", type=int, default=40,
                        help="samples per gesture (default 40)")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN,
                        help="frames per sequence (default 30)")
    parser.add_argument("--camera", type=int, default=0,
                        help="webcam index (default 0)")
    parser.add_argument("--no-preview", action="store_true",
                        help="disable the preview window (faster)")
    parser.add_argument("--synthetic", action="store_true",
                        help="generate synthetic data instead of using a webcam")
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "gestures"))
    parser.add_argument("--vocab", default=os.path.join(ROOT, "vocabulary.json"))
    args = parser.parse_args()

    vocabulary = load_vocabulary(args.vocab)
    gestures = list(vocabulary.keys())
    if args.gesture:
        if args.gesture not in vocabulary:
            print(f"Unknown gesture '{args.gesture}'. Available: {gestures}")
            sys.exit(1)
        gestures = [args.gesture]

    os.makedirs(args.data_dir, exist_ok=True)
    labels_path = write_labels(args.data_dir, gestures)
    print(f"labels -> {labels_path}")

    if args.synthetic:
        counts = collect_synthetic(gestures, args.data_dir, args.sequences,
                                   args.seq_len)
    else:
        counts = collect_webcam(gestures, args.data_dir, args.sequences,
                                args.seq_len, args.camera, not args.no_preview)

    print("\n=== Collection summary ===")
    for g, c in counts.items():
        print(f"  {g:12s}: {c} sequences")
    total = sum(counts.values())
    print(f"Total sequences: {total}")
    print(f"Data directory:  {args.data_dir}")
    print("Next: `python server/scripts/train_model.py`")


if __name__ == "__main__":
    main()
