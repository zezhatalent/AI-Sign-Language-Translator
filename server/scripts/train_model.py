"""
train_model.py - Module 2: train the gesture classifier (LSTM / 1D-CNN).

Loads collected landmark sequences from ``data/gestures/``, trains a recurrent
or convolutional classifier, saves the Keras model and converts it to a
TensorFlow Lite model for edge deployment.

Outputs (written to ``models/``):
    gesture_model.keras        Keras model
    gesture_model.tflite       TensorFlow Lite model (edge)
    gesture_labels.json        class-index mapping
    training_report.json       metrics + history
    training_history.png       accuracy/loss curves (in docs/figures/)

Usage
-----
    python server/scripts/train_model.py                     # LSTM, defaults
    python server/scripts/train_model.py --epochs 60 --batch-size 32
    python server/scripts/train_model.py --architecture cnn1d
    python server/scripts/train_model.py --synthetic         # no data? demo run
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server.app import models as model_defs
from server.app.synthetic_data import ensure_synthetic_dataset

DEFAULT_EPOCHS = 50
DEFAULT_BATCH = 32


def save_labels(label_names: list, model_dir: str) -> str:
    path = os.path.join(model_dir, "gesture_labels.json")
    mapping = {name: i for i, name in enumerate(label_names)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(mapping, fh, indent=2)
    return path


def plot_history(history: dict, fig_path: str) -> None:
    """Render training curves to a PNG (best-effort, matplotlib optional)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        epochs = range(1, len(history["loss"]) + 1)
        ax1.plot(epochs, history["loss"], label="train loss")
        ax1.plot(epochs, history["val_loss"], label="val loss")
        ax1.set_title("Loss")
        ax1.set_xlabel("epoch")
        ax1.legend()
        ax2.plot(epochs, history["accuracy"], label="train acc")
        ax2.plot(epochs, history["val_accuracy"], label="val acc")
        ax2.set_title("Accuracy")
        ax2.set_xlabel("epoch")
        ax2.legend()
        fig.tight_layout()
        os.makedirs(os.path.dirname(fig_path), exist_ok=True)
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
        print(f"Training curves -> {fig_path}")
    except Exception as exc:
        print(f"Could not plot history ({exc}); skipping figure.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data", "gestures"))
    parser.add_argument("--model-dir", default=os.path.join(ROOT, "models"))
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--seq-len", type=int, default=model_defs.DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--architecture", default="lstm",
                        choices=["lstm", "cnn1d"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true",
                        help="generate synthetic samples before training "
                             "(useful when no webcam data exists)")
    parser.add_argument("--synthetic-samples", type=int, default=40,
                        help="synthetic samples per gesture")
    parser.add_argument("--fig-path", default=os.path.join(ROOT, "docs", "figures",
                                                           "training_history.png"))
    args = parser.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Vocabulary / labels
    # ------------------------------------------------------------------ #
    vocab_path = os.path.join(ROOT, "vocabulary.json")
    with open(vocab_path, "r", encoding="utf-8") as fh:
        vocabulary = json.load(fh)
    gestures = sorted(vocabulary.keys())
    print(f"Vocabulary: {len(gestures)} gestures")

    # ------------------------------------------------------------------ #
    # 2. Data (optionally synthetic)
    # ------------------------------------------------------------------ #
    npy_count = sum(
        len([f for f in os.listdir(os.path.join(args.data_dir, g))
             if f.endswith(".npy")])
        for g in gestures
        if os.path.isdir(os.path.join(args.data_dir, g))
    )
    if args.synthetic or npy_count == 0:
        if npy_count == 0 and not args.synthetic:
            print("No real data found - generating synthetic samples so the "
                  "pipeline can be tested. Use collect_data.py for real data.")
        ensure_synthetic_dataset(
            gestures, args.data_dir,
            samples_per_gesture=args.synthetic_samples,
            sequence_length=args.seq_len,
        )

    labels_map = {g: i for i, g in enumerate(gestures)}
    label_names = list(gestures)
    labels_path = save_labels(label_names, args.model_dir)
    print(f"Labels -> {labels_path}")

    X, y = model_defs.load_dataset(args.data_dir, labels_map,
                                   sequence_length=args.seq_len)
    print(f"Dataset: {X.shape[0]} samples x {X.shape[1]} frames x "
          f"{X.shape[2]} features")

    # ------------------------------------------------------------------ #
    # 3. Split
    # ------------------------------------------------------------------ #
    split = model_defs.split_dataset(
        X, y,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    X_tr, y_tr = split["X_train"], split["y_train"]
    X_va, y_va = split["X_val"], split["y_val"]
    X_te, y_te = split["X_test"], split["y_test"]

    from tensorflow.keras.utils import to_categorical  # type: ignore

    num_classes = len(label_names)
    y_tr_cat = to_categorical(y_tr, num_classes=num_classes)
    y_va_cat = to_categorical(y_va, num_classes=num_classes)

    # ------------------------------------------------------------------ #
    # 4. Build + train
    # ------------------------------------------------------------------ #
    print(f"\nBuilding {args.architecture.upper()} model "
          f"({num_classes} classes, seq_len {args.seq_len})...")
    model = model_defs.build_model(
        architecture=args.architecture,
        num_classes=num_classes,
        sequence_length=args.seq_len,
    )
    model_defs.compile_model(model, learning_rate=args.lr)
    model.summary()

    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    keras_path = os.path.join(args.model_dir, "gesture_model.keras")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(keras_path, monitor="val_loss", save_best_only=True,
                        verbose=1),
    ]

    print(f"\nTraining ({args.epochs} epochs, batch {args.batch_size})...")
    hist = model.fit(
        X_tr, y_tr_cat,
        validation_data=(X_va, y_va_cat),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    plot_history(history, args.fig_path)

    # Save the final (best) model explicitly.
    try:
        model.save(keras_path)
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: could not re-save model ({exc}) - checkpoint exists.")

    # ------------------------------------------------------------------ #
    # 5. TFLite conversion (Module 3: edge deployment artifact)
    # ------------------------------------------------------------------ #
    tflite_path = os.path.join(args.model_dir, "gesture_model.tflite")
    try:
        import tensorflow as tf  # type: ignore

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        with open(tflite_path, "wb") as fh:
            fh.write(tflite_model)
        size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
        print(f"TFLite model -> {tflite_path} ({size_mb:.2f} MB)")
    except Exception as exc:
        print(f"WARNING: TFLite conversion failed: {exc}")

    # ------------------------------------------------------------------ #
    # 6. Evaluation
    # ------------------------------------------------------------------ #
    loss, acc = model.evaluate(X_va, y_va_cat, verbose=0)
    report = {
        "architecture": args.architecture,
        "num_classes": num_classes,
        "sequence_length": args.seq_len,
        "samples": int(X.shape[0]),
        "epochs_run": len(history["loss"]),
        "val_loss": round(float(loss), 4),
        "val_accuracy": round(float(acc), 4),
        "history": history,
        "label_names": label_names,
        "labels_path": labels_path,
        "keras_model": keras_path,
        "tflite_model": tflite_path if os.path.exists(tflite_path) else None,
    }

    if X_te is not None and len(X_te):
        from tensorflow.keras.utils import to_categorical as _tc
        test_acc = model.evaluate(X_te, _tc(y_te, num_classes=num_classes),
                                  verbose=0)[1]
        report["test_accuracy"] = round(float(test_acc), 4)
        print(f"Test accuracy: {test_acc:.4f}")

    report_path = os.path.join(args.model_dir, "training_report.json")
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Report -> {report_path}")

    print(f"\nValidation accuracy: {acc:.4f}")
    print("Done. Start the server with `start.bat` (or uvicorn) and open the "
          "dashboard.")


if __name__ == "__main__":
    main()
