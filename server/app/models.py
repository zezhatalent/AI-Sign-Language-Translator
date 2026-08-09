"""
models.py

Neural network definitions for the sign-language gesture classifier.

Two architectures are provided:

1. ``build_lstm_model``  - 2-layer BiLSTM/LSTM network (primary).
2. ``build_cnn1d_model`` - 1D-CNN + GRU hybrid (lighter / faster on edge).

Input shape : (batch, sequence_length, FEATURE_DIM)  where FEATURE_DIM = 63
              (21 MediaPipe hand landmarks x 3 coordinates, wrist-normalized).
Output shape: (batch, num_classes) softmax over the vocabulary.

The models are kept intentionally small (a few hundred thousand parameters)
so they can be converted to TensorFlow Lite and run on edge hardware such as
a Raspberry Pi or an Android phone.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

logger = logging.getLogger("models")

# --------------------------------------------------------------------------- #
# Constants shared across the project
# --------------------------------------------------------------------------- #
NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
FEATURE_DIM = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63
DEFAULT_SEQUENCE_LENGTH = 30

# --------------------------------------------------------------------------- #
# LSTM architecture
# --------------------------------------------------------------------------- #
def build_lstm_model(
    num_classes: int,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    feature_dim: int = FEATURE_DIM,
    units: int = 128,
) -> "Model":
    """Two stacked LSTM layers followed by a dense softmax head."""
    from tensorflow.keras import Sequential  # type: ignore
    from tensorflow.keras.layers import (  # type: ignore
        Dense,
        Dropout,
        Input,
        LSTM,
    )

    model = Sequential(name="sign_lstm")
    model.add(Input(shape=(sequence_length, feature_dim)))
    model.add(LSTM(units, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(units, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(units // 2, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation="softmax"))
    return model


# --------------------------------------------------------------------------- #
# 1D-CNN architecture (edge alternative)
# --------------------------------------------------------------------------- #
def build_cnn1d_model(
    num_classes: int,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    feature_dim: int = FEATURE_DIM,
) -> "Model":
    """A compact 1D-CNN + GRU hybrid, cheap to run on edge devices."""
    from tensorflow.keras import Sequential  # type: ignore
    from tensorflow.keras.layers import (  # type: ignore
        BatchNormalization,
        Conv1D,
        Dense,
        Dropout,
        GlobalAveragePooling1D,
        Input,
    )

    model = Sequential(name="sign_cnn1d")
    model.add(Input(shape=(sequence_length, feature_dim)))
    model.add(Conv1D(filters=64, kernel_size=5, padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(Conv1D(filters=128, kernel_size=3, padding="same", activation="relu"))
    model.add(BatchNormalization())
    model.add(GlobalAveragePooling1D())
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation="softmax"))
    return model


# --------------------------------------------------------------------------- #
# Factory / helpers
# --------------------------------------------------------------------------- #
def build_model(
    architecture: str = "lstm",
    num_classes: int = 30,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    feature_dim: int = FEATURE_DIM,
) -> "Model":
    """Build a model by name: 'lstm' (default) or 'cnn1d'."""
    architecture = (architecture or "lstm").lower()
    if architecture == "cnn1d":
        return build_cnn1d_model(num_classes, sequence_length, feature_dim)
    return build_lstm_model(num_classes, sequence_length, feature_dim)


def compile_model(model: "Model", learning_rate: float = 1e-3) -> "Model":
    """Attach optimizer / loss / metrics to a freshly built model."""
    from tensorflow.keras.optimizers import Adam  # type: ignore

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_keras_model(model_path: str, compile: bool = True) -> Optional["Model"]:
    """Load a saved .keras/.h5 model, returning None when missing/corrupt."""
    if not model_path or not os.path.exists(model_path):
        logger.info("No Keras model found at %s", model_path)
        return None
    try:
        from tensorflow.keras.models import load_model  # type: ignore

        return load_model(model_path, compile=compile)
    except Exception as exc:  # pragma: no cover - env dependent
        logger.warning("Could not load Keras model %s: %s", model_path, exc)
        return None


# --------------------------------------------------------------------------- #
# Dataset preparation
# --------------------------------------------------------------------------- #
def load_dataset(
    data_root: str,
    labels_map: dict,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
) -> tuple:
    """
    Load the collected landmark sequences from disk.

    Expected layout::

        data_root/
            hello/0001.npy
            hello/0002.npy
            goodbye/0001.npy
            ...

    Each .npy is a float array of shape (sequence_length, FEATURE_DIM).

    Returns ``(X, y)`` with:
        X : float32 array of shape (n_samples, sequence_length, FEATURE_DIM)
        y : int array of shape (n_samples,) of gesture indices
    """
    import glob

    X: list = []
    y: list = []
    counts: dict = {}

    for gesture, label in labels_map.items():
        pattern = os.path.join(data_root, gesture, "*.npy")
        files = sorted(glob.glob(pattern))
        counts[gesture] = len(files)
        for f in files:
            sample = np.load(f, allow_pickle=False)
            if sample.shape != (sequence_length, FEATURE_DIM):
                # Resample / pad to the target sequence length
                sample = _resize_sequence(sample, sequence_length)
            X.append(sample.astype(np.float32))
            y.append(label)

    logger.info("Dataset summary: %s", counts)
    if not X:
        raise FileNotFoundError(
            f"No gesture data found under {data_root!r}. "
            "Run `python server/scripts/collect_data.py` first."
        )

    X = np.stack(X)
    y = np.asarray(y, dtype=np.int32)
    return X, y


def _resize_sequence(sample: np.ndarray, target: int) -> np.ndarray:
    """Stretch or compress a sequence to exactly ``target`` frames."""
    current = sample.shape[0]
    if current == target:
        return sample
    if current == 0:
        return np.zeros((target, sample.shape[1]), dtype=np.float32)
    # Linear interpolation along the time axis
    from scipy.ndimage import zoom  # type: ignore

    factors = (target / current, 1.0)
    return zoom(sample.astype(np.float32), factors, order=1)


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    val_fraction: float = 0.2,
    test_fraction: float = 0.0,
    seed: int = 42,
) -> dict:
    """
    Stratified train / validation / test split.

    Returns a dict with keys ``X_train, y_train, X_val, y_val, X_test, y_test``.
    """
    from sklearn.model_selection import train_test_split  # type: ignore

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=val_fraction + test_fraction,
        stratify=y, random_state=seed, shuffle=True,
    )
    X_val, y_val, X_test, y_test = X_tmp, y_tmp, None, None
    if test_fraction and len(X_tmp) > 0:
        test_size = test_fraction / (val_fraction + test_fraction)
        X_val, X_test, y_val, y_test = train_test_split(
            X_tmp, y_tmp, test_size=test_size,
            stratify=y_tmp, random_state=seed, shuffle=True,
        )
    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }
