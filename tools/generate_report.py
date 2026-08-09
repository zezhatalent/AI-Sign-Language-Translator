"""
generate_report.py - Module 6 documentation helper.

Generates a complete Word (.docx) project report and figure PNGs into ``docs/``:

    docs/Report.docx
    docs/figures/architecture.png      system architecture diagram
    docs/figures/training_history.png  training curves (if training ran)

It reads real results from ``models/training_report.json`` (written by
``train_model.py``) when available and falls back to placeholders otherwise.

Usage
-----
    python tools/generate_report.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "docs", "figures")
REPORT_PATH = os.path.join(ROOT, "docs", "Report.docx")
TRAINING_REPORT = os.path.join(ROOT, "models", "training_report.json")
VOCABULARY = os.path.join(ROOT, "vocabulary.json")

# Palette (matches the dashboard dark theme)
CAT_BLUE = "#3987e5"
CAT_AQUA = "#199e70"
CAT_ORANGE = "#d95926"
GRID = "#2c2c2a"
INK = "#ffffff"
INK2 = "#c3c2b7"


def load_training_report() -> dict:
    if os.path.exists(TRAINING_REPORT):
        with open(TRAINING_REPORT, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def load_vocabulary() -> dict:
    with open(VOCABULARY, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def figure_architecture() -> str:
    """Block diagram: camera -> MediaPipe -> LSTM/TFLite -> TTS -> speaker."""
    plt.rcParams["figure.facecolor"] = "#0d0d0d"
    plt.rcParams["axes.facecolor"] = "#1a1a19"
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.labelcolor"] = INK2
    plt.rcParams["xtick.color"] = INK2
    plt.rcParams["ytick.color"] = INK2

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    boxes = [
        (0.1, "Module 1+3\nWebcam + MediaPipe\nhand landmarks (21 x 3)", CAT_BLUE),
        (2.6, "Feature prep\nwrist-normalized\n63-dim / frame", CAT_BLUE),
        (5.1, "Module 2+3\nLSTM / 1D-CNN\nTFLite (edge)", CAT_ORANGE),
        (7.6, "Module 4+5\nTTS + haptic\nphrase / vibration", CAT_AQUA),
    ]
    for x, label, color in boxes:
        ax.add_patch(plt.Rectangle((x, 1.0), 1.8, 1.0, fc=color, ec=INK, lw=1.5, alpha=0.9))
        ax.text(x + 0.9, 1.5, label, ha="center", va="center", fontsize=8.5,
                color="#0d0d0d", fontweight="bold")

    for x0, x1 in [(1.9, 2.6), (4.4, 5.1), (6.9, 7.6)]:
        ax.annotate("", xy=(x1, 1.5), xytext=(x0, 1.5),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2))

    ax.text(5.0, 0.35, "30+ sign vocabulary  |  sliding window (30 frames)  |  "
                        "smoothing + confidence gate",
            ha="center", fontsize=9, color=INK2)
    ax.set_title("System Architecture - Edge-AI Sign Language to Speech Translator",
                 fontsize=13, fontweight="bold", pad=14)

    path = os.path.join(FIG_DIR, "architecture.png")
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_training_history(report: dict) -> str:
    """Accuracy / loss curves from the saved training history."""
    history = report.get("history")
    path = os.path.join(FIG_DIR, "training_history.png")
    if not history:
        return path  # exists only if training ran

    plt.rcParams["figure.facecolor"] = "#0d0d0d"
    plt.rcParams["axes.facecolor"] = "#1a1a19"
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.labelcolor"] = INK2
    plt.rcParams["xtick.color"] = INK2
    plt.rcParams["ytick.color"] = INK2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = range(1, len(history.get("loss", [])) + 1)

    ax1.plot(epochs, history.get("loss", []), color=CAT_ORANGE, lw=2, label="train loss")
    ax1.plot(epochs, history.get("val_loss", []), color=CAT_BLUE, lw=2, ls="--", label="val loss")
    ax1.set_title("Loss")
    ax1.set_xlabel("epoch")
    ax1.legend(frameon=False)
    ax1.grid(color=GRID, lw=0.7, alpha=0.5)

    ax2.plot(epochs, history.get("accuracy", []), color=CAT_ORANGE, lw=2, label="train accuracy")
    ax2.plot(epochs, history.get("val_accuracy", []), color=CAT_BLUE, lw=2, ls="--", label="val accuracy")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("epoch")
    ax2.legend(frameon=False)
    ax2.grid(color=GRID, lw=0.7, alpha=0.5)

    fig.suptitle("Gesture Classifier Training History", fontweight="bold")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_latency(report: dict) -> str:
    """Bar chart of latency statistics from training_report/benchmark."""
    path = os.path.join(FIG_DIR, "latency_benchmark.png")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    plt.rcParams["figure.facecolor"] = "#0d0d0d"
    plt.rcParams["axes.facecolor"] = "#1a1a19"
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.labelcolor"] = INK2
    plt.rcParams["xtick.color"] = INK2
    plt.rcParams["ytick.color"] = INK2

    stats = report.get("latency_benchmark", {})
    if not stats:
        ax.text(0.5, 0.5, "Run POST /api/benchmark to populate latency data",
                ha="center", va="center", color=INK2)
        ax.axis("off")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    labels = ["mean", "median", "p95", "p99"]
    values = [stats.get(k, 0) for k in ("mean_total_ms", "median_ms", "p95_ms", "p99_ms")]
    bars = ax.bar(labels, values, color=CAT_BLUE, width=0.55)
    ax.bar_label(bars, fmt="%.0f ms", padding=3, color=INK2, fontsize=9)
    ax.set_ylabel("milliseconds")
    ax.set_title("End-to-End Inference Latency")
    ax.grid(axis="y", color=GRID, lw=0.7, alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# DOCX report
# --------------------------------------------------------------------------- #
def build_report(report: dict, vocabulary: dict) -> str:
    from docx import Document  # type: ignore
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    acc = report.get("val_accuracy")
    acc_txt = f"{acc * 100:.1f}%" if acc is not None else "pending training"

    # ---------- Title page ----------
    title = doc.add_heading("Edge-AI Wearable for Real-Time Sign Language to Speech Translation", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("A Complete End-to-End Final Year Project")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph(
        "Tech stack: Python · MediaPipe Hands · TensorFlow (LSTM / 1D-CNN) · "
        "TFLite · FastAPI · React · TTS (pyttsx3 / Web Speech)\n"
        "Generated: " + __import__("datetime").date.today().isoformat()
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # ---------- 1. Abstract ----------
    doc.add_heading("1. Abstract", level=1)
    doc.add_paragraph(
        "This project implements a wearable-style sign language translator that "
        "recognizes 30+ common signs from a live video stream and converts them "
        "into audible speech. Hand landmarks are extracted with MediaPipe Hands, "
        "classified by an LSTM/1D-CNN sequence model converted to TensorFlow Lite "
        "for edge deployment, and finally spoken with a text-to-speech engine. A "
        "React dashboard provides the live camera feed, landmark overlay, "
        "recognized gesture and confidence, TTS output, haptic feedback "
        "simulation, and end-to-end latency monitoring."
    )

    # ---------- 2. Objectives ----------
    doc.add_heading("2. Objectives", level=1)
    for obj in [
        "Collect a landmark-sequence dataset for a vocabulary of 30+ signs.",
        "Train and deploy a gesture classifier as a lightweight TFLite model.",
        "Provide real-time inference with a confidence-gated smoothing stage.",
        "Convert recognized signs into spoken phrases via TTS.",
        "Simulate haptic feedback (vibration) on gesture confirmation.",
        "Measure and report end-to-end latency and accuracy.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # ---------- 3. Architecture ----------
    doc.add_heading("3. System Architecture", level=1)
    doc.add_paragraph(
        "The pipeline is: webcam -> MediaPipe hand landmarks (21 x 3) -> "
        "wrist-normalized 63-dim features -> sliding window of 30 frames -> "
        "LSTM / 1D-CNN classifier (TFLite) -> phrase + confidence -> TTS "
        "speech output with haptic confirmation."
    )
    arch_path = os.path.join(FIG_DIR, "architecture.png")
    if os.path.exists(arch_path):
        doc.add_picture(arch_path, width=Inches(6.3))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---------- 4. Modules ----------
    doc.add_heading("4. Implementation Modules", level=1)
    modules = [
        ("Module 1 - Data Collection",
         "collect_data.py captures landmark sequences from a webcam. Each sample "
         "is 30 frames of 63 wrist-normalized features saved as .npy per gesture. "
         "A synthetic generator produces demo data when no webcam is available."),
        ("Module 2 - Gesture Recognition Model",
         "The LSTM (or 1D-CNN) classifier is trained on the landmark dataset with "
         "train/validation split, early stopping, and class-balanced labels, then "
         "converted to TensorFlow Lite."),
        ("Module 3 - Edge Deployment",
         "The .tflite model is served by the FastAPI backend through a WebSocket "
         "stream and REST endpoints, mimicking an on-device wearable edge model."),
        ("Module 4 - Text-to-Speech",
         "Recognized phrases are spoken through pyttsx3 (server) and/or the "
         "browser Web Speech API."),
        ("Module 5 - Haptic Feedback",
         "A vibration motor is simulated with the Web Vibration API on each "
         "newly confirmed gesture."),
        ("Module 6 - Latency & Accuracy Benchmarking",
         "The dashboard measures round-trip latency (mean/p95/p99) per frame and "
         "the backend provides a benchmark endpoint; training accuracy is saved "
         "to models/training_report.json."),
    ]
    for title_, body in modules:
        doc.add_heading(title_, level=2)
        doc.add_paragraph(body)

    # ---------- 5. Results ----------
    doc.add_heading("5. Results", level=1)
    table = doc.add_table(rows=5, cols=2)
    table.style = "Light Grid Accent 1"
    rows = [
        ("Vocabulary size", f"{len(vocabulary)} signs"),
        ("Sequence length", str(report.get("sequence_length", "30"))),
        ("Validation accuracy", acc_txt),
        ("Model architecture", report.get("architecture", "lstm").upper()),
        ("Model format", "TensorFlow Lite (.tflite)"),
    ]
    for i, (k, v) in enumerate(rows):
        table.rows[i].cells[0].text = k
        table.rows[i].cells[1].text = v

    hist_path = os.path.join(FIG_DIR, "training_history.png")
    if os.path.exists(hist_path):
        doc.add_heading("Training Curves", level=2)
        doc.add_picture(hist_path, width=Inches(6.3))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    lat_path = os.path.join(FIG_DIR, "latency_benchmark.png")
    if os.path.exists(lat_path):
        doc.add_heading("Latency Benchmark", level=2)
        doc.add_picture(lat_path, width=Inches(5.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---------- 6. Conclusion ----------
    doc.add_heading("6. Conclusion & Future Work", level=1)
    doc.add_paragraph(
        "The system demonstrates a complete, runnable edge-AI sign language "
        "translation pipeline. Future work includes two-hand modeling, larger "
        "multi-user datasets, on-device TensorFlow.js inference, sentence "
        "grammar assembly, and real wearable vibration hardware."
    )

    # ---------- 7. References ----------
    doc.add_heading("7. References", level=1)
    for ref in [
        "MediaPipe Hands: On-device Real-time Hand Tracking, Zhang et al. (2020).",
        "TensorFlow Lite: ML deployment for mobile and edge devices, Google.",
        "Keras / TensorFlow documentation: https://www.tensorflow.org/",
        "FastAPI documentation: https://fastapi.tiangolo.com/",
        "pyttsx3 - Text to speech, cross-platform: https://github.com/nateshmbhat/pyttsx3",
    ]:
        doc.add_paragraph(ref, style="List Number")

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    doc.save(REPORT_PATH)
    return REPORT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", default=REPORT_PATH)
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    report = load_training_report()
    vocabulary = load_vocabulary()

    print("Generating figures...")
    figure_architecture()
    figure_training_history(report)
    if not args.skip_latency:
        figure_latency(report)

    print(f"Building report -> {args.out}")
    build_report(report, vocabulary)
    print("Done.")


if __name__ == "__main__":
    main()
