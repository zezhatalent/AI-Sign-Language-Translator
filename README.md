# Edge-AI Wearable for Real-Time Sign Language to Speech Translation

A complete end-to-end final-year project that recognises hand sign language
gestures from a live webcam feed and converts them into audible speech.

```
Webcam -> MediaPipe Hands (21 x 3 landmarks)
       -> wrist-normalised 63-dim features
       -> sliding window (30 frames)
       -> LSTM / 1D-CNN classifier (TensorFlow Lite for edge)
       -> recognised phrase -> TTS speech + haptic vibration
```

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [Project Structure](#project-structure)
4. [Quick Start](#quick-start)
5. [Modules](#modules)
6. [How the System Works](#how-the-system-works)
7. [Running Without a Webcam](#running-without-a-webcam)
8. [API Reference](#api-reference)
9. [Vocabulary](#vocabulary)
10. [Benchmarking and Reporting](#benchmarking-and-reporting)
11. [Hardware / Edge Deployment Notes](#hardware--edge-deployment-notes)
12. [Troubleshooting](#troubleshooting)

---

## Project Overview

| | |
|---|---|
| **Goal** | Recognise 30+ common sign language gestures in real-time and speak the corresponding phrase |
| **Modules** | 1 - Data Collection 2 - LSTM / 1D-CNN Model 3 - Edge (TFLite) Deployment 4 - Text-to-Speech 5 - Haptic Feedback 6 - Latency Benchmarking |
| **Latency target** | < 150 ms end-to-end (browser MediaPipe + backend inference + WS round-trip) |
| **Model size** | < 1 MB TFLite (suitable for Raspberry Pi / Android) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Hand tracking (browser) | MediaPipe Tasks-Vision HandLandmarker |
| Hand tracking (server) | mediapipe for Python |
| ML framework | TensorFlow / Keras |
| Model formats | Keras (.keras) + TensorFlow Lite (.tflite) |
| Backend | FastAPI + uvicorn (Python 3.10+) |
| Frontend | React 18 + Vite 5 |
| Text-to-speech | pyttsx3 (server, cross-platform) / Web Speech API (browser) |
| Data collection | OpenCV webcam + MediaPipe |
| Reporting | python-docx, matplotlib |

---

## Project Structure

```
AI-Sign-Language-Translator/
  README.md                 this file
  requirements.txt          Python dependencies
  vocabulary.json           sign -> phrase mapping (35 gestures)
  setup.bat                 first-time setup (creates venv, installs deps)
  start.bat                 launches backend + frontend dev servers
  run_train.bat             convenience shortcut for training
  .gitignore

  server/
    app/
      __init__.py
      main.py               FastAPI server (REST + WebSocket)
      models.py              LSTM and 1D-CNN definitions, dataset helpers
      sign_detector.py       MediaPipe hand landmark extraction
      gesture_classifier.py  model inference + sliding window + smoothing
      tts_engine.py          text-to-speech wrapper (pyttsx3/espeak/say)
      synthetic_data.py      synthetic data generator for demo / testing
    scripts/
      collect_data.py        webcam + MediaPipe landmark recorder
      train_model.py         train gesture classifier, convert to TFLite

  frontend/
    package.json
    vite.config.js           dev proxy -> localhost:8000
    index.html
    src/
      main.jsx
      App.jsx                main dashboard layout
      api.js                 backend URL helpers
      index.css              dark theme (dataviz palette)
      utils/landmarks.js     wrist-normalisation (matches Python)
      hooks/
        useHandTracker.js    MediaPipe Tasks-Vision HandLandmarker hook
        useWebSocket.js      WebSocket wrapper with reconnect
      components/
        CameraFeed.jsx       webcam video + landmark overlay
        GestureDisplay.jsx   large gesture word + confidence bar
        LatencyMeter.jsx     latency stats (mean / p95 / fps)
        SpeechPanel.jsx      TTS mode toggle + log
        BenchmarkPanel.jsx   one-click latency benchmark
        HistoryPanel.jsx     recent recognitions list
        VocabularyPanel.jsx  vocabulary reference grid
        HealthBar.jsx        backend / model / mediapipe status chips
        HudCard.jsx          reusable card shell

  data/gestures/             collected landmark sequences (.npy)
  models/                    trained models
  tools/
    generate_report.py       generates docs/Report.docx + figures
  docs/
    Report.docx              generated project report
    figures/
      architecture.png       system architecture diagram
      latency_benchmark.png  latency bar chart
```

---

## Quick Start

### Prerequisites

- Python 3.10 - 3.12
- Node.js 18+ and npm
- A webcam (or use `--synthetic` mode)

### 1. Run setup

```
setup.bat
```

This creates a Python virtual environment in `.venv/`, installs all Python
dependencies, installs the React frontend packages, and downloads the
MediaPipe hand-landmarker task model into `frontend/public/models/`.

### 2. Collect data (or generate synthetic)

```bash
# Webcam collection (interactive)
.venv\Scripts\python server\scripts\collect_data.py

# Or generate synthetic data for pipeline testing (no webcam needed)
.venv\Scripts\python server\scripts\collect_data.py --synthetic --sequences 40
```

### 3. Train the model

```bash
.venv\Scripts\python server\scripts\train_model.py --epochs 50

# First-time / no data? Use the synthetic flag:
.venv\Scripts\python server\scripts\train_model.py --synthetic --epochs 30
```

This produces:
- `models/gesture_model.keras` (Keras model)
- `models/gesture_model.tflite` (TensorFlow Lite for edge deployment)
- `models/gesture_labels.json` (class labels)
- `models/training_report.json` (accuracy + training history)
- `docs/figures/training_history.png`

### 4. Start the application

```
start.bat
```

- Dashboard: <http://localhost:5173>
- API docs (Swagger): <http://localhost:8000/docs>
- Backend health: <http://localhost:8000/api/health>

---

## Modules

### Module 1 - Data Collection (`server/scripts/collect_data.py`)

Records 21 hand landmarks per frame from your webcam using MediaPipe Hands.
Each gesture sample is a 30-frame sequence of 63-dimensional feature vectors
(21 landmarks x 3 coordinates, wrist-normalised). Files are stored under
`data/gestures/<gesture>/0001.npy`.

Key arguments:

```
--gesture hello     collect only one gesture
--sequences 50      number of samples per gesture
--seq-len 30        frames per sequence (default 30)
--camera 0          webcam index
--synthetic         generate synthetic data without a webcam
```

**Controls** (when the camera preview is open):

| Key | Action |
|---|---|
| S | Start recording |
| R | Restart / discard the current recording |
| N | Skip to the next gesture |
| Q | Quit |

### Module 2 - Gesture Recognition Model (`server/app/models.py`, `server/scripts/train_model.py`)

Two architectures are provided:

| Architecture | Description |
|---|---|
| **LSTM** (default) | Two stacked LSTM layers + dense softmax (primary) |
| **1D-CNN** | Conv1D + GlobalAveragePooling (lighter, faster on edge) |

Both accept input shape `(batch, 30, 63)` and output softmax over the number
of vocabulary classes. Training uses:
- Stratified train / validation split
- Early stopping on validation loss (patience 10)
- Model checkpointing (best validation loss)

Key arguments for `train_model.py`:

```
--architecture lstm|cnn1d
--epochs 50
--batch-size 32
--lr 0.001
--synthetic          auto-generate data if no .npy files found
```

### Module 3 - Edge Deployment

The trained Keras model is automatically converted to TensorFlow Lite during
training. The backend loads the `.tflite` file via `tf.lite.Interpreter` to
simulate on-device inference (the same runtime that runs on a Raspberry Pi or
Android phone).

For real deployment to edge hardware:
1. Copy `models/gesture_model.tflite` and `models/gesture_labels.json` to the
   target device.
2. Use TensorFlow Lite Runtime (Python) or the Android TFLite library.
3. Run MediaPipe Hands on-device for landmark extraction, or use the same
   normalisation logic from `server/app/sign_detector.py`.

### Module 4 - Text-to-Speech Output (`server/app/tts_engine.py`)

Three TTS engines are supported (auto-detected):

| Engine | Platform | Notes |
|---|---|---|
| **pyttsx3** | Windows (SAPI5), Linux | Offline, preferred |
| **espeak** | Linux | Offline, fallback |
| **say** | macOS | Offline, fallback |
| **Web Speech API** | All browsers | In-browser, default for the dashboard |

The dashboard lets you toggle between browser TTS, server TTS, and off. A
"Speak" button in the Speech panel lets you test the server TTS independently.

### Module 5 - Haptic Feedback Simulation

In the browser dashboard, when a gesture is recognised and confirmed:

```js
navigator.vibrate(80);  // Web Vibration API (simulates motor pulse)
```

On a physical wearable (e.g., ESP32 + vibration motor), the same event would
trigger a GPIO pin instead. The detection message from the WebSocket contains
the gesture label, ready to drive an embedded haptic controller.

### Module 6 - Latency and Accuracy Benchmarking

Two mechanisms:

1. **Live round-trip latency**: the dashboard measures the time from sending a
   feature frame over WebSocket to receiving the classification response. A
   rolling window reports mean, p95, and the instantaneous frame rate.

2. **Benchmark endpoint**: `POST /api/benchmark` runs the classifier over N
   synthetic sequences and reports mean / median / p95 / p99 inference time
   and throughput.

Training accuracy is written to `models/training_report.json`.

---

## How the System Works

### Landmark Normalisation

Every frame, MediaPipe Hands returns 21 landmarks with `(x, y, z)` in the
range `[0, 1]` (relative to the frame). The normalisation step converts these
into a 63-dimensional vector that is invariant to hand position and size:

1. Subtract the wrist position (landmark 0) -- translation invariance
2. Divide by the wrist-to-middle-MCP distance (landmark 9) -- scale invariance
3. Flatten to 63 values

This same normalisation is applied in the browser
(`frontend/src/utils/landmarks.js`) and in the Python backend
(`server/app/sign_detector.py`), ensuring that training data and inference
data match exactly.

### Smoothing

The `GestureClassifier` maintains a sliding window of the last 30 frames. When
the window is full, the model produces a softmax probability distribution. A
smoothing stage applies a majority vote over the last N predictions (default
15), requiring at least 9 votes and a minimum confidence of 60% for a gesture
to be reported. This eliminates flicker between consecutive gestures.

---

## Running Without a Webcam

The entire pipeline can be exercised without a physical webcam by using the
`--synthetic` flag:

```bash
# Step 1: generate synthetic data
.venv\Scripts\python server\scripts\collect_data.py --synthetic

# Step 2: train
.venv\Scripts\python server\scripts\train_model.py --synthetic --epochs 30

# Step 3: start
start.bat
```

Synthetic data is deterministic (seeded per gesture) and produces class-
distinct temporal patterns so the classifier can train and the dashboard can
run. Real-world accuracy requires real data collected with a webcam.

---

## API Reference

All endpoints are served by the FastAPI backend on `http://localhost:8000`.
Interactive documentation is available at `/docs`.

### `GET /api/health`
Server status, model availability, mediapipe status, TTS backend.

### `GET /api/vocabulary`
Full sign-to-phrase vocabulary mapping.

### `POST /api/detect`
Classify a sequence of landmark features.

```json
// Single frame (buffered on server):
{ "frame": [ ...63 floats... ] }

// Full window:
{ "sequence": [ [ ...63 floats... ], ... ] }

// Response:
{
  "gesture": "hello",
  "phrase": "Hello",
  "confidence": 0.92,
  "latency_ms": 12.3,
  "backend": "tflite",
  "window_fill": 0.83
}
```

### `POST /api/frame`
Send a base64 JPEG/PNG image. Server-side MediaPipe extracts landmarks,
then classifies. Slower than WebSocket but requires no client-side ML.

### `POST /api/speak`
Server TTS: `{ "text": "Hello" }`.

### `POST /api/reset`
Clear the classification sliding window.

### `POST /api/benchmark`
Run an end-to-end latency benchmark: `{ "samples": 20, "sequence_length": 30 }`.

### `WebSocket /ws/detect`
Stream feature frames and receive classification responses in real time.

```json
// Send each frame:
{ "feature": [ ...63 floats... ], "seq": 42 }

// Response:
{
  "type": "detection",
  "gesture": "hello",
  "phrase": "Hello",
  "confidence": 0.92,
  "latency_ms": 12.3,
  "window_fill": 0.83,
  "seq": 42
}
```

---

## Vocabulary

35 common signs are included in `vocabulary.json`:

| greeting | basic | emergency | daily | emotion |
|---|---|---|---|---|
| hello | yes | help | water | good |
| goodbye | no | | food | bad |
| thank you | more | | eat | happy |
| please | | | drink | sad |
| | | | home | sorry |
| | | | work | love |
| | | | milk | |

| family | social | education | command | cognition |
|---|---|---|---|---|
| mother | friend | school | stop | understand |
| father | name | learn | go | question |
| | | | come | |
| | | | look | |
| | | | listen | |

| sleep |
|---|

Add your own signs by adding an entry to `vocabulary.json` and collecting
data for the new gesture.

---

## Benchmarking and Reporting

### Generate the project report

```bash
.venv\Scripts\python tools\generate_report.py
```

Outputs:
- `docs/Report.docx` -- Word document with architecture diagram, modules,
  results table, training curves, and references.
- `docs/figures/architecture.png` -- system architecture block diagram.
- `docs/figures/training_history.png` -- loss / accuracy curves (requires
  training to have been run at least once).
- `docs/figures/latency_benchmark.png` -- latency bar chart (populated after
  running the benchmark).

### Run the API benchmark

```bash
curl -X POST http://localhost:8000/api/benchmark -H "Content-Type: application/json" -d '{"samples":30}'
```

---

## Hardware / Edge Deployment Notes

This project simulates edge deployment by running the TFLite model in the
Python backend. For a real wearable:

| Component | Suggested hardware |
|---|---|
| Camera | Raspberry Pi Camera Module 2/3, or USB webcam |
| Processor | Raspberry Pi 5, Jetson Nano, ESP32-S3 (limited) |
| Hand tracking | MediaPipe (runs on Pi at ~10 fps with GPU, ~3 fps without) |
| LSTM inference | TFLite Runtime (Python or C++) |
| TTS | eSpeak (offline), or send text to a paired phone via Bluetooth |
| Haptic | Vibration motor on GPIO pin |
| Battery | LiPo with a power management board |

The `.tflite` model (< 1 MB) runs comfortably on resource-constrained
devices. The MediaPipe hand tracking is the heavier component; on a
Raspberry Pi, consider using a lower-complexity model or processing at a
reduced frame rate.

---

## Troubleshooting

**Camera permission denied**
The browser requires HTTPS or localhost for `getUserMedia`. Make sure you are
accessing the dashboard at `http://localhost:5173`.

**No trained model found**
Run `train_model.py` with `--synthetic` to create a demo model, or use a
webcam to collect real data first.

**Mediapipe import error**
Mediapipe requires Python 3.10 - 3.12. Check `python --version`.

**pyttsx3 not available on Linux**
Install espeak: `sudo apt install espeak` and the backend will use it as a
fallback.

**Frontend does not connect to backend**
Ensure both servers are running (check the two console windows opened by
`start.bat`). The frontend runs on port 5173, the backend on port 8000.

**WebSocket closes repeatedly**
The WebSocket auto-reconnects. If it stays disconnected, check that the
backend is running and no other process is using port 8000.
