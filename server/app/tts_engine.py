"""
tts_engine.py

Text-to-speech wrapper used to convert a recognized sign phrase into audible
speech. Prefers ``pyttsx3`` (offline, cross-platform, works on Windows via
SAPI5) and falls back to ``espeak`` (Linux) or ``say`` (macOS).

The browser frontend additionally uses the Web Speech API (SpeechSynthesis),
so a spoken sentence is produced both on the server and in the browser for
maximum compatibility.
"""

from __future__ import annotations

import logging
import platform
import shutil
import subprocess
import threading
import time
from typing import List, Optional

logger = logging.getLogger("tts_engine")


class TTSEngine:
    """Small engine-agnostic TTS wrapper with timing + thread-safety."""

    def __init__(self, engine: str = "auto") -> None:
        self.preferred = engine  # "auto" | "pyttsx3" | "espeak" | "say" | "none"
        self._pyttsx_engine = None
        self._lock = threading.Lock()
        self.backend: str = "none"
        self._detect_backend()

    # ------------------------------------------------------------------ #
    # Backend detection
    # ------------------------------------------------------------------ #
    def _detect_backend(self) -> None:
        order = []
        if self.preferred != "auto":
            order = [self.preferred]
        else:
            order = ["pyttsx3", "espeak", "say"]

        for name in order:
            if name == "pyttsx3" and self._init_pyttsx3():
                self.backend = "pyttsx3"
                return
            if name == "espeak" and shutil.which("espeak"):
                self.backend = "espeak"
                return
            if name == "say" and (platform.system() == "Darwin" and shutil.which("say")):
                self.backend = "say"
                return
        logger.warning("No TTS backend available. Set engine='none' to silence.")
        self.backend = "none"

    def _init_pyttsx3(self) -> bool:
        try:
            import pyttsx3  # type: ignore

            # Lazy driver selection to avoid opening the driver at import time.
            self._pyttsx_engine = pyttsx3.init()
            # Keep the rate reasonable for short phrases.
            try:
                self._pyttsx_engine.setProperty("rate", 175)
            except Exception:  # pragma: no cover
                pass
            logger.info("TTS backend: pyttsx3")
            return True
        except Exception as exc:  # pragma: no cover - env dependent
            logger.info("pyttsx3 unavailable (%s); trying next backend.", exc)
            return False

    # ------------------------------------------------------------------ #
    # Speaking
    # ------------------------------------------------------------------ #
    def speak(self, text: str, block: bool = True) -> dict:
        """
        Speak ``text`` aloud. Returns a dict with timing + backend info::

            {"ok": True, "backend": "pyttsx3", "text": "Hello",
             "elapsed_ms": 640.2, "error": None}
        """
        text = (text or "").strip()
        result = {"ok": False, "backend": self.backend, "text": text,
                  "elapsed_ms": 0.0, "error": None}
        if not text or self.backend == "none":
            result["error"] = "No TTS backend available."
            return result

        start = time.perf_counter()
        try:
            with self._lock:
                if self.backend == "pyttsx3":
                    self._pyttsx_engine.say(text)
                    if block:
                        self._pyttsx_engine.runAndWait()
                elif self.backend == "espeak":
                    subprocess.run(["espeak", text], check=False)
                elif self.backend == "say":
                    subprocess.run(["say", text], check=False)
            result["elapsed_ms"] = round((time.perf_counter() - start) * 1000.0, 1)
            result["ok"] = True
        except Exception as exc:  # pragma: no cover
            logger.exception("TTS failed")
            result["error"] = str(exc)
        return result

    def speak_async(self, text: str) -> threading.Thread:
        """Speak without blocking the caller (returns the thread)."""
        t = threading.Thread(target=self.speak, kwargs={"text": text, "block": True},
                             daemon=True)
        t.start()
        return t

    def voices(self) -> List[dict]:
        if self.backend != "pyttsx3" or self._pyttsx_engine is None:
            return []
        try:
            out = []
            for v in self._pyttsx_engine.getProperty("voices"):
                out.append({"id": getattr(v, "id", ""), "name": getattr(v, "name", "")})
            return out
        except Exception:  # pragma: no cover
            return []

    def shutdown(self) -> None:
        if self._pyttsx_engine is not None:
            try:
                self._pyttsx_engine.stop()
            except Exception:  # pragma: no cover
                pass
