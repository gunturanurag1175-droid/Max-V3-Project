"""
M.A.X v4 — Audio Pipeline
Stages:
  1. Continuous microphone capture (sounddevice)
  2. WebRTC VAD  — drops silent chunks before transcription
  3. Wake-word check — looks for trigger phrase in the first Whisper pass
  4. Full Whisper (CUDA) transcription of the captured speech segment

Exported class: AudioPipeline
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Callable, Optional

import numpy as np

from config import CONFIG, AudioConfig, WakeWordConfig, WhisperConfig

logger = logging.getLogger("max.audio")


# ── Lazy imports (heavy; only loaded when AudioPipeline is instantiated) ──────

def _import_sounddevice():
    import sounddevice as sd
    return sd

def _import_webrtcvad():
    import webrtcvad
    return webrtcvad

def _import_whisper():
    from faster_whisper import WhisperModel
    return WhisperModel


# ── VAD helper ────────────────────────────────────────────────────────────────

class VADFilter:
    """
    Wraps webrtcvad.  Feed it 16-bit PCM chunks of exactly
    vad_chunk_ms milliseconds and it returns True/False.
    """

    def __init__(self, cfg: AudioConfig) -> None:
        webrtcvad = _import_webrtcvad()
        self._vad = webrtcvad.Vad(cfg.vad_aggressiveness)
        self._sample_rate = cfg.sample_rate
        self._chunk_ms    = cfg.vad_chunk_ms

    def is_speech(self, pcm_bytes: bytes) -> bool:
        try:
            return self._vad.is_speech(pcm_bytes, self._sample_rate)
        except Exception:
            return True   # be permissive on error


# ── Whisper wrapper ───────────────────────────────────────────────────────────

class WhisperSTT:
    """
    Loads Faster-Whisper once on init, then transcribes on demand.
    Falls back to CPU if CUDA is unavailable.
    """

    def __init__(self, cfg: WhisperConfig) -> None:
        WhisperModel = _import_whisper()
        device = cfg.device
        compute = cfg.compute_type

        logger.info("Loading Whisper model=%s device=%s …", cfg.model_size, device)
        try:
            self._model = WhisperModel(
                cfg.model_size, device=device, compute_type=compute
            )
            logger.info("Whisper loaded on %s.", device)
        except Exception as exc:
            logger.warning("CUDA failed (%s), falling back to CPU.", exc)
            self._model = WhisperModel(
                cfg.model_size, device="cpu", compute_type="int8"
            )

        self._language  = cfg.language
        self._beam_size = cfg.beam_size

    def transcribe(self, audio_np: np.ndarray) -> str:
        """
        audio_np: float32 numpy array, shape (N,), range [-1, 1], 16 kHz mono.
        Returns the raw transcript string.
        """
        segments, _ = self._model.transcribe(
            audio_np,
            language=self._language,
            beam_size=self._beam_size,
            vad_filter=False,   # we do our own VAD upstream
        )
        text = " ".join(s.text for s in segments).strip()
        logger.debug("Whisper: %r", text)
        return text


# ── Wake-word checker ─────────────────────────────────────────────────────────

class WakeWordDetector:
    def __init__(self, cfg: WakeWordConfig) -> None:
        self._keywords = [kw.lower().strip() for kw in cfg.keywords if kw.strip()]
        # Compile boundary-safe keyword regexes (e.g. "max" won't match "maximize").
        self._patterns = []
        for kw in sorted(self._keywords, key=len, reverse=True):
            parts = [re.escape(p) for p in kw.split()]
            pattern = re.compile(r"\b" + r"\s+".join(parts) + r"\b", re.IGNORECASE)
            self._patterns.append(pattern)

    def contains_wake_word(self, text: str) -> bool:
        return any(p.search(text) for p in self._patterns)

    def strip_wake_word(self, text: str) -> str:
        cleaned = text
        for pattern in self._patterns:
            cleaned, n = pattern.subn(" ", cleaned, count=1)
            if n:
                break

        # Drop greeting fillers so "hello max" becomes wake-only.
        cleaned = re.sub(r"\b(hello|hi|hey|okay|ok)\b", " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.!?:;")
        return cleaned


# ── Main audio pipeline ───────────────────────────────────────────────────────

class AudioPipeline:
    """
    Orchestrates the full audio pipeline.

    Usage
    -----
    pipeline = AudioPipeline()
    pipeline.start(on_command=my_callback)   # non-blocking

    my_callback(text: str) is called on the main thread (via an event queue)
    every time a full wake-word + command is recognised.

    pipeline.stop()  # clean shutdown
    """

    def __init__(self) -> None:
        self._acfg  = CONFIG.audio
        self._wkcfg = CONFIG.wake
        self._wscfg = CONFIG.whisper

        self._vad    = VADFilter(self._acfg)
        self._stt    = WhisperSTT(self._wscfg)
        self._wake   = WakeWordDetector(self._wkcfg)

        self._cmd_queue: queue.Queue[str] = queue.Queue()
        self._running   = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._can_listen: Callable[[], bool] = lambda: True

        sd = _import_sounddevice()
        self._sd = sd

    # ── Public API ────────────────────────────────────────────────────────────

    def start(
        self,
        on_command: Callable[[str], None],
        can_listen: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Start background mic thread.  on_command(text) called for each command."""
        self._on_command = on_command
        self._can_listen = can_listen or (lambda: True)
        self._running.set()
        self._thread = threading.Thread(
            target=self._listen_loop, daemon=True, name="max-audio"
        )
        self._thread.start()
        logger.info("Audio pipeline started. Listening for wake word…")

    def stop(self) -> None:
        self._running.clear()
        if self._thread:
            self._thread.join(timeout=3)
        logger.info("Audio pipeline stopped.")

    # ── Internal listen loop ──────────────────────────────────────────────────

    def _listen_loop(self) -> None:
        sr           = self._acfg.sample_rate
        chunk_frames = int(sr * self._acfg.vad_chunk_ms / 1000)

        while self._running.is_set():
            try:
                if not self._can_listen():
                    time.sleep(0.05)
                    continue

                audio_segment = self._capture_until_silence(chunk_frames, sr)
                if audio_segment is None or len(audio_segment) < sr * 0.3:
                    continue   # too short — noise burst

                # Quick transcription to check for wake word
                text = self._stt.transcribe(audio_segment)
                if not text:
                    continue

                if self._wake.contains_wake_word(text):
                    command = self._wake.strip_wake_word(text).strip()
                    if not command:
                        # Wake word only — do a second capture for the command
                        logger.info("Wake word detected. Waiting for command…")
                        audio_segment2 = self._capture_until_silence(
                            chunk_frames, sr, timeout=10.0
                        )
                        if audio_segment2 is not None:
                            command = self._stt.transcribe(audio_segment2).strip()

                    if command:
                        logger.info("Command: %r", command)
                        self._on_command(command)

            except Exception as exc:
                logger.error("Audio loop error: %s", exc, exc_info=True)
                time.sleep(0.5)

    def _capture_until_silence(
        self,
        chunk_frames: int,
        sr: int,
        timeout: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """
        Record from mic until `silence_chunks` consecutive silent chunks,
        or max_record_sec is reached.
        Returns a float32 numpy array at 16 kHz, or None on error.
        """
        max_frames      = int(sr * (timeout or self._acfg.max_record_sec))
        silence_needed  = self._acfg.silence_chunks
        silence_count   = 0
        speech_started  = False
        recorded_chunks = []

        try:
            with self._sd.RawInputStream(
                samplerate=sr,
                channels=1,
                dtype="int16",
                blocksize=chunk_frames,
            ) as stream:
                while True:
                    if not self._can_listen():
                        return None

                    raw, _ = stream.read(chunk_frames)
                    pcm_bytes = bytes(raw)

                    is_speech = self._vad.is_speech(pcm_bytes)

                    if is_speech:
                        speech_started = True
                        silence_count  = 0
                        recorded_chunks.append(pcm_bytes)
                    else:
                        if speech_started:
                            silence_count += 1
                            recorded_chunks.append(pcm_bytes)
                            if silence_count >= silence_needed:
                                break

                    total_frames = len(recorded_chunks) * chunk_frames
                    if total_frames >= max_frames:
                        break

        except Exception as exc:
            logger.error("Mic capture error: %s", exc)
            return None

        if not recorded_chunks or not speech_started:
            return None

        # Convert int16 PCM → float32 [-1, 1]
        pcm_all = np.frombuffer(b"".join(recorded_chunks), dtype=np.int16)
        return pcm_all.astype(np.float32) / 32768.0
