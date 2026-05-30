"""
M.A.X v4 — Configuration
All tuneable constants live here. Edit this file to customize the assistant.
"""

from dataclasses import dataclass, field
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DB_PATH  = BASE_DIR / "max_local.db"
LOG_PATH = BASE_DIR / "max.log"


# ── Sub-configs ───────────────────────────────────────────────────────────────

@dataclass
class AudioConfig:
    sample_rate: int   = 16_000   # Hz  — Whisper expects 16 kHz
    channels: int      = 1
    # VAD chunk must be exactly 10 / 20 / 30 ms
    vad_chunk_ms: int  = 30
    vad_aggressiveness: int = 2   # 0 (lenient) … 3 (aggressive)
    # How many consecutive silent chunks trigger end-of-speech
    silence_chunks: int = 20      # 20 × 30 ms = 600 ms silence
    max_record_sec: float = 15.0  # safety cap on a single utterance


@dataclass
class WakeWordConfig:
    # All phrases that will activate the assistant (case-insensitive)
    keywords: list = field(default_factory=lambda: ["max", "hey max", "okay max"])
    # If True, the first word spoken after silence is checked before transcribing fully
    fast_check: bool = True


@dataclass
class WhisperConfig:
    model_size: str    = "base"       # tiny | base | small | medium | large-v3
    device: str        = "cuda"       # "cuda" or "cpu"
    compute_type: str  = "float16"    # float16 (GPU) | int8 (CPU)
    language: str      = "en"
    beam_size: int     = 5


@dataclass
class OllamaConfig:
    base_url: str    = "http://localhost:11434"
    model: str       = "qwen3:4b"
    timeout: int     = 30             # seconds before giving up
    temperature: float = 0.1          # low = deterministic routing
    max_tokens: int  = 512


@dataclass
class TTSConfig:
    # edge-tts neural voices (no API key needed)
    voice: str  = "en-US-AriaNeural"
    rate: str   = "+5%"
    volume: str = "+0%"
    # pyttsx3 used as offline fallback
    fallback_rate: int = 175


@dataclass
class WeatherConfig:
    # Open-Meteo is free and needs no API key
    geocoding_url: str = "https://geocoding-api.open-meteo.com/v1/search"
    forecast_url: str  = "https://api.open-meteo.com/v1/forecast"


@dataclass
class AssistantConfig:
    name: str         = "MAX"
    user_name: str    = "Anurag"
    default_city: str = "Hyderabad"
    history_window: int = 10          # turns kept in context for LLM

    audio:   AudioConfig   = field(default_factory=AudioConfig)
    wake:    WakeWordConfig= field(default_factory=WakeWordConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    ollama:  OllamaConfig  = field(default_factory=OllamaConfig)
    tts:     TTSConfig     = field(default_factory=TTSConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)


# ── Singleton ─────────────────────────────────────────────────────────────────
CONFIG = AssistantConfig()