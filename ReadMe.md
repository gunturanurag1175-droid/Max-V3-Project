# M.A.X — Modular Autonomous Executor `v3.0`

> A fully local, voice-first AI desktop assistant for Windows.  
> Zero cloud dependency. Every component runs on your own machine.

---

## Table of Contents

1. [What is M.A.X](#1-what-is-max)
2. [System Architecture](#2-system-architecture)
3. [Full Data Flow](#3-full-data-flow)
4. [Module Reference](#4-module-reference)
5. [LLM JSON Schema](#5-llm-json-schema)
6. [Action Handlers](#6-action-handlers)
7. [Hardware Requirements](#7-hardware-requirements)
8. [Installation](#8-installation)
9. [Configuration](#9-configuration)
10. [Running M.A.X](#10-running-max)
11. [Database Schema](#11-database-schema)
12. [TTS Engine Deep Dive](#12-tts-engine-deep-dive)
13. [Adding a New Handler](#13-adding-a-new-handler)
14. [Troubleshooting](#14-troubleshooting)
15. [Roadmap](#15-roadmap)

---

## 1. What is M.A.X

M.A.X is a hands-free AI desktop assistant built around three core principles:

| Principle | Implementation |
|-----------|----------------|
| **100% local** | Whisper on CUDA, Ollama LLM, SQLite — nothing leaves your machine |
| **Structured routing** | LLM returns strict JSON; handlers execute deterministically |
| **Modular and hackable** | Each concern lives in its own file; add a handler in under 20 lines |

It listens for a wake word, transcribes your speech with Whisper, sends the transcript to a local `qwen3:4b` model that returns a structured JSON action, executes the appropriate handler, and speaks the result back via Edge-TTS — all while logging everything to a local SQLite database.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        M.A.X  v3.0                              │
│                                                                 │
│   ┌──────────┐    ┌──────────┐    ┌──────────────────────────┐ │
│   │Microphone│───▶│   VAD    │───▶│   Wake Word Detection    │ │
│   │ (16kHz)  │    │webrtcvad │    │  SVM Model + Text Regex  │ │
│   └──────────┘    └──────────┘    └────────────┬─────────────┘ │
│                                                │ wake detected  │
│                                                ▼               │
│                                   ┌────────────────────────┐   │
│                                   │    Whisper STT (CUDA)  │   │
│                                   │  faster-whisper small  │   │
│                                   └────────────┬───────────┘   │
│                                                │ transcript     │
│                                                ▼               │
│                                   ┌────────────────────────┐   │
│                                   │     Text Splitter      │   │
│                                   │ compound cmd → task[]  │   │
│                                   └────────────┬───────────┘   │
│                                                │ task list      │
│                                                ▼               │
│   ┌─────────────────────────────────────────────────────────┐  │
│   │                    LLM Intent Router                    │  │
│   │                                                         │  │
│   │  Context injected:  conversation_history (last 20)      │  │
│   │                     user_memory  (name, city, notes)    │  │
│   │                     session_id                          │  │
│   │                                                         │  │
│   │  Model: qwen3:4b via Ollama  (localhost:11434)          │  │
│   │  Output: strict JSON  { action, query, tts_response }   │  │
│   └─────────────┬────────────────────────────┬─────────────┘  │
│                 │ action == handler           │ action ==       │
│                 │                            │ "conversation"  │
│                 ▼                            ▼                 │
│   ┌─────────────────────┐      ┌─────────────────────────┐    │
│   │   Handler Layer     │      │   LLM generates natural │    │
│   │                     │      │   language response     │    │
│   │  youtube  spotify   │      └─────────────┬───────────┘    │
│   │  system   browser   │                    │                 │
│   │  weather  timer     │                    │                 │
│   │  memory   files     │                    │                 │
│   │  calc     telegram  │                    │                 │
│   │  whatsapp google    │                    │                 │
│   └─────────┬───────────┘                    │                 │
│             │ result string                  │                 │
│             └───────────────┬────────────────┘                 │
│                             │                                  │
│                             ▼                                  │
│                ┌────────────────────────┐                      │
│                │     TTS Engine         │                      │
│                │  edge-tts GuyNeural    │                      │
│                │  non-blocking queue    │                      │
│                │  interruptible player  │                      │
│                └────────────┬───────────┘                      │
│                             │ audio                            │
│                             ▼                                  │
│                ┌────────────────────────┐                      │
│                │    🔊 Audio Output     │                      │
│                └────────────────────────┘                      │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐  │
│   │              SQLite Local Database                      │  │
│   │  conversations · memory · sessions · handler_logs ·     │  │
│   │  wake_events · timer_log · error_log                    │  │
│   └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Full Data Flow

```
SLEEP STATE
────────────────────────────────────────────────────────
Microphone ON  →  VAD filters frames (30ms windows)
     │
     ├── No speech detected  →  loop back
     │
     └── Speech detected  →  Whisper transcribes
                                    │
                                    ├── NOT wake word  →  loop back
                                    │
                                    └── IS wake word  ──▶  ACTIVE STATE


ACTIVE STATE
────────────────────────────────────────────────────────
Microphone ON  →  VAD  →  Whisper STT  →  raw transcript
     │
     ▼
Text Splitter
  "open youtube and set volume to 50"
  ──▶ ["open youtube", "set volume to 50"]
     │
     ▼  (for each task in list)
LLM Router  (qwen3:4b via Ollama)
  System prompt  : persona + JSON schema + rules
  User message   : { user_input, user_name, preferred_city,
                     user_notes, conversation_history, session_id }
  LLM output     : { "action": "youtube",
                     "query": null,
                     "tts_response": "Opening YouTube." }
     │
     ├── action in HANDLER_REGISTRY
     │       │
     │       ▼
     │   handler_fn(query)  →  result string
     │       │
     │       └── SQLite: log to handler_logs + messages
     │
     └── action == "conversation"
             │
             ▼
         LLM generates tts_response (natural language)
             │
             └── SQLite: log to messages, append to history
     │
     ▼
TTS Engine.speak(tts_response)           ← non-blocking
     │
     └── 12-second follow-up listen window
               │
               ├── Negative / exit reply  →  SLEEP STATE
               └── New command  ──────────▶  Text Splitter (loop)


DATABASE WRITES (every turn)
────────────────────────────────────────────────────────
messages       : user_input, llm_json, handler_result, timings
handler_logs   : handler_name, success, execution_ms
memory         : upsert on any memory.save action
sessions       : update total_turns, total_actions
error_log      : on any exception with stack trace
```

---

## 4. Module Reference

| File | Responsibility |
|------|----------------|
| `main.py` | Entry point. Orchestrates the main loop. Wires all modules together. |
| `audio.py` | `AudioRecorder` (VAD + sounddevice), `WakeWordDetector` (SVM + regex), `SpeechToText` (Whisper) |
| `llm_router.py` | `LLMRouter` — builds context payload, calls Ollama, parses and validates JSON response |
| `handlers.py` | All 13 handler functions + `HandlerRegistry` dispatcher |
| `tts.py` | `TTSEngine` — non-blocking, queue-driven, interruptible Edge-TTS + pygame playback |
| `local_db.py` | `Database` — SQLite init, all write/read helpers, session management |
| `memory.py` | `MemoryStore` — thin wrapper over `local_db.py` for key-value user memory |
| `config.py` | All constants, paths, voice config, handler mappings, wake words |
| `utils.py` | `TextSplitter`, `sanitise_for_tts`, `is_garbage`, `remove_emojis`, misc helpers |

---

## 5. LLM JSON Schema

Every LLM response **must** be a raw JSON object — no markdown, no preamble:

```json
{
  "action":       "handler_name | conversation",
  "query":        "parameter extracted for the handler, or 'none'",
  "tts_response": "what the TTS engine speaks aloud"
}
```

### Action values

| `action` | Handler triggered | `query` carries |
|----------|-------------------|-----------------|
| `youtube` | YouTube handler | search term or `null` |
| `spotify` | Spotify handler | song/artist/intent |
| `telegram` | Telegram handler | `null` |
| `browser` | Browser handler | `chrome\|brave\|edge` + optional URL |
| `whatsapp` | WhatsApp handler | `null` |
| `google` | Google Search handler | search query |
| `system` | System Control handler | `volume:60\|brightness:+20\|lock` etc. |
| `filesystem` | File/Folder handler | file or folder name |
| `weather` | Weather handler | city name or `null` |
| `timer` | Timer handler | `"5 minutes"` |
| `reminder` | Reminder handler | `"20 minutes:drink water"` |
| `calculator` | Calculator handler | math expression |
| `memory` | Memory handler | `"save:user_name:Anurag"` or `"recall:all"` |
| `conversation` | No handler — LLM speaks directly | `"none"` |

### Example responses

```json
{ "action": "spotify",     "query": "sad songs",          "tts_response": "Playing sad songs on Spotify."          }
{ "action": "system",      "query": "volume:60",           "tts_response": "Volume set to 60 percent."              }
{ "action": "weather",     "query": "Hyderabad",           "tts_response": "Checking weather for Hyderabad."        }
{ "action": "timer",       "query": "10 minutes",          "tts_response": "Timer set for 10 minutes."              }
{ "action": "calculator",  "query": "sqrt(144)",           "tts_response": "Computing that."                        }
{ "action": "memory",      "query": "save:user_name:Anurag","tts_response": "Got it. I'll call you Anurag."         }
{ "action": "conversation","query": "none",                "tts_response": "TCP is reliable; UDP just fires packets."}
```

---

## 6. Action Handlers

### YouTube
- `intent: open` → `webbrowser.open("https://youtube.com")`
- `intent: search` → `webbrowser.open(youtube_search_url(query))`
- `intent: play` → searches and auto-clicks the first result via `pyautogui`

### Spotify
- Uses `pyautogui` hotkeys to control the native Spotify desktop app.
- `play <query>` → focuses Spotify search bar → types query → Enter.
- `pause / resume` → `pyautogui.press('playpause')`.
- `skip` → `pyautogui.press('nexttrack')`.
- Falls back to `os.startfile("spotify:")` if app not running.

### Telegram
- `subprocess.Popen(TELEGRAM_EXE_PATH)`.
- Falls back to Start Menu shortcut search if path not found.

### Browser
- Resolves `chrome / brave / edge` to known exe paths.
- Falls back to `webbrowser.open()` with default browser.
- Supports `navigate` intent to open a specific URL directly.

### WhatsApp
- Tries native app via `os.system("start whatsapp:")`.
- Falls back to `https://web.whatsapp.com`.

### Google Search
- `webbrowser.open(f"https://google.com/search?q={urllib.parse.quote(query)}")`.

### System Controls
- **Volume**: `pycaw` → `IAudioEndpointVolume.SetMasterVolumeLevelScalar()`.
- **Brightness**: `screen-brightness-control` → `sbc.set_brightness()`.
- **Lock**: `ctypes.windll.user32.LockWorkStation()`.
- **Sleep**: PowerShell `SetSuspendState`.
- **Shutdown / Restart**: `subprocess.run(["shutdown", ...])`.
- **Screenshot**: PowerShell `System.Windows.Forms` bitmap capture.
- **Dark/Light mode**: Registry key `AppsUseLightTheme`.

### File / Folder Search
- `subprocess.run(["cmd", "/c", "dir /s /b ..."])` — fast Windows dir search.
- Searches Desktop, Documents, Downloads, OneDrive, D:\\ in order.
- Opens with `os.startfile()` or `explorer.exe`.

### Weather
- HTTP GET to `https://wttr.in/{city}?format=3`.
- Uses `preferred_city` from user memory if no city in query.
- Fallback city: `Hyderabad`.

### Timer
- `threading.Thread(target=sleep_then_speak, daemon=True)`.
- Registers in `timer_reminder_log` table on SQLite.
- Fires `tts.speak("Time's up!")` from the background thread.

### Reminder
- Same threading model as Timer.
- Parses `"N minutes:message"` from query field.
- Speaks the reminder message when the thread fires.

### Calculator
- Translates natural language to expression: `"square root of 144"` → `sqrt(144)`.
- Safe `eval()` with a whitelist namespace: only `math.*` names allowed.
- Blocks `import`, `exec`, `__`, `open` at the expression level.

### Memory
- `save:key:value` → upserts to `user_memory` SQLite table.
- `recall:all` → returns formatted string of all saved facts.
- `forget_all` → deletes all rows for this device from `user_memory`.
- Changes are immediately injected into the LLM system prompt on next turn.

---

## 7. Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| OS | Windows 10 | Windows 11 |
| CPU | Intel i5 / Ryzen 5 | Intel i7 / Ryzen 7 |
| RAM | 8 GB | 16 GB |
| GPU | NVIDIA GTX 1060 (6 GB VRAM) | RTX 3060+ |
| CUDA | 11.8 | 12.x |
| Storage | 10 GB free | 20 GB free |
| Microphone | Any USB or built-in | Dedicated USB (reduces VAD noise) |

### VRAM breakdown

| Model | VRAM used |
|-------|-----------|
| Whisper `small.en` (int8_float16) | ~1.0 GB |
| Ollama `qwen3:4b` | ~3.5 GB |
| **Total** | **~4.5 GB** |

A 6 GB VRAM card (GTX 1060, RTX 3060) runs both models simultaneously without offloading.

---

## 8. Installation

### Step 1 — Clone

```bash
git clone https://github.com/yourname/max-assistant.git
cd max-assistant
```

### Step 2 — Python environment

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
```

### Step 3 — CUDA PyTorch

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Step 4 — Python dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt`**

```text
faster-whisper>=1.0.0
edge-tts>=6.1.9
pygame>=2.5.0
sounddevice>=0.4.6
numpy>=1.24.0
scipy>=1.10.0
webrtcvad>=2.0.10
requests>=2.28.0
pygetwindow>=0.0.9
screen-brightness-control>=0.23.0
psutil>=5.9.0
pyperclip>=1.8.2
pyautogui>=0.9.54
pycaw>=20240210
librosa>=0.10.0
scikit-learn>=1.3.0
```

### Step 5 — Ollama

```bash
# Download from https://ollama.com/download
# Then pull the model:
ollama pull qwen3:4b

# Verify it's running:
ollama list
```

### Step 6 — Wake word model

Place your trained `max_wakeword.pkl` in the project root, or set `WAKE_WORD_MODEL_PATH` in `config.py` to its full path.

If you don't have one, the system automatically falls back to text-regex wake word detection.

### Step 7 — Database initialisation

The SQLite database is created automatically on first run. To create it manually:

```bash
python local_db.py --init
```

This creates `~/.max_assistant/max_v3.db` with all tables and indexes.

---

## 9. Configuration

All configuration lives in `config.py`. Key settings:

```python
# ── Identity ─────────────────────────────────────────
WAKE_WORDS          = ["max", "hey max", "okay max"]
WAKE_WORD_MODEL     = "max_wakeword.pkl"
WAKE_WORD_THRESHOLD = 0.72

# ── Ollama ───────────────────────────────────────────
OLLAMA_HOST         = "http://localhost:11434"
OLLAMA_MODEL        = "qwen3:4b"
OLLAMA_TIMEOUT_S    = 60
OLLAMA_TEMPERATURE  = 0.85
OLLAMA_TOP_P        = 0.9
OLLAMA_MAX_TOKENS   = 150      # JSON responses are short

# ── Audio ────────────────────────────────────────────
SAMPLE_RATE         = 16000
VAD_AGGRESSIVENESS  = 3        # 0 (least) … 3 (most aggressive)
VAD_FRAME_MS        = 30
WAKE_LISTEN_TIMEOUT = 3.0      # seconds to listen in sleep state
FOLLOW_UP_TIMEOUT   = 12.0     # seconds to wait after speaking

# ── Whisper ──────────────────────────────────────────
WHISPER_MODEL       = "small.en"
WHISPER_DEVICE      = "cuda"
WHISPER_COMPUTE     = "int8_float16"

# ── TTS ──────────────────────────────────────────────
TTS_VOICE           = "en-US-GuyNeural"
TTS_RATE            = "+8%"
TTS_PITCH           = "-5Hz"

# ── Database ─────────────────────────────────────────
DB_PATH             = "~/.max_assistant/max_v3.db"

# ── App paths ────────────────────────────────────────
TELEGRAM_EXE        = r"C:\Users\{USER}\AppData\Roaming\Telegram Desktop\Telegram.exe"
DISCORD_EXE         = r"C:\Users\{USER}\AppData\Local\Discord\app-{VERSION}\Discord.exe"
VSCODE_EXE          = r"D:\VS Studio\Microsoft VS Code\Code.exe"
BRAVE_EXE           = r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"

# ── Defaults ─────────────────────────────────────────
DEFAULT_CITY        = "Hyderabad"
HISTORY_WINDOW      = 20       # max conversation turns to inject into LLM
```

---

## 10. Running M.A.X

```bash
# Activate environment
.venv\Scripts\activate

# Start Ollama (if not already running as a service)
ollama serve

# Run MAX
python main.py
```

**Expected startup output:**

```
══════════════════════════════════════════════════════
  🤖  M.A.X  v3.0  —  Modular Autonomous Executor
  Say 'Max' to wake up
══════════════════════════════════════════════════════
⏳ Loading Whisper model (small.en on CUDA)...
✅ Whisper loaded and warmed up
⏳ Loading wake word model...
✅ Wake word model loaded — listening for 'max'
✅ SQLite database ready — ~/.max_assistant/max_v3.db
✅ TTS engine online — en-US-GuyNeural
✅ Ollama reachable — qwen3:4b
🟡 SLEEPING — waiting for wake word...
```

**Exit**: say `"goodbye"` / `"shutdown"` or press `Ctrl+C`.

### Command-line flags

```bash
python main.py --debug          # verbose logging to console
python main.py --no-wake        # skip wake word, start active immediately
python main.py --tts-test       # run TTS self-test and exit
python main.py --db-path ./custom.db   # custom database location
```

---

## 11. Database Schema

M.A.X uses a single SQLite file at `~/.max_assistant/max_v3.db`.

### Tables

```
user_profiles        — device identity, preferences
user_memory          — key-value persistent memory (name, city, etc.)
user_notes           — append-only notes ("remember that X")
sessions             — one row per wake→sleep cycle
messages             — full interaction log (input, JSON, result, timings)
handler_logs         — per-handler execution records
wake_events          — wake word detection audit log
timer_reminder_log   — active timers and reminders (restart-safe)
error_log            — exception capture with stack traces
```

### Useful queries

```sql
-- Last 10 interactions
SELECT user_input_cleaned, llm_action, handler_result, created_at
FROM messages ORDER BY created_at DESC LIMIT 10;

-- Most used handlers
SELECT llm_action, COUNT(*) as uses
FROM messages WHERE llm_action != 'conversation'
GROUP BY llm_action ORDER BY uses DESC;

-- Average LLM response time
SELECT AVG(llm_duration_ms) as avg_ms FROM messages
WHERE llm_duration_ms IS NOT NULL;

-- All saved memory
SELECT key, value, updated_at FROM user_memory
ORDER BY updated_at DESC;

-- All errors today
SELECT error_type, error_message, created_at FROM error_log
WHERE DATE(created_at) = DATE('now') ORDER BY created_at DESC;
```

---

## 12. TTS Engine Deep Dive

The TTS engine (`tts.py`) is designed around three non-negotiable requirements:

**Non-blocking** — `tts.speak("text")` returns immediately. The main loop never waits for audio to finish before continuing.

**Queue-driven** — Multiple utterances queue up and play sequentially. Queue capacity is configurable (default: 12). Full queue drops the new item with a warning rather than blocking.

**Interruptible** — `tts.speak("new text", interrupt=True)` signals the worker thread via a threading.Event, stops pygame mid-playback, flushes the queue, and immediately starts the new utterance.

### Architecture internals

```
Main Thread                     TTS Worker Thread (daemon)
──────────────────────          ──────────────────────────────────
tts.speak("Hello")       ──▶   queue.get() → _TTSItem("Hello")
                                    │
tts.speak("Max online")  ──▶       │  asyncio.run(_generate_audio())
                                    │  → edge_tts.Communicate.save()
tts.speak("Stop!", int.) ──▶       │  → jarvis_tts_<id>.mp3
  _stop_event.set()               │
  pygame.mixer.stop()             │  pygame.mixer.music.load()
  queue ← INTERRUPT               │  pygame.mixer.music.play()
  _flush_queue()                  │
                                    │  poll: get_busy() + stop_event
  queue ← "Stop!"          ──▶   │  → stopped by stop_event
                                    │
                                    └── load("Stop!") → play
```

### Temp file lifecycle

Each utterance writes to `{tmp_dir}/max_tts_{item_id}.mp3`. The file is:
1. Written by `edge_tts.Communicate.save()`.
2. Loaded by `pygame.mixer.music.load()`.
3. Unloaded by `pygame.mixer.music.unload()` after playback.
4. Deleted by `Path.unlink()` with a 8-attempt retry loop (Windows file lock protection).

### Changing the voice

```python
from tts import TTSConfig, TTSEngine

# Indian English male voice
cfg = TTSConfig(voice="en-IN-PrabhatNeural", rate="+5%", pitch="+0Hz")
engine = TTSEngine(cfg)

# List all English voices
from tts import get_available_voices
for v in get_available_voices(filter_locale="en"):
    print(v["ShortName"], v["Gender"])
```

---

## 13. Adding a New Handler

Adding a new action takes four steps.

**Step 1** — Write the handler in `handlers.py`:

```python
def handle_notion(query: str) -> str:
    """
    Opens Notion to a specific page if query is provided,
    otherwise opens the Notion desktop app.
    """
    if not query or query == "null":
        try:
            subprocess.Popen(NOTION_EXE)
            return "Opening Notion."
        except FileNotFoundError:
            webbrowser.open("https://notion.so")
            return "Opening Notion in your browser."
    
    # Deep-link to a specific page by name
    encoded = urllib.parse.quote(query)
    webbrowser.open(f"https://www.notion.so/search?q={encoded}")
    return f"Searching Notion for {query}."
```

**Step 2** — Register it in the `HandlerRegistry` (still in `handlers.py`):

```python
HANDLER_REGISTRY: dict[str, Callable[[str], str]] = {
    "youtube":    handle_youtube,
    "spotify":    handle_spotify,
    # ... existing handlers ...
    "notion":     handle_notion,   # ← add this line
}
```

**Step 3** — Add it to the LLM system prompt in `llm_router.py` (the action list in the prompt):

```python
# Inside _build_system_prompt():
VALID_ACTIONS = [
    "youtube", "spotify", "telegram", "browser",
    "whatsapp", "google", "system", "filesystem",
    "weather", "timer", "reminder", "calculator",
    "memory", "notion",   # ← add here
    "conversation",
]
```

**Step 4** — Add path constant to `config.py` if needed:

```python
NOTION_EXE = rf"C:\Users\{USER}\AppData\Local\Programs\Notion\Notion.exe"
```

Done. No other files need to change. M.A.X will automatically route `"action": "notion"` from the LLM to your new function.

---

## 14. Troubleshooting

### "Whisper model loading fails"

```bash
# Verify CUDA is available to PyTorch
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
# Should print: True  12.x
```

If False: reinstall PyTorch with the correct CUDA index URL (see Step 3 of Installation).

---

### "Ollama connection refused"

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start it manually
ollama serve

# Verify model is pulled
ollama list | grep qwen3
```

---

### "pygame mixer init failed"

Usually caused by no audio output device being available, or a conflict with another application.

```bash
# List available audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"
```

Set `pygame_frequency` in `TTSConfig` to match your device's native sample rate (44100 or 48000).

---

### "VAD never triggers"

- Check microphone permissions in Windows Settings → Privacy → Microphone.
- Try lowering `VAD_AGGRESSIVENESS` from 3 to 2 in `config.py`.
- Verify the correct input device is selected:
  ```python
  import sounddevice as sd
  sd.default.device = [YOUR_MIC_INDEX, None]
  ```

---

### "LLM returns non-JSON text"

The `LLMRouter` has a JSON repair layer: it strips code fences, trims whitespace, and retries extraction with a targeted fallback prompt. If this still fails after two retries, it falls back to:

```json
{ "action": "conversation", "query": "none", "tts_response": "I didn't quite get that. Could you rephrase?" }
```

Increase `OLLAMA_MAX_TOKENS` if responses are being cut mid-JSON.

---

### "Edge-TTS: NoAudioReceived error"

Caused by the text being empty after sanitisation (e.g., a string that was entirely emoji), or a transient network issue with the Edge-TTS CDN endpoint.

M.A.X logs this to `error_log` and silently skips the utterance. The main loop continues normally.

---

### Wake word triggers too often (false positives)

1. Increase `WAKE_WORD_THRESHOLD` from `0.72` to `0.82` in `config.py`.
2. Retrain the SVM model with more negative examples.
3. Temporarily disable the audio model and rely on Whisper text-matching only by setting `WAKE_WORD_MODEL = None`.

---

## 15. Roadmap

| Priority | Feature | Status |
|----------|---------|--------|
| 🔥 High | Async interrupt architecture (cancel TTS mid-sentence on new voice input) | Planned |
| 🔥 High | Semantic intent routing via sentence-transformers (replace regex) | Planned |
| 🟡 Medium | Voice-defined workflow macros (`"save this as study mode"`) | Planned |
| 🟡 Medium | Declarative `@handler` plugin registry | Planned |
| 🟡 Medium | Supabase sync layer (optional cloud backup of memory + logs) | Planned |
| 🟢 Low | Proactive context awareness (clipboard watcher, notification reader) | Idea |
| 🟢 Low | Web dashboard for session analytics and memory editing | Idea |
| 🟢 Low | Multi-language support (Hindi, Telugu) | Idea |

---

## License

MIT — build it, break it, ship it.

---

## Credits

Built by Anurag. Powered by:
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — OpenAI Whisper on CUDA
- [Ollama](https://ollama.com) — local LLM inference
- [edge-tts](https://github.com/rany2/edge-tts) — Microsoft Neural TTS, no API key
- [webrtcvad](https://github.com/wiseman/py-webrtcvad) — Voice Activity Detection
- [pycaw](https://github.com/AndreMiras/pycaw) — Windows Core Audio API

---

*"Faster than Google, better looking."*