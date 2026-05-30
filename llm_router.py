"""
M.A.X v4 — LLM Router (Ollama / qwen3:4b)

Sends user text + memory + history to the local Ollama instance.
Expects a strict JSON response:
{
    "action":       "youtube" | "spotify" | "conversation" | …,
    "query":        "extracted query or 'none'",
    "tts_response": "what MAX says aloud"
}

Falls back to a deterministic response on timeout / parse failure.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional, Tuple

import requests

from config import CONFIG, OllamaConfig

logger = logging.getLogger("max.llm")

# ── Known handler names — used to validate the action field ──────────────────
KNOWN_ACTIONS = {
    "youtube", "spotify", "telegram", "chrome", "brave", "edge",
    "whatsapp", "gmail", "notepad", "email_send", "calendar_list", "calendar_create", "notes_create",
    "google_search", "volume", "brightness", "power",
    "file_search", "weather", "timer", "reminder", "calculator",
    "memory_save", "memory_recall", "close_control", "conversation",
}

_REQUIRED_ROUTE_KEYS = ("action", "query", "tts_response")
_MAX_TTS_RESPONSE_LEN = 500

# ── System prompt ─────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
You are MAX, a fast and precise voice assistant router.
Your ONLY job is to output a single raw JSON object — no markdown, no
explanation, nothing else.

SCHEMA (must match exactly):
{
  "action":       "<handler_name or conversation>",
  "query":        "<extracted parameter, or none>",
  "tts_response": "<what you say aloud to the user>"
}

VALID actions:
  youtube        — open / search / play a YouTube video
  spotify        — play / pause / skip / search music
  telegram       — open Telegram desktop app
  gmail          — open/search/compose in Gmail
  notepad        — open Notepad text editor
  email_send     — send an email via connector (query = request/details)
  calendar_list  — list calendar events (query = this week / today / tomorrow)
  calendar_create— create calendar event (query = event details)
  notes_create   — create/save a note (query = note content)
  chrome         — open Chrome browser (query = URL or search term)
  brave          — open Brave browser
  edge           — open Edge browser
  whatsapp       — open WhatsApp
  google_search  — web search
  volume         — volume control  (query: up | down | mute | <0-100>)
  brightness     — brightness      (query: up | down | <0-100>)
  power          — system power    (query: lock | sleep | shutdown | restart)
  file_search    — find and open a local file (query = filename)
  weather        — weather info    (query = city name, or none for default)
  timer          — set a timer     (query = "30 seconds" / "5 minutes" etc.)
  reminder       — set a reminder  (query = "<time> to <message>")
  calculator     — math expression (query = expression)
  memory_save    — save a fact     (query = "key=value")
  memory_recall  — recall a fact   (query = key)
  close_control  — close/stop app or media (query = original close/stop request)
  conversation   — general Q&A / chat

RULES:
- Return ONLY the JSON object. No backticks, no commentary.
- tts_response must be one short natural sentence.
- If unsure, use action = "conversation".
- For normal chat requests (explain, summarize, draft, rewrite, plan, compare,
  analyze, design, coding help, etc.), ALWAYS use action = "conversation".
- Use file_search ONLY when user explicitly asks to find/open a local file or
  folder. Do not use file_search for writing/editing requests that merely
  mention the word "file".
- For conversation:
  - query should contain the user's full request (never empty).
  - tts_response should be a direct answer starter, not "I'll help you" or a
    question that repeats the user prompt.
"""

_NON_FILE_INTENT_HINTS = (
    "rewrite", "summarize", "explain", "draft", "create", "design", "analyze",
    "analyse", "compare", "propose", "plan", "synonym", "synonyms", "budget",
    "architecture", "strategy", "pipeline", "test", "tests", "edge case",
    "question", "questions", "who", "what", "why", "how",
)

_GENERIC_NON_ANSWER_PATTERNS = (
    r"^i(?:\s+will|[' ]ll)?\s+help\b",
    r"^sure[,.\s]+i(?:\s+will|[' ]ll)?\s+help\b",
    r"^i(?:\s+will|[' ]ll)?\s+(?:design|create|draft|write|explain|show)\b",
    r"^i(?:\s+have|[' ]ve)\s+rewritten\b",
    r"^what would you like",
    r"^could you (?:please )?(?:clarify|specify)",
    r"^how can i help",
    r"can't reach my brain",
    r"is ollama running\??",
    r"something went wrong on my end",
)

_UNIT_CONVERSION_RE = re.compile(
    r"\b-?\d+(?:\.\d+)?\s*[a-zA-Z]+\s*(?:to|in)\s*[a-zA-Z]+\b",
    re.IGNORECASE,
)
_CLOSE_CONTROL_RE = re.compile(
    r"^\s*(?:close|stop|exit|quit|terminate|shut(?:\s+down)?|turn\s+off|pause|end)\b",
    re.IGNORECASE,
)
_SEARCH_FOLLOWUP_RE = re.compile(
    r"^\s*(?:show\s+more|more\s+results|next\s+page|show\s+next)\b",
    re.IGNORECASE,
)


# ── Route result dataclass ────────────────────────────────────────────────────

class RouteResult:
    __slots__ = ("action", "query", "tts_response", "raw")

    def __init__(self, action: str, query: str, tts_response: str, raw: str = "") -> None:
        self.action       = action
        self.query        = query
        self.tts_response = tts_response
        self.raw          = raw

    def __repr__(self) -> str:
        return (
            f"RouteResult(action={self.action!r}, "
            f"query={self.query!r}, tts={self.tts_response!r})"
        )


# ── LLM Router ────────────────────────────────────────────────────────────────

class LLMRouter:
    """
    Sends a user command to Ollama and parses the JSON response.

    Usage
    -----
    router = LLMRouter()
    result = router.route("play some lofi music", context_string)
    """

    def __init__(self, cfg: OllamaConfig = CONFIG.ollama) -> None:
        self._cfg     = cfg
        self._api_url = f"{cfg.base_url}/api/generate"
        self._session = requests.Session()

    # ── Public API ────────────────────────────────────────────────────────────

    def route(self, user_text: str, context: str = "") -> RouteResult:
        """
        Route a single command.

        Parameters
        ----------
        user_text : the cleaned command string
        context   : memory + history string from LocalDB.build_context_string()
        """
        prompt = self._build_prompt(user_text, context)

        try:
            raw = self._call_ollama(prompt)
        except requests.exceptions.ConnectionError:
            logger.error("Ollama is not running.")
            return self._fallback("I can't reach my brain right now. Is Ollama running?")
        except requests.exceptions.Timeout:
            logger.error("Ollama timed out.")
            return self._fallback("That took too long. Please try again.")
        except Exception as exc:
            logger.error("LLM call error: %s", exc)
            return self._fallback("Something went wrong on my end.")

        parsed = self._parse(raw)
        return self._postprocess(parsed, user_text=user_text, context=context)

    def is_online(self) -> bool:
        """Quick health-check: is Ollama reachable?"""
        try:
            resp = self._session.get(
                f"{self._cfg.base_url}/api/tags", timeout=3
            )
            return resp.status_code == 200
        except Exception:
            return False

    # ── Internal ──────────────────────────────────────────────────────────────

    def _build_prompt(self, user_text: str, context: str) -> str:
        parts = [_SYSTEM_PROMPT]
        if context:
            parts.append(context)
        parts.append(f"\nUser command: {user_text}\n\nJSON:")
        return "\n".join(parts)

    @staticmethod
    def _extract_ollama_text(data: Dict[str, Any]) -> str:
        response = str(data.get("response", "")).strip()
        if response:
            return response

        # Defensive fallback for Ollama/model combos that still return content
        # only in `thinking` despite think=false.
        thinking = str(data.get("thinking", "")).strip()
        if thinking:
            logger.debug("Ollama returned empty `response`; using `thinking` field.")
            return thinking

        logger.warning(
            "Ollama returned empty output (done_reason=%r).",
            data.get("done_reason"),
        )
        return ""

    def _call_ollama(self, prompt: str) -> str:
        payload = {
            "model":  self._cfg.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            # qwen3 models may emit JSON into `thinking` unless disabled.
            "think": False,
            "options": {
                "temperature": self._cfg.temperature,
                "num_predict": self._cfg.max_tokens,
            },
        }
        resp = self._session.post(
            self._api_url,
            json=payload,
            timeout=self._cfg.timeout,
        )
        resp.raise_for_status()
        return self._extract_ollama_text(resp.json())

    @staticmethod
    def _looks_like_non_answer(reply: str, user_text: str) -> bool:
        lowered = reply.lower().strip()
        user_lower = user_text.lower().strip()
        if not lowered:
            return True

        if any(re.search(p, lowered) for p in _GENERIC_NON_ANSWER_PATTERNS):
            return True

        # Placeholder response instead of actual content.
        if user_lower.startswith("summarize") and "summary" in lowered:
            has_list_shape = ("- " in reply) or ("1." in reply) or ("•" in reply)
            if not has_list_shape:
                return True

        if "rewrite" in user_lower and "politely" in user_lower:
            if "rewritten your request" in lowered:
                return True

        user_norm = re.sub(r"\W+", " ", user_text.lower()).strip()
        reply_norm = re.sub(r"\W+", " ", lowered).strip()
        if user_norm and reply_norm == user_norm:
            return True

        return False

    @staticmethod
    def _is_explicit_file_request(user_text: str) -> bool:
        lowered = user_text.lower().strip()

        explicit_patterns = (
            r"\b(find|search|locate|open|show)\b.{0,50}\b(file|folder|document|pdf|docx|txt|ppt|pptx|xls|xlsx|image|photo|video)\b",
            r"\b(file|folder|document)\b.{0,20}\b(named|called)\b",
            r"\b(open|find|search|locate)\b.{0,35}\.[a-z0-9]{1,5}\b",
        )
        if any(re.search(p, lowered) for p in explicit_patterns):
            return True

        if any(hint in lowered for hint in _NON_FILE_INTENT_HINTS):
            return False

        return False

    @staticmethod
    def _is_unit_conversion_request(user_text: str) -> bool:
        return bool(_UNIT_CONVERSION_RE.search(user_text.strip()))

    @staticmethod
    def _force_destination_action(user_text: str) -> Optional[tuple[str, str]]:
        """
        Deterministic overrides for app destinations when the LLM is unsure.
        """
        lowered = user_text.lower().strip()

        if lowered in {"notepad", "note pad"} or re.search(
            r"\b(open|launch|start)\b.*\b(note\s*pad|notepad)\b",
            lowered,
        ):
            return ("notepad", "none")

        if lowered == "gmail" or re.search(
            r"\b(open|launch|start|check)\b.*\bgmail\b",
            lowered,
        ):
            return ("gmail", "none")

        if re.search(r"\b(compose|draft|send)\b.*\b(gmail|email)\b", lowered):
            return ("gmail", user_text)

        return None

    @staticmethod
    def _force_media_action(user_text: str) -> Optional[tuple[str, str]]:
        lowered = user_text.lower().strip()
        if not lowered:
            return None

        youtube_alias = r"(?:youtube|you\s*tube|you\s*too|u\s*tube|yt|you+t+u+b+e+)"
        spotify_alias = r"(?:spotify|spoti\s*fy)"

        if re.search(youtube_alias, lowered):
            if re.search(r"\b(play|search|find)\b", lowered):
                query = re.sub(r"^\s*(?:play|search|find)\s+", "", user_text, flags=re.IGNORECASE).strip()
                query = re.sub(
                    rf"\s+(?:on|in)\s+{youtube_alias}\b.*$",
                    "",
                    query,
                    flags=re.IGNORECASE,
                ).strip(" .,:;?!")
                if query:
                    return ("youtube", query)
            if re.search(r"\b(open|show|launch|start|go(?:\s+to)?)\b", lowered):
                return ("youtube", "none")
            if re.fullmatch(rf"\s*{youtube_alias}\s*", lowered):
                return ("youtube", "none")

        if re.search(spotify_alias, lowered):
            if re.search(r"\b(play|search|find)\b", lowered):
                query = re.sub(r"^\s*(?:play|search|find)\s+", "", user_text, flags=re.IGNORECASE).strip()
                query = re.sub(
                    rf"\s+(?:on|in)\s+{spotify_alias}\b.*$",
                    "",
                    query,
                    flags=re.IGNORECASE,
                ).strip(" .,:;?!")
                if query:
                    return ("spotify", query)
            if re.search(r"\b(open|show|launch|start|go(?:\s+to)?)\b", lowered):
                return ("spotify", "none")
            if re.fullmatch(rf"\s*{spotify_alias}(?:\s+music)?\s*", lowered):
                return ("spotify", "music")

        if re.search(r"^\s*play\b", lowered) and re.search(r"\b(music|song|songs|playlist|track|tracks)\b", lowered):
            query = re.sub(r"^\s*play\s+", "", user_text, flags=re.IGNORECASE).strip(" .,:;?!")
            return ("spotify", query or "music")

        if re.search(r"^\s*(?:next|skip)\b.*\b(song|track)\b", lowered):
            return ("spotify", "next")

        return None

    @staticmethod
    def _force_connector_action(user_text: str) -> Optional[tuple[str, str]]:
        """
        Deterministic overrides for connector-backed API tasks.
        """
        lowered = user_text.lower().strip()

        if re.search(
            r"\b(what(?:'s| is)|show|list|check)\b.*\b(calendar|schedule)\b",
            lowered,
        ):
            return ("calendar_list", user_text)

        if re.search(r"\b(calendar|schedule)\b.*\b(this week|today|tomorrow|next week)\b", lowered):
            if not re.search(r"\b(create|add|schedule|set)\b.*\b(event|meeting)\b", lowered):
                return ("calendar_list", user_text)

        if re.search(r"\b(send|write|draft)\b.*\b(email|mail)\b", lowered):
            return ("email_send", user_text)

        if re.search(r"\b(create|add|schedule|set)\b.*\b(calendar|event|meeting)\b", lowered):
            return ("calendar_create", user_text)

        if re.search(r"\b(note|notes)\b", lowered) and re.search(
            r"\b(create|save|write|add|remember|store)\b",
            lowered,
        ):
            return ("notes_create", user_text)

        return None

    @staticmethod
    def _force_memory_action(user_text: str) -> Optional[tuple[str, str]]:
        lowered = user_text.lower().strip()

        save_match = re.search(
            r"\bremember(?:\s+that)?(?:\s+my)?\s+(.+?)\s+is\s+(.+)$",
            user_text,
            flags=re.IGNORECASE,
        )
        if save_match:
            key = save_match.group(1).strip(" .,:;?!").lower()
            value = save_match.group(2).strip(" .,:;?!")
            if key.startswith("the "):
                key = key[4:].strip()
            if key and value:
                return ("memory_save", f"{key}={value}")

        recall_match = re.search(
            r"\bwhat(?:'s| is)\s+my\s+(.+?)(?:\?|$)",
            user_text,
            flags=re.IGNORECASE,
        )
        if recall_match:
            key = recall_match.group(1).strip(" .,:;?!").lower()
            if key:
                return ("memory_recall", key)

        if re.search(r"\brecall\s+my\s+(.+)$", lowered):
            key = re.sub(r"^\s*recall\s+my\s+", "", lowered).strip(" .,:;?!")
            if key:
                return ("memory_recall", key)

        return None

    @staticmethod
    def _extract_search_query(user_text: str) -> str:
        text = (user_text or "").strip()
        if not text:
            return ""

        match = re.search(r"\bsearch(?:\s+(?:for|about))?\s+(.+)$", text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,:;?!")

        match = re.search(r"\bgoogle\s+(?:for|search)\s+(.+)$", text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,:;?!")

        return ""

    @staticmethod
    def _extract_last_search_query_from_context(context: str) -> str:
        if not context:
            return ""

        lines = [line.strip() for line in context.splitlines() if line.strip()]
        for line in reversed(lines):
            if not line.lower().startswith("user:"):
                continue
            user_text = line.split(":", 1)[1].strip()
            query = LLMRouter._extract_search_query(user_text)
            if query:
                return query
        return ""

    @staticmethod
    def _force_utility_action(user_text: str, context: str) -> Optional[tuple[str, str]]:
        lowered = user_text.lower().strip()
        if not lowered:
            return None

        if (
            re.search(r"\b(actually|change|update|make it|reschedule)\b", lowered)
            and re.search(r"\b(day after|tomorrow|today|\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", lowered)
            and "reminder" in (context or "").lower()
        ):
            return ("reminder", user_text)

        if "weather" in lowered:
            city_match = re.search(r"\b(?:in|for)\s+([A-Za-z][A-Za-z\s]{1,40})\??$", user_text, flags=re.IGNORECASE)
            city = city_match.group(1).strip() if city_match else "none"
            return ("weather", city)

        if "reminder" in lowered or re.search(r"\bremind\s+me\b", lowered):
            cleaned = re.sub(
                r"^\s*(?:set\s+)?(?:a\s+)?reminder\s*(?:for|at|to)?\s*",
                "",
                user_text,
                flags=re.IGNORECASE,
            ).strip(" .,:;?!")
            return ("reminder", cleaned or "none")

        if "timer" in lowered:
            cleaned = re.sub(
                r"^\s*(?:set\s+)?(?:a\s+)?timer\s*(?:for)?\s*",
                "",
                user_text,
                flags=re.IGNORECASE,
            ).strip(" .,:;?!")
            return ("timer", cleaned or "none")

        if _SEARCH_FOLLOWUP_RE.match(lowered):
            last_query = LLMRouter._extract_last_search_query_from_context(context)
            if last_query:
                return ("google_search", last_query)

        search_query = LLMRouter._extract_search_query(user_text)
        if search_query and not re.search(r"\b(youtube|spotify|gmail|calendar|file)\b", lowered):
            return ("google_search", search_query)

        if lowered in {"google", "google search"}:
            return ("google_search", "none")

        return None

    @staticmethod
    def _force_close_control_action(user_text: str) -> Optional[tuple[str, str]]:
        lowered = user_text.lower().strip()
        if not lowered:
            return None

        if not _CLOSE_CONTROL_RE.search(lowered):
            return None

        # Let explicit power intents continue to the power handler.
        if re.search(r"\b(shutdown|restart|sleep|lock)\b", lowered):
            return None

        # Avoid hijacking timer/reminder control phrases.
        if re.search(r"\b(timer|reminder)\b", lowered):
            return None

        target_hints = (
            r"\b(youtube|you\s*tube|you\s*too|yt|spotify|telegram|whatsapp|gmail|"
            r"notepad|note\s*pad|chrome|brave|edge|music|song|songs|video|videos|"
            r"it|that|this|app|application|window)\b"
        )
        if re.search(target_hints, lowered):
            return ("close_control", user_text)

        if lowered in {"close", "stop", "exit", "quit", "pause", "turn off"}:
            return ("close_control", user_text)

        return None

    @staticmethod
    def _try_budget_response(query: str) -> str:
        lowered = query.lower()
        if "budget" not in lowered or "salary" not in lowered:
            return ""

        salary_match = re.search(r"(\d[\d,]*)", query)
        if not salary_match:
            return ""

        salary = int(salary_match.group(1).replace(",", ""))
        if salary <= 0:
            return ""

        categories_match = re.search(r"\bwith\b(.+)$", lowered)
        if not categories_match:
            return ""

        raw_categories = categories_match.group(1)
        tokens = re.split(r",|\band\b", raw_categories)
        categories = [t.strip() for t in tokens if t.strip()]
        if not categories:
            return ""

        pct_defaults = {
            "rent": 30,
            "food": 20,
            "savings": 30,
            "emergencies": 10,
            "transport": 10,
            "utilities": 10,
        }

        allocations: list[tuple[str, int]] = []
        used = 0
        for cat in categories:
            pct = pct_defaults.get(cat, 10)
            amt = int(round(salary * (pct / 100.0)))
            allocations.append((cat, amt))
            used += amt

        remainder = salary - used
        if remainder > 0:
            allocations.append(("miscellaneous", remainder))

        parts = [f"{name.capitalize()} Rs.{amt:,}" for name, amt in allocations]
        joined = "; ".join(parts)
        return f"Monthly budget for Rs.{salary:,}: {joined}."

    @staticmethod
    def _try_polite_rewrite(query: str) -> str:
        lowered = query.lower()
        if "rewrite" not in lowered or "politely" not in lowered:
            return ""

        # Prefer text that comes after "politely".
        match = re.search(r"rewrite(?:\s+this)?\s+politely[.:]?\s*(.+)$", query, re.IGNORECASE)
        target = match.group(1).strip() if match else ""

        # If user gave two clauses like "rewrite this politely. Send me the file now"
        if not target and "." in query:
            parts = [p.strip() for p in query.split(".") if p.strip()]
            if len(parts) >= 2:
                target = parts[-1]

        if not target:
            return "Please share the sentence you want me to rewrite politely."

        target = target.strip(" \"'")
        if not target:
            return "Please share the sentence you want me to rewrite politely."

        target = target.rstrip(".!?")
        first = target[0].lower() + target[1:] if len(target) > 1 else target.lower()
        return f"Could you please {first}?"

    def _retry_conversation_response(self, user_text: str, context: str) -> str:
        retry_rules = (
            "EXTRA CONVERSATION RULES:\n"
            "- For action='conversation', tts_response must contain the actual answer.\n"
            "- Do not say what you will do; do it directly.\n"
            "- If user asks for plan/list/strategy/comparison, include concise numbered points.\n"
            "- If user asks to rewrite text, return the rewritten text directly.\n"
            "- If user asks for a summary, include the actual bullet points, not a placeholder sentence.\n"
        )
        parts = [_SYSTEM_PROMPT, retry_rules]
        if context:
            parts.append(context)
        parts.append(f"\nUser command: {user_text}\n\nJSON:")
        retry_prompt = "\n".join(parts)

        try:
            raw = self._call_ollama(retry_prompt)
            parsed = self._parse(raw)
            return parsed.tts_response.strip()
        except requests.exceptions.ConnectionError:
            logger.error("Ollama is not running during conversation retry.")
        except requests.exceptions.Timeout:
            logger.error("Conversation retry timed out.")
        except Exception as exc:
            logger.error("Conversation retry failed: %s", exc)
        return ""

    def _postprocess(self, parsed: RouteResult, user_text: str, context: str) -> RouteResult:
        action = parsed.action
        query = parsed.query.strip()
        tts = parsed.tts_response.strip()

        forced_memory = self._force_memory_action(user_text)
        if forced_memory:
            forced_action, forced_query = forced_memory
            if action != forced_action or not query or query.lower() in {"none", "null"}:
                action, query = forced_action, forced_query
                tts = ""

        forced_media = self._force_media_action(user_text)
        if forced_media:
            forced_action, forced_query = forced_media
            if action != forced_action or not query or query.lower() in {"none", "null"}:
                action, query = forced_action, forced_query
                tts = ""

        forced_connector = self._force_connector_action(user_text)
        if forced_connector:
            forced_action, forced_query = forced_connector
            if action != forced_action or not query or query.lower() in {"none", "null"}:
                action, query = forced_action, forced_query
                tts = ""

        forced_utility = self._force_utility_action(user_text, context)
        if forced_utility:
            forced_action, forced_query = forced_utility
            if (
                forced_action == "reminder"
                or action not in {
                    "email_send", "calendar_list", "calendar_create", "notes_create",
                    "power", "close_control", "memory_save", "memory_recall",
                }
            ):
                action, query = forced_action, forced_query
                tts = ""

        forced_destination = self._force_destination_action(user_text)
        if forced_destination and action not in {
            "gmail", "notepad", "email_send", "calendar_list", "calendar_create", "notes_create"
        }:
            action, query = forced_destination
            tts = ""

        forced_close_control = self._force_close_control_action(user_text)
        if forced_close_control:
            action, query = forced_close_control
            tts = ""

        if action == "file_search" and not self._is_explicit_file_request(user_text):
            logger.info(
                "Route correction: file_search -> conversation for non-file request: %r",
                user_text,
            )
            action = "conversation"
            query = user_text
            # Discard file-search phrasing from initial route so conversation
            # retry can generate a proper answer.
            tts = ""

        if action == "calculator" and self._is_unit_conversion_request(user_text):
            # Preserve source utterance so calculator handler can do proper
            # unit conversion instead of relying on possibly wrong rewritten math.
            query = user_text

        if action == "conversation":
            if not query or query.lower() in {"none", "null"}:
                query = user_text

            query_lower = query.lower()
            deterministic_rewrite = self._try_polite_rewrite(query)
            deterministic_budget = self._try_budget_response(query)
            missing_summary_source = (
                "summarize" in query_lower
                and "text" in query_lower
                and ":" not in query
                and "\"" not in query
                and len(query.split()) <= 16
            )
            if deterministic_rewrite:
                tts = deterministic_rewrite
            elif deterministic_budget:
                tts = deterministic_budget
            elif missing_summary_source:
                tts = (
                    "Please share the text you want summarized, and I will return "
                    "3 bullet points plus 2 follow-up questions."
                )
            elif self._looks_like_non_answer(tts, query):
                improved = self._retry_conversation_response(query, context)
                if improved and not self._looks_like_non_answer(improved, query):
                    tts = improved
                else:
                    tts = "I did not get a clear answer for that. Please try again."

        if not tts:
            tts = self._default_tts_for_action(action, query)
        if not tts:
            tts = "I didn't catch that clearly. Please try again."

        logger.info("Final route: action=%s query=%r", action, query)
        return RouteResult(action=action, query=query, tts_response=tts, raw=parsed.raw)

    @staticmethod
    def _normalise_action(raw: Any) -> str:
        return str(raw if raw is not None else "conversation").lower().strip()

    @staticmethod
    def _normalise_query(raw: Any) -> str:
        query = str(raw if raw is not None else "none").strip()
        return query or "none"

    @staticmethod
    def _normalise_tts(raw: Any, action: str) -> str:
        tts = str(raw if raw is not None else "").strip()
        if not tts:
            tts = f"Sure, {action} on it."
        if len(tts) > _MAX_TTS_RESPONSE_LEN:
            tts = tts[:_MAX_TTS_RESPONSE_LEN].rstrip() + "..."
        return tts

    @staticmethod
    def _default_tts_for_action(action: str, query: str) -> str:
        q = (query or "").strip()
        q_lower = q.lower()

        if action == "youtube":
            if not q or q_lower in {"none", "open"}:
                return "Opening YouTube."
            return f"Searching YouTube for {q}."

        if action == "spotify":
            if not q or q_lower in {"none", "open"}:
                return "Opening Spotify."
            if q_lower in {"next", "skip"}:
                return "Skipping to the next song on Spotify."
            if q_lower in {"pause", "stop"}:
                return "Pausing Spotify."
            return f"Playing {q} on Spotify."

        if action == "google_search":
            if not q or q_lower in {"none"}:
                return "Opening Google."
            return f"Searching Google for {q}."

        if action == "weather":
            return "Checking the weather."

        if action == "timer":
            return "Setting a timer."

        if action == "reminder":
            return "Setting a reminder."

        if action == "calendar_list":
            return "Checking your calendar."

        if action == "calendar_create":
            return "Preparing your calendar event."

        if action == "email_send":
            return "Preparing your email."

        if action == "notes_create":
            return "Saving your note."

        if action == "volume":
            return "Updating volume."

        if action == "brightness":
            return "Adjusting brightness."

        if action == "memory_save":
            return "I saved that in memory."

        if action == "memory_recall":
            return "Let me check your saved memory."

        if action == "close_control":
            return "Closing it."

        return ""

    def _validate_route_obj(self, obj: Dict[str, Any]) -> Tuple[str, str, str]:
        missing = [k for k in _REQUIRED_ROUTE_KEYS if k not in obj]
        if missing:
            raise ValueError(f"Missing required keys: {missing}")

        action = self._normalise_action(obj.get("action"))
        query = self._normalise_query(obj.get("query"))
        tts = self._normalise_tts(obj.get("tts_response"), action=action)

        if action not in KNOWN_ACTIONS:
            logger.warning("Unknown action %r — defaulting to conversation.", action)
            action = "conversation"

        return action, query, tts

    def _parse(self, raw: str) -> RouteResult:
        """Extract JSON from the LLM response, tolerating minor formatting issues."""
        # Strip markdown fences if present
        cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`")

        # Find the first {...} block
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            logger.warning("No JSON found in LLM output: %r", raw[:200])
            return self._fallback("I didn't understand that. Could you repeat?")

        try:
            obj: Dict[str, Any] = json.loads(match.group())
        except json.JSONDecodeError as exc:
            logger.warning("JSON parse error (%s): %r", exc, raw[:200])
            return self._fallback("I got confused. Please try again.")

        try:
            action, query, tts = self._validate_route_obj(obj)
        except Exception as exc:
            logger.warning("Route schema validation failed (%s): %r", exc, raw[:200])
            return self._fallback("I didn't understand that. Could you repeat?")

        logger.info("Route: action=%s query=%r", action, query)
        return RouteResult(action=action, query=query, tts_response=tts, raw=raw)

    @staticmethod
    def _fallback(message: str) -> RouteResult:
        return RouteResult(
            action="conversation",
            query="none",
            tts_response=message,
        )
