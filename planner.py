"""
Lightweight planner layer for multi-step tasks.
Current scope: email send planning (draft -> confirm -> execute).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

import requests

from config import CONFIG, OllamaConfig

_EMAIL_EXTRACT_RE = re.compile(
    r"\b([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,24})\b",
    flags=re.IGNORECASE,
)
_EMAIL_FULL_RE = re.compile(
    r"^[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,24}$",
    flags=re.IGNORECASE,
)
_GLUED_EMAIL_PATTERNS = (
    re.compile(
        r"^([A-Z0-9][A-Z0-9._%+-]{0,63})(?:attherate|addtherate|adderate|atthrate|atrate)([A-Z0-9][A-Z0-9.-]{0,190}\.[A-Z]{2,24})$",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^([A-Z0-9][A-Z0-9._%+-]{0,63})at([A-Z0-9][A-Z0-9.-]{0,190}\.[A-Z]{2,24})$",
        flags=re.IGNORECASE,
    ),
)
_SPOKEN_EMAIL_REPLACEMENTS = (
    (r"\bat\s+the\s+(?:rate|rait|raite|raid)", " @ "),
    (r"\battherate\b", "@"),
    (r"\badd\s+the\s+rate\b", " @ "),
    (r"\baddrate\b", "@"),
    (r"\bat\s+symbol\b", " @ "),
    (r"\bdot\b", " . "),
    (r"\bperiod\b", " . "),
    (r"\bunderscore\b", " _ "),
    (r"\bhyphen\b", " - "),
    (r"\bdash\b", " - "),
    (r"\bat\b", " @ "),
)


@dataclass
class EmailPlanResult:
    ready: bool
    response: str
    payload_json: str = ""
    summary: str = ""


class TaskPlanner:
    def __init__(self, cfg: OllamaConfig = CONFIG.ollama) -> None:
        self._cfg = cfg
        self._api_url = f"{cfg.base_url}/api/generate"
        self._session = requests.Session()

    def prepare_email_send(self, user_text: str, context: str = "") -> EmailPlanResult:
        to_addr = self._extract_email(user_text)
        if not to_addr:
            to_addr = self._infer_email_from_context(user_text=user_text, context=context)
        if not to_addr:
            return EmailPlanResult(
                ready=False,
                response="Please include the recipient email address, for example: send email to name@example.com ...",
            )

        subject, body = self._extract_subject_body(user_text)
        if not subject:
            subject = self._derive_subject(user_text)
        if not body:
            body = self._draft_body(user_text=user_text, context=context)

        payload = {
            "mode": "send",
            "to": to_addr,
            "subject": subject,
            "body": body,
        }
        summary = f"Send email to {to_addr} with subject '{subject}'."
        response = (
            f"I prepared the email to {to_addr} with subject '{subject}'. "
            f"Say confirm to send or cancel to abort."
        )
        return EmailPlanResult(
            ready=True,
            response=response,
            payload_json=json.dumps(payload, ensure_ascii=False),
            summary=summary,
        )

    @staticmethod
    def _extract_email(text: str) -> str:
        source = (text or "").strip()
        if not source:
            return ""

        direct = TaskPlanner._find_direct_email(source)
        if direct:
            return direct

        normalized = TaskPlanner._normalise_spoken_email_text(source)
        direct = TaskPlanner._find_direct_email(normalized)
        if direct:
            return direct

        for token in re.findall(r"[A-Z0-9._%+-]+", normalized, flags=re.IGNORECASE):
            lower_token = token.lower()
            if "." not in lower_token and "@" not in lower_token and "at" not in lower_token:
                continue
            recovered = TaskPlanner._recover_glued_email(token)
            if recovered:
                return recovered

        return ""

    @staticmethod
    def _find_direct_email(text: str) -> str:
        match = _EMAIL_EXTRACT_RE.search(text)
        if not match:
            return ""
        return match.group(1).strip(" \t\r\n,;:!?").lower()

    @staticmethod
    def _normalise_spoken_email_text(text: str) -> str:
        normalized = f" {(text or '').lower().strip()} "
        for pattern, replacement in _SPOKEN_EMAIL_REPLACEMENTS:
            normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)

        normalized = re.sub(r"\s*@\s*", "@", normalized)
        normalized = re.sub(r"\s*\.\s*", ".", normalized)
        normalized = re.sub(r"\s*_\s*", "_", normalized)
        normalized = re.sub(r"\s*-\s*", "-", normalized)
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip()

    @staticmethod
    def _recover_glued_email(text: str) -> str:
        candidate = (text or "").strip(" \t\r\n,;:!?").lower()
        if not candidate:
            return ""

        if "@" in candidate:
            return candidate if _EMAIL_FULL_RE.fullmatch(candidate) else ""

        for pattern in _GLUED_EMAIL_PATTERNS:
            match = pattern.fullmatch(candidate)
            if not match:
                continue
            local = match.group(1).strip(".-_")
            domain = match.group(2).strip(".-_")
            fixed = f"{local}@{domain}"
            if _EMAIL_FULL_RE.fullmatch(fixed):
                return fixed

        return ""

    @staticmethod
    def _extract_contact_name(user_text: str) -> str:
        text = (user_text or "").strip()
        if not text:
            return ""
        match = re.search(r"\bto\s+([A-Z][A-Z0-9._-]{1,40})\b", text, flags=re.IGNORECASE)
        if not match:
            match = re.search(
                r"^\s*(?:email|mail|message|send\s+email\s+to)\s+([A-Z][A-Z0-9._-]{1,40})\b",
                text,
                flags=re.IGNORECASE,
            )
        if not match:
            return ""
        name = match.group(1).strip().lower()
        if name in {"email", "mail", "gmail"}:
            return ""
        return name

    @staticmethod
    def _context_memory_pairs(context: str) -> dict[str, str]:
        text = (context or "").strip()
        if not text:
            return {}
        match = re.search(r"\[User memory:\s*(.+?)\]", text, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            return {}

        pairs: dict[str, str] = {}
        for chunk in match.group(1).split(";"):
            part = chunk.strip()
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            key = key.strip().lower()
            value = value.strip()
            if key and value:
                pairs[key] = value
        return pairs

    @staticmethod
    def _infer_email_from_context(user_text: str, context: str) -> str:
        contact = TaskPlanner._extract_contact_name(user_text)
        if not contact:
            return ""

        memories = TaskPlanner._context_memory_pairs(context)
        if not memories:
            return ""

        key_candidates = {
            contact,
            f"{contact}_email",
            f"email_{contact}",
            f"contact_{contact}",
            f"{contact} email",
            f"{contact}'s email",
        }

        for key, value in memories.items():
            if key in key_candidates or contact in key:
                found = TaskPlanner._find_direct_email(value)
                if found:
                    return found

        return ""

    @staticmethod
    def _extract_subject_body(text: str) -> tuple[str, str]:
        subject = ""
        body = ""

        subj_match = re.search(
            r"\bsubject\s+(.+?)(?=\s+\bbody\b|$)",
            text,
            flags=re.IGNORECASE,
        )
        if subj_match:
            subject = subj_match.group(1).strip(" .,:;")

        body_match = re.search(
            r"\bbody\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if body_match:
            body = body_match.group(1).strip()

        return subject, body

    @staticmethod
    def _derive_subject(text: str) -> str:
        about_match = re.search(r"\babout\s+(.+)$", text, flags=re.IGNORECASE)
        if about_match:
            phrase = about_match.group(1).strip(" .,:;")
            words = phrase.split()
            if words:
                return " ".join(words[:8]).title()
        return "Update"

    def _draft_body(self, user_text: str, context: str) -> str:
        prompt_parts = [
            "Return ONLY JSON with schema: {\"body\":\"<email body>\"}.",
            "Write a professional email body only (no subject line).",
            "Keep it concise, clear, and formal.",
            "Do not include placeholders like [Name].",
            "Do not include reasoning or analysis text.",
        ]
        if context:
            prompt_parts.append(context)
        prompt_parts.append(f"Request: {user_text}")
        prompt_parts.append("JSON:")
        prompt = "\n".join(prompt_parts)

        drafted_json = self._call_ollama_json(prompt, max_tokens=260)
        if drafted_json:
            body = str(drafted_json.get("body", "")).strip()
            cleaned = self._clean_text(body)
            if cleaned:
                return cleaned

        drafted = self._call_ollama_text(prompt, max_tokens=220)
        if drafted:
            cleaned = self._clean_text(drafted)
            if cleaned:
                return cleaned
        return "Hello,\n\nI wanted to share an important update.\n\nRegards,"

    def _call_ollama_text(self, prompt: str, max_tokens: int = 200) -> str:
        payload = {
            "model": self._cfg.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "num_predict": max_tokens,
            },
        }
        try:
            resp = self._session.post(
                self._api_url,
                json=payload,
                timeout=self._cfg.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("response", "")).strip()
            if text:
                return text
            return str(data.get("thinking", "")).strip()
        except Exception:
            return ""

    def _call_ollama_json(self, prompt: str, max_tokens: int = 240) -> dict:
        payload = {
            "model": self._cfg.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {
                "temperature": 0.2,
                "num_predict": max_tokens,
            },
        }
        try:
            resp = self._session.post(
                self._api_url,
                json=payload,
                timeout=self._cfg.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("response", "")).strip() or str(data.get("thinking", "")).strip()
            if not text:
                return {}
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _clean_text(text: str) -> str:
        cleaned = text.strip()
        cleaned = re.sub(r"```(?:[a-zA-Z0-9_+-]+)?", "", cleaned).replace("```", "")
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"\b(we are|steps?:|important:)\b.*", "", cleaned, flags=re.IGNORECASE | re.DOTALL)

        quoted = re.findall(r"\"([^\"]{20,})\"", cleaned)
        if quoted:
            cleaned = quoted[-1].strip()

        cleaned = re.sub(r"\[[^\]]+\]", "", cleaned).strip()
        cleaned = cleaned.strip()
        if len(cleaned) > 1200:
            cleaned = cleaned[:1200].rstrip() + "..."
        return cleaned
