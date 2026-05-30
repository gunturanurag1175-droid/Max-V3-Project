"""
Gmail API connector.

Auth:
  - Set env var: GMAIL_ACCESS_TOKEN
  - Token should be an OAuth2 access token with Gmail scopes.
"""

from __future__ import annotations

import base64
import os
from email.message import EmailMessage
from typing import Optional
from urllib.parse import urlencode

import requests

from connectors.base import BaseConnector, ConnectorResult


class GmailAPIConnector(BaseConnector):
    def __init__(self, access_token: Optional[str] = None, user_id: str = "me") -> None:
        self._access_token = access_token or os.getenv("GMAIL_ACCESS_TOKEN", "").strip()
        self._user_id = user_id
        self._base = f"https://gmail.googleapis.com/gmail/v1/users/{self._user_id}"

    @property
    def configured(self) -> bool:
        return bool(self._access_token)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._access_token}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _build_raw_message(to_addr: str, subject: str, body: str) -> str:
        msg = EmailMessage()
        msg["To"] = to_addr
        msg["Subject"] = subject
        msg.set_content(body)
        raw_bytes = msg.as_bytes()
        return base64.urlsafe_b64encode(raw_bytes).decode("utf-8")

    @staticmethod
    def compose_url(
        to_addr: str = "",
        subject: str = "",
        body: str = "",
    ) -> str:
        params = {}
        if to_addr:
            params["to"] = to_addr
        if subject:
            params["su"] = subject
        if body:
            params["body"] = body
        url = "https://mail.google.com/mail/u/0/?view=cm&fs=1&tf=1"
        if params:
            return f"{url}&{urlencode(params)}"
        return url

    def send_message(self, to_addr: str, subject: str, body: str) -> ConnectorResult:
        if not self.configured:
            return ConnectorResult(
                ok=False,
                message="Gmail API token is not configured.",
                error="missing_gmail_access_token",
            )

        payload = {"raw": self._build_raw_message(to_addr, subject, body)}
        try:
            resp = requests.post(
                f"{self._base}/messages/send",
                headers=self._headers(),
                json=payload,
                timeout=20,
            )
            if resp.status_code in (200, 202):
                data = resp.json()
                return ConnectorResult(
                    ok=True,
                    message="Email sent successfully.",
                    data={"id": data.get("id"), "thread_id": data.get("threadId")},
                )
            return ConnectorResult(
                ok=False,
                message="Failed to send email via Gmail API.",
                error=f"http_{resp.status_code}",
                data={"response": resp.text[:300]},
            )
        except Exception as exc:
            return ConnectorResult(
                ok=False,
                message="Failed to send email via Gmail API.",
                error=str(exc),
            )

    def create_draft(self, to_addr: str, subject: str, body: str) -> ConnectorResult:
        if not self.configured:
            return ConnectorResult(
                ok=False,
                message="Gmail API token is not configured.",
                error="missing_gmail_access_token",
            )

        payload = {
            "message": {
                "raw": self._build_raw_message(to_addr, subject, body),
            }
        }
        try:
            resp = requests.post(
                f"{self._base}/drafts",
                headers=self._headers(),
                json=payload,
                timeout=20,
            )
            if resp.status_code in (200, 201):
                data = resp.json()
                draft_id = (data.get("id") or data.get("draft", {}).get("id"))
                return ConnectorResult(
                    ok=True,
                    message="Draft created successfully.",
                    data={"draft_id": draft_id},
                )
            return ConnectorResult(
                ok=False,
                message="Failed to create Gmail draft.",
                error=f"http_{resp.status_code}",
                data={"response": resp.text[:300]},
            )
        except Exception as exc:
            return ConnectorResult(
                ok=False,
                message="Failed to create Gmail draft.",
                error=str(exc),
            )

