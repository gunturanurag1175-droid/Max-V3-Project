"""
Google Calendar API connector.

Auth:
  - Set env var: GOOGLE_CALENDAR_ACCESS_TOKEN
"""

from __future__ import annotations

import os
from typing import Optional

import requests

from connectors.base import BaseConnector, ConnectorResult


class GoogleCalendarConnector(BaseConnector):
    def __init__(self, access_token: Optional[str] = None, calendar_id: str = "primary") -> None:
        self._access_token = access_token or os.getenv("GOOGLE_CALENDAR_ACCESS_TOKEN", "").strip()
        self._calendar_id = calendar_id
        self._base = f"https://www.googleapis.com/calendar/v3/calendars/{self._calendar_id}"

    @property
    def configured(self) -> bool:
        return bool(self._access_token)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._access_token}",
            "Content-Type": "application/json",
        }

    def create_event(
        self,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        timezone: str = "Asia/Kolkata",
    ) -> ConnectorResult:
        if not self.configured:
            return ConnectorResult(
                ok=False,
                message="Calendar API token is not configured.",
                error="missing_calendar_access_token",
            )

        payload = {
            "summary": summary,
            "description": description,
            "start": {"dateTime": start_iso, "timeZone": timezone},
            "end": {"dateTime": end_iso, "timeZone": timezone},
        }

        try:
            resp = requests.post(
                f"{self._base}/events",
                headers=self._headers(),
                json=payload,
                timeout=20,
            )
            if resp.status_code in (200, 201):
                data = resp.json()
                return ConnectorResult(
                    ok=True,
                    message="Calendar event created.",
                    data={"event_id": data.get("id"), "html_link": data.get("htmlLink")},
                )

            return ConnectorResult(
                ok=False,
                message="Failed to create calendar event.",
                error=f"http_{resp.status_code}",
                data={"response": resp.text[:300]},
            )
        except Exception as exc:
            return ConnectorResult(
                ok=False,
                message="Failed to create calendar event.",
                error=str(exc),
            )

    def list_events(
        self,
        start_iso: str,
        end_iso: str,
        max_results: int = 10,
    ) -> ConnectorResult:
        if not self.configured:
            return ConnectorResult(
                ok=False,
                message="Calendar API token is not configured.",
                error="missing_calendar_access_token",
            )

        params = {
            "timeMin": start_iso,
            "timeMax": end_iso,
            "singleEvents": "true",
            "orderBy": "startTime",
            "maxResults": max(1, min(20, int(max_results))),
        }

        try:
            resp = requests.get(
                f"{self._base}/events",
                headers=self._headers(),
                params=params,
                timeout=20,
            )
            if resp.status_code == 200:
                data = resp.json()
                items = data.get("items", [])
                return ConnectorResult(
                    ok=True,
                    message="Calendar events fetched.",
                    data={"items": items},
                )

            return ConnectorResult(
                ok=False,
                message="Failed to fetch calendar events.",
                error=f"http_{resp.status_code}",
                data={"response": resp.text[:300]},
            )
        except Exception as exc:
            return ConnectorResult(
                ok=False,
                message="Failed to fetch calendar events.",
                error=str(exc),
            )
