"""
Connector base abstractions for destination APIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ConnectorResult:
    ok: bool
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class BaseConnector:
    """Small interface marker for connector implementations."""

    def health(self) -> ConnectorResult:
        return ConnectorResult(ok=True, message="Connector ready.")

