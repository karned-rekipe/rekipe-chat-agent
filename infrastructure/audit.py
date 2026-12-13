"""Metadata-only audit records safe for technical logs."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from application.service import RequestContext


class AuditLogger:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("rekipe_chat.audit")

    def record(
        self,
        context: RequestContext,
        *,
        action: str,
        outcome: str,
        session_id: str | None = None,
        proposal_id: str | None = None,
        tool: str | None = None,
        **metadata: Any,
    ) -> None:
        payload = {
            "event": "rekipe_chat_audit",
            "request_id": context.request_id,
            "tenant_hash": _hash(context.tenant_id),
            "subject_hash": _hash(context.user_id),
            "action": action,
            "outcome": outcome,
            "session_id": session_id,
            "proposal_id": proposal_id,
            "tool": tool,
            **metadata,
        }
        self._logger.info(json.dumps(payload, sort_keys=True, default=str))


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:16]
