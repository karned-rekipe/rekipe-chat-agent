from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from application.service import RequestContext
from infrastructure.audit import AuditLogger
from infrastructure.config import load_llm_settings, load_runtime_settings


class Resolver:
    def get(self, _logical: str, _key: str) -> str:
        return "vault-secret"


def write_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "llm": {"model_name": "model", "api_key": ""},
                "secrets": {"mappings": {"llm.api_key": "path"}},
            }
        ),
        encoding="utf-8",
    )


def test_llm_config_uses_vault_and_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "chat.json"
    write_config(path)
    monkeypatch.setenv("REKIPE_CHAT_LLM_MODEL", "override")
    with patch("infrastructure.config.build_secret_resolver", return_value=Resolver()):
        settings = load_llm_settings(path)
    assert settings.model_name == "override"
    assert settings.api_key.get_secret_value() == "vault-secret"


def test_runtime_config_and_boolean_validation() -> None:
    settings = load_runtime_settings(
        {
            "REKIPE_CHAT_PORT": "9999",
            "REKIPE_CHAT_AUTH_DISABLED": "yes",
            "REKIPE_CHAT_GATEWAY_TIMEOUT_SECONDS": "5",
        }
    )
    assert settings.port == 9999
    assert settings.auth_disabled is True
    with pytest.raises(ValueError):
        load_runtime_settings({"REKIPE_CHAT_AUTH_DISABLED": "sometimes"})


def test_audit_hashes_identity_and_never_logs_raw_values(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    context = RequestContext(
        tenant_id="private-tenant",
        user_id="private-user",
        request_id="request",
        forwarded_headers={},
    )
    AuditLogger().record(
        context,
        action="turn",
        outcome="success",
        session_id="session",
    )
    assert "private-tenant" not in caplog.text
    assert "private-user" not in caplog.text
    assert "tenant_hash" in caplog.text
