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


def test_llm_config_uses_vault_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
            "REKIPE_CHAT_ENVIRONMENT": "local",
            "REKIPE_TENANT_ID": "fc880718-cfc4-57e4-b7c5-2ceaad4199af",
            "REKIPE_MEMBERSHIP_ID": "8ec10692-f31b-5aba-9771-1b9da653c33e",
            "REKIPE_CHAT_GATEWAY_TIMEOUT_SECONDS": "5",
        }
    )
    assert settings.port == 9999
    assert settings.auth_disabled is True
    with pytest.raises(ValueError):
        load_runtime_settings({"REKIPE_CHAT_AUTH_DISABLED": "sometimes"})


def test_shared_runtime_accepts_only_https_or_internal_cluster_jwks() -> None:
    base = {
        "REKIPE_CHAT_AUTH_ISSUER_URL": "https://keycloak.example.test/realms/rekipe",
        "REKIPE_CHAT_AUTH_AUDIENCE": "rekipe-chat-agent",
        "REKIPE_CHAT_READINESS_TENANT_ID": "fc880718-cfc4-57e4-b7c5-2ceaad4199af",
    }
    shared = {
        **base,
        "REKIPE_CHAT_AUTH_JWKS_URI": (
            "http://keycloak-keycloakx-http.keycloak.svc.cluster.local/realms/rekipe/certs"
        ),
    }
    settings = load_runtime_settings(shared)
    assert settings.auth_jwks_uri is not None

    with pytest.raises(ValueError, match="READINESS_TENANT_ID"):
        load_runtime_settings(
            {
                key: value
                for key, value in shared.items()
                if key != "REKIPE_CHAT_READINESS_TENANT_ID"
            }
        )

    with pytest.raises(ValueError, match="internal cluster HTTP"):
        load_runtime_settings(
            {
                **base,
                "REKIPE_CHAT_AUTH_JWKS_URI": "http://keycloak.example.test/certs",
            }
        )


def test_audit_hashes_identity_and_never_logs_raw_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    context = RequestContext(
        tenant_id="private-tenant",
        membership_id="private-membership",
        user_id="private-user",
        roles=frozenset({"member"}),
        scopes=frozenset(),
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
