"""Validated environment and Vault-backed model configuration."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import UUID

from arclith.infrastructure.secret_factory import build_secret_resolver
from pydantic import BaseModel, ConfigDict, Field, SecretStr

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "chat.json"


class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: Literal["openai", "anthropic"] = "openai"
    model_name: str
    base_url: str | None = None
    api_key: SecretStr
    timeout_seconds: float = Field(default=90, gt=0, le=300)
    max_turn_tokens: int = Field(default=4096, ge=256, le=32_768)


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=8056, ge=1, le=65_535)
    gateway_url: str = "http://127.0.0.1:8051/mcp"
    gateway_timeout_seconds: float = Field(default=300, gt=0, le=300)
    mongodb_url: str = "mongodb://127.0.0.1:5971"
    mongodb_database: str = "rekipe-chat-agent"
    environment: str = "shared"
    auth_disabled: bool = False
    auth_issuer_url: str | None = None
    auth_jwks_uri: str | None = None
    auth_audience: str = "rekipe-chat-agent"
    auth_required_role: str = "rekipe:mcp-access"
    auth_tenant_claim: Literal["rekipe_tenants"] = "rekipe_tenants"
    local_user_id: str = "local-dev"
    local_tenant_id: str | None = None
    local_membership_id: str | None = None
    tenant_vault_addr: str = "http://127.0.0.1:5991"
    tenant_vault_mount: str = "kv"
    tenant_vault_path_prefix: str = "rekipe/tenants"
    tenant_cache_ttl_seconds: int = Field(default=300, ge=1, le=3600)
    readiness_tenant_id: str | None = None


def load_llm_settings(path: Path = _CONFIG_PATH) -> LLMSettings:
    data = _read_json(path)
    resolved = deepcopy(data)
    resolver = build_secret_resolver(resolved)
    mappings = (resolved.get("secrets") or {}).get("mappings") or {}
    secret_key = mappings.get("llm.api_key")
    if resolver is not None and secret_key:
        value = resolver.get("llm.api_key", secret_key)
        if value:
            resolved.setdefault("llm", {})["api_key"] = value
    llm = resolved.get("llm", {})
    overrides = {
        "provider": os.getenv("REKIPE_CHAT_LLM_PROVIDER"),
        "model_name": os.getenv("REKIPE_CHAT_LLM_MODEL"),
        "base_url": os.getenv("REKIPE_CHAT_LLM_BASE_URL"),
        "api_key": os.getenv("REKIPE_CHAT_LLM_API_KEY"),
        "timeout_seconds": os.getenv("REKIPE_CHAT_LLM_TIMEOUT_SECONDS"),
        "max_turn_tokens": os.getenv("REKIPE_CHAT_LLM_MAX_TOKENS"),
    }
    llm.update(
        {key: value for key, value in overrides.items() if value not in (None, "")}
    )
    settings = LLMSettings.model_validate(llm)
    if not settings.api_key.get_secret_value():
        raise RuntimeError(
            "Secret LLM indisponible; vérifiez Vault rekipe/meal-planner-agent/openai"
        )
    return settings


def load_runtime_settings(env: dict[str, str] | None = None) -> RuntimeSettings:
    values = os.environ if env is None else env
    settings = RuntimeSettings(
        host=values.get("REKIPE_CHAT_HOST", "127.0.0.1"),
        port=int(values.get("REKIPE_CHAT_PORT", "8056")),
        gateway_url=values.get("REKIPE_CHAT_GATEWAY_URL", "http://127.0.0.1:8051/mcp"),
        gateway_timeout_seconds=float(
            values.get("REKIPE_CHAT_GATEWAY_TIMEOUT_SECONDS", "300")
        ),
        mongodb_url=values.get("REKIPE_CHAT_MONGODB_URL", "mongodb://127.0.0.1:5971"),
        mongodb_database=values.get(
            "REKIPE_CHAT_MONGODB_DATABASE", "rekipe-chat-agent"
        ),
        environment=values.get("REKIPE_CHAT_ENVIRONMENT", "shared"),
        auth_disabled=_boolean(values.get("REKIPE_CHAT_AUTH_DISABLED", "false")),
        auth_issuer_url=values.get("REKIPE_CHAT_AUTH_ISSUER_URL"),
        auth_jwks_uri=values.get("REKIPE_CHAT_AUTH_JWKS_URI"),
        auth_audience=values.get("REKIPE_CHAT_AUTH_AUDIENCE", "rekipe-chat-agent"),
        auth_required_role=values.get(
            "REKIPE_CHAT_AUTH_REQUIRED_ROLE", "rekipe:mcp-access"
        ),
        auth_tenant_claim=_tenant_claim(
            values.get("REKIPE_CHAT_AUTH_TENANT_CLAIM", "rekipe_tenants")
        ),
        local_user_id=values.get("REKIPE_CHAT_LOCAL_USER_ID", "local-dev"),
        local_tenant_id=values.get("REKIPE_TENANT_ID"),
        local_membership_id=values.get("REKIPE_MEMBERSHIP_ID"),
        tenant_vault_addr=values.get(
            "REKIPE_CHAT_TENANT_VAULT_ADDR", "http://127.0.0.1:5991"
        ),
        tenant_vault_mount=values.get("REKIPE_CHAT_TENANT_VAULT_MOUNT", "kv"),
        tenant_vault_path_prefix=values.get(
            "REKIPE_CHAT_TENANT_VAULT_PATH_PREFIX", "rekipe/tenants"
        ),
        tenant_cache_ttl_seconds=int(
            values.get("REKIPE_CHAT_TENANT_CACHE_TTL_SECONDS", "300")
        ),
        readiness_tenant_id=values.get("REKIPE_CHAT_READINESS_TENANT_ID"),
    )
    _validate_runtime(settings)
    return settings


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("chat configuration must be a JSON object")
    return value


def _boolean(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("boolean environment value expected")


def _tenant_claim(value: str) -> Literal["rekipe_tenants"]:
    if value != "rekipe_tenants":
        raise ValueError("REKIPE_CHAT_AUTH_TENANT_CLAIM must be rekipe_tenants")
    return "rekipe_tenants"


def _validate_runtime(settings: RuntimeSettings) -> None:
    if settings.auth_disabled:
        _validate_local_bypass(settings)
        return
    _validate_oauth_urls(settings)
    if not settings.readiness_tenant_id:
        raise ValueError("REKIPE_CHAT_READINESS_TENANT_ID is required in tenant mode")
    try:
        parsed = UUID(settings.readiness_tenant_id)
    except ValueError as exc:
        raise ValueError("REKIPE_CHAT_READINESS_TENANT_ID must be a UUID") from exc
    if str(parsed) != settings.readiness_tenant_id.lower():
        raise ValueError("REKIPE_CHAT_READINESS_TENANT_ID must be canonical")


def _validate_local_bypass(settings: RuntimeSettings) -> None:
    loopback_hosts = {"127.0.0.1", "::1", "localhost"}
    if (
        settings.environment.strip().lower() != "local"
        or settings.host not in loopback_hosts
    ):
        raise ValueError(
            "REKIPE_CHAT_AUTH_DISABLED is restricted to a loopback local environment"
        )
    if not settings.local_tenant_id or not settings.local_membership_id:
        raise ValueError(
            "REKIPE_TENANT_ID and REKIPE_MEMBERSHIP_ID are required locally"
        )


def _validate_oauth_urls(settings: RuntimeSettings) -> None:
    if not settings.auth_issuer_url or not settings.auth_jwks_uri:
        raise ValueError(
            "OAuth issuer and JWKS are required when authentication is enabled"
        )
    if urlsplit(settings.auth_issuer_url).scheme != "https":
        raise ValueError("REKIPE_CHAT_AUTH_ISSUER_URL must use HTTPS")
    parsed_jwks = urlsplit(settings.auth_jwks_uri)
    if not (
        parsed_jwks.scheme == "https"
        or (
            parsed_jwks.scheme == "http"
            and (parsed_jwks.hostname or "").endswith(".svc.cluster.local")
        )
    ):
        raise ValueError(
            "REKIPE_CHAT_AUTH_JWKS_URI must use HTTPS or internal cluster HTTP"
        )
