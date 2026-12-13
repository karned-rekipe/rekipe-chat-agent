from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from domain.errors import ForbiddenError
from infrastructure.auth import RequestAuthenticator
from infrastructure.config import RuntimeSettings


def test_local_auth_requires_explicit_user_and_tenant() -> None:
    auth = RequestAuthenticator(RuntimeSettings(auth_disabled=True))
    with pytest.raises(ForbiddenError):
        auth.authenticate({"X-Tenant-URI": "foyer"})

    context = auth.authenticate(
        {
            "X-Tenant-URI": "foyer",
            "X-User-ID": "alice",
            "Cookie": "not-forwarded",
        }
    )
    assert context.user_id == "alice"
    assert context.tenant_id == "foyer"
    assert "cookie" not in context.forwarded_headers


def test_oauth_verifies_role_and_tenant() -> None:
    settings = RuntimeSettings(
        auth_disabled=False,
        auth_issuer_url="https://id.example/realms/rekipe",
        auth_jwks_uri="https://id.example/jwks",
        auth_audience="chat",
    )
    auth = RequestAuthenticator(settings)
    auth._jwks = Mock()  # type: ignore[attr-defined]
    auth._jwks.get_signing_key_from_jwt.return_value.key = "key"  # type: ignore[attr-defined]
    claims = {
        "sub": "subject",
        "tenant_id": "foyer",
        "realm_access": {"roles": ["rekipe:mcp-access"]},
    }
    with patch("infrastructure.auth.jwt.decode", return_value=claims) as decode:
        context = auth.authenticate(
            {"Authorization": "Bearer token", "X-Tenant-URI": "foyer"}
        )
    assert context.user_id == "subject"
    decode.assert_called_once()

    with patch("infrastructure.auth.jwt.decode", return_value=claims):
        with pytest.raises(ForbiddenError, match="correspond pas"):
            auth.authenticate(
                {"Authorization": "Bearer token", "X-Tenant-URI": "other"}
            )


def test_oauth_rejects_missing_bearer_and_role() -> None:
    settings = RuntimeSettings(
        auth_issuer_url="https://id.example/realms/rekipe",
        auth_jwks_uri="https://id.example/jwks",
    )
    auth = RequestAuthenticator(settings)
    with pytest.raises(ForbiddenError, match="Bearer"):
        auth.authenticate({})
    auth._jwks = Mock()  # type: ignore[attr-defined]
    auth._jwks.get_signing_key_from_jwt.return_value.key = "key"  # type: ignore[attr-defined]
    with patch(
        "infrastructure.auth.jwt.decode",
        return_value={"sub": "s", "tenant_id": "t", "realm_access": {"roles": []}},
    ):
        with pytest.raises(ForbiddenError, match="Rôle"):
            auth.authenticate({"Authorization": "Bearer token"})
