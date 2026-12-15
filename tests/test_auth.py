from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from domain.errors import AuthenticationError, ForbiddenError
from infrastructure.auth import RequestAuthenticator
from infrastructure.config import RuntimeSettings


TENANT_ID = "fc880718-cfc4-57e4-b7c5-2ceaad4199af"
TENANT_B = "3d69df0c-52c0-5ef5-aed7-aebc9773da9f"
MEMBERSHIP_ID = "8ec10692-f31b-5aba-9771-1b9da653c33e"


def _membership_claim(*, tenant_id: str = TENANT_ID) -> dict:
    return {
        "schema_version": 1,
        "memberships": [
            {
                "tenant_id": tenant_id,
                "membership_id": MEMBERSHIP_ID,
                "roles": ["member"],
                "version": 1,
            }
        ],
    }


def test_local_auth_requires_explicit_loopback_and_configured_tenant() -> None:
    auth = RequestAuthenticator(RuntimeSettings(auth_disabled=True))
    with pytest.raises(ForbiddenError, match="loopback"):
        auth.authenticate({}, client_host="203.0.113.1")
    with pytest.raises(AuthenticationError, match="incomplet"):
        auth.authenticate({}, client_host="127.0.0.1")

    auth = RequestAuthenticator(
        RuntimeSettings(
            environment="local",
            auth_disabled=True,
            local_tenant_id=TENANT_ID,
            local_membership_id=MEMBERSHIP_ID,
        )
    )
    context = auth.authenticate(
        {
            "X-Rekipe-Tenant-Id": TENANT_ID,
            "X-User-ID": "alice",
            "Cookie": "not-forwarded",
        },
        client_host="127.0.0.1",
    )
    assert context.user_id == "alice"
    assert context.tenant_id == TENANT_ID
    assert context.membership_id == MEMBERSHIP_ID
    assert "cookie" not in context.forwarded_headers


def test_documentation_is_exposed_only_with_the_loopback_bypass() -> None:
    local_bypass = RequestAuthenticator(
        RuntimeSettings(
            environment="local",
            host="127.0.0.1",
            auth_disabled=True,
        )
    )
    local_oauth = RequestAuthenticator(
        RuntimeSettings(
            environment="local",
            host="127.0.0.1",
            auth_disabled=False,
        )
    )

    assert local_bypass.expose_documentation is True
    assert local_oauth.expose_documentation is False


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
        "rekipe_tenants": _membership_claim(),
        "realm_access": {"roles": ["rekipe:mcp-access"]},
    }
    with patch("infrastructure.auth.jwt.decode", return_value=claims) as decode:
        context = auth.authenticate(
            {"Authorization": "Bearer token", "X-Rekipe-Tenant-Id": TENANT_ID}
        )
    assert context.user_id == "subject"
    decode.assert_called_once()

    with patch("infrastructure.auth.jwt.decode", return_value=claims):
        with pytest.raises(ForbiddenError, match="pas autorisé"):
            auth.authenticate(
                {"Authorization": "Bearer token", "X-Rekipe-Tenant-Id": TENANT_B}
            )


def test_oauth_rejects_missing_bearer_and_role() -> None:
    settings = RuntimeSettings(
        auth_issuer_url="https://id.example/realms/rekipe",
        auth_jwks_uri="https://id.example/jwks",
    )
    auth = RequestAuthenticator(settings)
    with pytest.raises(AuthenticationError, match="Bearer"):
        auth.authenticate({})
    auth._jwks = Mock()  # type: ignore[attr-defined]
    auth._jwks.get_signing_key_from_jwt.return_value.key = "key"  # type: ignore[attr-defined]
    with patch(
        "infrastructure.auth.jwt.decode",
        return_value={
            "sub": "s",
            "rekipe_tenants": _membership_claim(),
            "realm_access": {"roles": []},
        },
    ):
        with pytest.raises(ForbiddenError, match="Rôle"):
            auth.authenticate({"Authorization": "Bearer token"})
