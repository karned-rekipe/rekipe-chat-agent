"""OAuth or explicit local request identity."""

from __future__ import annotations

from collections.abc import Mapping
from uuid import uuid4

import jwt
from jwt import PyJWKClient

from application.service import RequestContext
from domain.errors import ForbiddenError
from infrastructure.config import RuntimeSettings


class RequestAuthenticator:
    def __init__(self, settings: RuntimeSettings) -> None:
        self._settings = settings
        self._jwks = (
            PyJWKClient(settings.auth_jwks_uri, cache_keys=True)
            if settings.auth_jwks_uri
            else None
        )

    def authenticate(self, headers: Mapping[str, str]) -> RequestContext:
        normalized = {key.lower(): value for key, value in headers.items()}
        request_id = normalized.get("x-request-id") or str(uuid4())
        if self._settings.auth_disabled:
            return self._authenticate_local(normalized, request_id)
        return self._authenticate_oauth(normalized, request_id)

    def _authenticate_local(
        self,
        headers: Mapping[str, str],
        request_id: str,
    ) -> RequestContext:
        user_id = headers.get("x-user-id")
        tenant_id = _tenant_header(headers)
        if not user_id or not tenant_id:
            raise ForbiddenError(
                "X-User-ID et X-Tenant-URI sont requis en mode local"
            )
        return _context(
            user_id=user_id,
            tenant_id=tenant_id,
            request_id=request_id,
            headers=headers,
        )

    def _authenticate_oauth(
        self,
        headers: Mapping[str, str],
        request_id: str,
    ) -> RequestContext:
        claims = self._decode_claims(headers)
        self._require_role(claims)
        tenant_id = self._tenant_from_claims(claims, headers)
        return _context(
            user_id=str(claims["sub"]),
            tenant_id=tenant_id,
            request_id=request_id,
            headers=headers,
        )

    def _decode_claims(self, headers: Mapping[str, str]) -> dict[str, object]:
        authorization = headers.get("authorization", "")
        if not authorization.lower().startswith("bearer "):
            raise ForbiddenError("Bearer OAuth requis")
        if self._jwks is None or not self._settings.auth_issuer_url:
            raise ForbiddenError("Configuration OAuth incomplète")
        token = authorization.split(" ", 1)[1]
        try:
            signing_key = self._jwks.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "RS384", "RS512"],
                audience=self._settings.auth_audience,
                issuer=self._settings.auth_issuer_url,
                options={"require": ["exp", "sub", "iss", "aud"]},
            )
        except Exception as exc:
            raise ForbiddenError("Bearer OAuth invalide") from exc
        if not isinstance(claims, dict):
            raise ForbiddenError("Claims OAuth invalides")
        return claims

    def _require_role(self, claims: Mapping[str, object]) -> None:
        realm_access = claims.get("realm_access")
        roles_value = (
            realm_access.get("roles")
            if isinstance(realm_access, Mapping)
            else None
        )
        roles = set(roles_value if isinstance(roles_value, list) else [])
        if self._settings.auth_required_role not in roles:
            raise ForbiddenError("Rôle chat requis")

    def _tenant_from_claims(
        self,
        claims: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> str:
        tenant_header = _tenant_header(headers)
        claim_tenant = claims.get(self._settings.auth_tenant_claim)
        tenant_id = str(claim_tenant or tenant_header or "")
        if not tenant_id:
            raise ForbiddenError("Tenant absent du contexte OAuth")
        if claim_tenant and tenant_header and str(claim_tenant) != tenant_header:
            raise ForbiddenError("Le tenant OAuth ne correspond pas à la requête")
        return tenant_id


def _context(
    *,
    user_id: str,
    tenant_id: str,
    request_id: str,
    headers: Mapping[str, str],
) -> RequestContext:
    forwarded = {
        key: value
        for key, value in headers.items()
        if key
        in {
            "authorization",
            "traceparent",
            "tracestate",
            "x-request-id",
            "x-tenant-id",
            "x-tenant-uri",
        }
        and value
    }
    forwarded["x-request-id"] = request_id
    forwarded.setdefault("x-tenant-uri", tenant_id)
    return RequestContext(
        tenant_id=tenant_id,
        user_id=user_id,
        request_id=request_id,
        forwarded_headers=forwarded,
    )


def _tenant_header(headers: Mapping[str, str]) -> str | None:
    return headers.get("x-tenant-uri") or headers.get("x-tenant-id")
