"""OAuth request identity and explicit loopback-only local bypass."""

from __future__ import annotations

from collections.abc import Mapping
from ipaddress import ip_address
from typing import Any
from uuid import UUID, uuid4

import jwt
from jwt import PyJWKClient

from application.service import RequestContext
from domain.errors import AuthenticationError, ForbiddenError
from infrastructure.config import RuntimeSettings

_ALLOWED_TENANT_ROLES = frozenset({"admin", "member", "child", "guest"})


class RequestAuthenticator:
    def __init__(self, settings: RuntimeSettings) -> None:
        self._settings = settings
        self._jwks = (
            PyJWKClient(settings.auth_jwks_uri, cache_keys=True)
            if settings.auth_jwks_uri
            else None
        )

    @property
    def expose_documentation(self) -> bool:
        return (
            self._settings.auth_disabled
            and self._settings.environment == "local"
            and _is_loopback(self._settings.host)
        )

    def authenticate(
        self,
        headers: Mapping[str, str],
        *,
        client_host: str | None = None,
    ) -> RequestContext:
        normalized = {key.lower(): value for key, value in headers.items()}
        request_id = normalized.get("x-request-id") or str(uuid4())
        if self._settings.auth_disabled:
            return self._authenticate_local(normalized, request_id, client_host)
        return self._authenticate_oauth(normalized, request_id)

    def _authenticate_local(
        self,
        headers: Mapping[str, str],
        request_id: str,
        client_host: str | None,
    ) -> RequestContext:
        if not client_host or not _is_loopback(client_host):
            raise ForbiddenError("Le bypass local est limité au loopback")
        user_id = headers.get("x-user-id")
        tenant_id = self._settings.local_tenant_id
        membership_id = self._settings.local_membership_id
        selected = headers.get("x-rekipe-tenant-id")
        if selected and selected != tenant_id:
            raise ForbiddenError("Le tenant local demandé n'est pas autorisé")
        if not user_id or not tenant_id or not membership_id:
            raise AuthenticationError("Contexte local incomplet")
        _canonical_uuid(tenant_id)
        _canonical_uuid(membership_id)
        return _context(
            user_id=user_id,
            tenant_id=tenant_id,
            membership_id=membership_id,
            roles=frozenset({"admin"}),
            scopes=frozenset(),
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
        membership = _select_membership(
            claims,
            headers.get("x-rekipe-tenant-id"),
        )
        scopes = claims.get("scope")
        return _context(
            user_id=str(claims["sub"]),
            tenant_id=membership["tenant_id"],
            membership_id=membership["membership_id"],
            roles=membership["roles"],
            scopes=frozenset(scopes.split())
            if isinstance(scopes, str)
            else frozenset(),
            request_id=request_id,
            headers=headers,
        )

    def _decode_claims(self, headers: Mapping[str, str]) -> dict[str, object]:
        authorization = headers.get("authorization", "")
        if not authorization.lower().startswith("bearer "):
            raise AuthenticationError("Bearer OAuth requis")
        if self._jwks is None or not self._settings.auth_issuer_url:
            raise AuthenticationError("Configuration OAuth incomplète")
        token = authorization.split(" ", 1)[1]
        try:
            signing_key = self._jwks.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                audience=self._settings.auth_audience,
                issuer=self._settings.auth_issuer_url,
                options={"require": ["exp", "sub", "iss", "aud"]},
            )
        except Exception as exc:
            raise AuthenticationError("Bearer OAuth invalide") from exc
        if not isinstance(claims, dict):
            raise AuthenticationError("Claims OAuth invalides")
        return claims

    def _require_role(self, claims: Mapping[str, object]) -> None:
        realm_access = claims.get("realm_access")
        roles_value = (
            realm_access.get("roles") if isinstance(realm_access, Mapping) else None
        )
        roles = set(roles_value if isinstance(roles_value, list) else [])
        if self._settings.auth_required_role not in roles:
            raise ForbiddenError("Rôle chat requis")


def _select_membership(
    claims: Mapping[str, object], selected_tenant_id: str | None
) -> dict[str, Any]:
    memberships = _parse_memberships(claims.get("rekipe_tenants"))
    if selected_tenant_id is None or not selected_tenant_id.strip():
        if len(memberships) != 1:
            raise ForbiddenError("Un tenant actif doit être sélectionné")
        return memberships[0]
    selected = _canonical_uuid(selected_tenant_id)
    membership = next(
        (item for item in memberships if item["tenant_id"] == selected), None
    )
    if membership is None:
        raise ForbiddenError("Le tenant actif n'est pas autorisé")
    return membership


def _parse_memberships(raw_claim: object) -> list[dict[str, Any]]:
    claim = raw_claim
    if not isinstance(claim, Mapping) or claim.get("schema_version") != 1:
        raise AuthenticationError("Claim rekipe_tenants absent ou incompatible")
    raw_memberships = claim.get("memberships")
    if not isinstance(raw_memberships, list) or not raw_memberships:
        raise ForbiddenError("Aucun membership tenant actif")
    memberships = [_parse_membership(item) for item in raw_memberships]
    if len({item["tenant_id"] for item in memberships}) != len(memberships):
        raise AuthenticationError("Memberships tenant ambigus")
    return memberships


def _parse_membership(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise AuthenticationError("Membership tenant invalide")
    _validate_membership_version(raw.get("version"))
    return {
        "tenant_id": _canonical_uuid(raw.get("tenant_id")),
        "membership_id": _canonical_uuid(raw.get("membership_id")),
        "roles": _parse_roles(raw.get("roles")),
    }


def _parse_roles(raw_roles: object) -> frozenset[str]:
    if not isinstance(raw_roles, list) or not raw_roles:
        raise AuthenticationError("Rôles tenant invalides")
    if not all(isinstance(role, str) for role in raw_roles):
        raise AuthenticationError("Rôles tenant invalides")
    normalized_roles = frozenset(raw_roles)
    if len(normalized_roles) != len(raw_roles) or not normalized_roles.issubset(
        _ALLOWED_TENANT_ROLES
    ):
        raise AuthenticationError("Rôles tenant invalides")
    return normalized_roles


def _validate_membership_version(raw_version: object) -> None:
    if (
        isinstance(raw_version, bool)
        or not isinstance(raw_version, int)
        or raw_version < 1
    ):
        raise AuthenticationError("Version de membership invalide")


def _context(
    *,
    user_id: str,
    tenant_id: str,
    membership_id: str,
    roles: frozenset[str],
    scopes: frozenset[str],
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
        }
        and value
    }
    forwarded["x-request-id"] = request_id
    forwarded["x-rekipe-tenant-id"] = tenant_id
    return RequestContext(
        tenant_id=tenant_id,
        membership_id=membership_id,
        user_id=user_id,
        roles=roles,
        scopes=scopes,
        request_id=request_id,
        forwarded_headers=forwarded,
    )


def _canonical_uuid(value: Any) -> str:
    if not isinstance(value, str):
        raise AuthenticationError("Identifiant tenant invalide")
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise AuthenticationError("Identifiant tenant invalide") from exc
    if str(parsed) != value.lower():
        raise AuthenticationError("Identifiant tenant invalide")
    return str(parsed)


def _is_loopback(host: str) -> bool:
    if host.strip().lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False
