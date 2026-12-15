"""Resolve tenant-owned Chat MongoDB coordinates from Vault after membership validation."""

from __future__ import annotations

from arclith.adapters.output.memory.cache_adapter import MemoryCacheAdapter
from arclith.adapters.output.vault.tenant_adapter import VaultTenantResolver
from infrastructure.vault_token import refresh_vault_token_from_file


class ChatTenantStorageResolver:
    def __init__(
        self,
        *,
        vault_addr: str,
        vault_mount: str,
        vault_path_prefix: str,
        ttl_seconds: int,
    ) -> None:
        self._resolver = VaultTenantResolver(
            adapter_name="mongodb",
            addr=vault_addr,
            mount=vault_mount,
            path_prefix=vault_path_prefix,
            cache=MemoryCacheAdapter(),
            ttl_s=ttl_seconds,
        )

    async def __call__(self, tenant_id: str) -> tuple[str, str]:
        refresh_vault_token_from_file()
        resolved = await self._resolver.resolve(tenant_id)
        mongodb = resolved.get("mongodb")
        if mongodb is None:
            raise RuntimeError("Coordonnées MongoDB absentes pour le tenant")
        uri = mongodb.get("uri")
        database = mongodb.get("rekipe_chat_agent_db_name")
        if not uri or not database:
            raise RuntimeError(
                "Coordonnées uri/rekipe_chat_agent_db_name absentes pour le tenant"
            )
        return uri, database
