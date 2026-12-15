"""Rekipe Chat Agent API entrypoint."""

from __future__ import annotations

import logging

import uvicorn

from adapters.input.api import build_app
from adapters.output.mcp_gateway import FastMCPGatewayAdapter
from adapters.output.model import PydanticAIChatModel
from adapters.output.repository import MongoConversationRepository
from application.service import ChatService
from infrastructure.auth import RequestAuthenticator
from infrastructure.config import load_runtime_settings
from infrastructure.tenant_storage import ChatTenantStorageResolver

logging.basicConfig(level=logging.INFO, format="%(message)s")

settings = load_runtime_settings()
if settings.auth_disabled:
    repository = MongoConversationRepository(
        settings.mongodb_url,
        settings.mongodb_database,
    )
else:
    repository = MongoConversationRepository(
        tenant_resolver=ChatTenantStorageResolver(
            vault_addr=settings.tenant_vault_addr,
            vault_mount=settings.tenant_vault_mount,
            vault_path_prefix=settings.tenant_vault_path_prefix,
            ttl_seconds=settings.tenant_cache_ttl_seconds,
        ),
        readiness_tenant_id=settings.readiness_tenant_id,
    )
gateway = FastMCPGatewayAdapter(
    settings.gateway_url,
    timeout_seconds=settings.gateway_timeout_seconds,
)
service = ChatService(repository, gateway, PydanticAIChatModel())
app = build_app(
    service,
    RequestAuthenticator(settings),
    initialize=repository.initialize,
    close=repository.close,
    readiness=repository.check_readiness,
)

if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port)
