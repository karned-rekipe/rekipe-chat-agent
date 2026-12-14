"""Strict client for the single unified Rekipe MCP endpoint."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import httpx
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from domain.models import ToolDefinition

_FORWARDED_HEADERS = frozenset(
    {
        "authorization",
        "traceparent",
        "tracestate",
        "x-request-id",
        "x-tenant-id",
        "x-tenant-uri",
    }
)


class FastMCPGatewayAdapter:
    def __init__(self, url: str, *, timeout_seconds: float = 300) -> None:
        self._url = url
        self._timeout_seconds = timeout_seconds

    async def list_tools(
        self, headers: Mapping[str, str]
    ) -> list[ToolDefinition]:
        async with self._client(headers) as client:
            tools = await client.list_tools()
        return [
            ToolDefinition(
                name=tool.name,
                description=tool.description,
                input_schema=tool.inputSchema,
            )
            for tool in tools
        ]

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> Any:
        async with self._client(headers) as client:
            result = await client.call_tool(name, dict(arguments))
        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        if structured is not None:
            return structured
        data = getattr(result, "data", None)
        if data is not None:
            return data
        return [
            getattr(item, "text", str(item))
            for item in getattr(result, "content", [])
        ]

    def _client(self, headers: Mapping[str, str]) -> Client[Any]:
        allowed = {
            key.lower(): value
            for key, value in headers.items()
            if key.lower() in _FORWARDED_HEADERS and value
        }
        transport = StreamableHttpTransport(
            self._url,
            headers=allowed,
            httpx_client_factory=self._httpx_factory(allowed),
        )
        return Client(
            transport,
            timeout=self._timeout_seconds,
            init_timeout=self._timeout_seconds,
        )

    def _httpx_factory(
        self, headers: Mapping[str, str]
    ) -> Callable[..., httpx.AsyncClient]:
        def create(**kwargs: Any) -> httpx.AsyncClient:
            timeout = kwargs.get("timeout") or httpx.Timeout(
                self._timeout_seconds,
                read=self._timeout_seconds,
            )
            return httpx.AsyncClient(headers=dict(headers), timeout=timeout)

        return create
