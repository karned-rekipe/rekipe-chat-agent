from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from adapters.output.mcp_gateway import FastMCPGatewayAdapter


class FakeContextClient:
    def __init__(self, result: Any) -> None:
        self.result = result

    async def __aenter__(self) -> FakeContextClient:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def list_tools(self) -> list[Any]:
        return [
            SimpleNamespace(
                name="recipe_list_recipes",
                description="List",
                inputSchema={"type": "object"},
            )
        ]

    async def call_tool(self, _name: str, _arguments: dict[str, Any]) -> Any:
        return self.result


@pytest.mark.asyncio
async def test_mcp_adapter_extracts_structured_results() -> None:
    adapter = FastMCPGatewayAdapter("http://gateway/mcp")
    client = FakeContextClient(SimpleNamespace(structured_content={"result": [1]}))
    setattr(adapter, "_client", lambda _headers: client)
    tools = await adapter.list_tools({})
    result = await adapter.call_tool("recipe_list_recipes", {}, {})
    assert tools[0].name == "recipe_list_recipes"
    assert result == [1]


@pytest.mark.asyncio
async def test_mcp_adapter_falls_back_to_data_and_content() -> None:
    adapter = FastMCPGatewayAdapter("http://gateway/mcp")
    data_client = FakeContextClient(
        SimpleNamespace(structured_content=None, data={"ok": True})
    )
    setattr(adapter, "_client", lambda _headers: data_client)
    assert await adapter.call_tool("x", {}, {}) == {"ok": True}
    content_client = FakeContextClient(
        SimpleNamespace(
            structured_content=None,
            data=None,
            content=[SimpleNamespace(text="value")],
        )
    )
    setattr(adapter, "_client", lambda _headers: content_client)
    assert await adapter.call_tool("x", {}, {}) == ["value"]


def test_mcp_client_keeps_only_forwarded_headers() -> None:
    adapter = FastMCPGatewayAdapter("http://gateway/mcp", timeout_seconds=5)
    with (
        patch("adapters.output.mcp_gateway.StreamableHttpTransport") as transport,
        patch("adapters.output.mcp_gateway.Client") as client,
    ):
        adapter._client(
            {
                "Authorization": "Bearer token",
                "X-Rekipe-Tenant-Id": "foyer",
                "Cookie": "secret",
            }
        )
    sent = transport.call_args.kwargs["headers"]
    assert sent == {
        "authorization": "Bearer token",
        "x-rekipe-tenant-id": "foyer",
    }
    assert client.called
