from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from copy import deepcopy
from typing import Any

import pytest

from adapters.output.repository import MemoryConversationRepository
from application.service import ChatService, RequestContext, compact_value, find_uuid
from domain.errors import (
    ExecutionInDoubtError,
    NotFoundError,
    ProposalConflictError,
    ToolNotAllowedError,
)
from domain.models import (
    AssistantDecision,
    ChatMessage,
    ProposalStatus,
    ToolCall,
    ToolDefinition,
    ToolObservation,
)


class FakeGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.state: dict[str, Any] = {}
        self.fail: set[str] = set()
        self.tools = [
            ToolDefinition(name="recipe_get_profile", input_schema={}),
            ToolDefinition(name="recipe_list_recipes", input_schema={}),
            ToolDefinition(name="shopping_create_shopping_list", input_schema={}),
            ToolDefinition(name="shopping_get_shopping_list", input_schema={}),
            ToolDefinition(name="shopping_update_shopping_list", input_schema={}),
            ToolDefinition(name="shopping_purge_all", input_schema={}),
        ]

    async def list_tools(self, _headers: Mapping[str, str]) -> list[ToolDefinition]:
        return self.tools

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any], _headers: Mapping[str, str]
    ) -> Any:
        self.calls.append((name, dict(arguments)))
        if name in self.fail:
            raise RuntimeError("unknown downstream outcome")
        if name == "recipe_list_recipes":
            return [{"uuid": "recipe-1", "name": "Cookies"}]
        if name == "shopping_get_shopping_list":
            return deepcopy(self.state.get(str(arguments["uuid"])))
        if name == "shopping_create_shopping_list":
            created = {"uuid": "list-1", "name": arguments["name"], "version": 1}
            self.state["list-1"] = created
            return created
        if name == "shopping_update_shopping_list":
            current = self.state[str(arguments["uuid"])]
            current.update(name=arguments["name"], version=current["version"] + 1)
            return deepcopy(current)
        return {}


class FakeModel:
    def __init__(self, *decisions: AssistantDecision) -> None:
        self.decisions = list(decisions)
        self.seen_tool_names: list[str] = []

    async def decide(
        self,
        *,
        history: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        observations: Sequence[ToolObservation],
    ) -> AssistantDecision:
        assert history
        assert tools
        self.seen_tool_names = [tool.name for tool in tools]
        return self.decisions.pop(0)

    async def stream_text(self, text: str) -> AsyncIterator[str]:
        yield text


def context(*, tenant: str = "foyer-demo", user: str = "user-1") -> RequestContext:
    return RequestContext(
        tenant_id=tenant,
        user_id=user,
        request_id="request-1",
        forwarded_headers={"x-tenant-uri": tenant, "x-request-id": "request-1"},
    )


async def collect(stream: AsyncIterator[Any]) -> list[Any]:
    return [item async for item in stream]


@pytest.mark.asyncio
async def test_read_turn_executes_only_allowlisted_read() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Je consulte.",
            read_calls=[ToolCall(name="recipe_list_recipes", arguments={})],
        ),
        AssistantDecision(message="J'ai trouvé Cookies."),
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(service.stream_turn(session.uuid, "Une idée ?", context()))

    assert [item.event for item in events] == [
        "started",
        "progress",
        "tool_started",
        "tool_finished",
        "text_delta",
        "completed",
    ]
    assert gateway.calls == [("recipe_list_recipes", {})]
    stored = await service.get_session(session.uuid, context())
    assert stored.messages[-1].content == "J'ai trouvé Cookies."


@pytest.mark.asyncio
async def test_identity_profile_is_never_exposed_to_the_model() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(AssistantDecision(message="Bonjour."))
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    await collect(service.stream_turn(session.uuid, "Bonjour", context()))

    assert "recipe_get_profile" not in model.seen_tool_names


@pytest.mark.asyncio
async def test_mutation_is_proposed_then_confirmed_once_and_reread() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Je vous propose de créer la liste.",
            write_call=ToolCall(
                name="shopping_create_shopping_list", arguments={"name": "Goûter"}
            ),
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(service.stream_turn(session.uuid, "Crée Goûter", context()))
    proposal_event = next(item for item in events if item.event == "proposal")
    proposal_id = proposal_event.data["proposal"]["uuid"]
    proposal = await service.get_proposal(proposal_id, context())
    assert proposal.status is ProposalStatus.PENDING
    assert gateway.calls == []

    applied = await service.confirm_proposal(
        proposal.uuid, proposal.confirmation_digest, context()
    )
    repeated = await service.confirm_proposal(
        proposal.uuid, proposal.confirmation_digest, context()
    )

    assert applied.status is ProposalStatus.APPLIED
    assert repeated.result == applied.result
    assert gateway.calls == [
        ("shopping_create_shopping_list", {"name": "Goûter"}),
        ("shopping_get_shopping_list", {"uuid": "list-1"}),
    ]


@pytest.mark.asyncio
async def test_stale_target_requires_new_proposal_without_write() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.state["list-1"] = {"uuid": "list-1", "name": "Avant", "version": 1}
    model = FakeModel(
        AssistantDecision(
            message="Je propose le renommage.",
            write_call=ToolCall(
                name="shopping_update_shopping_list",
                arguments={"uuid": "list-1", "name": "Après"},
            ),
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())
    events = await collect(service.stream_turn(session.uuid, "Renomme", context()))
    proposal_id = next(
        item.data["proposal"]["uuid"] for item in events if item.event == "proposal"
    )
    proposal = await service.get_proposal(proposal_id, context())
    gateway.state["list-1"]["version"] = 2

    with pytest.raises(ProposalConflictError, match="cible a changé"):
        await service.confirm_proposal(
            proposal.uuid, proposal.confirmation_digest, context()
        )

    stored = await service.get_proposal(proposal.uuid, context())
    assert stored.status is ProposalStatus.STALE
    assert all(name != "shopping_update_shopping_list" for name, _ in gateway.calls)


@pytest.mark.asyncio
async def test_failed_downstream_is_in_doubt_and_never_retried() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.fail.add("shopping_create_shopping_list")
    model = FakeModel(
        AssistantDecision(
            message="Proposition.",
            write_call=ToolCall(
                name="shopping_create_shopping_list", arguments={"name": "Test"}
            ),
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())
    events = await collect(service.stream_turn(session.uuid, "Crée", context()))
    proposal_id = next(
        item.data["proposal"]["uuid"] for item in events if item.event == "proposal"
    )
    proposal = await service.get_proposal(proposal_id, context())

    with pytest.raises(ExecutionInDoubtError):
        await service.confirm_proposal(
            proposal.uuid, proposal.confirmation_digest, context()
        )
    with pytest.raises(ExecutionInDoubtError):
        await service.confirm_proposal(
            proposal.uuid, proposal.confirmation_digest, context()
        )
    assert [name for name, _ in gateway.calls].count(
        "shopping_create_shopping_list"
    ) == 1


@pytest.mark.asyncio
async def test_cancel_is_idempotent_and_tenant_isolated() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Proposition.",
            write_call=ToolCall(
                name="shopping_create_shopping_list", arguments={"name": "Test"}
            ),
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())
    events = await collect(service.stream_turn(session.uuid, "Crée", context()))
    proposal_id = next(
        item.data["proposal"]["uuid"] for item in events if item.event == "proposal"
    )
    first = await service.cancel_proposal(proposal_id, context())
    second = await service.cancel_proposal(proposal_id, context())
    assert first.status is second.status is ProposalStatus.CANCELLED
    with pytest.raises(NotFoundError):
        await service.get_session(session.uuid, context(tenant="other"))
    with pytest.raises(NotFoundError):
        await service.get_proposal(proposal_id, context(user="other"))


@pytest.mark.asyncio
async def test_model_cannot_request_denied_tool() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Impossible.",
            write_call=ToolCall(name="shopping_purge_all", arguments={}),
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())
    with pytest.raises(ToolNotAllowedError):
        await collect(service.stream_turn(session.uuid, "Purge", context()))
    assert gateway.calls == []


@pytest.mark.asyncio
async def test_misplaced_allowed_mutation_becomes_proposal_not_execution() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Je propose la création.",
            read_calls=[
                ToolCall(
                    name="shopping_create_shopping_list",
                    arguments={"name": "Canal corrigé"},
                )
            ],
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())
    events = await collect(service.stream_turn(session.uuid, "Crée", context()))
    assert any(item.event == "proposal" for item in events)
    assert gateway.calls == []


def test_compaction_and_uuid_detection_remove_embedded_binary() -> None:
    value = {
        "result": {
            "uuid": "abc",
            "avatar_data": "data:image/png;base64,secret",
            "nested": [{"created_by": "secret", "name": "Visible"}],
        }
    }
    assert compact_value(value) == {"uuid": "abc", "nested": [{"name": "Visible"}]}
    assert find_uuid(value) == "abc"
