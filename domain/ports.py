"""Hexagonal ports for persistence, MCP and the language model."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, Protocol

from domain.models import (
    AssistantDecision,
    ChatMessage,
    ChatSession,
    MutationProposal,
    ToolDefinition,
    ToolObservation,
)


class ConversationRepository(Protocol):
    async def create_session(self, session: ChatSession) -> ChatSession: ...

    async def get_session(
        self, session_id: str, *, tenant_id: str, user_id: str
    ) -> ChatSession | None: ...

    async def save_session(self, session: ChatSession) -> ChatSession: ...

    async def list_sessions(
        self, *, tenant_id: str, user_id: str, limit: int
    ) -> list[ChatSession]: ...

    async def get_latest_onboarding_session(
        self, *, tenant_id: str, user_id: str
    ) -> ChatSession | None: ...

    async def save_proposal(self, proposal: MutationProposal) -> MutationProposal: ...

    async def get_proposal(
        self, proposal_id: str, *, tenant_id: str, user_id: str
    ) -> MutationProposal | None: ...

    async def claim_proposal(
        self,
        proposal_id: str,
        *,
        tenant_id: str,
        user_id: str,
        confirmation_digest: str,
    ) -> MutationProposal | None: ...


class MCPGateway(Protocol):
    async def list_tools(self, headers: Mapping[str, str]) -> list[ToolDefinition]: ...

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any], headers: Mapping[str, str]
    ) -> Any: ...


class ChatModel(Protocol):
    async def decide(
        self,
        *,
        history: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        observations: Sequence[ToolObservation],
    ) -> AssistantDecision: ...

    def stream_text(self, text: str) -> AsyncIterator[str]: ...
