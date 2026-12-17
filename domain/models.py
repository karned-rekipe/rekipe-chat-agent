"""Conversation-owned models; no Rekipe business entity is duplicated here."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid4())


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ProposalStatus(StrEnum):
    PENDING = "pending"
    EXECUTING = "executing"
    APPLIED = "applied"
    CANCELLED = "cancelled"
    STALE = "stale"
    EXPIRED = "expired"
    IN_DOUBT = "in_doubt"
    FAILED = "failed"


class ChatSessionKind(StrEnum):
    CONVERSATION = "conversation"
    ONBOARDING = "onboarding"


class OnboardingStatus(StrEnum):
    NOT_STARTED = "not_started"
    COLLECTING = "collecting"
    PROPOSAL_READY = "proposal_ready"
    APPLYING = "applying"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class ReadinessLevel(StrEnum):
    REQUIRED = "required"
    RECOMMENDED = "recommended"
    OPTIONAL = "optional"
    DEFERRED = "deferred"


class ReadinessState(StrEnum):
    COMPLETE = "complete"
    MISSING = "missing"
    UNAVAILABLE = "unavailable"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uuid: str = Field(default_factory=new_id)
    role: MessageRole
    content: str = Field(min_length=1, max_length=20_000)
    proposal_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ChatSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uuid: str = Field(default_factory=new_id)
    tenant_id: str = Field(min_length=1, max_length=255)
    user_id: str = Field(min_length=1, max_length=255)
    kind: ChatSessionKind = ChatSessionKind.CONVERSATION
    onboarding_status: OnboardingStatus | None = None
    title: str = Field(default="Nouvelle conversation", max_length=120)
    messages: list[ChatMessage] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=160)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)


class AssistantDecision(BaseModel):
    """Strict model output; the application still authorizes every call."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=12_000)
    read_calls: list[ToolCall] = Field(default_factory=list, max_length=5)
    write_call: ToolCall | None = None


class ToolObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call: ToolCall
    result: Any


class MutationProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uuid: str = Field(default_factory=new_id)
    session_id: str
    turn_id: str
    tenant_id: str
    user_id: str
    tool: ToolCall
    target: dict[str, Any]
    before: Any = None
    after: Any = None
    warnings: list[str] = Field(default_factory=list)
    expected_versions: dict[str, int] = Field(default_factory=dict)
    before_digest: str
    confirmation_digest: str
    status: ProposalStatus = ProposalStatus.PENDING
    result: Any = None
    error_code: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    purge_at: datetime


class ChatEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: Literal[
        "started",
        "progress",
        "text_delta",
        "tool_started",
        "tool_finished",
        "proposal",
        "completed",
        "error",
    ]
    session_id: str
    turn_id: str
    request_id: str
    data: dict[str, Any] = Field(default_factory=dict)


class ReadinessEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    level: ReadinessLevel
    state: ReadinessState
    owner: str
    read_tool: str
    correction_tools: tuple[str, ...] = ()
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class OnboardingReadiness(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ready: bool
    estimated_minutes: int = Field(ge=0, le=60)
    evidence: tuple[ReadinessEvidence, ...]
    next_question: str | None = None


class OnboardingProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session: ChatSession
    status: OnboardingStatus
    readiness: OnboardingReadiness
