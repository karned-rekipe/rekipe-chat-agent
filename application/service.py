"""Conversation orchestration and human-confirmed MCP mutations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from application.policy import (
    READ_TOOL_ALLOWLIST,
    MutationSpec,
    is_read_allowed,
    mutation_spec,
)
from domain.errors import (
    ExecutionInDoubtError,
    ForbiddenError,
    NotFoundError,
    ProposalConflictError,
    ProposalExpiredError,
    ToolNotAllowedError,
)
from domain.models import (
    AssistantDecision,
    ChatEvent,
    ChatMessage,
    ChatSession,
    MessageRole,
    MutationProposal,
    ProposalStatus,
    ToolCall,
    ToolDefinition,
    ToolObservation,
    new_id,
    utc_now,
)
from domain.ports import ChatModel, ConversationRepository, MCPGateway

_SENSITIVE_FIELDS = frozenset(
    {
        "avatar_data",
        "created_by",
        "updated_by",
        "deleted_by",
        "deleted_at",
        "is_deleted",
    }
)


@dataclass(frozen=True, slots=True)
class RequestContext:
    tenant_id: str
    user_id: str
    request_id: str
    forwarded_headers: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ChatLimits:
    session_ttl: timedelta = timedelta(days=7)
    proposal_ttl: timedelta = timedelta(minutes=15)
    audit_ttl: timedelta = timedelta(days=30)
    message_limit: int = 50
    reasoning_rounds: int = 3


class ChatService:
    def __init__(
        self,
        repository: ConversationRepository,
        gateway: MCPGateway,
        model: ChatModel,
        *,
        limits: ChatLimits | None = None,
    ) -> None:
        self._repository = repository
        self._gateway = gateway
        self._model = model
        self._limits = limits or ChatLimits()

    async def create_session(self, context: RequestContext) -> ChatSession:
        now = utc_now()
        session = ChatSession(
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            expires_at=now + self._limits.session_ttl,
        )
        return await self._repository.create_session(session)

    async def get_session(
        self, session_id: str, context: RequestContext
    ) -> ChatSession:
        session = await self._repository.get_session(
            session_id,
            tenant_id=context.tenant_id,
            user_id=context.user_id,
        )
        if session is None:
            raise NotFoundError("Conversation introuvable")
        return session

    async def list_sessions(
        self, context: RequestContext, *, limit: int = 20
    ) -> list[ChatSession]:
        return await self._repository.list_sessions(
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            limit=min(max(limit, 1), 50),
        )

    async def stream_turn(
        self,
        session_id: str,
        content: str,
        context: RequestContext,
    ) -> AsyncIterator[ChatEvent]:
        session = await self.get_session(session_id, context)
        turn_id = new_id()
        yield self._event("started", session_id, turn_id, context)

        session.messages.append(ChatMessage(role=MessageRole.USER, content=content))
        self._touch_session(session)
        await self._repository.save_session(session)

        yield self._event(
            "progress",
            session_id,
            turn_id,
            context,
            message="Analyse de la demande",
        )
        catalog = await self._allowed_catalog(context.forwarded_headers)
        observations: list[ToolObservation] = []

        for _round in range(self._limits.reasoning_rounds):
            decision = await self._model.decide(
                history=session.messages,
                tools=catalog,
                observations=observations,
            )
            decision = _normalize_decision(decision)
            if decision.read_calls:
                for call in decision.read_calls:
                    if not is_read_allowed(call.name):
                        raise ToolNotAllowedError(
                            f"Lecture MCP non autorisée: {call.name}"
                        )
                    yield self._event(
                        "tool_started",
                        session_id,
                        turn_id,
                        context,
                        tool=call.name,
                    )
                    result = await self._gateway.call_tool(
                        call.name,
                        call.arguments,
                        context.forwarded_headers,
                    )
                    observations.append(
                        ToolObservation(call=call, result=compact_value(result))
                    )
                    yield self._event(
                        "tool_finished",
                        session_id,
                        turn_id,
                        context,
                        tool=call.name,
                    )
                continue

            proposal: MutationProposal | None = None
            if decision.write_call is not None:
                proposal = await self._prepare_proposal(
                    session=session,
                    turn_id=turn_id,
                    call=decision.write_call,
                    context=context,
                )

            message = ChatMessage(
                role=MessageRole.ASSISTANT,
                content=decision.message,
                proposal_id=proposal.uuid if proposal else None,
            )
            session.messages.append(message)
            self._touch_session(session)
            await self._repository.save_session(session)
            async for delta in self._model.stream_text(decision.message):
                yield self._event(
                    "text_delta",
                    session_id,
                    turn_id,
                    context,
                    text=delta,
                )
            if proposal is not None:
                yield self._event(
                    "proposal",
                    session_id,
                    turn_id,
                    context,
                    proposal=proposal.model_dump(mode="json"),
                )
            yield self._event(
                "completed",
                session_id,
                turn_id,
                context,
                proposal_id=proposal.uuid if proposal else None,
                model_usage=_model_usage(self._model),
            )
            return

        fallback = "Je n'ai pas pu terminer cette demande avec les lectures autorisées."
        session.messages.append(
            ChatMessage(role=MessageRole.ASSISTANT, content=fallback)
        )
        self._touch_session(session)
        await self._repository.save_session(session)
        yield self._event(
            "text_delta", session_id, turn_id, context, text=fallback
        )
        yield self._event("completed", session_id, turn_id, context)

    async def get_proposal(
        self, proposal_id: str, context: RequestContext
    ) -> MutationProposal:
        proposal = await self._repository.get_proposal(
            proposal_id,
            tenant_id=context.tenant_id,
            user_id=context.user_id,
        )
        if proposal is None:
            raise NotFoundError("Proposition introuvable")
        return proposal

    async def cancel_proposal(
        self, proposal_id: str, context: RequestContext
    ) -> MutationProposal:
        proposal = await self.get_proposal(proposal_id, context)
        if proposal.status is ProposalStatus.CANCELLED:
            return proposal
        if proposal.status is not ProposalStatus.PENDING:
            raise ProposalConflictError("Cette proposition n'est plus annulable")
        proposal.status = ProposalStatus.CANCELLED
        proposal.updated_at = utc_now()
        return await self._repository.save_proposal(proposal)

    async def confirm_proposal(
        self,
        proposal_id: str,
        confirmation_digest: str,
        context: RequestContext,
    ) -> MutationProposal:
        proposal = await self.get_proposal(proposal_id, context)
        already_applied = await self._validate_confirmable(
            proposal, confirmation_digest
        )
        if already_applied:
            return proposal

        spec = mutation_spec(proposal.tool.name)
        if spec is None:
            raise ToolNotAllowedError("Mutation MCP non autorisée")
        current = await self._read_target(
            spec, proposal.tool.arguments, context.forwarded_headers
        )
        await self._reject_stale(proposal, current)
        claimed = await self._claim_proposal(proposal, confirmation_digest, context)
        return await self._execute_claimed(claimed, spec, current, context)

    async def _validate_confirmable(
        self,
        proposal: MutationProposal,
        confirmation_digest: str,
    ) -> bool:
        if proposal.status is ProposalStatus.APPLIED:
            if proposal.confirmation_digest != confirmation_digest:
                raise ProposalConflictError("Le digest de confirmation a changé")
            return True
        if proposal.status is ProposalStatus.IN_DOUBT:
            raise ExecutionInDoubtError(
                "Le résultat de l'appel précédent est incertain; aucun retry automatique"
            )
        if proposal.status is not ProposalStatus.PENDING:
            raise ProposalConflictError("Cette proposition n'est plus confirmable")
        if proposal.expires_at <= utc_now():
            proposal.status = ProposalStatus.EXPIRED
            proposal.updated_at = utc_now()
            await self._repository.save_proposal(proposal)
            raise ProposalExpiredError("La proposition a expiré")
        if proposal.confirmation_digest != confirmation_digest:
            raise ProposalConflictError("La proposition affichée a été modifiée")
        return False

    async def _reject_stale(
        self,
        proposal: MutationProposal,
        current: Any,
    ) -> None:
        if digest(current) != proposal.before_digest:
            proposal.status = ProposalStatus.STALE
            proposal.updated_at = utc_now()
            await self._repository.save_proposal(proposal)
            raise ProposalConflictError(
                "La cible a changé; une nouvelle proposition doit être confirmée"
            )

    async def _claim_proposal(
        self,
        proposal: MutationProposal,
        confirmation_digest: str,
        context: RequestContext,
    ) -> MutationProposal:
        claimed = await self._repository.claim_proposal(
            proposal.uuid,
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            confirmation_digest=confirmation_digest,
        )
        if claimed is None:
            latest = await self.get_proposal(proposal.uuid, context)
            if latest.status is ProposalStatus.APPLIED:
                return latest
            raise ProposalConflictError("La proposition est déjà en cours")
        return claimed

    async def _execute_claimed(
        self,
        claimed: MutationProposal,
        spec: MutationSpec,
        current: Any,
        context: RequestContext,
    ) -> MutationProposal:
        if claimed.status is ProposalStatus.APPLIED:
            return claimed
        arguments = deepcopy(claimed.tool.arguments)
        if spec.expected_version_argument and isinstance(current, dict):
            version = current.get("version")
            if isinstance(version, int):
                arguments[spec.expected_version_argument] = version
        try:
            raw_result = await self._gateway.call_tool(
                claimed.tool.name,
                arguments,
                context.forwarded_headers,
            )
        except Exception as exc:
            claimed.status = ProposalStatus.IN_DOUBT
            claimed.error_code = "downstream_outcome_unknown"
            claimed.updated_at = utc_now()
            await self._repository.save_proposal(claimed)
            raise ExecutionInDoubtError(
                "Résultat MCP incertain; l'écriture ne sera pas rejouée"
            ) from exc

        claimed.result = compact_value(raw_result)
        reread = await self._reread_result(
            spec,
            arguments,
            raw_result,
            context.forwarded_headers,
        )
        if reread is not None:
            claimed.result = compact_value(reread)
        claimed.status = ProposalStatus.APPLIED
        claimed.updated_at = utc_now()
        return await self._repository.save_proposal(claimed)

    async def _allowed_catalog(
        self, headers: Mapping[str, str]
    ) -> list[ToolDefinition]:
        discovered = await self._gateway.list_tools(headers)
        allowed = READ_TOOL_ALLOWLIST | set(
            name for name in (item.name for item in discovered) if mutation_spec(name)
        )
        catalog: list[ToolDefinition] = []
        for item in discovered:
            if item.name not in allowed:
                continue
            channel = (
                "MUTATION: utiliser exclusivement write_call; aucune écriture immédiate."
                if mutation_spec(item.name)
                else "LECTURE: utiliser exclusivement read_calls."
            )
            catalog.append(
                item.model_copy(
                    update={
                        "description": f"[{channel}] {item.description or ''}".strip()
                    }
                )
            )
        return catalog

    async def _prepare_proposal(
        self,
        *,
        session: ChatSession,
        turn_id: str,
        call: ToolCall,
        context: RequestContext,
    ) -> MutationProposal:
        spec = mutation_spec(call.name)
        if spec is None:
            raise ToolNotAllowedError(f"Mutation MCP non autorisée: {call.name}")
        before = await self._read_target(
            spec, call.arguments, context.forwarded_headers
        )
        arguments = deepcopy(call.arguments)
        expected_versions: dict[str, int] = {}
        if spec.expected_version_argument and isinstance(before, dict):
            version = before.get("version")
            if isinstance(version, int):
                arguments[spec.expected_version_argument] = version
                expected_versions[str(_target_value(spec, arguments))] = version
        normalized_call = ToolCall(name=call.name, arguments=arguments)
        after = project_after(call.name, before, arguments)
        warnings = [spec.warning] if spec.warning else []
        target = {
            "kind": call.name.split("_", 1)[0],
            "identifier": _target_value(spec, arguments),
        }
        before_hash = digest(before)
        confirmation_hash = digest(
            {
                "session_id": session.uuid,
                "tenant_id": context.tenant_id,
                "user_id": context.user_id,
                "tool": normalized_call.model_dump(mode="json"),
                "before_digest": before_hash,
                "after": after,
            }
        )
        now = utc_now()
        proposal = MutationProposal(
            session_id=session.uuid,
            turn_id=turn_id,
            tenant_id=context.tenant_id,
            user_id=context.user_id,
            tool=normalized_call,
            target=target,
            before=before,
            after=after,
            warnings=warnings,
            expected_versions=expected_versions,
            before_digest=before_hash,
            confirmation_digest=confirmation_hash,
            expires_at=now + self._limits.proposal_ttl,
            purge_at=now + self._limits.audit_ttl,
        )
        return await self._repository.save_proposal(proposal)

    async def _read_target(
        self,
        spec: MutationSpec,
        arguments: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> Any:
        if not spec.read_tool:
            return None
        target = _target_value(spec, arguments)
        if not isinstance(target, str) or not target:
            raise ForbiddenError("La mutation ne cible aucun identifiant explicite")
        result = await self._gateway.call_tool(
            spec.read_tool,
            {spec.read_argument: target},
            headers,
        )
        return compact_value(result)

    async def _reread_result(
        self,
        spec: MutationSpec,
        arguments: Mapping[str, Any],
        raw_result: Any,
        headers: Mapping[str, str],
    ) -> Any:
        if spec.read_tool:
            return await self._read_target(spec, arguments, headers)
        if not spec.create_result_read_tool:
            return None
        created_id = find_uuid(raw_result)
        if created_id is None:
            return None
        return await self._gateway.call_tool(
            spec.create_result_read_tool,
            {"uuid": created_id},
            headers,
        )

    def _touch_session(self, session: ChatSession) -> None:
        now = utc_now()
        session.updated_at = now
        session.expires_at = now + self._limits.session_ttl
        session.messages = session.messages[-self._limits.message_limit :]
        if session.title == "Nouvelle conversation":
            first = next(
                (item.content for item in session.messages if item.role is MessageRole.USER),
                None,
            )
            if first:
                session.title = first[:117] + ("..." if len(first) > 117 else "")

    @staticmethod
    def _event(
        event: str,
        session_id: str,
        turn_id: str,
        context: RequestContext,
        **data: Any,
    ) -> ChatEvent:
        return ChatEvent(
            event=event,  # type: ignore[arg-type]
            session_id=session_id,
            turn_id=turn_id,
            request_id=context.request_id,
            data=data,
        )


def compact_value(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"result"}:
            return compact_value(value["result"])
        return {
            key: compact_value(item)
            for key, item in value.items()
            if key not in _SENSITIVE_FIELDS
            and not (isinstance(item, str) and item.startswith("data:"))
        }
    if isinstance(value, list):
        return [compact_value(item) for item in value]
    return value


def digest(value: Any) -> str:
    encoded = json.dumps(
        compact_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def project_after(name: str, before: Any, arguments: Mapping[str, Any]) -> Any:
    if before is None:
        return {"operation": name, "create": compact_value(dict(arguments))}
    projected = deepcopy(before)
    if isinstance(projected, dict):
        if isinstance(arguments.get("payload"), Mapping):
            projected.update(compact_value(arguments["payload"]))
        elif isinstance(arguments.get("patch"), Mapping):
            projected.update(compact_value(arguments["patch"]))
        elif name == "planning_transition_meal_plan_status":
            projected["status"] = arguments.get("target_status")
        elif name == "shopping_update_shopping_list":
            projected["name"] = arguments.get("name")
        else:
            projected["requested_change"] = compact_value(dict(arguments))
    return projected


def find_uuid(value: Any) -> str | None:
    compacted = compact_value(value)
    if isinstance(compacted, dict):
        for key in ("uuid", "id"):
            candidate = compacted.get(key)
            if isinstance(candidate, str):
                return candidate
        for item in compacted.values():
            found = find_uuid(item)
            if found:
                return found
    if isinstance(compacted, list):
        for item in compacted:
            found = find_uuid(item)
            if found:
                return found
    return None


def _target_value(spec: MutationSpec, arguments: Mapping[str, Any]) -> Any:
    if not spec.target_argument:
        return None
    return arguments.get(spec.target_argument)


def _model_usage(model: ChatModel) -> dict[str, int]:
    getter = getattr(model, "usage_metadata", None)
    if callable(getter):
        value = getter()
        if isinstance(value, dict):
            return {
                str(key): int(item)
                for key, item in value.items()
                if isinstance(item, int)
            }
    return {}


def _normalize_decision(decision: AssistantDecision) -> AssistantDecision:
    misplaced_mutations = [
        call for call in decision.read_calls if mutation_spec(call.name) is not None
    ]
    if not misplaced_mutations:
        return decision
    regular_reads = [call for call in decision.read_calls if is_read_allowed(call.name)]
    if (
        len(misplaced_mutations) == 1
        and not regular_reads
        and decision.write_call is None
    ):
        return decision.model_copy(
            update={"read_calls": [], "write_call": misplaced_mutations[0]}
        )
    raise ToolNotAllowedError("Une mutation a été placée dans un canal non autorisé")
