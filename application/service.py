"""Conversation orchestration and human-confirmed MCP mutations."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import AsyncIterator, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from application.policy import (
    READ_TOOL_ALLOWLIST,
    MutationSpec,
    is_read_allowed,
    mutation_spec,
)
from application.recipe_search import rank_recipe_candidates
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
    ChatSessionKind,
    MessageRole,
    MutationProposal,
    OnboardingProgress,
    OnboardingReadiness,
    OnboardingStatus,
    ProposalStatus,
    ReadinessLevel,
    ReadinessState,
    ToolCall,
    ToolDefinition,
    ToolObservation,
    new_id,
    utc_now,
)
from application.onboarding import OnboardingReadinessChecker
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

_FRENCH_MONTHS = (
    "",
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)

_SLOT_LABELS = {
    "breakfast": "petit-déjeuner",
    "lunch": "déjeuner",
    "gouter": "goûter",
    "dinner": "dîner",
}

_SLOT_CODE_ALIASES = {
    "breakfast": "breakfast",
    "matin": "breakfast",
    "petit dej": "breakfast",
    "petit dejeuner": "breakfast",
    "lunch": "lunch",
    "midi": "lunch",
    "dejeuner": "lunch",
    "gouter": "gouter",
    "quatre heures": "gouter",
    "collation": "gouter",
    "dinner": "dinner",
    "soir": "dinner",
    "souper": "dinner",
    "diner": "dinner",
}

_PLANNING_OPERATION_ALIASES = {
    "add": "add_item",
    "ajoute": "add_item",
    "ajouter": "add_item",
}

_PLANNING_PATCH_TOOLS = frozenset(
    {"planning_patch_calendar", "planning_patch_meal_plan_slots"}
)

_ACTION_MARKERS = (
    "ajoute",
    "ajouter",
    "cree",
    "creer",
    "modifie",
    "modifier",
    "mets",
    "mettre",
    "planifie",
    "planifier",
    "genere",
    "generer",
    "renomme",
    "renommer",
    "coche",
    "cocher",
    "decale",
    "decaler",
    "deplace",
    "deplacer",
    "passe",
    "passer",
    "reporte",
    "reporter",
    "avance",
    "avancer",
)

_PLANNING_ADD_MARKERS = (
    "ajoute",
    "ajouter",
    "mets",
    "mettre",
    "planifie",
    "planifier",
)

_PLANNING_MOVE_MARKERS = (
    "avance",
    "avancer",
    "decale",
    "decaler",
    "deplace",
    "deplacer",
    "passe",
    "passer",
    "reporte",
    "reporter",
)

_PLANNING_TIME_MARKERS = (
    "aujourd hui",
    "demain",
    "apres demain",
    "lundi",
    "mardi",
    "mercredi",
    "jeudi",
    "vendredi",
    "samedi",
    "dimanche",
)

_WEEKDAY_INDEX = {
    "lundi": 0,
    "mardi": 1,
    "mercredi": 2,
    "jeudi": 3,
    "vendredi": 4,
    "samedi": 5,
    "dimanche": 6,
}

_PLANNING_MOVE_RANGE = re.compile(
    r"\b(?:de|du)\s+(?P<source>.+?)\s+(?:a|au|aux)\s+(?P<target>.+)$"
)

_CONFIRMATION_MARKERS = (
    "faut il",
    "puis je",
    "dois je",
    "veux tu que",
    "souhaites tu",
    "souhaitez vous",
    "est ce que je peux",
    "confirme",
)

_CLARIFICATION_MARKERS = (
    "combien",
    "quel ",
    "quelle ",
    "quand",
    "precise",
    "lequel",
    "laquelle",
)

_MEAL_PLANNING_MARKERS = (
    "petit dejeuner",
    "dejeuner",
    "midi",
    "gouter",
    "diner",
    "soir",
    "repas",
    "planning",
)

_ATTENDANCE_PHRASE = re.compile(
    r"\b(?:pour\s+)?\d+\s*(?:personnes?|convives?)\b",
    flags=re.IGNORECASE,
)
_RECIPE_CHOICE_LINE = re.compile(
    r"^\s*(?P<number>\d{1,2})\s*[.)-]\s*(?P<title>\S.*)\s*$",
    flags=re.MULTILINE,
)
_RECIPE_CHOICE_NUMBER_MARKERS = frozenset(
    {"choix", "choisi", "choisis", "numero", "option", "prends", "veux"}
)

_RECIPE_URL = re.compile(r"https?://[^\s<>\"']+", flags=re.IGNORECASE)
_RECIPE_CREATION_ACTION_MARKERS = (
    "ajoute",
    "ajouter",
    "cree",
    "creer",
    "importe",
    "importer",
    "enregistre",
    "enregistrer",
)
_RECIPE_DUPLICATE_MARKERS = (
    "cree la quand meme",
    "creer quand meme",
    "meme si elle existe",
    "accepte le doublon",
    "cree un doublon",
)


@dataclass(frozen=True, slots=True)
class RequestContext:
    tenant_id: str
    membership_id: str
    user_id: str
    roles: frozenset[str]
    scopes: frozenset[str]
    request_id: str
    forwarded_headers: Mapping[str, str]

    @property
    def can_write(self) -> bool:
        return not self.roles.isdisjoint({"admin", "member"})


@dataclass(frozen=True, slots=True)
class ChatLimits:
    session_ttl: timedelta = timedelta(days=7)
    proposal_ttl: timedelta = timedelta(minutes=15)
    audit_ttl: timedelta = timedelta(days=30)
    message_limit: int = 50
    reasoning_rounds: int = 8


@dataclass(frozen=True, slots=True)
class _RecipeChoiceContext:
    request: str
    selected_title: str


class _ProposalCorrectionNeeded(Exception):
    def __init__(
        self,
        errors: list[str],
        *,
        status: str = "invalid_target_state",
        user_message: str | None = None,
    ) -> None:
        super().__init__("La proposition doit être corrigée")
        self.errors = errors
        self.status = status
        self.user_message = user_message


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

    async def onboarding_readiness(
        self,
        context: RequestContext,
    ) -> OnboardingReadiness:
        return await OnboardingReadinessChecker(self._gateway).check(context)

    async def start_onboarding(
        self,
        context: RequestContext,
    ) -> OnboardingProgress:
        self._require_onboarding_admin(context)
        session = await self._repository.get_latest_onboarding_session(
            tenant_id=context.tenant_id,
            user_id=context.user_id,
        )
        if (
            session is None
            or session.expires_at <= utc_now()
            or session.onboarding_status is OnboardingStatus.CANCELLED
        ):
            now = utc_now()
            session = ChatSession(
                tenant_id=context.tenant_id,
                user_id=context.user_id,
                kind=ChatSessionKind.ONBOARDING,
                onboarding_status=OnboardingStatus.NOT_STARTED,
                title="Configuration du foyer",
                expires_at=now + self._limits.session_ttl,
            )
            session = await self._repository.create_session(session)
        return await self._refresh_onboarding_progress(session, context)

    async def current_onboarding(
        self,
        context: RequestContext,
    ) -> OnboardingProgress:
        self._require_onboarding_admin(context)
        session = await self._repository.get_latest_onboarding_session(
            tenant_id=context.tenant_id,
            user_id=context.user_id,
        )
        if session is None or session.expires_at <= utc_now():
            raise NotFoundError("Parcours d’onboarding introuvable")
        return await self._refresh_onboarding_progress(session, context)

    async def refresh_onboarding(
        self,
        session_id: str,
        context: RequestContext,
    ) -> OnboardingProgress:
        self._require_onboarding_admin(context)
        session = await self.get_session(session_id, context)
        self._require_onboarding_session(session)
        return await self._refresh_onboarding_progress(session, context)

    async def cancel_onboarding(
        self,
        session_id: str,
        context: RequestContext,
    ) -> OnboardingProgress:
        self._require_onboarding_admin(context)
        session = await self.get_session(session_id, context)
        self._require_onboarding_session(session)
        session.onboarding_status = OnboardingStatus.CANCELLED
        self._touch_session(session)
        session = await self._repository.save_session(session)
        readiness = await self.onboarding_readiness(context)
        return OnboardingProgress(
            session=session,
            status=OnboardingStatus.CANCELLED,
            readiness=readiness,
        )

    async def _refresh_onboarding_progress(
        self,
        session: ChatSession,
        context: RequestContext,
    ) -> OnboardingProgress:
        self._require_onboarding_session(session)
        readiness = await self.onboarding_readiness(context)
        if session.onboarding_status is OnboardingStatus.CANCELLED:
            status = OnboardingStatus.CANCELLED
        elif readiness.ready:
            status = OnboardingStatus.COMPLETED
        elif any(
            item.level is ReadinessLevel.REQUIRED
            and item.state is ReadinessState.UNAVAILABLE
            for item in readiness.evidence
        ):
            status = OnboardingStatus.BLOCKED
        else:
            status = await self._onboarding_activity_status(session)
        if session.onboarding_status is not status:
            session.onboarding_status = status
            self._touch_session(session)
            session = await self._repository.save_session(session)
        return OnboardingProgress(
            session=session,
            status=status,
            readiness=readiness,
        )

    async def _onboarding_activity_status(
        self,
        session: ChatSession,
    ) -> OnboardingStatus:
        seen: set[str] = set()
        for message in reversed(session.messages):
            proposal_id = message.proposal_id
            if proposal_id is None or proposal_id in seen:
                continue
            seen.add(proposal_id)
            proposal = await self._repository.get_proposal(
                proposal_id,
                tenant_id=session.tenant_id,
                user_id=session.user_id,
            )
            if proposal is None:
                continue
            if (
                proposal.status is ProposalStatus.PENDING
                and proposal.expires_at <= utc_now()
            ):
                proposal.status = ProposalStatus.EXPIRED
                proposal.updated_at = utc_now()
                await self._repository.save_proposal(proposal)
            if proposal.status is ProposalStatus.PENDING:
                return OnboardingStatus.PROPOSAL_READY
            if proposal.status is ProposalStatus.EXECUTING:
                return OnboardingStatus.APPLYING
            if proposal.status in {
                ProposalStatus.IN_DOUBT,
                ProposalStatus.FAILED,
                ProposalStatus.STALE,
            }:
                return OnboardingStatus.BLOCKED
            break
        return OnboardingStatus.COLLECTING

    @staticmethod
    def _require_onboarding_admin(context: RequestContext) -> None:
        if "admin" not in context.roles:
            raise ForbiddenError("Seul un administrateur peut configurer le foyer")

    @staticmethod
    def _require_onboarding_session(session: ChatSession) -> None:
        if session.kind is not ChatSessionKind.ONBOARDING:
            raise NotFoundError("Parcours d’onboarding introuvable")

    async def _set_onboarding_status(
        self,
        session_id: str,
        context: RequestContext,
        status: OnboardingStatus,
    ) -> ChatSession | None:
        session = await self._repository.get_session(
            session_id,
            tenant_id=context.tenant_id,
            user_id=context.user_id,
        )
        if session is None or session.kind is not ChatSessionKind.ONBOARDING:
            return None
        if session.onboarding_status is OnboardingStatus.CANCELLED:
            return session
        session.onboarding_status = status
        self._touch_session(session)
        return await self._repository.save_session(session)

    async def stream_turn(
        self,
        session_id: str,
        content: str,
        context: RequestContext,
    ) -> AsyncIterator[ChatEvent]:
        session = await self.get_session(session_id, context)
        session = await self._prepare_onboarding_turn(session)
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
            decision = await self._next_decision(session, catalog, observations)
            decision = unwrap_nested_decision(decision)
            decision = _normalize_decision(decision)
            if decision.read_calls:
                async for event in self._execute_reads(
                    decision.read_calls,
                    catalog,
                    observations,
                    session_id,
                    turn_id,
                    context,
                    planning_recipe_request=(
                        _planning_request_for_current_turn(session.messages) is not None
                    ),
                ):
                    yield event
                continue

            guidance = decision_guidance(
                decision,
                session.messages,
                observations,
            )
            if guidance is not None:
                observations.append(guidance)
                yield self._event(
                    "progress",
                    session_id,
                    turn_id,
                    context,
                    message="Préparation de l'action",
                )
                continue

            try:
                proposal = await self._proposal_from_decision(
                    decision, catalog, session, turn_id, context
                )
            except _ProposalCorrectionNeeded as exc:
                if exc.user_message is not None:
                    decision = AssistantDecision(message=exc.user_message)
                    proposal = None
                else:
                    observations.append(correction_observation(decision, exc))
                    yield self._event(
                        "progress",
                        session_id,
                        turn_id,
                        context,
                        message="Vérification de l'action",
                    )
                    continue

            if proposal is not None and should_auto_apply_planning_addition(
                proposal,
                observations,
                session.messages,
            ):
                yield self._event(
                    "progress",
                    session_id,
                    turn_id,
                    context,
                    message="Ajout dans le planning",
                )
                proposal = await self._auto_apply_proposal(proposal, context)

            async for event in self._emit_response(
                decision,
                proposal,
                session,
                session_id,
                turn_id,
                context,
            ):
                yield event
            return

        fallback = (
            "Je n’ai pas réussi à préparer cette action. "
            "Je n’ai rien modifié dans Rekipe. Réessaie en indiquant la recette "
            "et le créneau."
        )
        session.messages.append(
            ChatMessage(role=MessageRole.ASSISTANT, content=fallback)
        )
        self._touch_session(session)
        await self._repository.save_session(session)
        yield self._event("text_delta", session_id, turn_id, context, text=fallback)
        yield self._event("completed", session_id, turn_id, context)

    async def _auto_apply_proposal(
        self,
        proposal: MutationProposal,
        context: RequestContext,
    ) -> MutationProposal:
        try:
            return await self.confirm_proposal(
                proposal.uuid,
                proposal.confirmation_digest,
                context,
            )
        except ExecutionInDoubtError:
            return await self.get_proposal(proposal.uuid, context)

    async def _next_decision(
        self,
        session: ChatSession,
        catalog: list[ToolDefinition],
        observations: list[ToolObservation],
    ) -> AssistantDecision:
        recipe_creation = deterministic_recipe_creation_decision(session.messages)
        if recipe_creation is not None:
            return recipe_creation
        created_recipe_followup = await self._created_recipe_followup_decision(
            session,
            observations,
        )
        if created_recipe_followup is not None:
            return created_recipe_followup
        selected = deterministic_planning_selected_recipe_decision(
            session.messages,
            observations,
        )
        if selected is not None:
            return selected
        unavailable = deterministic_planning_recipe_unavailable_decision(
            session.messages,
            observations,
        )
        if unavailable is not None:
            return unavailable
        choice = deterministic_planning_recipe_choice_decision(
            session.messages,
            observations,
        )
        if choice is not None:
            return choice
        deterministic = deterministic_planning_addition_decision(
            session.messages,
            observations,
        )
        if deterministic is not None:
            return deterministic
        return await self._model.decide(
            history=model_history(session.messages),
            tools=catalog,
            observations=observations,
        )

    async def _created_recipe_followup_decision(
        self,
        session: ChatSession,
        observations: list[ToolObservation],
    ) -> AssistantDecision | None:
        request = _latest_user_planning_add_request(session.messages)
        if request is None or not _planning_request_uses_previous_recipe(request):
            return None
        proposal = await self._latest_applied_recipe_creation(session)
        if proposal is None:
            return None
        recipe_uuid = find_uuid(proposal.result)
        target_date = _target_date_from_request(request)
        if recipe_uuid is None or target_date is None:
            return None

        reads: list[ToolCall] = []
        if _recipe_detail_by_uuid(observations, recipe_uuid) is None:
            reads.append(
                ToolCall(name="recipe_get_recipe", arguments={"uuid": recipe_uuid})
            )
        if not _calendar_observation_covers(observations, target_date):
            reads.append(
                ToolCall(
                    name="planning_get_meal_calendar",
                    arguments={"date_from": target_date, "date_to": target_date},
                )
            )
        if reads:
            name = _recipe_name_from_result(proposal.result)
            label = f" « {name} »" if name else " la recette créée"
            return AssistantDecision(
                message=f"Je retrouve{label} et le créneau demandé.",
                read_calls=reads,
            )
        return deterministic_planning_addition_decision(
            session.messages,
            observations,
            request=request,
            expected_recipe_uuid=recipe_uuid,
        )

    async def _latest_applied_recipe_creation(
        self,
        session: ChatSession,
    ) -> MutationProposal | None:
        seen: set[str] = set()
        for message in reversed(session.messages):
            proposal_id = message.proposal_id
            if proposal_id is None or proposal_id in seen:
                continue
            seen.add(proposal_id)
            proposal = await self._repository.get_proposal(
                proposal_id,
                tenant_id=session.tenant_id,
                user_id=session.user_id,
            )
            if (
                proposal is not None
                and proposal.status is ProposalStatus.APPLIED
                and proposal.tool.name == "recipe_creator_ai_create_recipe_from_url"
            ):
                return proposal
        return None

    async def _execute_reads(
        self,
        calls: list[ToolCall],
        catalog: list[ToolDefinition],
        observations: list[ToolObservation],
        session_id: str,
        turn_id: str,
        context: RequestContext,
        *,
        planning_recipe_request: bool,
    ) -> AsyncIterator[ChatEvent]:
        for call in calls:
            if not is_read_allowed(call.name):
                raise ToolNotAllowedError(f"Lecture MCP non autorisée: {call.name}")
            call = normalize_read_arguments(call, catalog)
            yield self._event(
                "tool_started", session_id, turn_id, context, tool=call.name
            )
            result = await self._execute_read_call(
                call,
                context.forwarded_headers,
                planning_recipe_request=planning_recipe_request,
            )
            observations.append(
                ToolObservation(call=call, result=compact_value(result))
            )
            yield self._event(
                "tool_finished", session_id, turn_id, context, tool=call.name
            )

    async def _execute_read_call(
        self,
        call: ToolCall,
        headers: Mapping[str, str],
        *,
        planning_recipe_request: bool,
    ) -> Any:
        result = await self._gateway.call_tool(call.name, call.arguments, headers)
        query = call.arguments.get("name")
        if not _needs_recipe_fallback(call, query, result):
            return result

        recipes = await self._load_recipe_catalog(
            call.arguments,
            headers,
            eligible_only=planning_recipe_request,
        )
        assert isinstance(query, str)
        candidates = rank_recipe_candidates(query, recipes)
        if candidates or not planning_recipe_request:
            return candidates

        all_recipes = await self._load_recipe_catalog(
            call.arguments,
            headers,
            eligible_only=False,
            discard_eligibility_filter=True,
        )
        return [
            _unavailable_recipe(candidate)
            for candidate in rank_recipe_candidates(query, all_recipes)
        ]

    async def _load_recipe_catalog(
        self,
        original_arguments: Mapping[str, Any],
        headers: Mapping[str, str],
        *,
        eligible_only: bool,
        discard_eligibility_filter: bool = False,
    ) -> list[Mapping[str, Any]]:
        recipes: list[Mapping[str, Any]] = []
        page_size = 200
        for offset in range(0, 1000, page_size):
            ignored = {"name", "offset", "limit"}
            if discard_eligibility_filter:
                ignored.add("meal_planner_eligible")
            arguments = {
                key: value
                for key, value in original_arguments.items()
                if key not in ignored
            }
            if eligible_only:
                arguments["meal_planner_eligible"] = True
            arguments.update({"offset": offset, "limit": page_size})
            page = await self._gateway.call_tool(
                "recipe_list_recipes",
                arguments,
                headers,
            )
            items = _result_items(page, ("data", "items", "recipes"))
            recipes.extend(items)
            if len(items) < page_size:
                break
        return recipes

    async def _proposal_from_decision(
        self,
        decision: AssistantDecision,
        catalog: list[ToolDefinition],
        session: ChatSession,
        turn_id: str,
        context: RequestContext,
    ) -> MutationProposal | None:
        call = decision.write_call
        if call is None:
            return None
        if not context.can_write:
            raise ForbiddenError("Ce membership ne peut pas modifier les données")
        if (
            call.name == "planning_create_meal_plan"
            and _planning_request_for_current_turn(session.messages) is not None
        ):
            raise _ProposalCorrectionNeeded(
                [
                    "utiliser planning_get_meal_calendar puis modifier son UUID; "
                    "ne pas créer un planning pour ajouter une recette"
                ],
                status="invalid_target",
            )
        if mutation_spec(call.name) is None:
            raise ToolNotAllowedError(f"Mutation MCP non autorisée: {call.name}")
        if call.name not in _PLANNING_PATCH_TOOLS:
            errors = [
                *validate_tool_arguments(call, catalog),
                *validate_mutation_semantics(call),
            ]
            if errors:
                raise _ProposalCorrectionNeeded(errors, status="invalid_arguments")
        elif call.name == "planning_patch_meal_plan_slots" and not isinstance(
            call.arguments.get("uuid"), str
        ):
            raise _ProposalCorrectionNeeded(
                ["arguments.uuid: identifiant du planning obligatoire"],
                status="invalid_arguments",
            )
        return await self._prepare_proposal(
            session=session,
            turn_id=turn_id,
            call=call,
            catalog=catalog,
            context=context,
        )

    async def _emit_response(
        self,
        decision: AssistantDecision,
        proposal: MutationProposal | None,
        session: ChatSession,
        session_id: str,
        turn_id: str,
        context: RequestContext,
    ) -> AsyncIterator[ChatEvent]:
        content = proposal_response_message(decision, proposal)
        session.messages.append(
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=content,
                proposal_id=proposal.uuid if proposal else None,
            )
        )
        await self._save_response_session(session, proposal, context)
        if proposal is not None and proposal.status is ProposalStatus.APPLIED:
            yield self._event(
                "proposal",
                session_id,
                turn_id,
                context,
                proposal=proposal.model_dump(mode="json"),
            )
        async for delta in self._model.stream_text(content):
            yield self._event("text_delta", session_id, turn_id, context, text=delta)
        if proposal is not None and proposal.status is not ProposalStatus.APPLIED:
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

    async def _prepare_onboarding_turn(self, session: ChatSession) -> ChatSession:
        if session.kind is not ChatSessionKind.ONBOARDING:
            return session
        if session.onboarding_status is OnboardingStatus.CANCELLED:
            raise ProposalConflictError("Ce parcours a été annulé")
        if session.onboarding_status is OnboardingStatus.COMPLETED:
            return session
        session.onboarding_status = OnboardingStatus.COLLECTING
        self._touch_session(session)
        return await self._repository.save_session(session)

    async def _save_response_session(
        self,
        session: ChatSession,
        proposal: MutationProposal | None,
        context: RequestContext,
    ) -> None:
        if session.kind is ChatSessionKind.ONBOARDING:
            if proposal is not None and proposal.status is ProposalStatus.PENDING:
                session.onboarding_status = OnboardingStatus.PROPOSAL_READY
            elif session.onboarding_status is not OnboardingStatus.COMPLETED:
                session.onboarding_status = OnboardingStatus.COLLECTING
        self._touch_session(session)
        await self._repository.save_session(session)
        if (
            session.kind is ChatSessionKind.ONBOARDING
            and proposal is not None
            and proposal.status is ProposalStatus.APPLIED
        ):
            await self._refresh_onboarding_progress(session, context)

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
        proposal = await self._repository.save_proposal(proposal)
        await self._set_onboarding_status(
            proposal.session_id,
            context,
            OnboardingStatus.COLLECTING,
        )
        return proposal

    async def confirm_proposal(
        self,
        proposal_id: str,
        confirmation_digest: str,
        context: RequestContext,
    ) -> MutationProposal:
        if not context.can_write:
            raise ForbiddenError("Ce membership ne peut pas confirmer une mutation")
        proposal = await self.get_proposal(proposal_id, context)
        already_applied = await self._validate_confirmable(
            proposal, confirmation_digest
        )
        if already_applied:
            await self._record_applied_proposal_message(proposal)
            onboarding = await self._set_onboarding_status(
                proposal.session_id,
                context,
                OnboardingStatus.APPLYING,
            )
            if onboarding is not None:
                await self._refresh_onboarding_progress(onboarding, context)
            return proposal

        spec = mutation_spec(proposal.tool.name)
        if spec is None:
            raise ToolNotAllowedError("Mutation MCP non autorisée")
        onboarding = await self._set_onboarding_status(
            proposal.session_id,
            context,
            OnboardingStatus.APPLYING,
        )
        try:
            current = await self._read_target(
                spec, proposal.tool.arguments, context.forwarded_headers
            )
            await self._reject_stale(proposal, current)
            claimed = await self._claim_proposal(
                proposal, confirmation_digest, context
            )
            applied = await self._execute_claimed(claimed, spec, current, context)
            await self._record_applied_proposal_message(applied)
        except Exception:
            if onboarding is not None:
                await self._set_onboarding_status(
                    proposal.session_id,
                    context,
                    OnboardingStatus.BLOCKED,
                )
            raise
        if onboarding is not None:
            refreshed = await self.get_session(onboarding.uuid, context)
            await self._refresh_onboarding_progress(refreshed, context)
        return applied

    async def _record_applied_proposal_message(
        self,
        proposal: MutationProposal,
    ) -> None:
        if proposal.status is not ProposalStatus.APPLIED:
            return
        session = await self._repository.get_session(
            proposal.session_id,
            tenant_id=proposal.tenant_id,
            user_id=proposal.user_id,
        )
        if session is None:
            return
        content = applied_proposal_session_message(proposal)
        if any(
            message.role is MessageRole.ASSISTANT
            and message.proposal_id == proposal.uuid
            and message.content == content
            for message in session.messages
        ):
            return
        session.messages.append(
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=content,
                proposal_id=proposal.uuid,
            )
        )
        self._touch_session(session)
        await self._repository.save_session(session)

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
        if proposal.status is ProposalStatus.EXPIRED:
            raise ProposalExpiredError("La proposition a expiré")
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
        catalog: list[ToolDefinition],
        context: RequestContext,
    ) -> MutationProposal:
        spec = mutation_spec(call.name)
        if spec is None:
            raise ToolNotAllowedError(f"Mutation MCP non autorisée: {call.name}")
        before = await self._read_target(
            spec, call.arguments, context.forwarded_headers
        )
        arguments = normalize_mutation_arguments(
            call.name,
            before,
            deepcopy(call.arguments),
        )
        target_errors = validate_mutation_target(call.name, before, arguments)
        if target_errors:
            raise _ProposalCorrectionNeeded(
                target_errors,
                user_message=planning_no_attendees_message(
                    call.name, before, arguments
                ),
            )
        await self._refresh_planning_recipe_snapshots(
            call.name,
            arguments,
            context.forwarded_headers,
        )
        expected_versions = _inject_expected_version(spec, before, arguments)
        normalized_call = ToolCall(name=call.name, arguments=arguments)
        argument_errors = [
            *validate_tool_arguments(normalized_call, catalog),
            *validate_mutation_semantics(normalized_call),
        ]
        if argument_errors:
            raise _ProposalCorrectionNeeded(
                argument_errors,
                status="invalid_arguments",
            )
        after = project_after(call.name, before, arguments)
        warnings = [spec.warning] if spec.warning else []
        target = {
            "kind": call.name.split("_", 1)[0],
            "identifier": _proposal_target_identifier(spec, before, arguments),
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

    async def _refresh_planning_recipe_snapshots(
        self,
        name: str,
        arguments: dict[str, Any],
        headers: Mapping[str, str],
    ) -> None:
        if name not in _PLANNING_PATCH_TOOLS:
            return
        for item in _planning_recipe_items(arguments):
            recipe_uuid = item.get("recipe_uuid")
            if not isinstance(recipe_uuid, str) or not recipe_uuid:
                continue
            recipe = compact_value(
                await self._gateway.call_tool(
                    "recipe_get_recipe",
                    {"uuid": recipe_uuid},
                    headers,
                )
            )
            if isinstance(recipe, Mapping):
                item["recipe_snapshot"] = _recipe_snapshot(recipe, recipe_uuid)

    async def _read_target(
        self,
        spec: MutationSpec,
        arguments: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> Any:
        if not spec.read_tool:
            return None
        if spec.read_without_arguments:
            return await self._gateway.call_tool(spec.read_tool, {}, headers)
        if spec.read_calendar_dates:
            calendar_arguments = _calendar_read_arguments(arguments)
            return await self._gateway.call_tool(
                spec.read_tool,
                calendar_arguments,
                headers,
            )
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
        if duplicate_confirmation_required(raw_result):
            return None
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
                (
                    item.content
                    for item in session.messages
                    if item.role is MessageRole.USER
                ),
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
        for key in ("uuid", "recipe_uuid", "id"):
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


def duplicate_confirmation_required(value: Any) -> bool:
    compacted = compact_value(value)
    if isinstance(compacted, Mapping):
        if compacted.get("duplicate_confirmation_required") is True:
            return True
        return any(duplicate_confirmation_required(item) for item in compacted.values())
    if isinstance(compacted, list):
        return any(duplicate_confirmation_required(item) for item in compacted)
    return False


def _target_value(spec: MutationSpec, arguments: Mapping[str, Any]) -> Any:
    if not spec.target_argument:
        return None
    return arguments.get(spec.target_argument)


def _inject_expected_version(
    spec: MutationSpec,
    before: Any,
    arguments: dict[str, Any],
) -> dict[str, int]:
    if not spec.expected_version_argument or not isinstance(before, Mapping):
        return {}
    version = before.get("version")
    if not isinstance(version, int):
        return {}
    arguments[spec.expected_version_argument] = version
    return {str(_target_value(spec, arguments)): version}


def _proposal_target_identifier(
    spec: MutationSpec,
    before: Any,
    arguments: Mapping[str, Any],
) -> Any:
    target = _target_value(spec, arguments)
    if target is not None or not spec.read_calendar_dates:
        return target
    return before.get("uuid") if isinstance(before, Mapping) else None


def _calendar_read_arguments(arguments: Mapping[str, Any]) -> dict[str, str]:
    payload = arguments.get("payload")
    operations = payload.get("operations") if isinstance(payload, Mapping) else None
    dates = sorted(
        {
            operation["slot_date"]
            for operation in operations or []
            if isinstance(operation, Mapping)
            and isinstance(operation.get("slot_date"), str)
        }
    )
    if not dates:
        raise ForbiddenError("La mutation ne cible aucune date de calendrier")
    return {"date_from": dates[0], "date_to": dates[-1]}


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
    misplaced_read = decision.write_call
    if misplaced_read is not None and is_read_allowed(misplaced_read.name):
        return _move_write_call_to_reads(decision, misplaced_read)
    misplaced_mutations = _mutation_calls(decision.read_calls)
    if not misplaced_mutations:
        return decision
    if len(misplaced_mutations) == 1 and decision.write_call is None:
        return decision.model_copy(
            update={"read_calls": [], "write_call": misplaced_mutations[0]}
        )
    raise ToolNotAllowedError("Une mutation a été placée dans un canal non autorisé")


def _mutation_calls(calls: list[ToolCall]) -> list[ToolCall]:
    return [call for call in calls if mutation_spec(call.name) is not None]


def _move_write_call_to_reads(
    decision: AssistantDecision,
    call: ToolCall,
) -> AssistantDecision:
    if len(decision.read_calls) >= 5:
        raise ToolNotAllowedError("Trop de lectures demandées dans ce tour")
    return decision.model_copy(
        update={"read_calls": [*decision.read_calls, call], "write_call": None}
    )


def unwrap_nested_decision(decision: AssistantDecision) -> AssistantDecision:
    message = decision.message.strip()
    if not (message.startswith("{") and message.endswith("}")):
        return decision
    try:
        nested = AssistantDecision.model_validate(json.loads(message))
    except (ValueError, TypeError):
        return decision
    if decision.read_calls or decision.write_call is not None:
        return decision.model_copy(update={"message": nested.message})
    return nested


def needs_write_call(
    decision: AssistantDecision,
    history: list[ChatMessage],
) -> bool:
    if decision.read_calls or decision.write_call is not None:
        return False
    message = _normalized_text(decision.message)
    confirmation = _contains_marker(message, _CONFIRMATION_MARKERS)
    clarification = _contains_marker(message, _CLARIFICATION_MARKERS)
    bare_question = decision.message.rstrip().endswith("?") and not clarification
    if not confirmation and not bare_question:
        return False
    return _contains_marker(_recent_user_text(history), _ACTION_MARKERS)


def needs_slot_attendance_lookup(
    decision: AssistantDecision,
    history: list[ChatMessage],
) -> bool:
    if decision.read_calls or decision.write_call is not None:
        return False
    message = _normalized_text(decision.message)
    discusses_headcount = "personne" in message or "convive" in message
    user_text = _recent_user_text(history)
    planning_action = _contains_marker(user_text, _ACTION_MARKERS) and _contains_marker(
        user_text, _MEAL_PLANNING_MARKERS
    )
    return discusses_headcount and planning_action


def needs_planning_action_completion(
    decision: AssistantDecision,
    history: list[ChatMessage],
) -> bool:
    if decision.read_calls or decision.write_call is not None:
        return False
    user_text = _recent_user_text(history)
    planning_action = _contains_marker(user_text, _ACTION_MARKERS) and _contains_marker(
        user_text, _MEAL_PLANNING_MARKERS
    )
    if not planning_action:
        return False
    message = _normalized_text(decision.message)
    recipe_not_found = "recette" in message and _contains_marker(
        message, ("aucune recette", "recette introuvable", "recette non trouvee")
    )
    return not recipe_not_found


def decision_guidance(
    decision: AssistantDecision,
    history: list[ChatMessage],
    observations: list[ToolObservation],
) -> ToolObservation | None:
    if _is_recipe_choice_response(
        decision, observations
    ) or _is_recipe_unavailable_response(decision, observations):
        return None
    if needs_planning_action_completion(decision, history):
        return ToolObservation(
            call=ToolCall(name="application_planning_completion_check"),
            result={
                "status": "planning_action_incomplete",
                "instruction": (
                    "La demande est complète. Lis la fiche complète de la recette "
                    "candidate avec recipe_get_recipe, puis fournis la write_call. "
                    "Ne demande pas une permission ou une information déjà disponible."
                ),
            },
        )
    if needs_slot_attendance_lookup(decision, history):
        return ToolObservation(
            call=ToolCall(name="application_slot_attendance_check"),
            result={
                "status": "slot_lookup_required",
                "instruction": (
                    "Ne demande jamais le nombre de personnes. Lis le planning : "
                    "le créneau est l'unique source des participants et du nombre."
                ),
            },
        )
    if not needs_write_call(decision, history):
        return None
    return ToolObservation(
        call=ToolCall(name="application_confirmation_check"),
        result={
            "status": "missing_write_call",
            "instruction": (
                "La question de confirmation doit contenir la write_call complète. "
                "Ne demande pas une seconde confirmation sans proposition exécutable."
            ),
        },
    )


def _is_recipe_choice_response(
    decision: AssistantDecision,
    observations: list[ToolObservation],
) -> bool:
    if decision.read_calls or decision.write_call is not None:
        return False
    candidates = _latest_recipe_candidates(observations)
    if len(candidates) < 2:
        return False
    message = _normalized_text(decision.message)
    matching_titles = sum(
        1
        for candidate in candidates
        if isinstance((title := candidate.get("name")), str)
        and _normalized_text(title).strip() in message
    )
    return matching_titles >= 2 and _contains_marker(
        message,
        ("laquelle", "lequel", "choisis", "choisir"),
    )


def _is_recipe_unavailable_response(
    decision: AssistantDecision,
    observations: list[ToolObservation],
) -> bool:
    if decision.read_calls or decision.write_call is not None:
        return False
    candidates = _latest_recipe_candidates(observations)
    if not candidates or not all(
        candidate.get("meal_planner_eligible") is False for candidate in candidates
    ):
        return False
    message = _normalized_text(decision.message)
    return any(
        isinstance((title := candidate.get("name")), str)
        and _normalized_text(title).strip() in message
        for candidate in candidates
    )


def correction_observation(
    decision: AssistantDecision,
    correction: _ProposalCorrectionNeeded,
) -> ToolObservation:
    call = decision.write_call or ToolCall(name="application_validation")
    return ToolObservation(
        call=call,
        result={
            "status": correction.status,
            "errors": correction.errors,
            "instruction": (
                "Corrige l'appel avec le schéma et l'état lus. "
                "Ne prétends pas que l'action a été effectuée."
            ),
        },
    )


def _recent_user_text(history: list[ChatMessage]) -> str:
    return " ".join(
        _normalized_text(item.content)
        for item in history[-6:]
        if item.role is MessageRole.USER
    )


def model_history(history: list[ChatMessage]) -> list[ChatMessage]:
    latest_user = next(
        (item for item in reversed(history) if item.role is MessageRole.USER),
        None,
    )
    selected_recipe = _resolved_recipe_choice(history)
    if latest_user is not None and _contains_planning_action(latest_user.content):
        return _planning_model_history(history, latest_user)
    user_text = _recent_user_text(history)
    if not _contains_planning_action(user_text):
        return history
    preserved_uuid = (
        latest_user.uuid
        if selected_recipe is not None and latest_user is not None
        else None
    )
    return [
        _planning_aware_message(
            item,
            preserve_numeric=item.uuid == preserved_uuid,
        )
        for item in history
    ]


def _planning_model_history(
    history: list[ChatMessage],
    latest_user: ChatMessage,
) -> list[ChatMessage]:
    contextual_recipe = _latest_applied_recipe_message(history)
    if contextual_recipe is not None and _planning_request_uses_previous_recipe(
        latest_user.content
    ):
        return [contextual_recipe, _planning_aware_message(latest_user)]
    return [_planning_aware_message(latest_user)]


def _contains_planning_action(value: str) -> bool:
    normalized = _normalized_text(value)
    return _contains_marker(normalized, _ACTION_MARKERS) and _contains_marker(
        normalized,
        _MEAL_PLANNING_MARKERS,
    )


def _planning_request_uses_previous_recipe(value: str) -> bool:
    normalized = _normalized_text(value)
    return _contains_marker(
        normalized,
        (
            "cette recette",
            "la recette",
            "celle ci",
            "celle la",
            "ajoute la",
            "ajouter la",
            "ajoute ca",
            "ajouter ca",
            "mets la",
            "mettre la",
            "mets ca",
            "mettre ca",
            "planifie la",
            "planifier la",
            "planifie ca",
            "planifier ca",
        ),
    )


def _latest_applied_recipe_message(
    history: list[ChatMessage],
) -> ChatMessage | None:
    return next(
        (
            message
            for message in reversed(history)
            if message.role is MessageRole.ASSISTANT
            and message.proposal_id is not None
            and "a ete creee avec l ia" in _normalized_text(message.content)
        ),
        None,
    )


def _planning_aware_message(
    message: ChatMessage,
    *,
    preserve_numeric: bool = False,
) -> ChatMessage:
    content = _ATTENDANCE_PHRASE.sub(
        "pour les participants inscrits sur le créneau",
        message.content,
    )
    normalized = _normalized_text(content).strip()
    if (
        message.role is MessageRole.USER
        and normalized.isdigit()
        and not preserve_numeric
    ):
        content = "Utilise les participants inscrits sur le créneau."
    if message.role is MessageRole.ASSISTANT and (
        "combien" in normalized and "personne" in normalized
    ):
        content = "Le nombre de personnes vient du créneau du planning."
    return (
        message
        if content == message.content
        else message.model_copy(update={"content": content})
    )


def _contains_marker(value: str, markers: tuple[str, ...]) -> bool:
    return any(marker in value for marker in markers)


def proposal_confirmation_message(call: ToolCall) -> str:
    if call.name == "recipe_creator_ai_create_recipe_from_url":
        return "Je crée cette recette avec l’IA à partir de ce lien ?"
    if call.name in _PLANNING_PATCH_TOOLS:
        move = _planning_move_details(call)
        if move is not None:
            subject, source_date, source_slot, target_date, target_slot = move
            return (
                f"Je déplace {subject} du {source_slot} du {source_date} "
                f"au {target_slot} du {target_date} ?"
            )
        addition = _planning_addition_details(call)
        if addition is not None:
            subject, slot, planned_date, people = addition
            return f"J’ajoute {subject} au {slot} du {planned_date}{people} ?"
    labels = {
        "recipe_create_recipe": "cette recette",
        "recipe_update_recipe": "cette modification de recette",
        "recipe_patch_recipe": "cette modification de recette",
        "recipe_patch_ingredient_catalog_assignment": "ce classement d’ingrédient",
        "planning_create_meal_plan": "ce nouveau planning",
        "planning_update_meal_plan": "cette modification du planning",
        "planning_transition_meal_plan_status": "ce changement du planning",
        "shopping_create_shopping_list": "cette nouvelle liste de courses",
        "shopping_generate_shopping_list_from_meal_plan": "ces courses",
        "shopping_generate_shopping_list_from_period": "ces courses",
        "shopping_update_shopping_list": "cette modification des courses",
        "shopping_add_manual_shopping_item": "cet ajout aux courses",
        "shopping_set_shopping_item_checked": "ce changement dans les courses",
    }
    return f"J’applique {labels.get(call.name, 'cette modification')} dans Rekipe ?"


def proposal_response_message(
    decision: AssistantDecision,
    proposal: MutationProposal | None,
) -> str:
    if proposal is None:
        return decision.message
    if proposal.status is ProposalStatus.APPLIED:
        return proposal_applied_message(proposal.tool)
    if proposal.status is ProposalStatus.IN_DOUBT:
        return (
            "Je ne peux pas confirmer que la modification a été enregistrée. "
            "Vérifie le planning avant de réessayer, pour éviter un doublon."
        )
    return proposal_confirmation_message(proposal.tool)


def proposal_applied_message(call: ToolCall) -> str:
    if call.name == "recipe_creator_ai_create_recipe_from_url":
        return (
            "C’est fait : la recette a été créée avec l’IA et ajoutée à vos recettes."
        )
    if call.name in _PLANNING_PATCH_TOOLS:
        move = _planning_move_details(call)
        if move is not None:
            subject, _source_date, _source_slot, target_date, target_slot = move
            return (
                f"C’est fait : {subject} a été déplacée au {target_slot} "
                f"du {target_date}."
            )
        addition = _planning_addition_details(call)
        if addition is not None:
            subject, slot, planned_date, people = addition
            return (
                f"C’est fait : {subject} a été ajoutée au {slot} du "
                f"{planned_date}{people}."
            )
    return "C’est fait. La modification a été appliquée dans Rekipe."


def applied_proposal_session_message(proposal: MutationProposal) -> str:
    if proposal.tool.name != "recipe_creator_ai_create_recipe_from_url":
        return proposal_applied_message(proposal.tool)
    name = _recipe_name_from_result(proposal.result)
    label = f"« {name} »" if name else "Cette recette"
    if duplicate_confirmation_required(proposal.result):
        return (
            f"{label} existe déjà dans Rekipe. Rien n’a été créé. "
            "Si vous voulez vraiment un doublon, dites « crée-la quand même »."
        )
    if name:
        return f"C’est fait : {label} a été créée avec l’IA et ajoutée à vos recettes."
    return proposal_applied_message(proposal.tool)


def _recipe_name_from_result(result: Any) -> str | None:
    if not isinstance(result, Mapping):
        return None
    for key in ("name", "recipe_name", "existing_recipe_name"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def deterministic_recipe_creation_decision(
    history: list[ChatMessage],
) -> AssistantDecision | None:
    latest = next(
        (item for item in reversed(history) if item.role is MessageRole.USER),
        None,
    )
    if latest is None:
        return None

    normalized = _normalized_text(latest.content)
    duplicate_requested = _contains_marker(normalized, _RECIPE_DUPLICATE_MARKERS)
    source_url, source_request = _recipe_creation_source(
        history,
        latest.content,
        reuse_previous=duplicate_requested,
    )

    if source_url is None or not _contains_marker(
        normalized, _RECIPE_CREATION_ACTION_MARKERS
    ):
        return None

    generate_image = "sans image" not in _normalized_text(
        f"{source_request} {latest.content}"
    )
    return AssistantDecision(
        message="Je prépare la création de cette recette à partir du lien.",
        write_call=ToolCall(
            name="recipe_creator_ai_create_recipe_from_url",
            arguments={
                "source_url": source_url,
                "allow_duplicate": duplicate_requested,
                "generate_image": generate_image,
            },
        ),
    )


def _recipe_creation_source(
    history: list[ChatMessage],
    latest_content: str,
    *,
    reuse_previous: bool,
) -> tuple[str | None, str]:
    source_url = _recipe_url(latest_content)
    if source_url is not None or not reuse_previous:
        return source_url, latest_content
    for item in reversed(history[:-1]):
        if item.role is MessageRole.USER and (source_url := _recipe_url(item.content)):
            return source_url, item.content
    return None, latest_content


def _recipe_url(value: str) -> str | None:
    match = _RECIPE_URL.search(value)
    if match is None:
        return None
    return match.group(0).rstrip(".,;:!?)]}»")


def should_auto_apply_planning_addition(
    proposal: MutationProposal,
    observations: list[ToolObservation],
    history: list[ChatMessage],
) -> bool:
    """Auto-apply only an explicit, additive and uniquely resolved recipe request."""
    recipe_uuid = _single_added_recipe_uuid(proposal.tool)
    if recipe_uuid is None:
        return False
    candidates = _latest_recipe_candidates(observations)
    return any(
        (
            _selected_recipe_can_be_auto_applied(recipe_uuid, candidates, history),
            _created_recipe_can_be_auto_applied(recipe_uuid, observations, history),
            _unique_recipe_can_be_auto_applied(recipe_uuid, candidates, history),
        )
    )


def _selected_recipe_can_be_auto_applied(
    recipe_uuid: str,
    candidates: list[Mapping[str, Any]],
    history: list[ChatMessage],
) -> bool:
    selected = next(
        (candidate for candidate in candidates if candidate.get("uuid") == recipe_uuid),
        None,
    )
    return selected is not None and _latest_user_selected_recipe(history, selected)


def _created_recipe_can_be_auto_applied(
    recipe_uuid: str,
    observations: list[ToolObservation],
    history: list[ChatMessage],
) -> bool:
    request = _latest_user_planning_add_request(history)
    return (
        request is not None
        and _planning_request_uses_previous_recipe(request)
        and _latest_user_requested_action(history)
        and _single_recipe_detail_uuid(observations) == recipe_uuid
    )


def _unique_recipe_can_be_auto_applied(
    recipe_uuid: str,
    candidates: list[Mapping[str, Any]],
    history: list[ChatMessage],
) -> bool:
    return (
        _latest_user_requested_action(history)
        and _single_candidate_uuid(candidates) == recipe_uuid
    )


def _latest_user_selected_recipe(
    history: list[ChatMessage],
    candidate: Mapping[str, Any],
) -> bool:
    choice = _resolved_recipe_choice(history)
    title = candidate.get("name")
    if choice is None or not isinstance(title, str):
        return False
    return (
        _normalized_text(title).strip()
        == _normalized_text(choice.selected_title).strip()
    )


def deterministic_planning_addition_decision(
    history: list[ChatMessage],
    observations: list[ToolObservation],
    *,
    request: str | None = None,
    expected_recipe_uuid: str | None = None,
) -> AssistantDecision | None:
    """Finish the standard unique-recipe planning flow from trusted reads."""
    request = request or _latest_user_planning_add_request(history)
    if request is None:
        return None
    target_date, slot_code = _planning_target_from_observations(
        request,
        observations,
    )
    recipe = _unique_read_recipe(
        observations,
        expected_recipe_uuid=expected_recipe_uuid,
    )
    plan_uuid = _unique_covering_plan_uuid(observations, target_date)
    if target_date is None or slot_code is None or recipe is None or plan_uuid is None:
        return None
    recipe_uuid = recipe.get("uuid")
    if not isinstance(recipe_uuid, str) or not recipe_uuid:
        return None
    return AssistantDecision(
        message="J’ajoute la recette au créneau demandé.",
        write_call=ToolCall(
            name="planning_patch_calendar",
            arguments={
                "payload": {
                    "operations": [
                        {
                            "op": "add_item",
                            "slot_date": target_date,
                            "slot_code": slot_code,
                            "item": {
                                "item_type": "recipe",
                                "recipe_uuid": recipe_uuid,
                                "recipe_snapshot": _recipe_snapshot(
                                    recipe, recipe_uuid
                                ),
                            },
                        }
                    ]
                },
            },
        ),
    )


def deterministic_planning_recipe_unavailable_decision(
    history: list[ChatMessage],
    observations: list[ToolObservation],
) -> AssistantDecision | None:
    if _latest_user_planning_add_request(history) is None:
        return None
    candidates = _latest_recipe_candidates(observations)
    if not _all_recipes_unavailable(candidates):
        return None
    titles = _recipe_titles(candidates, limit=3)
    if not titles:
        return None
    if len(titles) == 1:
        return AssistantDecision(
            message=(
                f"J’ai trouvé « {titles[0]} », mais je ne peux pas l’ajouter au "
                f"planning : {_unavailable_recipe_detail(candidates[0])}. "
                "Complète d’abord sa fiche recette."
            )
        )
    formatted = ", ".join(f"« {title} »" for title in titles)
    return AssistantDecision(
        message=(
            f"J’ai trouvé {formatted}, mais aucune de ces recettes n’est encore "
            "complète et active. Je ne peux donc pas les ajouter au planning."
        )
    )


def _all_recipes_unavailable(candidates: list[Mapping[str, Any]]) -> bool:
    return bool(candidates) and all(
        candidate.get("meal_planner_eligible") is False for candidate in candidates
    )


def _recipe_titles(candidates: list[Mapping[str, Any]], *, limit: int) -> list[str]:
    return [
        title.strip()
        for candidate in candidates[:limit]
        if isinstance((title := candidate.get("name")), str) and title.strip()
    ]


def _unavailable_recipe_detail(candidate: Mapping[str, Any]) -> str:
    if candidate.get("planning_unavailable_reason") == "missing_ingredients":
        return "elle n’a pas encore d’ingrédients"
    return "elle n’est pas encore active"


def deterministic_planning_selected_recipe_decision(
    history: list[ChatMessage],
    observations: list[ToolObservation],
) -> AssistantDecision | None:
    """Resolve a numbered recipe choice without asking the model to infer it again."""
    choice = _resolved_recipe_choice(history)
    if choice is None:
        return None
    target_date = _target_date_from_request(choice.request)
    slot_code = _slot_code_from_request(choice.request)
    if target_date is None or slot_code is None:
        return None
    reads = _selected_recipe_read_calls(choice, target_date, observations)
    if reads:
        return AssistantDecision(message="Je retrouve ce choix.", read_calls=reads)
    candidate = _selected_recipe_candidate(
        _latest_recipe_candidates(observations),
        choice.selected_title,
    )
    if candidate is None:
        return AssistantDecision(
            message=(
                f"Je ne retrouve plus « {choice.selected_title} » parmi les "
                "recettes disponibles. Rien n’a été ajouté."
            )
        )
    return _selected_recipe_candidate_decision(
        choice,
        candidate,
        history,
        observations,
    )


def _selected_recipe_read_calls(
    choice: _RecipeChoiceContext,
    target_date: str,
    observations: list[ToolObservation],
) -> list[ToolCall]:
    observed_tools = {item.call.name for item in observations}
    reads: list[ToolCall] = []
    if "planning_get_meal_calendar" not in observed_tools:
        reads.append(
            ToolCall(
                name="planning_get_meal_calendar",
                arguments={"date_from": target_date, "date_to": target_date},
            )
        )
    if "recipe_list_recipes" not in observed_tools:
        reads.append(
            ToolCall(
                name="recipe_list_recipes",
                arguments={
                    "name": choice.selected_title,
                    "meal_planner_eligible": True,
                },
            )
        )
    return reads


def _selected_recipe_candidate_decision(
    choice: _RecipeChoiceContext,
    candidate: Mapping[str, Any],
    history: list[ChatMessage],
    observations: list[ToolObservation],
) -> AssistantDecision | None:
    if candidate.get("meal_planner_eligible") is False:
        return AssistantDecision(
            message=(
                f"Je ne peux pas ajouter « {choice.selected_title} » au planning : "
                f"{_unavailable_recipe_detail(candidate)}."
            )
        )
    recipe_uuid = candidate.get("uuid")
    if not isinstance(recipe_uuid, str) or not recipe_uuid:
        return AssistantDecision(
            message=(
                f"Je ne peux pas utiliser « {choice.selected_title} » pour le "
                "moment. Rien n’a été ajouté."
            )
        )
    recipe_detail = _recipe_detail_observation(observations, recipe_uuid)
    if recipe_detail is None:
        return AssistantDecision(
            message="Je vérifie la recette choisie.",
            read_calls=[
                ToolCall(name="recipe_get_recipe", arguments={"uuid": recipe_uuid})
            ],
        )
    if not isinstance(recipe_detail.result, Mapping):
        return AssistantDecision(
            message=(
                f"La recette « {choice.selected_title} » n’est plus disponible. "
                "Rien n’a été ajouté."
            )
        )
    return deterministic_planning_addition_decision(
        history,
        observations,
        request=choice.request,
        expected_recipe_uuid=recipe_uuid,
    )


def _recipe_detail_observation(
    observations: list[ToolObservation],
    recipe_uuid: str,
) -> ToolObservation | None:
    return next(
        (
            item
            for item in reversed(observations)
            if item.call.name == "recipe_get_recipe"
            and item.call.arguments.get("uuid") == recipe_uuid
        ),
        None,
    )


def deterministic_planning_recipe_choice_decision(
    history: list[ChatMessage],
    observations: list[ToolObservation],
) -> AssistantDecision | None:
    if _latest_user_planning_add_request(history) is None:
        return None
    candidates = _latest_recipe_candidates(observations)
    if len(candidates) < 2:
        return None
    titles = [
        title.strip()
        for candidate in candidates[:5]
        if isinstance((title := candidate.get("name")), str) and title.strip()
    ]
    if len(titles) < 2:
        return None
    choices = "\n".join(
        f"{index}. {title}" for index, title in enumerate(titles, start=1)
    )
    return AssistantDecision(
        message=(
            f"J’ai trouvé plusieurs recettes :\n{choices}\nLaquelle veux-tu ajouter ?"
        )
    )


def _planning_request_for_current_turn(
    history: list[ChatMessage],
) -> str | None:
    direct_request = _latest_user_planning_add_request(history)
    if direct_request is not None:
        return direct_request
    choice = _resolved_recipe_choice(history)
    return choice.request if choice is not None else None


def _resolved_recipe_choice(
    history: list[ChatMessage],
) -> _RecipeChoiceContext | None:
    latest_user_index = _latest_user_message_index(history)
    if (
        latest_user_index is None
        or _latest_user_planning_add_request(history) is not None
    ):
        return None
    prompt = _latest_recipe_choice_prompt(history, latest_user_index)
    if prompt is None:
        return None
    prompt_index, choices = prompt
    request = _planning_request_before(history, prompt_index)
    selected_title = _selected_title_after_prompt(
        history,
        prompt_index,
        latest_user_index,
        choices,
    )
    if request is None or selected_title is None:
        return None
    return _RecipeChoiceContext(request=request, selected_title=selected_title)


def _latest_user_message_index(history: list[ChatMessage]) -> int | None:
    return next(
        (
            index
            for index in range(len(history) - 1, -1, -1)
            if history[index].role is MessageRole.USER
        ),
        None,
    )


def _latest_recipe_choice_prompt(
    history: list[ChatMessage],
    latest_user_index: int,
) -> tuple[int, list[tuple[int, str]]] | None:
    for prompt_index in range(latest_user_index - 1, -1, -1):
        prompt = history[prompt_index]
        if prompt.role is not MessageRole.ASSISTANT:
            continue
        choices = _recipe_choices_from_prompt(prompt.content)
        if len(choices) >= 2:
            return prompt_index, choices
    return None


def _selected_title_after_prompt(
    history: list[ChatMessage],
    prompt_index: int,
    latest_user_index: int,
    choices: list[tuple[int, str]],
) -> str | None:
    latest_user = history[latest_user_index]
    if latest_user_index <= prompt_index or latest_user.role is not MessageRole.USER:
        return None
    return _selected_title_from_choice(latest_user.content, choices)


def _recipe_choices_from_prompt(content: str) -> list[tuple[int, str]]:
    normalized = _normalized_text(content)
    if "plusieurs recette" not in normalized or "laquelle" not in normalized:
        return []
    return [
        (int(match.group("number")), match.group("title").strip())
        for match in _RECIPE_CHOICE_LINE.finditer(content)
    ]


def _planning_request_before(
    history: list[ChatMessage],
    stop: int,
) -> str | None:
    for message in reversed(history[:stop]):
        if message.role is not MessageRole.USER:
            continue
        normalized = _normalized_text(message.content)
        if _contains_marker(normalized, _PLANNING_ADD_MARKERS) and _contains_marker(
            normalized,
            _MEAL_PLANNING_MARKERS,
        ):
            return normalized
    return None


def _selected_title_from_choice(
    selection: str,
    choices: list[tuple[int, str]],
) -> str | None:
    normalized = _normalized_text(selection).strip()
    numbers = re.findall(r"\b\d{1,2}\b", normalized)
    tokens = set(normalized.split())
    selected_by_name = _selected_title_by_name(
        normalized,
        choices,
        numbers,
        tokens,
    )
    if selected_by_name is not None:
        return selected_by_name

    accepts_number = normalized.isdigit() or bool(
        tokens & _RECIPE_CHOICE_NUMBER_MARKERS
    )
    if len(numbers) != 1 or not accepts_number:
        return None
    number = int(numbers[0])
    return next((title for index, title in choices if index == number), None)


def _selected_title_by_name(
    normalized: str,
    choices: list[tuple[int, str]],
    numbers: list[str],
    tokens: set[str],
) -> str | None:
    title_matches = [
        title
        for _number, title in choices
        if _normalized_text(title).strip() in normalized
    ]
    if len(title_matches) != 1:
        return None
    normalized_title = _normalized_text(title_matches[0]).strip()
    is_bare_title = normalized in {
        normalized_title,
        f"le {normalized_title}",
        f"la {normalized_title}",
        f"l {normalized_title}",
    }
    numbered_choice = len(numbers) == 1 and any(
        index == int(numbers[0]) for index, _title in choices
    )
    is_choice_phrase = bool(tokens & _RECIPE_CHOICE_NUMBER_MARKERS)
    return (
        title_matches[0]
        if is_bare_title or numbered_choice or is_choice_phrase
        else None
    )


def _selected_recipe_candidate(
    candidates: list[Mapping[str, Any]],
    selected_title: str,
) -> Mapping[str, Any] | None:
    normalized_title = _normalized_text(selected_title).strip()
    matches = [
        candidate
        for candidate in candidates
        if isinstance((title := candidate.get("name")), str)
        and _normalized_text(title).strip() == normalized_title
    ]
    return matches[0] if len(matches) == 1 else None


def _latest_user_planning_add_request(history: list[ChatMessage]) -> str | None:
    latest_user = next(
        (message for message in reversed(history) if message.role is MessageRole.USER),
        None,
    )
    if latest_user is None:
        return None
    normalized = _normalized_text(latest_user.content)
    if not _contains_marker(normalized, _PLANNING_ADD_MARKERS):
        return None
    if not _contains_marker(normalized, _MEAL_PLANNING_MARKERS):
        return None
    if _is_planning_move_request(normalized):
        return None
    return normalized


def _is_planning_move_request(normalized: str) -> bool:
    if _contains_marker(normalized, _PLANNING_MOVE_MARKERS):
        return True
    move_range = _PLANNING_MOVE_RANGE.search(normalized)
    if move_range is None:
        return False
    return _has_planning_time_reference(
        move_range.group("source")
    ) and _has_planning_time_reference(move_range.group("target"))


def _has_planning_time_reference(value: str) -> bool:
    return (
        _contains_marker(value, _MEAL_PLANNING_MARKERS)
        or _contains_marker(value, _PLANNING_TIME_MARKERS)
        or re.search(r"\b\d{1,2}(?:/\d{1,2})?\b", value) is not None
    )


def _planning_target_from_observations(
    request: str,
    observations: list[ToolObservation],
) -> tuple[str | None, str | None]:
    calendar = next(
        (
            item
            for item in reversed(observations)
            if item.call.name == "planning_get_meal_calendar"
        ),
        None,
    )
    if calendar is None:
        return None, None
    date_from = calendar.call.arguments.get("date_from")
    date_to = calendar.call.arguments.get("date_to")
    target_date = (
        date_from
        if isinstance(date_from, str) and (date_to is None or date_to == date_from)
        else _target_date_from_request(request)
    )
    return target_date, _slot_code_from_request(request)


def _target_date_from_request(request: str) -> str | None:
    return (
        _relative_date_from_request(request)
        or _iso_date_from_request(request)
        or _weekday_date_from_request(request)
    )


def _relative_date_from_request(request: str) -> str | None:
    words = set(request.split())
    today = date.today()
    if "apres demain" in request:
        return (today + timedelta(days=2)).isoformat()
    if "demain" in words:
        return (today + timedelta(days=1)).isoformat()
    if "aujourd" in words or "aujourdhui" in words:
        return today.isoformat()
    return None


def _iso_date_from_request(request: str) -> str | None:
    match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", request)
    if match is None:
        return None
    try:
        return date.fromisoformat(match.group()).isoformat()
    except ValueError:
        return None


def _weekday_date_from_request(request: str) -> str | None:
    words = set(request.split())
    today = date.today()
    weekday = next((day for day in _WEEKDAY_INDEX if day in words), None)
    if weekday is None:
        return None
    offset = (_WEEKDAY_INDEX[weekday] - today.weekday()) % 7
    if offset == 0 and "prochain" in words:
        offset = 7
    return (today + timedelta(days=offset)).isoformat()


def _slot_code_from_request(request: str) -> str | None:
    normalized = " ".join(request.split())
    for alias, slot_code in sorted(
        _SLOT_CODE_ALIASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if f" {alias} " in f" {normalized} ":
            return slot_code
    return None


def _unique_read_recipe(
    observations: list[ToolObservation],
    *,
    expected_recipe_uuid: str | None = None,
) -> Mapping[str, Any] | None:
    candidates = _latest_recipe_candidates(observations)
    candidate_uuid = expected_recipe_uuid or _single_candidate_uuid(candidates)
    if candidate_uuid is None:
        return None
    detail = _recipe_detail_by_uuid(observations, candidate_uuid)
    if expected_recipe_uuid is not None and detail is not None:
        return detail
    candidate = _recipe_candidate_by_uuid(candidates, candidate_uuid)
    if candidate is None:
        return None
    return detail or candidate


def _recipe_candidate_by_uuid(
    candidates: list[Mapping[str, Any]],
    recipe_uuid: str,
) -> Mapping[str, Any] | None:
    matches = [
        candidate for candidate in candidates if candidate.get("uuid") == recipe_uuid
    ]
    return matches[0] if len(matches) == 1 else None


def _recipe_detail_by_uuid(
    observations: list[ToolObservation],
    recipe_uuid: str,
) -> Mapping[str, Any] | None:
    matches = [
        item.result
        for item in observations
        if item.call.name == "recipe_get_recipe"
        and isinstance(item.result, Mapping)
        and item.result.get("uuid") == recipe_uuid
    ]
    return matches[0] if len(matches) == 1 else None


def _unique_covering_plan_uuid(
    observations: list[ToolObservation],
    target_date: str | None,
) -> str | None:
    if target_date is None:
        return None
    calendar = next(
        (
            item
            for item in reversed(observations)
            if item.call.name == "planning_get_meal_calendar"
        ),
        None,
    )
    if calendar is None or not isinstance(calendar.result, Mapping):
        return None
    if not _calendar_covers_date(calendar.result, target_date):
        return None
    plan_uuid = calendar.result.get("uuid")
    return plan_uuid if isinstance(plan_uuid, str) else None


def _calendar_covers_date(calendar: Mapping[str, Any], target_date: str) -> bool:
    slots = calendar.get("slots")
    return isinstance(slots, list) and any(
        isinstance(slot, Mapping) and slot.get("date") == target_date for slot in slots
    )


def _calendar_observation_covers(
    observations: list[ToolObservation],
    target_date: str,
) -> bool:
    return any(
        item.call.name == "planning_get_meal_calendar"
        and (
            (
                item.call.arguments.get("date_from") == target_date
                and item.call.arguments.get("date_to") == target_date
            )
            or (
                isinstance(item.result, Mapping)
                and _calendar_covers_date(item.result, target_date)
            )
        )
        for item in observations
    )


def _single_recipe_detail_uuid(
    observations: list[ToolObservation],
) -> str | None:
    recipe_uuids = {
        recipe_uuid
        for item in observations
        if item.call.name == "recipe_get_recipe"
        and isinstance(item.result, Mapping)
        and isinstance((recipe_uuid := item.result.get("uuid")), str)
        and recipe_uuid
    }
    return next(iter(recipe_uuids)) if len(recipe_uuids) == 1 else None


def _result_items(
    result: Any,
    keys: tuple[str, ...],
) -> list[Mapping[str, Any]]:
    if isinstance(result, Mapping):
        result = next(
            (result[key] for key in keys if isinstance(result.get(key), list)),
            None,
        )
    if not isinstance(result, list):
        return []
    return [item for item in result if isinstance(item, Mapping)]


def _needs_recipe_fallback(call: ToolCall, query: Any, result: Any) -> bool:
    return (
        call.name == "recipe_list_recipes"
        and isinstance(query, str)
        and bool(query.strip())
        and not _result_items(result, ("data", "items", "recipes"))
    )


def _unavailable_recipe(candidate: Mapping[str, Any]) -> Mapping[str, Any]:
    return {
        **candidate,
        "meal_planner_eligible": False,
        "planning_unavailable_reason": _planning_unavailable_reason(candidate),
    }


def _planning_unavailable_reason(recipe: Mapping[str, Any]) -> str:
    ingredients = recipe.get("ingredients")
    if not isinstance(ingredients, list) or not ingredients:
        return "missing_ingredients"
    return "inactive"


def _latest_user_requested_action(history: list[ChatMessage]) -> bool:
    latest_user = next(
        (message for message in reversed(history) if message.role is MessageRole.USER),
        None,
    )
    return latest_user is not None and _contains_marker(
        _normalized_text(latest_user.content),
        _ACTION_MARKERS,
    )


def _single_added_recipe_uuid(call: ToolCall) -> str | None:
    item = _single_planning_add_item(call)
    if item is None or item.get("item_type") != "recipe":
        return None
    recipe_uuid = item.get("recipe_uuid")
    return recipe_uuid if isinstance(recipe_uuid, str) and recipe_uuid else None


def _single_planning_add_item(call: ToolCall) -> Mapping[str, Any] | None:
    if call.name not in _PLANNING_PATCH_TOOLS:
        return None
    payload = call.arguments.get("payload")
    operations = payload.get("operations") if isinstance(payload, Mapping) else None
    if not isinstance(operations, list) or len(operations) != 1:
        return None
    operation = operations[0]
    if not isinstance(operation, Mapping) or operation.get("op") != "add_item":
        return None
    item = operation.get("item")
    return item if isinstance(item, Mapping) else None


def _single_candidate_uuid(candidates: list[Mapping[str, Any]]) -> str | None:
    if len(candidates) != 1:
        return None
    candidate_uuid = candidates[0].get("uuid")
    return candidate_uuid if isinstance(candidate_uuid, str) else None


def _latest_recipe_candidates(
    observations: list[ToolObservation],
) -> list[Mapping[str, Any]]:
    observation = next(
        (
            item
            for item in reversed(observations)
            if item.call.name == "recipe_list_recipes"
        ),
        None,
    )
    if observation is None:
        return []
    return _result_items(observation.result, ("data", "items", "recipes"))


def _planning_item_label(item: Mapping[str, Any]) -> str:
    snapshot = item.get("recipe_snapshot")
    title = snapshot.get("title") if isinstance(snapshot, Mapping) else None
    if isinstance(title, str) and title.strip():
        cleaned = title.strip()
        return f"« {cleaned[0].upper()}{cleaned[1:]} »"
    ingredient_name = item.get("ingredient_name")
    if isinstance(ingredient_name, str) and ingredient_name.strip():
        return f"« {ingredient_name.strip()} »"
    note = item.get("note")
    if isinstance(note, str) and note.strip():
        return f"la note « {note.strip()} »"
    return "cet élément"


def _planning_operations(call: ToolCall) -> list[Any]:
    payload = call.arguments.get("payload")
    operations = payload.get("operations") if isinstance(payload, Mapping) else None
    return operations if isinstance(operations, list) else []


def _planning_operation(
    operations: list[Any], operation_name: str
) -> Mapping[str, Any] | None:
    return next(
        (
            operation
            for operation in operations
            if isinstance(operation, Mapping) and operation.get("op") == operation_name
        ),
        None,
    )


def _planning_addition_details(
    call: ToolCall,
) -> tuple[str, str, str, str] | None:
    operations = _planning_operations(call)
    if len(operations) != 1:
        return None
    addition = _planning_operation(operations, "add_item")
    item = addition.get("item") if addition is not None else None
    if addition is None or not isinstance(item, Mapping):
        return None
    headcount = item.get("headcount")
    people = (
        f" pour {headcount} {'personne' if headcount == 1 else 'personnes'}"
        if isinstance(headcount, int) and headcount > 0
        else ""
    )
    return (
        _planning_item_label(item),
        _slot_label(addition.get("slot_code")),
        _french_date(addition.get("slot_date")),
        people,
    )


def _planning_move_details(
    call: ToolCall,
) -> tuple[str, str, str, str, str] | None:
    operations = _planning_operations(call)
    if len(operations) != 2:
        return None
    removal = _planning_operation(operations, "remove_item")
    addition = _planning_operation(operations, "add_item")
    item = addition.get("item") if addition is not None else None
    if removal is None or addition is None or not isinstance(item, Mapping):
        return None
    return (
        _planning_item_label(item),
        _french_date(removal.get("slot_date")),
        _slot_label(removal.get("slot_code")),
        _french_date(addition.get("slot_date")),
        _slot_label(addition.get("slot_code")),
    )


def _slot_label(value: Any) -> str:
    slot_code = str(value if value is not None else "repas")
    return _SLOT_LABELS.get(slot_code, slot_code)


def _french_date(value: Any) -> str:
    if isinstance(value, date):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            return value
    else:
        return "jour demandé"
    return f"{parsed.day} {_FRENCH_MONTHS[parsed.month]}"


def _normalized_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value)
    return "".join(
        character.casefold() if character.isalnum() else " "
        for character in decomposed
        if not unicodedata.combining(character)
    )


def validate_tool_arguments(
    call: ToolCall,
    catalog: list[ToolDefinition],
) -> list[str]:
    definition = next((item for item in catalog if item.name == call.name), None)
    if definition is None:
        return [f"outil absent du catalogue: {call.name}"]
    return _json_schema_errors(
        definition.input_schema, call.arguments, path="arguments"
    )


def validate_mutation_semantics(call: ToolCall) -> list[str]:
    if call.name not in _PLANNING_PATCH_TOOLS:
        return []
    payload = call.arguments.get("payload")
    operations = payload.get("operations") if isinstance(payload, Mapping) else None
    if not isinstance(operations, list):
        return []
    errors: list[str] = []
    for index, operation in enumerate(operations):
        item = operation.get("item") if isinstance(operation, Mapping) else None
        if not isinstance(item, Mapping) or item.get("item_type") != "note":
            continue
        note = item.get("note")
        if isinstance(note, str) and note.strip().casefold().startswith("ajouter "):
            errors.append(
                f"arguments.payload.operations[{index}].item: "
                "une note 'Ajouter ...' ne remplace pas une recette; "
                "chercher puis utiliser l'item recipe"
            )
    return errors


def normalize_read_arguments(
    call: ToolCall,
    catalog: list[ToolDefinition],
) -> ToolCall:
    """Drop model-invented read arguments forbidden by an MCP schema.

    The model can mistake a request such as "liste 3 ingrédients" for an API
    pagination parameter. Read calls remain subject to the MCP contract, but
    replaying an unsupported optional argument turns a safe consultation into a
    gateway error. Mutations deliberately do not use this normalisation: their
    full arguments must be explicitly validated before a proposal is prepared.
    """

    definition = next((item for item in catalog if item.name == call.name), None)
    if definition is None:
        return call
    schema = definition.input_schema
    properties = schema.get("properties")
    if schema.get("additionalProperties") is not False or not isinstance(
        properties, Mapping
    ):
        return call
    arguments = {
        key: value for key, value in call.arguments.items() if key in properties
    }
    if len(arguments) == len(call.arguments):
        return call
    return ToolCall(name=call.name, arguments=arguments)


def _json_schema_errors(schema: Any, value: Any, *, path: str) -> list[str]:
    if not isinstance(schema, Mapping) or not schema:
        return []
    union_errors = _json_union_errors(schema, value, path)
    if union_errors is not None:
        return union_errors
    scalar_errors = _json_scalar_errors(schema, value, path)
    if scalar_errors:
        return scalar_errors
    if isinstance(value, Mapping):
        return _json_object_errors(schema, value, path)
    if isinstance(value, list):
        return _json_array_errors(schema, value, path)
    return []


def _json_union_errors(
    schema: Mapping[str, Any],
    value: Any,
    path: str,
) -> list[str] | None:
    any_of = schema.get("anyOf")
    if not isinstance(any_of, list):
        return None
    candidates = [
        _json_schema_errors(candidate, value, path=path) for candidate in any_of
    ]
    if any(not errors for errors in candidates):
        return []
    return min(candidates, key=len, default=[f"{path}: valeur invalide"])


def _json_scalar_errors(
    schema: Mapping[str, Any],
    value: Any,
    path: str,
) -> list[str]:
    expected_type = schema.get("type")
    if isinstance(expected_type, str) and not _matches_json_type(value, expected_type):
        return [f"{path}: type {expected_type} attendu"]
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        return [f"{path}: valeur hors des choix autorisés"]
    return []


def _json_object_errors(
    schema: Mapping[str, Any],
    value: Mapping[str, Any],
    path: str,
) -> list[str]:
    errors = _json_required_errors(schema.get("required"), value, path)
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return errors
    errors.extend(_json_unknown_property_errors(schema, properties, value, path))
    for name, item in value.items():
        child_schema = properties.get(name)
        if child_schema is not None:
            errors.extend(
                _json_schema_errors(child_schema, item, path=f"{path}.{name}")
            )
    return errors


def _json_required_errors(
    required: Any,
    value: Mapping[str, Any],
    path: str,
) -> list[str]:
    if not isinstance(required, list):
        return []
    return [
        f"{path}.{name}: champ obligatoire manquant"
        for name in required
        if isinstance(name, str) and name not in value
    ]


def _json_unknown_property_errors(
    schema: Mapping[str, Any],
    properties: Mapping[str, Any],
    value: Mapping[str, Any],
    path: str,
) -> list[str]:
    if schema.get("additionalProperties") is not False:
        return []
    return [f"{path}.{name}: champ inconnu" for name in value if name not in properties]


def _json_array_errors(
    schema: Mapping[str, Any],
    value: list[Any],
    path: str,
) -> list[str]:
    item_schema = schema.get("items")
    if item_schema is None:
        return []
    errors: list[str] = []
    for index, item in enumerate(value):
        errors.extend(_json_schema_errors(item_schema, item, path=f"{path}[{index}]"))
    return errors


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, Mapping)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return True


def normalize_mutation_arguments(
    name: str,
    before: Any,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    if name not in _PLANNING_PATCH_TOOLS or not isinstance(before, Mapping):
        return arguments
    context = _planning_patch_context(before, arguments)
    if context is None:
        return arguments
    plan_uuid = before.get("uuid")
    if (
        name == "planning_patch_meal_plan_slots"
        and isinstance(plan_uuid, str)
        and plan_uuid
    ):
        arguments["uuid"] = plan_uuid
    operations, slots = context
    available = _slots_by_normalized_key(slots)
    for operation in operations:
        _normalize_planning_operation(operation, available)
    return arguments


def validate_mutation_target(
    name: str,
    before: Any,
    arguments: Mapping[str, Any],
) -> list[str]:
    if name not in _PLANNING_PATCH_TOOLS or not isinstance(before, Mapping):
        return []
    context = _planning_patch_context(before, arguments)
    if context is None:
        return []
    operations, slots = context
    current_slots = {
        (slot.get("date"), slot.get("slot_code")): slot
        for slot in slots
        if isinstance(slot, Mapping)
    }
    errors: list[str] = []
    for index, operation in enumerate(operations):
        error = _planning_operation_target_error(index, operation, current_slots)
        if error is not None:
            errors.append(error)
    return errors


def planning_no_attendees_message(
    name: str,
    before: Any,
    arguments: Mapping[str, Any],
) -> str | None:
    if name not in _PLANNING_PATCH_TOOLS or not isinstance(before, Mapping):
        return None
    context = _planning_patch_context(before, arguments)
    if context is None:
        return None
    operations, slots = context
    current_slots = {
        (slot.get("date"), slot.get("slot_code")): slot
        for slot in slots
        if isinstance(slot, Mapping)
    }
    for operation in operations:
        message = _operation_no_attendees_message(operation, current_slots)
        if message is not None:
            return message
    return None


def _planning_patch_context(
    before: Mapping[str, Any],
    arguments: Mapping[str, Any],
) -> tuple[list[Any], list[Any]] | None:
    payload = arguments.get("payload")
    operations = payload.get("operations") if isinstance(payload, Mapping) else None
    slots = before.get("slots")
    if not isinstance(operations, list) or not isinstance(slots, list):
        return None
    return operations, slots


def _slots_by_normalized_key(
    slots: list[Any],
) -> dict[tuple[str, str], list[Mapping[str, Any]]]:
    available: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for slot in slots:
        if not isinstance(slot, Mapping):
            continue
        slot_date = slot.get("date")
        slot_code = slot.get("slot_code")
        if isinstance(slot_date, str) and isinstance(slot_code, str):
            key = (slot_date, _normalized_slot_code(slot_code))
            available.setdefault(key, []).append(slot)
    return available


def _normalize_planning_operation(
    operation: Any,
    slots: Mapping[tuple[str, str], list[Mapping[str, Any]]],
) -> None:
    if not isinstance(operation, dict):
        return
    operation_name = operation.get("op")
    if isinstance(operation_name, str):
        normalized_name = " ".join(_normalized_text(operation_name).split())
        operation["op"] = _PLANNING_OPERATION_ALIASES.get(
            normalized_name,
            operation_name,
        )
    slot_date = operation.get("slot_date")
    slot_code = operation.get("slot_code")
    if not isinstance(slot_date, str) or not isinstance(slot_code, str):
        return
    candidates = slots.get((slot_date, _normalized_slot_code(slot_code)), [])
    if len(candidates) != 1:
        return
    slot = candidates[0]
    operation["slot_code"] = slot.get("slot_code")
    _copy_slot_attendance_to_item(operation, slot)


def _copy_slot_attendance_to_item(
    operation: dict[str, Any],
    slot: Mapping[str, Any],
) -> None:
    if operation.get("op") != "add_item":
        return
    item = operation.get("item")
    if not isinstance(item, dict) or item.get("item_type") not in {
        "recipe",
        "ingredient",
    }:
        return
    member_ids = slot.get("member_ids")
    safe_member_ids = list(member_ids) if isinstance(member_ids, list) else []
    item["member_ids"] = safe_member_ids
    headcount = _slot_headcount(slot)
    if headcount > 0:
        item["headcount"] = headcount
    else:
        item.pop("headcount", None)


def _slot_headcount(slot: Mapping[str, Any]) -> int:
    headcount = slot.get("headcount")
    if isinstance(headcount, int) and not isinstance(headcount, bool) and headcount > 0:
        return headcount
    member_ids = slot.get("member_ids")
    return len(member_ids) if isinstance(member_ids, list) else 0


def _is_attendance_bound_add(operation: Any) -> bool:
    if not isinstance(operation, Mapping) or operation.get("op") != "add_item":
        return False
    item = operation.get("item")
    return isinstance(item, Mapping) and item.get("item_type") in {
        "recipe",
        "ingredient",
    }


def _planning_operation_target_error(
    index: int,
    operation: Any,
    slots: Mapping[tuple[Any, Any], Mapping[str, Any]],
) -> str | None:
    if not isinstance(operation, Mapping):
        return None
    slot = slots.get((operation.get("slot_date"), operation.get("slot_code")))
    if slot is None:
        return f"arguments.payload.operations[{index}]: créneau introuvable"
    if operation.get("op") == "remove_item":
        return _remove_item_target_error(index, operation, slot)
    if not _is_attendance_bound_add(operation):
        return None
    if _slot_headcount(slot) > 0:
        return None
    return (
        f"arguments.payload.operations[{index}].item.headcount: "
        "aucun convive présent sur le créneau"
    )


def _remove_item_target_error(
    index: int,
    operation: Mapping[str, Any],
    slot: Mapping[str, Any],
) -> str | None:
    item_uuid = operation.get("item_uuid")
    items = slot.get("items")
    if isinstance(item_uuid, str) and isinstance(items, list):
        found = any(
            isinstance(item, Mapping) and item.get("uuid") == item_uuid
            for item in items
        )
        if found:
            return None
    return f"arguments.payload.operations[{index}]: repas à déplacer introuvable"


def _operation_no_attendees_message(
    operation: Any,
    slots: Mapping[tuple[Any, Any], Mapping[str, Any]],
) -> str | None:
    if not _is_attendance_bound_add(operation):
        return None
    slot = slots.get((operation.get("slot_date"), operation.get("slot_code")))
    if slot is None or _slot_headcount(slot) > 0:
        return None
    item = operation.get("item")
    subject = _planning_item_label(item) if isinstance(item, Mapping) else "cet élément"
    slot_code = str(operation.get("slot_code", "repas"))
    slot_label = _SLOT_LABELS.get(slot_code, slot_code)
    planned_date = _french_date(operation.get("slot_date"))
    message = (
        f"Je ne peux pas ajouter {subject} au {slot_label} du {planned_date} : "
        "personne ne sera là sur ce créneau."
    )
    alternatives = _attended_slot_alternatives(operation, slots)
    if not alternatives:
        return message
    if len(alternatives) == 1:
        return f"{message} Je peux la mettre {alternatives[0]} à la place, si tu veux."
    return (
        f"{message} Je peux la mettre {alternatives[0]} ou {alternatives[1]}. "
        "Quel créneau préfères-tu ?"
    )


def _attended_slot_alternatives(
    operation: Mapping[str, Any],
    slots: Mapping[tuple[Any, Any], Mapping[str, Any]],
) -> list[str]:
    target_date = operation.get("slot_date")
    target_slot = operation.get("slot_code")
    order = {"breakfast": 0, "lunch": 1, "gouter": 2, "dinner": 3}
    target_rank = order.get(str(target_slot), 99)
    candidates = [
        slot
        for (slot_date, slot_code), slot in slots.items()
        if slot_date == target_date
        and slot_code != target_slot
        and _slot_headcount(slot) > 0
    ]
    candidates.sort(
        key=lambda slot: (
            abs(order.get(str(slot.get("slot_code")), 99) - target_rank),
            order.get(str(slot.get("slot_code")), 99),
        )
    )
    return [
        (
            f"au {_SLOT_LABELS.get(str(slot.get('slot_code')), str(slot.get('slot_code')))} "
            f"du {_french_date(slot.get('date'))}"
        )
        for slot in candidates[:2]
    ]


def _normalized_slot_code(value: str) -> str:
    alias_key = " ".join(_normalized_text(value).split())
    alias = _SLOT_CODE_ALIASES.get(alias_key)
    if alias is not None:
        return alias
    decomposed = unicodedata.normalize("NFD", value)
    without_accents = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return without_accents.casefold()


def _planning_recipe_items(arguments: Mapping[str, Any]) -> list[dict[str, Any]]:
    payload = arguments.get("payload")
    operations = payload.get("operations") if isinstance(payload, Mapping) else None
    if not isinstance(operations, list):
        return []
    return [
        item
        for operation in operations
        if isinstance(operation, Mapping) and operation.get("op") == "add_item"
        if isinstance((item := operation.get("item")), dict)
        and item.get("item_type") == "recipe"
    ]


def _recipe_snapshot(recipe: Mapping[str, Any], recipe_uuid: str) -> dict[str, Any]:
    description = recipe.get("description")
    version = recipe.get("version")
    servings = recipe.get("servings")
    return {
        "recipe_uuid": str(recipe.get("uuid") or recipe_uuid),
        "title": str(recipe.get("name") or "Recette"),
        "short_description": (
            description[:200] if isinstance(description, str) and description else None
        ),
        "servings_default": (
            servings
            if isinstance(servings, int)
            and not isinstance(servings, bool)
            and servings > 0
            else 1
        ),
        "total_duration_min": _recipe_total_duration(recipe),
        "ingredients": _recipe_snapshot_ingredients(recipe),
        "snapshot_taken_at": utc_now().isoformat(),
        "recipe_version": (
            version
            if isinstance(version, int) and not isinstance(version, bool)
            else None
        ),
    }


def _recipe_total_duration(recipe: Mapping[str, Any]) -> int | None:
    steps = recipe.get("steps")
    if not isinstance(steps, list):
        return None
    durations = [
        value
        for step in steps
        if isinstance(step, Mapping)
        and isinstance((value := step.get("total_time")), int)
        and not isinstance(value, bool)
    ]
    return sum(durations) if durations else None


def _recipe_snapshot_ingredients(recipe: Mapping[str, Any]) -> list[dict[str, Any]]:
    ingredients = recipe.get("ingredients")
    if not isinstance(ingredients, list):
        return []
    return [
        snapshot
        for ingredient in ingredients
        if isinstance(ingredient, Mapping)
        if (snapshot := _recipe_snapshot_ingredient(ingredient)) is not None
    ]


def _recipe_snapshot_ingredient(
    ingredient: Mapping[str, Any],
) -> dict[str, Any] | None:
    ingredient_uuid = ingredient.get("ingredient_uuid")
    if not isinstance(ingredient_uuid, str) or not ingredient_uuid:
        return None
    quantity = ingredient.get("quantity")
    green_score = ingredient.get("green_score")
    return {
        "ingredient_uuid": ingredient_uuid,
        "name": str(ingredient.get("name") or ""),
        "quantity": (
            float(quantity)
            if isinstance(quantity, (int, float)) and not isinstance(quantity, bool)
            else None
        ),
        "unit": _optional_text(ingredient.get("unit")),
        "season_months": _positive_season_months(ingredient.get("season_months")),
        "green_score": (
            int(green_score)
            if isinstance(green_score, (int, float))
            and not isinstance(green_score, bool)
            else None
        ),
        "rayon": _named_text(ingredient.get("rayon")),
        "group": _named_text(ingredient.get("group")),
        "supplier_uuid": _optional_text(ingredient.get("main_supplier_uuid")),
    }


def _optional_text(value: Any) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def _named_text(value: Any) -> str | None:
    if isinstance(value, Mapping):
        value = value.get("name")
    return _optional_text(value)


def _positive_season_months(value: Any) -> list[int]:
    if isinstance(value, Mapping):
        return sorted(
            int(month)
            for month, score in value.items()
            if isinstance(score, (int, float))
            and not isinstance(score, bool)
            and score > 0
        )
    if isinstance(value, list):
        return [month for month in value if isinstance(month, int) and 1 <= month <= 12]
    return []
