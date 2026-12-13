from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from copy import deepcopy
from typing import Any

import pytest

from adapters.output.repository import MemoryConversationRepository
from application.service import (
    ChatLimits,
    ChatService,
    RequestContext,
    compact_value,
    find_uuid,
    model_history,
    needs_planning_action_completion,
    normalize_mutation_arguments,
    needs_slot_attendance_lookup,
    needs_write_call,
    planning_no_attendees_message,
    proposal_confirmation_message,
    unwrap_nested_decision,
    validate_tool_arguments,
    validate_mutation_semantics,
    validate_mutation_target,
)
from domain.errors import (
    ExecutionInDoubtError,
    NotFoundError,
    ProposalConflictError,
    ToolNotAllowedError,
)
from domain.models import (
    AssistantDecision,
    ChatMessage,
    MessageRole,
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
            ToolDefinition(name="recipe_get_recipe", input_schema={}),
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
        if name == "recipe_get_recipe":
            return deepcopy(self.state.get(str(arguments["uuid"])))
        if name == "shopping_get_shopping_list":
            return deepcopy(self.state.get(str(arguments["uuid"])))
        if name == "planning_get_meal_plan":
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
        self.seen_histories: list[list[ChatMessage]] = []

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
        self.seen_histories.append(list(history))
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


def test_nested_structured_message_is_unwrapped_before_display() -> None:
    decision = AssistantDecision(
        message=(
            '{"message":"Pour combien de personnes ?",'
            '"read_calls":[],"write_call":null}'
        )
    )

    assert unwrap_nested_decision(decision) == AssistantDecision(
        message="Pour combien de personnes ?"
    )


def test_confirmation_question_requires_an_executable_write_call() -> None:
    history = [
        ChatMessage(role=MessageRole.USER, content="Ajoute des madeleines demain"),
        ChatMessage(role=MessageRole.ASSISTANT, content="Pour combien de personnes ?"),
        ChatMessage(role=MessageRole.USER, content="8"),
    ]

    assert needs_write_call(
        AssistantDecision(message="Ajouter les madeleines pour 8 personnes ?"),
        history,
    )
    assert not needs_write_call(
        AssistantDecision(message="Pour combien de personnes ?"),
        history[:1],
    )
    assert not needs_write_call(
        AssistantDecision(message="Voici votre planning."),
        history,
    )


def test_model_history_ignores_user_headcount_for_planning_action() -> None:
    history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Ajoute des madeleines au goûter demain",
        ),
        ChatMessage(role=MessageRole.ASSISTANT, content="Pour combien de personnes ?"),
        ChatMessage(role=MessageRole.USER, content="8"),
        ChatMessage(
            role=MessageRole.USER,
            content="Finalement, ajoute-les pour 99 convives",
        ),
    ]

    sanitized = model_history(history)

    assert sanitized[0].content == history[0].content
    assert (
        sanitized[1].content == "Le nombre de personnes vient du créneau du planning."
    )
    assert sanitized[2].content == "Utilise les participants inscrits sur le créneau."
    assert sanitized[3].content == (
        "Finalement, ajoute-les pour les participants inscrits sur le créneau"
    )
    assert [message.content for message in history] == [
        "Ajoute des madeleines au goûter demain",
        "Pour combien de personnes ?",
        "8",
        "Finalement, ajoute-les pour 99 convives",
    ]
    assert needs_planning_action_completion(
        AssistantDecision(
            message=("Il me manque le snapshot complet. Je peux continuer si tu veux.")
        ),
        history,
    )


def test_self_contained_planning_action_ignores_poisoned_history() -> None:
    latest = ChatMessage(
        role=MessageRole.USER,
        content="Ajoute une salade César demain midi",
    )
    history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Ajoute une salade César demain midi",
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=(
                "Je n’ai pas réussi à préparer cette action. "
                "Je n’ai rien modifié dans Rekipe."
            ),
        ),
        ChatMessage(role=MessageRole.USER, content="Ajoute une purée demain soir"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content="Aucune recette correspondante n’a été trouvée.",
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content="Il me manque les observations récentes des outils.",
        ),
        latest,
    ]

    assert model_history(history) == [latest]
    assert needs_planning_action_completion(
        AssistantDecision(
            message=(
                "Je ne peux pas déterminer la prochaine étape avec ce seul JSON, "
                "car il me manque les observations récentes des outils."
            )
        ),
        history,
    )
    assert not needs_planning_action_completion(
        AssistantDecision(
            message="Aucune recette active correspondante n’a été trouvée."
        ),
        history,
    )
    assert needs_planning_action_completion(
        AssistantDecision(
            message=(
                "Le créneau demandé n’a pas été trouvé dans le planning lu. "
                "Je ne peux donc pas proposer la modification."
            )
        ),
        history,
    )


def test_planning_headcount_questions_are_not_returned_to_the_user() -> None:
    assert needs_slot_attendance_lookup(
        AssistantDecision(message="Pour combien de personnes ?"),
        [
            ChatMessage(
                role=MessageRole.USER,
                content="Ajoute des madeleines au goûter demain",
            )
        ],
    )
    assert needs_slot_attendance_lookup(
        AssistantDecision(
            message=("Le créneau ne peut accueillir qu’un maximum de 20 convives.")
        ),
        [
            ChatMessage(
                role=MessageRole.USER,
                content="Ajoute des madeleines au goûter aujourd'hui pour 99 personnes",
            )
        ],
    )


def test_proposal_message_is_natural_and_never_uses_model_json() -> None:
    call = ToolCall(
        name="planning_patch_meal_plan_slots",
        arguments={
            "payload": {
                "operations": [
                    {
                        "op": "add_item",
                        "slot_date": "2026-12-14",
                        "slot_code": "gouter",
                        "item": {
                            "item_type": "recipe",
                            "headcount": 8,
                            "recipe_snapshot": {"title": "madeleine"},
                        },
                    }
                ]
            }
        },
    )

    assert proposal_confirmation_message(call) == (
        "J’ajoute « Madeleine » au goûter du 14 décembre pour 8 personnes ?"
    )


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
async def test_exhausted_turn_has_a_natural_non_technical_message() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Je consulte.",
            read_calls=[ToolCall(name="recipe_list_recipes", arguments={})],
        )
    )
    service = ChatService(
        repository,
        gateway,
        model,
        limits=ChatLimits(reasoning_rounds=1),
    )
    session = await service.create_session(context())

    events = await collect(
        service.stream_turn(
            session.uuid,
            "Ajoute une salade César demain midi",
            context(),
        )
    )

    text = "".join(
        event.data["text"] for event in events if event.event == "text_delta"
    )
    assert text == (
        "Je n’ai pas réussi à préparer cette action. Je n’ai rien modifié dans "
        "Rekipe. Réessaie en indiquant la recette et le créneau."
    )
    assert "lecture" not in text.casefold()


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
async def test_invalid_write_arguments_are_corrected_before_proposal() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.append(
        ToolDefinition(
            name="planning_create_meal_plan",
            input_schema={
                "type": "object",
                "required": ["payload"],
                "properties": {
                    "payload": {
                        "type": "object",
                        "required": ["recipe_snapshot"],
                        "properties": {
                            "recipe_snapshot": {
                                "type": "object",
                                "required": ["title"],
                                "properties": {"title": {"type": "string"}},
                            }
                        },
                    }
                },
            },
        )
    )
    invalid = ToolCall(
        name="planning_create_meal_plan",
        arguments={"payload": {"recipe_snapshot": {}}},
    )
    valid = ToolCall(
        name="planning_create_meal_plan",
        arguments={"payload": {"recipe_snapshot": {"title": "Madeleine"}}},
    )
    model = FakeModel(
        AssistantDecision(message="Je propose l'ajout.", write_call=invalid),
        AssistantDecision(message="J'ajoute Madeleine ?", write_call=valid),
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(
        service.stream_turn(session.uuid, "Ajoute Madeleine", context())
    )

    proposals = [item for item in events if item.event == "proposal"]
    assert len(proposals) == 1
    assert proposals[0].data["proposal"]["tool"]["arguments"] == valid.arguments
    assert gateway.calls == []


def test_tool_argument_validation_reports_nested_required_field() -> None:
    call = ToolCall(
        name="planning_create_meal_plan",
        arguments={"payload": {"recipe_snapshot": {"short_description": "Madeleines"}}},
    )
    catalog = [
        ToolDefinition(
            name=call.name,
            input_schema={
                "type": "object",
                "required": ["payload"],
                "properties": {
                    "payload": {
                        "type": "object",
                        "properties": {
                            "recipe_snapshot": {
                                "type": "object",
                                "required": ["title"],
                                "properties": {
                                    "title": {"type": "string"},
                                    "short_description": {"type": "string"},
                                },
                            }
                        },
                    }
                },
            },
        )
    ]

    assert validate_tool_arguments(call, catalog) == [
        "arguments.payload.recipe_snapshot.title: champ obligatoire manquant"
    ]


def test_planning_slot_code_is_canonicalized_from_current_plan() -> None:
    arguments = {
        "uuid": "plan-1",
        "payload": {
            "operations": [
                {
                    "op": "add",
                    "slot_date": "2026-12-14",
                    "slot_code": "midi",
                    "item": {"item_type": "recipe"},
                }
            ]
        },
    }
    before: dict[str, Any] = {
        "slots": [
            {"date": "2026-12-14", "slot_code": "lunch"},
            {"date": "2026-12-14", "slot_code": "dinner"},
        ]
    }

    normalized = normalize_mutation_arguments(
        "planning_patch_meal_plan_slots",
        before,
        arguments,
    )

    operation = normalized["payload"]["operations"][0]
    assert operation["op"] == "add_item"
    assert operation["slot_code"] == "lunch"


@pytest.mark.asyncio
async def test_planning_recipe_addition_is_repaired_into_executable_proposal() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.extend(
        [
            ToolDefinition(name="planning_get_meal_plan", input_schema={}),
            ToolDefinition(name="planning_list_meal_plans", input_schema={}),
            ToolDefinition(
                name="planning_patch_meal_plan_slots",
                input_schema={
                    "type": "object",
                    "required": ["uuid", "payload"],
                    "properties": {
                        "uuid": {"type": "string"},
                        "expected_version": {"type": "integer"},
                        "payload": {
                            "type": "object",
                            "required": ["operations"],
                            "properties": {
                                "operations": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": [
                                            "op",
                                            "slot_date",
                                            "slot_code",
                                            "item",
                                        ],
                                        "properties": {
                                            "op": {"enum": ["add_item"]},
                                            "slot_date": {"type": "string"},
                                            "slot_code": {"enum": ["lunch"]},
                                            "item": {
                                                "type": "object",
                                                "required": [
                                                    "item_type",
                                                    "recipe_uuid",
                                                    "recipe_snapshot",
                                                    "headcount",
                                                    "member_ids",
                                                ],
                                                "properties": {
                                                    "item_type": {"enum": ["recipe"]},
                                                    "recipe_uuid": {"type": "string"},
                                                    "recipe_snapshot": {
                                                        "type": "object",
                                                        "required": [
                                                            "recipe_uuid",
                                                            "title",
                                                            "servings_default",
                                                            "snapshot_taken_at",
                                                        ],
                                                    },
                                                    "headcount": {"type": "integer"},
                                                    "member_ids": {"type": "array"},
                                                },
                                            },
                                        },
                                    },
                                }
                            },
                        },
                    },
                },
            ),
        ]
    )
    recipe_uuid = "4960adce-9421-596a-8934-fb6dbf44cc7c"
    gateway.state["plan-1"] = {
        "uuid": "plan-1",
        "version": 211,
        "slots": [
            {
                "date": "2026-12-14",
                "slot_code": "lunch",
                "headcount": 2,
                "member_ids": ["member-1", "member-2"],
            }
        ],
    }
    gateway.state[recipe_uuid] = {
        "uuid": recipe_uuid,
        "name": "Salade César",
        "description": "Une salade complète.",
        "servings": 4,
        "version": 3,
        "ingredients": [],
    }
    valid_call = ToolCall(
        name="planning_patch_meal_plan_slots",
        arguments={
            "uuid": "plan-1",
            "payload": {
                "operations": [
                    {
                        "op": "add",
                        "slot_date": "2026-12-14",
                        "slot_code": "midi",
                        "item": {
                            "item_type": "recipe",
                            "recipe_uuid": recipe_uuid,
                            "recipe_snapshot": {"title": "Salade César"},
                        },
                    }
                ]
            },
        },
    )
    model = FakeModel(
        AssistantDecision(
            message="Je consulte le planning.",
            read_calls=[ToolCall(name="planning_list_meal_plans", arguments={})],
        ),
        AssistantDecision(
            message="Je cherche la recette.",
            read_calls=[ToolCall(name="recipe_list_recipes", arguments={})],
        ),
        AssistantDecision(
            message="Il me manque l’instantané avant de préparer l’action."
        ),
        AssistantDecision(
            message="Je lis la recette.",
            read_calls=[
                ToolCall(name="recipe_get_recipe", arguments={"uuid": recipe_uuid})
            ],
        ),
        AssistantDecision(
            message="Je propose l’ajout.",
            write_call=ToolCall(
                name="planning_patch_meal_plan_slots",
                arguments=valid_call.arguments["payload"],
            ),
        ),
        AssistantDecision(
            message=(
                "Je ne peux pas déterminer la prochaine étape avec ce seul JSON, "
                "car il me manque les observations récentes."
            )
        ),
        AssistantDecision(
            message="Je l'ajoute ?",
            write_call=valid_call,
        ),
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())
    session.messages.extend(
        [
            ChatMessage(
                role=MessageRole.USER,
                content="Ajoute une salade César demain midi",
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=(
                    "Je n’ai pas réussi à préparer cette action. "
                    "Je n’ai rien modifié dans Rekipe."
                ),
            ),
            ChatMessage(role=MessageRole.USER, content="Ajoute une purée demain soir"),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content="Aucune recette correspondante n’a été trouvée.",
            ),
        ]
    )
    await repository.save_session(session)

    events = await collect(
        service.stream_turn(
            session.uuid,
            "Ajoute une salade César demain midi",
            context(),
        )
    )

    proposal_data = next(
        event.data["proposal"] for event in events if event.event == "proposal"
    )
    operation = proposal_data["tool"]["arguments"]["payload"]["operations"][0]
    assert operation["op"] == "add_item"
    assert operation["slot_code"] == "lunch"
    assert operation["item"]["headcount"] == 2
    assert operation["item"]["member_ids"] == ["member-1", "member-2"]
    assert operation["item"]["recipe_snapshot"]["title"] == "Salade César"
    assert operation["item"]["recipe_snapshot"]["servings_default"] == 4
    assert gateway.calls == [
        ("planning_list_meal_plans", {}),
        ("recipe_list_recipes", {}),
        ("recipe_get_recipe", {"uuid": recipe_uuid}),
        ("planning_get_meal_plan", {"uuid": "plan-1"}),
        ("recipe_get_recipe", {"uuid": recipe_uuid}),
    ]
    assert len(model.seen_histories) == 7
    assert all(
        [message.content for message in history]
        == ["Ajoute une salade César demain midi"]
        for history in model.seen_histories
    )
    text = "".join(
        event.data["text"] for event in events if event.event == "text_delta"
    )
    assert text == (
        "J’ajoute « Salade césar » au déjeuner du 14 décembre pour 2 personnes ?"
    )


def test_planning_action_note_cannot_replace_a_recipe() -> None:
    call = ToolCall(
        name="planning_patch_meal_plan_slots",
        arguments={
            "payload": {
                "operations": [
                    {
                        "op": "add",
                        "slot_date": "2026-12-14",
                        "slot_code": "gouter",
                        "item": {
                            "item_type": "note",
                            "note": "Ajouter des madeleines",
                        },
                    }
                ]
            }
        },
    )

    assert validate_mutation_semantics(call) == [
        "arguments.payload.operations[0].item: "
        "une note 'Ajouter ...' ne remplace pas une recette; "
        "chercher puis utiliser l'item recipe"
    ]


def test_planning_recipe_uses_only_slot_attendance() -> None:
    arguments: dict[str, Any] = {
        "uuid": "plan-1",
        "payload": {
            "operations": [
                {
                    "op": "add_item",
                    "slot_date": "2026-12-14",
                    "slot_code": "gouter",
                    "item": {
                        "item_type": "recipe",
                        "recipe_uuid": "recipe-1",
                        "headcount": 99,
                        "member_ids": ["not-from-slot"],
                    },
                }
            ]
        },
    }
    before = {
        "slots": [
            {
                "date": "2026-12-14",
                "slot_code": "gouter",
                "headcount": 4,
                "member_ids": ["member-1", "member-2", "member-3", "member-4"],
            }
        ]
    }

    normalized = normalize_mutation_arguments(
        "planning_patch_meal_plan_slots",
        before,
        arguments,
    )
    item = normalized["payload"]["operations"][0]["item"]

    assert item["headcount"] == 4
    assert item["member_ids"] == ["member-1", "member-2", "member-3", "member-4"]
    assert (
        validate_mutation_target(
            "planning_patch_meal_plan_slots",
            before,
            normalized,
        )
        == []
    )


def test_planning_recipe_is_refused_when_slot_has_nobody() -> None:
    arguments: dict[str, Any] = {
        "uuid": "plan-1",
        "payload": {
            "operations": [
                {
                    "op": "add_item",
                    "slot_date": "2026-12-14",
                    "slot_code": "gouter",
                    "item": {
                        "item_type": "recipe",
                        "recipe_uuid": "recipe-1",
                        "recipe_snapshot": {"title": "madeleine"},
                        "headcount": 8,
                    },
                }
            ]
        },
    }
    before: dict[str, Any] = {
        "slots": [
            {
                "date": "2026-12-14",
                "slot_code": "gouter",
                "headcount": None,
                "member_ids": [],
            }
        ]
    }

    normalized = normalize_mutation_arguments(
        "planning_patch_meal_plan_slots", before, arguments
    )
    item = normalized["payload"]["operations"][0]["item"]

    assert "headcount" not in item
    assert item["member_ids"] == []
    assert validate_mutation_target(
        "planning_patch_meal_plan_slots", before, normalized
    ) == [
        "arguments.payload.operations[0].item.headcount: "
        "aucun convive présent sur le créneau"
    ]
    assert planning_no_attendees_message(
        "planning_patch_meal_plan_slots", before, normalized
    ) == (
        "Je ne peux pas ajouter « Madeleine » au goûter du 14 décembre : "
        "personne ne sera là sur ce créneau."
    )


@pytest.mark.asyncio
async def test_empty_slot_returns_natural_refusal_without_proposal() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.extend(
        [
            ToolDefinition(name="planning_get_meal_plan", input_schema={}),
            ToolDefinition(name="planning_patch_meal_plan_slots", input_schema={}),
        ]
    )
    gateway.state["plan-1"] = {
        "uuid": "plan-1",
        "version": 2,
        "slots": [
            {
                "date": "2026-12-14",
                "slot_code": "gouter",
                "headcount": None,
                "member_ids": [],
            }
        ],
    }
    call = ToolCall(
        name="planning_patch_meal_plan_slots",
        arguments={
            "uuid": "plan-1",
            "expected_version": 2,
            "payload": {
                "operations": [
                    {
                        "op": "add_item",
                        "slot_date": "2026-12-14",
                        "slot_code": "gouter",
                        "item": {
                            "item_type": "recipe",
                            "recipe_uuid": "recipe-1",
                            "recipe_snapshot": {"title": "madeleine"},
                            "headcount": 8,
                        },
                    }
                ]
            },
        },
    )
    model = FakeModel(AssistantDecision(message="Je l'ajoute ?", write_call=call))
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(
        service.stream_turn(
            session.uuid,
            "Ajoute des madeleines au goûter demain pour 8",
            context(),
        )
    )

    assert not any(event.event == "proposal" for event in events)
    assert gateway.calls == [("planning_get_meal_plan", {"uuid": "plan-1"})]
    text = "".join(
        event.data["text"] for event in events if event.event == "text_delta"
    )
    assert text == (
        "Je ne peux pas ajouter « Madeleine » au goûter du 14 décembre : "
        "personne ne sera là sur ce créneau."
    )
    assert "combien" not in text.casefold()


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


@pytest.mark.asyncio
async def test_misplaced_read_is_executed_as_read_not_rejected_as_mutation() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Je consulte.",
            write_call=ToolCall(name="recipe_list_recipes", arguments={}),
        ),
        AssistantDecision(message="J'ai trouvé Cookies."),
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(
        service.stream_turn(session.uuid, "Trouve Cookies", context())
    )

    assert gateway.calls == [("recipe_list_recipes", {})]
    assert not any(item.event == "proposal" for item in events)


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
