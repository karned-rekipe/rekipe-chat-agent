from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from copy import deepcopy
from datetime import date, timedelta
from typing import Any

import pytest

from adapters.output.repository import MemoryConversationRepository
from application.service import (
    ChatLimits,
    ChatService,
    RequestContext,
    compact_value,
    deterministic_planning_addition_decision,
    deterministic_planning_recipe_choice_decision,
    deterministic_planning_selected_recipe_decision,
    deterministic_recipe_creation_decision,
    duplicate_confirmation_required,
    find_uuid,
    model_history,
    needs_planning_action_completion,
    normalize_read_arguments,
    normalize_mutation_arguments,
    needs_slot_attendance_lookup,
    needs_write_call,
    planning_no_attendees_message,
    proposal_applied_message,
    proposal_confirmation_message,
    should_auto_apply_planning_addition,
    unwrap_nested_decision,
    validate_tool_arguments,
    validate_mutation_semantics,
    validate_mutation_target,
)
from domain.errors import (
    ExecutionInDoubtError,
    NotFoundError,
    ProposalConflictError,
    ProposalExpiredError,
    ToolNotAllowedError,
)
from domain.models import (
    AssistantDecision,
    ChatMessage,
    MessageRole,
    MutationProposal,
    ProposalStatus,
    ToolCall,
    ToolDefinition,
    ToolObservation,
    utc_now,
)


class FakeGateway:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.state: dict[str, Any] = {}
        self.fail: set[str] = set()
        self.recipe_candidates: list[dict[str, Any]] = [
            {"uuid": "recipe-1", "name": "Cookies"}
        ]
        self.recipe_creator_result: dict[str, Any] | None = None
        self.tools = [
            ToolDefinition(name="recipe_get_profile", input_schema={}),
            ToolDefinition(name="recipe_get_recipe", input_schema={}),
            ToolDefinition(name="recipe_list_recipes", input_schema={}),
            ToolDefinition(name="shopping_create_shopping_list", input_schema={}),
            ToolDefinition(name="shopping_get_shopping_list", input_schema={}),
            ToolDefinition(name="shopping_update_shopping_list", input_schema={}),
            ToolDefinition(name="shopping_purge_all", input_schema={}),
            ToolDefinition(
                name="recipe_creator_ai_create_recipe_from_url",
                input_schema={
                    "type": "object",
                    "properties": {
                        "source_url": {"type": "string"},
                        "allow_duplicate": {"type": "boolean"},
                        "generate_image": {"type": "boolean"},
                    },
                    "required": ["source_url"],
                    "additionalProperties": False,
                },
            ),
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
            return deepcopy(self.recipe_candidates)
        if name == "recipe_get_recipe":
            return deepcopy(self.state.get(str(arguments["uuid"])))
        if name == "shopping_get_shopping_list":
            return deepcopy(self.state.get(str(arguments["uuid"])))
        if name == "planning_get_meal_plan":
            return deepcopy(self.state.get(str(arguments["uuid"])))
        if name == "planning_get_meal_calendar":
            plans = [
                value
                for value in self.state.values()
                if isinstance(value, dict) and isinstance(value.get("slots"), list)
            ]
            return deepcopy(plans[0] if plans else None)
        if name == "shopping_create_shopping_list":
            created = {"uuid": "list-1", "name": arguments["name"], "version": 1}
            self.state["list-1"] = created
            return created
        if name == "recipe_creator_ai_create_recipe_from_url":
            if self.recipe_creator_result is not None:
                return deepcopy(self.recipe_creator_result)
            created = {
                "uuid": "recipe-created-1",
                "name": "Tarte tatin",
                "version": 1,
            }
            self.state[created["uuid"]] = created
            return {
                "recipe_uuid": created["uuid"],
                "recipe_name": created["name"],
                "created": True,
                "duplicate_confirmation_required": False,
                "image_generated": arguments.get("generate_image", True),
            }
        if name == "shopping_update_shopping_list":
            current = self.state[str(arguments["uuid"])]
            current.update(name=arguments["name"], version=current["version"] + 1)
            return deepcopy(current)
        if name in {"planning_patch_calendar", "planning_patch_meal_plan_slots"}:
            current = (
                self.state[str(arguments["uuid"])]
                if isinstance(arguments.get("uuid"), str)
                else next(
                    value
                    for value in self.state.values()
                    if isinstance(value, dict) and isinstance(value.get("slots"), list)
                )
            )
            for operation in arguments["payload"]["operations"]:
                slot = next(
                    item
                    for item in current["slots"]
                    if item["date"] == operation["slot_date"]
                    and item["slot_code"] == operation["slot_code"]
                )
                if operation["op"] == "add_item":
                    slot.setdefault("items", []).append(deepcopy(operation["item"]))
                elif operation["op"] == "remove_item":
                    slot["items"] = [
                        item
                        for item in slot.get("items", [])
                        if item.get("uuid") != operation["item_uuid"]
                    ]
            current["version"] += 1
            return deepcopy(current)
        return {}


class FakeModel:
    def __init__(self, *decisions: AssistantDecision) -> None:
        self.decisions = list(decisions)
        self.seen_tool_names: list[str] = []
        self.seen_histories: list[list[ChatMessage]] = []
        self.seen_observations: list[list[ToolObservation]] = []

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
        self.seen_observations.append(list(observations))
        return self.decisions.pop(0)

    async def stream_text(self, text: str) -> AsyncIterator[str]:
        yield text


def context(*, tenant: str = "foyer-demo", user: str = "user-1") -> RequestContext:
    return RequestContext(
        tenant_id=tenant,
        membership_id="8ec10692-f31b-5aba-9771-1b9da653c33e",
        user_id=user,
        roles=frozenset({"admin"}),
        scopes=frozenset({"recipes:read", "recipes:write"}),
        request_id="request-1",
        forwarded_headers={
            "x-rekipe-tenant-id": tenant,
            "x-request-id": "request-1",
        },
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


def test_read_arguments_drop_only_unsupported_schema_properties() -> None:
    call = ToolCall(name="recipe_list_ingredients", arguments={"limit": 3})
    catalog = [
        ToolDefinition(
            name="recipe_list_ingredients",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        )
    ]

    assert normalize_read_arguments(call, catalog) == ToolCall(
        name="recipe_list_ingredients",
        arguments={},
    )


@pytest.mark.asyncio
async def test_read_turn_drops_model_invented_ingredient_limit() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.append(
        ToolDefinition(
            name="recipe_list_ingredients",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        )
    )
    model = FakeModel(
        AssistantDecision(
            message="Je consulte.",
            read_calls=[
                ToolCall(name="recipe_list_ingredients", arguments={"limit": 3})
            ],
        ),
        AssistantDecision(message="Voici trois ingrédients."),
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    await collect(service.stream_turn(session.uuid, "Liste 3 ingrédients", context()))

    assert gateway.calls == [("recipe_list_ingredients", {})]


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


def test_recipe_url_creation_is_recognized_without_model_guessing() -> None:
    decision = deterministic_recipe_creation_decision(
        [
            ChatMessage(
                role=MessageRole.USER,
                content=(
                    "Ajoute cette recette sans image : "
                    "https://example.test/tarte-tatin?portion=6."
                ),
            )
        ]
    )

    assert decision is not None
    assert decision.write_call == ToolCall(
        name="recipe_creator_ai_create_recipe_from_url",
        arguments={
            "source_url": "https://example.test/tarte-tatin?portion=6",
            "allow_duplicate": False,
            "generate_image": False,
        },
    )


def test_recipe_duplicate_follow_up_reuses_the_previous_url() -> None:
    decision = deterministic_recipe_creation_decision(
        [
            ChatMessage(
                role=MessageRole.USER,
                content="Importe la recette https://example.test/tarte-tatin",
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content="Cette recette existe déjà.",
            ),
            ChatMessage(role=MessageRole.USER, content="Crée-la quand même"),
        ]
    )

    assert decision is not None
    assert decision.write_call is not None
    assert decision.write_call.arguments == {
        "source_url": "https://example.test/tarte-tatin",
        "allow_duplicate": True,
        "generate_image": True,
    }


def test_duplicate_recipe_result_is_detected_recursively() -> None:
    assert duplicate_confirmation_required(
        {"result": {"duplicate_confirmation_required": True}}
    )
    assert not duplicate_confirmation_required({"created": True})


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
    assert proposal_applied_message(call) == (
        "C’est fait : « Madeleine » a été ajoutée au goûter du 14 décembre "
        "pour 8 personnes."
    )

    call.arguments["payload"]["operations"][0]["item"]["headcount"] = 1
    assert proposal_confirmation_message(call).endswith("pour 1 personne ?")
    assert proposal_applied_message(call).endswith("pour 1 personne.")


def test_only_explicit_unique_recipe_addition_can_be_auto_applied() -> None:
    proposal = MutationProposal(
        session_id="session-1",
        turn_id="turn-1",
        tenant_id="foyer-demo",
        user_id="user-1",
        tool=ToolCall(
            name="planning_patch_meal_plan_slots",
            arguments={
                "uuid": "plan-1",
                "payload": {
                    "operations": [
                        {
                            "op": "add_item",
                            "slot_date": "2026-12-14",
                            "slot_code": "lunch",
                            "item": {
                                "item_type": "recipe",
                                "recipe_uuid": "recipe-1",
                            },
                        }
                    ]
                },
            },
        ),
        target={"kind": "planning", "identifier": "plan-1"},
        before_digest="before",
        confirmation_digest="confirmation",
        expires_at=utc_now() + timedelta(minutes=15),
        purge_at=utc_now() + timedelta(days=30),
    )
    explicit_history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Ajoute une salade César demain midi",
        )
    ]
    unique = [
        ToolObservation(
            call=ToolCall(name="recipe_list_recipes"),
            result={"data": [{"uuid": "recipe-1", "name": "Salade César"}]},
        )
    ]

    assert should_auto_apply_planning_addition(proposal, unique, explicit_history)
    assert not should_auto_apply_planning_addition(
        proposal,
        [
            ToolObservation(
                call=ToolCall(name="recipe_list_recipes"),
                result=[
                    {"uuid": "recipe-1", "name": "Cookies"},
                    {"uuid": "recipe-2", "name": "Cookies de Karine"},
                ],
            )
        ],
        explicit_history,
    )
    assert not should_auto_apply_planning_addition(
        proposal,
        unique,
        [ChatMessage(role=MessageRole.USER, content="Que contient le déjeuner ?")],
    )
    assert should_auto_apply_planning_addition(
        proposal,
        unique,
        [
            ChatMessage(
                role=MessageRole.USER,
                content="Ajoute une salade demain midi",
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=(
                    "J’ai trouvé plusieurs recettes :\n"
                    "1. Salade grecque\n2. Salade César\nLaquelle veux-tu ajouter ?"
                ),
            ),
            ChatMessage(role=MessageRole.USER, content="La 2, salade César"),
        ],
    )


def test_model_history_preserves_a_numbered_recipe_choice() -> None:
    history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Ajoute une salade demain midi",
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=(
                "J’ai trouvé plusieurs recettes :\n"
                "1. Salade pastèque-feta\n"
                "2. salade grecque\n"
                "Laquelle veux-tu ajouter ?"
            ),
        ),
        ChatMessage(role=MessageRole.USER, content="2"),
    ]

    assert model_history(history)[-1].content == "2"


def test_model_history_preserves_the_created_recipe_for_an_anaphoric_follow_up() -> (
    None
):
    created = ChatMessage(
        role=MessageRole.ASSISTANT,
        content=(
            "C’est fait : « Tarte tatin » a été créée avec l’IA et ajoutée à vos "
            "recettes."
        ),
        proposal_id="proposal-create",
    )
    latest = ChatMessage(
        role=MessageRole.USER,
        content="Mets ça au menu de vendredi midi",
    )
    history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Crée cette recette https://example.test/tarte-tatin",
        ),
        created,
        latest,
    ]

    sanitized = model_history(history)

    assert sanitized == [created, latest]


@pytest.mark.parametrize(
    ("selection", "repeated_prompt"),
    [
        ("2", False),
        ("Je veux la 2", False),
        ("salade grecque", False),
        ("J'ai choisi une salade grecque à l'étape précédente !!!", True),
    ],
)
@pytest.mark.asyncio
async def test_numbered_recipe_choice_is_applied_without_another_model_decision(
    selection: str,
    repeated_prompt: bool,
) -> None:
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.extend(
        [
            ToolDefinition(name="planning_get_meal_calendar", input_schema={}),
            ToolDefinition(name="planning_patch_calendar", input_schema={}),
        ]
    )
    gateway.recipe_candidates = [
        {"uuid": "recipe-watermelon", "name": "Salade pastèque-feta"},
        {"uuid": "recipe-greek", "name": "salade grecque"},
    ]
    gateway.state["recipe-greek"] = {
        "uuid": "recipe-greek",
        "name": "salade grecque",
        "description": "Une salade fraîche.",
        "servings": 4,
        "version": 2,
        "ingredients": [{"name": "tomate"}],
    }
    gateway.state["plan-1"] = {
        "uuid": "plan-1",
        "version": 4,
        "slots": [
            {
                "date": tomorrow,
                "slot_code": "lunch",
                "headcount": 2,
                "member_ids": ["member-1", "member-2"],
                "items": [],
            }
        ],
    }
    service = ChatService(repository, gateway, FakeModel())
    session = await service.create_session(context())
    session.messages.extend(
        [
            ChatMessage(
                role=MessageRole.USER,
                content="Ajoute une salade demain midi",
            ),
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content=(
                    "J’ai trouvé plusieurs recettes :\n"
                    "1. Salade pastèque-feta\n"
                    "2. salade grecque\n"
                    "Laquelle veux-tu ajouter ?"
                ),
            ),
        ]
    )
    if repeated_prompt:
        session.messages.extend(
            [
                ChatMessage(role=MessageRole.USER, content="2"),
                ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=(
                        "Il y a encore plusieurs salades possibles. "
                        "Laquelle veux-tu ajouter pour demain midi ?"
                    ),
                ),
            ]
        )
    await repository.save_session(session)

    events = await collect(service.stream_turn(session.uuid, selection, context()))

    proposal = next(
        event.data["proposal"] for event in events if event.event == "proposal"
    )
    assert proposal["status"] == "applied"
    assert (
        proposal["tool"]["arguments"]["payload"]["operations"][0]["item"]["recipe_uuid"]
        == "recipe-greek"
    )
    assert gateway.state["plan-1"]["slots"][0]["items"][0]["recipe_uuid"] == (
        "recipe-greek"
    )
    assert any(
        name == "recipe_get_recipe" and arguments == {"uuid": "recipe-greek"}
        for name, arguments in gateway.calls
    )


def test_recipe_choice_does_not_consume_a_later_planning_command() -> None:
    history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Ajoute une salade demain midi",
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=(
                "J’ai trouvé plusieurs recettes :\n"
                "1. Salade pastèque-feta\n"
                "2. salade grecque\n"
                "Laquelle veux-tu ajouter ?"
            ),
        ),
        ChatMessage(role=MessageRole.USER, content="2"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=(
                "C’est fait : « Salade grecque » a été ajoutée au déjeuner "
                "du 15 décembre pour 2 personnes."
            ),
        ),
        ChatMessage(
            role=MessageRole.USER,
            content=(
                "Déplace la salade grecque du déjeuner du 15 décembre "
                "au déjeuner du 17 décembre."
            ),
        ),
    ]

    assert deterministic_planning_selected_recipe_decision(history, []) is None


@pytest.mark.parametrize(
    "user_message",
    [
        "Déplace la salade grecque du déjeuner du 15 décembre au déjeuner du 17 décembre.",
        "Mets la salade grecque de demain midi à mercredi midi.",
    ],
)
def test_planning_move_is_not_routed_as_a_recipe_addition(
    user_message: str,
) -> None:
    observations = [
        ToolObservation(
            call=ToolCall(
                name="planning_get_meal_calendar",
                arguments={
                    "date_from": "2026-12-15",
                    "date_to": "2026-12-15",
                },
            ),
            result={
                "uuid": "plan-1",
                "slots": [
                    {
                        "date": "2026-12-15",
                        "slot_code": "lunch",
                    }
                ],
            },
        ),
        ToolObservation(
            call=ToolCall(name="recipe_list_recipes"),
            result=[{"uuid": "recipe-greek", "name": "salade grecque"}],
        ),
    ]

    assert (
        deterministic_planning_addition_decision(
            [ChatMessage(role=MessageRole.USER, content=user_message)],
            observations,
        )
        is None
    )


def test_unique_recipe_reads_build_the_planning_write_without_another_model_round() -> (
    None
):
    history = [
        ChatMessage(
            role=MessageRole.USER,
            content="Ajoute une salade César demain midi",
        )
    ]
    observations = [
        ToolObservation(
            call=ToolCall(
                name="planning_get_meal_calendar",
                arguments={
                    "date_from": "2026-12-14",
                    "date_to": "2026-12-14",
                },
            ),
            result={
                "uuid": "plan-1",
                "slots": [
                    {
                        "date": "2026-12-14",
                        "slot_code": "lunch",
                    }
                ],
            },
        ),
        ToolObservation(
            call=ToolCall(
                name="recipe_list_recipes",
                arguments={"name": "salade César"},
            ),
            result=[{"uuid": "recipe-1", "name": "salade césar"}],
        ),
        ToolObservation(
            call=ToolCall(
                name="recipe_get_recipe",
                arguments={"uuid": "recipe-1"},
            ),
            result={
                "uuid": "recipe-1",
                "name": "salade césar",
                "servings": 4,
                "version": 2,
                "ingredients": [],
            },
        ),
    ]

    decision = deterministic_planning_addition_decision(history, observations)

    assert decision is not None
    assert decision.write_call is not None
    assert decision.write_call.name == "planning_patch_calendar"
    assert "uuid" not in decision.write_call.arguments
    operation = decision.write_call.arguments["payload"]["operations"][0]
    assert operation["slot_date"] == "2026-12-14"
    assert operation["slot_code"] == "lunch"
    assert operation["item"]["recipe_uuid"] == "recipe-1"
    assert (
        deterministic_planning_addition_decision(
            history,
            [
                *observations[:2],
                ToolObservation(
                    call=ToolCall(name="recipe_list_recipes"),
                    result=[
                        {"uuid": "recipe-1", "name": "Cookies"},
                        {"uuid": "recipe-2", "name": "Cookies de Karine"},
                    ],
                ),
                observations[2],
            ],
        )
        is None
    )

    without_detail = deterministic_planning_addition_decision(
        [
            ChatMessage(
                role=MessageRole.USER,
                content="Ajoute des sprits demain soir",
            )
        ],
        observations[:2],
    )
    assert without_detail is not None
    assert without_detail.write_call is not None
    fallback_operation = without_detail.write_call.arguments["payload"]["operations"][0]
    assert fallback_operation["slot_code"] == "dinner"
    assert fallback_operation["item"]["recipe_uuid"] == "recipe-1"

    choice = deterministic_planning_recipe_choice_decision(
        history,
        [
            observations[0],
            ToolObservation(
                call=ToolCall(name="recipe_list_recipes"),
                result=[
                    {"uuid": "recipe-1", "name": "cookies (Karine)"},
                    {"uuid": "recipe-2", "name": "cookies"},
                ],
            ),
        ],
    )
    assert choice is not None
    assert choice.write_call is None
    assert choice.message == (
        "J’ai trouvé plusieurs recettes :\n"
        "1. cookies (Karine)\n"
        "2. cookies\n"
        "Laquelle veux-tu ajouter ?"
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
async def test_empty_exact_recipe_search_uses_ranked_catalog_fallback() -> None:
    class SearchGateway(FakeGateway):
        async def call_tool(
            self,
            name: str,
            arguments: Mapping[str, Any],
            headers: Mapping[str, str],
        ) -> Any:
            if name == "recipe_list_recipes" and arguments.get("name"):
                self.calls.append((name, dict(arguments)))
                return []
            return await super().call_tool(name, arguments, headers)

    repository = MemoryConversationRepository()
    gateway = SearchGateway()
    gateway.recipe_candidates = [
        {"uuid": "madeleine", "name": "Madeleines"},
        {"uuid": "cookies", "name": "Cookies"},
    ]
    model = FakeModel(
        AssistantDecision(
            message="Je cherche.",
            read_calls=[
                ToolCall(
                    name="recipe_list_recipes",
                    arguments={"name": "madeliens"},
                )
            ],
        ),
        AssistantDecision(message="J’ai trouvé « Madeleines »."),
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    await collect(service.stream_turn(session.uuid, "Cherche madeliens", context()))

    assert gateway.calls == [
        ("recipe_list_recipes", {"name": "madeliens"}),
        ("recipe_list_recipes", {"offset": 0, "limit": 200}),
    ]
    observation = model.seen_observations[-1][0]
    assert observation.result == [{"uuid": "madeleine", "name": "Madeleines"}]


@pytest.mark.asyncio
async def test_incomplete_typo_match_is_explained_without_planning_write() -> None:
    class SearchGateway(FakeGateway):
        async def call_tool(
            self,
            name: str,
            arguments: Mapping[str, Any],
            headers: Mapping[str, str],
        ) -> Any:
            if name == "recipe_list_recipes":
                self.calls.append((name, dict(arguments)))
                if arguments.get("name") or arguments.get("meal_planner_eligible"):
                    return []
                return [
                    {
                        "uuid": "madeleine",
                        "name": "madeleine",
                        "status": "active",
                        "ingredients": [],
                    }
                ]
            return await super().call_tool(name, arguments, headers)

    repository = MemoryConversationRepository()
    gateway = SearchGateway()
    model = FakeModel(
        AssistantDecision(
            message="Je cherche.",
            read_calls=[
                ToolCall(
                    name="recipe_list_recipes",
                    arguments={"name": "madeliens"},
                )
            ],
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(
        service.stream_turn(
            session.uuid,
            "Ajoute des madeliens au goûter demain",
            context(),
        )
    )

    text = "".join(
        event.data["text"] for event in events if event.event == "text_delta"
    )
    assert text == (
        "J’ai trouvé « madeleine », mais je ne peux pas l’ajouter au planning : "
        "elle n’a pas encore d’ingrédients. Complète d’abord sa fiche recette."
    )
    assert not any(event.event == "proposal" for event in events)
    assert gateway.calls == [
        ("recipe_list_recipes", {"name": "madeliens"}),
        (
            "recipe_list_recipes",
            {"meal_planner_eligible": True, "offset": 0, "limit": 200},
        ),
        ("recipe_list_recipes", {"offset": 0, "limit": 200}),
    ]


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
async def test_recipe_url_creation_is_proposed_confirmed_once_and_reread() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel()
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(
        service.stream_turn(
            session.uuid,
            "Ajoute cette recette https://example.test/tarte-tatin",
            context(),
        )
    )
    proposal_id = next(
        item.data["proposal"]["uuid"] for item in events if item.event == "proposal"
    )
    proposal = await service.get_proposal(proposal_id, context())

    assert proposal.status is ProposalStatus.PENDING
    assert proposal_confirmation_message(proposal.tool) == (
        "Je crée cette recette avec l’IA à partir de ce lien ?"
    )
    assert gateway.calls == []

    applied = await service.confirm_proposal(
        proposal.uuid, proposal.confirmation_digest, context()
    )
    repeated = await service.confirm_proposal(
        proposal.uuid, proposal.confirmation_digest, context()
    )

    assert applied.status is ProposalStatus.APPLIED
    assert repeated.result == applied.result
    assert applied.result == {
        "uuid": "recipe-created-1",
        "name": "Tarte tatin",
        "version": 1,
    }
    assert gateway.calls == [
        (
            "recipe_creator_ai_create_recipe_from_url",
            {
                "source_url": "https://example.test/tarte-tatin",
                "allow_duplicate": False,
                "generate_image": True,
            },
        ),
        ("recipe_get_recipe", {"uuid": "recipe-created-1"}),
    ]
    persisted = await repository.get_session(
        session.uuid,
        tenant_id=context().tenant_id,
        user_id=context().user_id,
    )
    assert persisted is not None
    applied_messages = [
        message
        for message in persisted.messages
        if message.role is MessageRole.ASSISTANT
        and message.proposal_id == proposal.uuid
        and "a été créée avec l’IA" in message.content
    ]
    assert [message.content for message in applied_messages] == [
        "C’est fait : « Tarte tatin » a été créée avec l’IA et ajoutée à vos recettes."
    ]


@pytest.mark.asyncio
async def test_created_recipe_can_be_added_with_an_anaphoric_follow_up() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.extend(
        [
            ToolDefinition(name="planning_get_meal_calendar", input_schema={}),
            ToolDefinition(name="planning_patch_calendar", input_schema={}),
        ]
    )
    model = FakeModel()
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    creation_events = await collect(
        service.stream_turn(
            session.uuid,
            "Crée cette recette https://example.test/tarte-tatin",
            context(),
        )
    )
    proposal_id = next(
        item.data["proposal"]["uuid"]
        for item in creation_events
        if item.event == "proposal"
    )
    creation = await service.get_proposal(proposal_id, context())
    await service.confirm_proposal(
        creation.uuid,
        creation.confirmation_digest,
        context(),
    )

    target_date = (
        date.today() + timedelta(days=(4 - date.today().weekday()) % 7)
    ).isoformat()
    gateway.state["recipe-created-1"].update(
        description="Une tarte aux pommes renversée.",
        servings=6,
        ingredients=[{"name": "Pommes"}],
    )
    gateway.state["plan-1"] = {
        "uuid": "plan-1",
        "version": 1,
        "slots": [
            {
                "date": target_date,
                "slot_code": "lunch",
                "headcount": 2,
                "member_ids": ["member-1", "member-2"],
                "items": [],
            }
        ],
    }
    gateway.calls.clear()

    events = await collect(
        service.stream_turn(
            session.uuid,
            "Mets ça au menu de vendredi midi",
            context(),
        )
    )

    proposal = next(
        item.data["proposal"] for item in events if item.event == "proposal"
    )
    assert proposal["status"] == "applied"
    assert all(name != "recipe_list_recipes" for name, _arguments in gateway.calls)
    assert ("recipe_get_recipe", {"uuid": "recipe-created-1"}) in gateway.calls
    assert model.seen_histories == []
    planned_items = gateway.state["plan-1"]["slots"][0]["items"]
    assert len(planned_items) == 1
    assert planned_items[0]["recipe_uuid"] == "recipe-created-1"
    text = "".join(
        event.data["text"] for event in events if event.event == "text_delta"
    )
    assert "Tarte tatin" in text
    assert "déjeuner" in text


@pytest.mark.asyncio
async def test_recipe_duplicate_result_stays_natural_and_is_not_reread() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.recipe_creator_result = {
        "recipe_uuid": "recipe-existing-1",
        "recipe_name": "Tarte tatin",
        "created": False,
        "duplicate_confirmation_required": True,
        "existing_recipe_uuid": "recipe-existing-1",
        "existing_recipe_name": "Tarte tatin",
    }
    service = ChatService(repository, gateway, FakeModel())
    session = await service.create_session(context())
    events = await collect(
        service.stream_turn(
            session.uuid,
            "Importe cette recette https://example.test/tarte-tatin",
            context(),
        )
    )
    proposal_id = next(
        item.data["proposal"]["uuid"] for item in events if item.event == "proposal"
    )
    proposal = await service.get_proposal(proposal_id, context())

    applied = await service.confirm_proposal(
        proposal.uuid, proposal.confirmation_digest, context()
    )

    assert applied.result == gateway.recipe_creator_result
    assert gateway.calls == [
        (
            "recipe_creator_ai_create_recipe_from_url",
            {
                "source_url": "https://example.test/tarte-tatin",
                "allow_duplicate": False,
                "generate_image": True,
            },
        )
    ]


@pytest.mark.asyncio
async def test_unique_recipe_addition_is_applied_and_reported_in_same_turn() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.extend(
        [
            ToolDefinition(name="planning_get_meal_calendar", input_schema={}),
            ToolDefinition(name="planning_patch_calendar", input_schema={}),
        ]
    )
    gateway.recipe_candidates = [{"uuid": "recipe-caesar", "name": "Salade César"}]
    gateway.state["plan-1"] = {
        "uuid": "plan-1",
        "version": 4,
        "slots": [
            {
                "date": "2026-12-14",
                "slot_code": "lunch",
                "headcount": 2,
                "member_ids": ["member-1", "member-2"],
                "items": [],
            }
        ],
    }
    gateway.state["recipe-caesar"] = {
        "uuid": "recipe-caesar",
        "name": "Salade César",
        "description": "Une salade complète.",
        "servings": 4,
        "version": 2,
        "ingredients": [],
    }
    model = FakeModel(
        AssistantDecision(
            message="Je cherche la recette.",
            read_calls=[
                ToolCall(name="recipe_list_recipes", arguments={"name": "Salade César"})
            ],
        ),
        AssistantDecision(
            message="J'ajoute la recette.",
            write_call=ToolCall(
                name="planning_patch_calendar",
                arguments={
                    "payload": {
                        "operations": [
                            {
                                "op": "add_item",
                                "slot_date": "2026-12-14",
                                "slot_code": "lunch",
                                "item": {
                                    "item_type": "recipe",
                                    "recipe_uuid": "recipe-caesar",
                                    "recipe_snapshot": {"title": "Salade César"},
                                },
                            }
                        ]
                    },
                },
            ),
        ),
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(
        service.stream_turn(
            session.uuid,
            "Ajoute une salade César demain midi",
            context(),
        )
    )

    proposal_event_index = next(
        index for index, event in enumerate(events) if event.event == "proposal"
    )
    text_event_index = next(
        index for index, event in enumerate(events) if event.event == "text_delta"
    )
    proposal_data = events[proposal_event_index].data["proposal"]
    assert proposal_data["status"] == "applied"
    assert proposal_event_index < text_event_index
    assert events[text_event_index].data["text"] == (
        "C’est fait : « Salade César » a été ajoutée au déjeuner du 14 décembre "
        "pour 2 personnes."
    )
    assert any(name == "planning_patch_calendar" for name, _arguments in gateway.calls)
    assert gateway.state["plan-1"]["version"] == 5
    assert len(gateway.state["plan-1"]["slots"][0]["items"]) == 1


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
        "uuid": "wrong-plan",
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
        "uuid": "calendar-plan",
        "slots": [
            {"date": "2026-12-14", "slot_code": "lunch"},
            {"date": "2026-12-14", "slot_code": "dinner"},
        ],
    }

    normalized = normalize_mutation_arguments(
        "planning_patch_meal_plan_slots",
        before,
        arguments,
    )

    operation = normalized["payload"]["operations"][0]
    assert operation["op"] == "add_item"
    assert operation["slot_code"] == "lunch"
    assert normalized["uuid"] == "calendar-plan"


@pytest.mark.asyncio
async def test_planning_recipe_addition_is_repaired_into_executable_proposal() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.extend(
        [
            ToolDefinition(name="planning_get_meal_calendar", input_schema={}),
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
        (
            "planning_get_meal_calendar",
            {"date_from": "2026-12-14", "date_to": "2026-12-14"},
        ),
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
        "J’ajoute « Salade César » au déjeuner du 14 décembre pour 2 personnes ?"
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


def test_empty_slot_suggests_nearest_attended_meals() -> None:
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
                    },
                }
            ]
        },
    }
    before = {
        "uuid": "plan-1",
        "slots": [
            {
                "date": "2026-12-14",
                "slot_code": "lunch",
                "headcount": 2,
                "member_ids": ["member-1", "member-2"],
            },
            {
                "date": "2026-12-14",
                "slot_code": "gouter",
                "headcount": None,
                "member_ids": [],
            },
            {
                "date": "2026-12-14",
                "slot_code": "dinner",
                "headcount": 2,
                "member_ids": ["member-1", "member-2"],
            },
        ],
    }

    normalized = normalize_mutation_arguments(
        "planning_patch_meal_plan_slots", before, arguments
    )

    assert planning_no_attendees_message(
        "planning_patch_meal_plan_slots", before, normalized
    ) == (
        "Je ne peux pas ajouter « Madeleine » au goûter du 14 décembre : "
        "personne ne sera là sur ce créneau. Je peux la mettre au déjeuner du "
        "14 décembre ou au dîner du 14 décembre. Quel créneau préfères-tu ?"
    )


def test_planning_move_is_validated_and_described_naturally() -> None:
    call = ToolCall(
        name="planning_patch_meal_plan_slots",
        arguments={
            "uuid": "plan-1",
            "payload": {
                "operations": [
                    {
                        "op": "remove_item",
                        "slot_date": "2026-12-14",
                        "slot_code": "lunch",
                        "item_uuid": "item-1",
                    },
                    {
                        "op": "add_item",
                        "slot_date": "2026-12-15",
                        "slot_code": "lunch",
                        "item": {
                            "item_type": "recipe",
                            "recipe_uuid": "recipe-1",
                            "recipe_snapshot": {"title": "gaufres"},
                        },
                    },
                ]
            },
        },
    )
    before = {
        "uuid": "plan-1",
        "slots": [
            {
                "date": "2026-12-14",
                "slot_code": "lunch",
                "headcount": 2,
                "member_ids": ["member-1", "member-2"],
                "items": [{"uuid": "item-1"}],
            },
            {
                "date": "2026-12-15",
                "slot_code": "lunch",
                "headcount": 1,
                "member_ids": ["member-1"],
                "items": [],
            },
        ],
    }

    normalized = normalize_mutation_arguments(
        call.name, before, deepcopy(call.arguments)
    )
    normalized_call = ToolCall(name=call.name, arguments=normalized)

    assert validate_mutation_target(call.name, before, normalized) == []
    assert normalized["payload"]["operations"][1]["item"]["headcount"] == 1
    assert proposal_confirmation_message(normalized_call) == (
        "Je déplace « Gaufres » du déjeuner du 14 décembre au déjeuner du 15 décembre ?"
    )
    assert proposal_applied_message(normalized_call) == (
        "C’est fait : « Gaufres » a été déplacée au déjeuner du 15 décembre."
    )


@pytest.mark.asyncio
async def test_empty_slot_returns_natural_refusal_without_proposal() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    gateway.tools.extend(
        [
            ToolDefinition(name="planning_get_meal_calendar", input_schema={}),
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
    assert gateway.calls == [
        (
            "planning_get_meal_calendar",
            {"date_from": "2026-12-14", "date_to": "2026-12-14"},
        )
    ]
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
async def test_expired_proposal_stays_explicit_on_repeated_confirmation() -> None:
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
    proposal = await service.get_proposal(proposal_id, context())
    proposal.expires_at = utc_now() - timedelta(seconds=1)
    await repository.save_proposal(proposal)

    for _attempt in range(2):
        with pytest.raises(ProposalExpiredError):
            await service.confirm_proposal(
                proposal.uuid, proposal.confirmation_digest, context()
            )

    stored = await service.get_proposal(proposal.uuid, context())
    assert stored.status is ProposalStatus.EXPIRED
    assert all(name != "shopping_create_shopping_list" for name, _ in gateway.calls)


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
async def test_misplaced_mutation_takes_precedence_over_mixed_read_calls() -> None:
    repository = MemoryConversationRepository()
    gateway = FakeGateway()
    model = FakeModel(
        AssistantDecision(
            message="Je propose la création.",
            read_calls=[
                ToolCall(name="recipe_list_recipes", arguments={}),
                ToolCall(
                    name="shopping_create_shopping_list",
                    arguments={"name": "Canal corrigé"},
                ),
            ],
        )
    )
    service = ChatService(repository, gateway, model)
    session = await service.create_session(context())

    events = await collect(service.stream_turn(session.uuid, "Crée", context()))

    proposal = next(
        item.data["proposal"] for item in events if item.event == "proposal"
    )
    assert proposal["tool"]["name"] == "shopping_create_shopping_list"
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
