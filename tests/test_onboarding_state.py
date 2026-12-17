from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from copy import deepcopy
from typing import Any

import pytest

from adapters.output.repository import MemoryConversationRepository
from application.service import ChatService, RequestContext
from domain.models import (
    AssistantDecision,
    ChatMessage,
    OnboardingStatus,
    ToolDefinition,
    ToolObservation,
)


class OnboardingGateway:
    def __init__(self, *, platform_available: bool = True) -> None:
        self.platform_available = platform_available
        self.recipes: list[dict[str, Any]] = []
        self.write_started = asyncio.Event()
        self.allow_write = asyncio.Event()
        self.allow_write.set()
        self.creation_count = 0
        self.tools = [
            ToolDefinition(name="platform_readiness"),
            ToolDefinition(name="planning_get_tenant_preferences"),
            ToolDefinition(name="planning_list_household_members"),
            ToolDefinition(name="shopping_list_suppliers"),
            ToolDefinition(name="recipe_list_recipes"),
            ToolDefinition(name="recipe_get_recipe"),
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

    async def list_tools(
        self, _headers: Mapping[str, str]
    ) -> list[ToolDefinition]:
        return self.tools

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
        _headers: Mapping[str, str],
    ) -> Any:
        if name == "platform_readiness":
            if not self.platform_available:
                raise RuntimeError("downstream private detail")
            return {
                "downstreams": {
                    domain: {"ready": True}
                    for domain in (
                        "recipe",
                        "recipe_creator",
                        "planning",
                        "shopping",
                        "media",
                    )
                }
            }
        if name == "planning_get_tenant_preferences":
            return {
                "locale": "fr-FR",
                "timezone": "Europe/Paris",
                "unit_system": "metric",
                "meal_slots": ["lunch", "dinner"],
            }
        if name == "planning_list_household_members":
            return []
        if name == "shopping_list_suppliers":
            return []
        if name == "recipe_list_recipes":
            return {"items": deepcopy(self.recipes)}
        if name == "recipe_get_recipe":
            return next(
                (
                    deepcopy(recipe)
                    for recipe in self.recipes
                    if recipe["uuid"] == arguments.get("uuid")
                ),
                None,
            )
        if name == "recipe_creator_ai_create_recipe_from_url":
            self.write_started.set()
            await self.allow_write.wait()
            if not self.recipes:
                self.creation_count += 1
                self.recipes.append(
                    {
                        "uuid": "recipe-onboarding-1",
                        "name": "Tarte de démonstration",
                        "ingredients": [{"name": "Pommes", "quantity": 4}],
                        "meal_planner_eligible": True,
                        "version": 1,
                    }
                )
            return {
                "recipe_uuid": self.recipes[0]["uuid"],
                "recipe_name": self.recipes[0]["name"],
                "created": self.creation_count == 1,
            }
        raise AssertionError(f"unexpected tool {name}")


class OnboardingModel:
    async def decide(
        self,
        *,
        history: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        observations: Sequence[ToolObservation],
    ) -> AssistantDecision:
        del history, tools, observations
        return AssistantDecision(message="Quelle est votre première recette ?")

    async def stream_text(self, text: str) -> AsyncIterator[str]:
        yield text


def context(*, tenant: str = "tenant-a", user: str = "admin-a") -> RequestContext:
    return RequestContext(
        tenant_id=tenant,
        membership_id="8ec10692-f31b-5aba-9771-1b9da653c33e",
        user_id=user,
        roles=frozenset({"admin"}),
        scopes=frozenset({"recipes:read", "recipes:write"}),
        request_id="request-onboarding",
        forwarded_headers={
            "authorization": "Bearer token",
            "x-rekipe-tenant-id": tenant,
        },
    )


@pytest.mark.asyncio
async def test_onboarding_resumes_and_completes_after_confirmed_recipe() -> None:
    repository = MemoryConversationRepository()
    gateway = OnboardingGateway()
    service = ChatService(repository, gateway, OnboardingModel())
    ctx = context()

    started = await service.start_onboarding(ctx)
    resumed = await service.start_onboarding(ctx)

    assert started.status is OnboardingStatus.COLLECTING
    assert resumed.session.uuid == started.session.uuid

    events = [
        event
        async for event in service.stream_turn(
            started.session.uuid,
            "Importe https://example.test/tarte",
            ctx,
        )
    ]
    proposal_payload = next(
        event.data["proposal"] for event in events if event.event == "proposal"
    )
    proposal_id = proposal_payload["uuid"]
    proposal = await service.get_proposal(proposal_id, ctx)
    current = await service.current_onboarding(ctx)
    assert current.status is OnboardingStatus.PROPOSAL_READY

    gateway.allow_write.clear()
    gateway.write_started.clear()
    confirmation = asyncio.create_task(
        service.confirm_proposal(proposal_id, proposal.confirmation_digest, ctx)
    )
    await gateway.write_started.wait()
    applying_session = await service.get_session(started.session.uuid, ctx)
    assert applying_session.onboarding_status is OnboardingStatus.APPLYING
    gateway.allow_write.set()
    applied = await confirmation

    assert applied.status.value == "applied"
    completed = await service.current_onboarding(ctx)
    assert completed.status is OnboardingStatus.COMPLETED
    assert completed.readiness.ready is True
    assert gateway.creation_count == 1

    replay = await service.confirm_proposal(
        proposal_id, proposal.confirmation_digest, ctx
    )
    assert replay.status.value == "applied"
    assert gateway.creation_count == 1


@pytest.mark.asyncio
async def test_onboarding_cancel_restart_block_and_tenant_isolation() -> None:
    repository = MemoryConversationRepository()
    gateway = OnboardingGateway(platform_available=False)
    service = ChatService(repository, gateway, OnboardingModel())
    tenant_a = context()

    blocked = await service.start_onboarding(tenant_a)
    assert blocked.status is OnboardingStatus.BLOCKED

    cancelled = await service.cancel_onboarding(blocked.session.uuid, tenant_a)
    assert cancelled.status is OnboardingStatus.CANCELLED
    restarted = await service.start_onboarding(tenant_a)
    assert restarted.session.uuid != blocked.session.uuid
    assert restarted.status is OnboardingStatus.BLOCKED

    tenant_b = context(tenant="tenant-b", user="admin-b")
    other = await service.start_onboarding(tenant_b)
    assert other.session.uuid != restarted.session.uuid
    assert other.session.tenant_id == "tenant-b"
