from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest

from application.onboarding import OnboardingReadinessChecker
from domain.models import ReadinessState, ToolDefinition


class OnboardingGateway:
    def __init__(
        self,
        *,
        members: list[dict[str, Any]] | None = None,
        recipes: list[dict[str, Any]] | None = None,
        platform_error: Exception | None = None,
        tool_inventory_error: Exception | None = None,
    ) -> None:
        self.members = members or []
        self.recipes = recipes or []
        self.platform_error = platform_error
        self.tool_inventory_error = tool_inventory_error

    async def list_tools(self, _headers: Mapping[str, str]) -> list[ToolDefinition]:
        if self.tool_inventory_error is not None:
            raise self.tool_inventory_error
        return [
            ToolDefinition(name=name)
            for name in (
                "platform_readiness",
                "recipe_list_recipes",
                "recipe_create_recipe",
                "recipe_creator_ai_create_recipe_from_url",
                "planning_get_tenant_preferences",
                "planning_update_tenant_preferences",
                "planning_list_household_members",
                "planning_create_household_member",
                "shopping_list_suppliers",
                "shopping_create_supplier",
                "media_generate_image",
            )
        ]

    async def call_tool(
        self,
        name: str,
        _arguments: Mapping[str, Any],
        _headers: Mapping[str, str],
    ) -> Any:
        if name == "platform_readiness":
            if self.platform_error is not None:
                raise self.platform_error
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
                "version": 1,
                "locale": "fr-FR",
                "timezone": "Europe/Paris",
                "unit_system": "metric",
                "meal_slots": ["lunch", "dinner"],
            }
        if name == "planning_list_household_members":
            return self.members
        if name == "recipe_list_recipes":
            return {"items": self.recipes}
        raise AssertionError(f"unexpected tool: {name}")


def context(*, roles: frozenset[str] = frozenset({"admin"})) -> SimpleNamespace:
    return SimpleNamespace(
        tenant_id="019b2e68-0000-7000-8000-000000000074",
        roles=roles,
        forwarded_headers={"authorization": "Bearer token"},
    )


def evidence(report: Any, key: str) -> Any:
    return next(item for item in report.evidence if item.key == key)


@pytest.mark.asyncio
async def test_new_tenant_gets_a_bounded_adaptive_onboarding() -> None:
    report = await OnboardingReadinessChecker(OnboardingGateway()).check(context())

    assert report.ready is False
    assert report.estimated_minutes == 5
    assert "lien" in (report.next_question or "")
    assert evidence(report, "tenant_identity").state is ReadinessState.COMPLETE
    defaults = evidence(report, "localized_defaults")
    assert defaults.state is ReadinessState.COMPLETE
    assert defaults.details == {
        "locale": "fr-FR",
        "timezone": "Europe/Paris",
        "unit_system": "metric",
    }
    assert evidence(report, "household_people").state is ReadinessState.MISSING
    assert evidence(report, "first_recipe").state is ReadinessState.MISSING


@pytest.mark.asyncio
async def test_existing_tenant_readiness_is_deterministic() -> None:
    gateway = OnboardingGateway(
        members=[{"uuid": "member-1"}],
        recipes=[{"uuid": "recipe-1"}],
    )

    first = await OnboardingReadinessChecker(gateway).check(context())
    second = await OnboardingReadinessChecker(gateway).check(context())

    assert first == second
    assert first.ready is True
    assert first.estimated_minutes == 0
    assert first.next_question is None


@pytest.mark.asyncio
async def test_unavailable_domains_and_non_admin_access_are_fail_closed() -> None:
    report = await OnboardingReadinessChecker(
        OnboardingGateway(platform_error=RuntimeError("private upstream detail"))
    ).check(context(roles=frozenset({"member"})))

    assert report.ready is False
    assert evidence(report, "tenant_identity").state is ReadinessState.MISSING
    unavailable = evidence(report, "domain_access")
    assert unavailable.state is ReadinessState.UNAVAILABLE
    assert "private upstream detail" not in unavailable.model_dump_json()


@pytest.mark.asyncio
async def test_unavailable_tool_inventory_returns_a_sanitized_report() -> None:
    report = await OnboardingReadinessChecker(
        OnboardingGateway(tool_inventory_error=RuntimeError("private catalog detail"))
    ).check(context())

    assert report.ready is False
    assert evidence(report, "domain_access").state is ReadinessState.UNAVAILABLE
    assert "private catalog detail" not in report.model_dump_json()
