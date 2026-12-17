"""Read-only tenant onboarding readiness assembled from domain-owned proofs."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from domain.models import (
    OnboardingReadiness,
    ReadinessEvidence,
    ReadinessLevel,
    ReadinessState,
)
from domain.ports import MCPGateway


class OnboardingReadinessChecker:
    def __init__(self, gateway: MCPGateway) -> None:
        self._gateway = gateway

    async def check(self, context: Any) -> OnboardingReadiness:
        headers = context.forwarded_headers
        try:
            tools = {item.name for item in await self._gateway.list_tools(headers)}
        except Exception:
            tools = set()
        platform, preferences, members, recipes = await asyncio.gather(
            self._read("platform_readiness", {}, headers, tools),
            self._read("planning_get_tenant_preferences", {}, headers, tools),
            self._read("planning_list_household_members", {}, headers, tools),
            self._read(
                "recipe_list_recipes",
                {"meal_planner_eligible": True, "limit": 1},
                headers,
                tools,
            ),
        )
        evidence = (
            self._identity(context),
            self._services(platform, tools),
            self._preferences(preferences),
            self._members(members),
            self._recipes(recipes),
            ReadinessEvidence(
                key="suppliers_and_habits",
                level=ReadinessLevel.OPTIONAL,
                state=ReadinessState.MISSING,
                owner="shopping/planning",
                read_tool="shopping_list_suppliers",
                correction_tools=(
                    "shopping_create_supplier",
                    "planning_create_member_meal_routine",
                ),
                message="Fournisseurs favoris et habitudes pourront être ajoutés plus tard.",
            ),
            ReadinessEvidence(
                key="billing",
                level=ReadinessLevel.DEFERRED,
                state=ReadinessState.MISSING,
                owner="rekipe-portal",
                read_tool="not_applicable",
                message="Le paiement n’est pas requis pour le moment.",
            ),
        )
        required = [item for item in evidence if item.level is ReadinessLevel.REQUIRED]
        ready = all(item.state is ReadinessState.COMPLETE for item in required)
        return OnboardingReadiness(
            ready=ready,
            estimated_minutes=0 if ready else 5,
            evidence=evidence,
            next_question=None if ready else self._next_question(required),
        )

    async def _read(
        self,
        name: str,
        arguments: Mapping[str, Any],
        headers: Mapping[str, str],
        tools: set[str],
    ) -> tuple[bool, Any]:
        if name not in tools:
            return False, None
        try:
            return True, await self._gateway.call_tool(name, arguments, headers)
        except Exception:
            return False, None

    @staticmethod
    def _identity(context: Any) -> ReadinessEvidence:
        complete = "admin" in context.roles and bool(context.tenant_id)
        return ReadinessEvidence(
            key="tenant_identity",
            level=ReadinessLevel.REQUIRED,
            state=(ReadinessState.COMPLETE if complete else ReadinessState.MISSING),
            owner="tenant-access",
            read_tool="jwt:rekipe_tenants",
            message=(
                "Le tenant est actif et votre accès administrateur est valide."
                if complete
                else "Un accès administrateur actif est nécessaire pour continuer."
            ),
        )

    @staticmethod
    def _services(
        result: tuple[bool, Any],
        tools: set[str],
    ) -> ReadinessEvidence:
        ok, payload = result
        downstreams = (
            payload.get("downstreams", {}) if isinstance(payload, dict) else {}
        )
        expected = ("recipe", "recipe_creator", "planning", "shopping", "media")
        accessible = {
            name: bool(
                isinstance(downstreams.get(name), dict)
                and downstreams[name].get("ready") is True
            )
            for name in expected
        }
        required_tools = {
            "recipe_list_recipes",
            "recipe_creator_ai_create_recipe_from_url",
            "planning_get_tenant_preferences",
            "shopping_list_suppliers",
        }
        complete = ok and all(accessible.values()) and required_tools.issubset(tools)
        return ReadinessEvidence(
            key="domain_access",
            level=ReadinessLevel.REQUIRED,
            state=(ReadinessState.COMPLETE if complete else ReadinessState.UNAVAILABLE),
            owner="mcp-gateway",
            read_tool="platform_readiness",
            message=(
                "Recipe, Planning, Courses, Media et Chat sont accessibles."
                if complete
                else "Un service Rekipe est momentanément indisponible."
            ),
            details={"domains": accessible},
        )

    @staticmethod
    def _preferences(result: tuple[bool, Any]) -> ReadinessEvidence:
        ok, payload = result
        values = payload if isinstance(payload, dict) else {}
        complete = (
            ok
            and bool(values.get("timezone"))
            and bool(values.get("locale"))
            and bool(values.get("unit_system"))
            and isinstance(values.get("meal_slots"), list)
            and bool(values["meal_slots"])
        )
        return ReadinessEvidence(
            key="localized_defaults",
            level=ReadinessLevel.REQUIRED,
            state=(ReadinessState.COMPLETE if complete else ReadinessState.UNAVAILABLE),
            owner="meal-planner",
            read_tool="planning_get_tenant_preferences",
            correction_tools=("planning_update_tenant_preferences",),
            message=(
                "Langue, fuseau, unités et repas utilisent des valeurs explicites."
                if complete
                else "Les préférences de base doivent être confirmées."
            ),
            details=(
                {
                    "locale": values.get("locale"),
                    "timezone": values.get("timezone"),
                    "unit_system": values.get("unit_system"),
                }
                if complete
                else {}
            ),
        )

    @staticmethod
    def _members(result: tuple[bool, Any]) -> ReadinessEvidence:
        ok, payload = result
        count = len(payload) if isinstance(payload, list) else 0
        return ReadinessEvidence(
            key="household_people",
            level=ReadinessLevel.RECOMMENDED,
            state=(
                ReadinessState.COMPLETE
                if ok and count > 0
                else ReadinessState.MISSING
                if ok
                else ReadinessState.UNAVAILABLE
            ),
            owner="meal-planner",
            read_tool="planning_list_household_members",
            correction_tools=("planning_create_household_member",),
            message=(
                f"{count} personne{'s' if count > 1 else ''} dans le foyer."
                if count
                else "Ajoutez les personnes du foyer pour personnaliser le planning."
            ),
            details={"count": count},
        )

    @staticmethod
    def _recipes(result: tuple[bool, Any]) -> ReadinessEvidence:
        ok, payload = result
        items = payload.get("items", []) if isinstance(payload, dict) else payload
        count = len(items) if isinstance(items, list) else 0
        complete = ok and count > 0
        return ReadinessEvidence(
            key="first_recipe",
            level=ReadinessLevel.REQUIRED,
            state=(
                ReadinessState.COMPLETE
                if complete
                else ReadinessState.MISSING
                if ok
                else ReadinessState.UNAVAILABLE
            ),
            owner="recipe",
            read_tool="recipe_list_recipes",
            correction_tools=(
                "recipe_creator_ai_create_recipe_from_url",
                "recipe_create_recipe",
            ),
            message=(
                "Une première recette exploitable est disponible."
                if complete
                else "Créez ou importez votre première recette."
            ),
            details={"eligible_count_at_least": count},
        )

    @staticmethod
    def _next_question(required: list[ReadinessEvidence]) -> str:
        missing = next(
            (item for item in required if item.state is not ReadinessState.COMPLETE),
            None,
        )
        if missing is None:
            return "Souhaitez-vous ajouter les personnes de votre foyer ?"
        if missing.key == "first_recipe":
            return (
                "Comment souhaitez-vous créer votre première recette : depuis un "
                "lien, un texte, une description ou une recette de démonstration ?"
            )
        if missing.key == "localized_defaults":
            return "Souhaitez-vous conserver les valeurs proposées pour votre foyer ?"
        return "Un accès Rekipe doit être rétabli avant de poursuivre."
