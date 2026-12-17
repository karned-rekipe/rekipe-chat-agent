"""Versioned deny-by-default MCP policy."""

from __future__ import annotations

from dataclasses import dataclass


READ_TOOL_ALLOWLIST = frozenset(
    {
        "platform_readiness",
        "recipe_get_recipe",
        "recipe_list_recipes",
        "recipe_get_ingredient",
        "recipe_list_ingredients",
        "recipe_list_units",
        "recipe_convert_ingredient_unit",
        "recipe_list_recipes_for_ingredient",
        "recipe_list_ingredient_duplicates",
        "recipe_list_ingredient_enrichment_suggestions",
        "recipe_get_equipment",
        "recipe_list_equipment",
        "recipe_list_recipes_for_equipment",
        "recipe_list_equipment_duplicates",
        "recipe_list_tags",
        "recipe_get_tag",
        "recipe_list_recipes_for_tag",
        "recipe_list_ingredient_groups",
        "recipe_list_ingredient_rayons",
        "planning_get_meal_plan",
        "planning_list_meal_plans",
        "planning_get_meal_plan_shopping_projection",
        "planning_get_meal_calendar",
        "planning_get_calendar_shopping_projection",
        "planning_get_tenant_preferences",
        "planning_get_household_schedule",
        "planning_list_household_members",
        "planning_list_member_meal_routines",
        "planning_get_member_meal_routine",
        "planning_preview_member_meal_routine",
        "planning_list_school_vacation_periods",
        "planning_find_recent_recipe_uuids",
        "shopping_get_shopping_list",
        "shopping_list_shopping_lists",
        "shopping_export_shopping_list_text",
        "shopping_analyze_shopping_list",
        "shopping_list_suppliers",
        "shopping_get_supplier",
    }
)


@dataclass(frozen=True, slots=True)
class MutationSpec:
    read_tool: str | None = None
    target_argument: str | None = None
    read_argument: str = "uuid"
    expected_version_argument: str | None = None
    create_result_read_tool: str | None = None
    warning: str | None = None
    read_calendar_dates: bool = False
    read_without_arguments: bool = False


MUTATION_ALLOWLIST: dict[str, MutationSpec] = {
    "recipe_creator_ai_create_recipe_from_url": MutationSpec(
        create_result_read_tool="recipe_get_recipe",
        warning="La recette sera créée avec l’IA à partir du lien fourni.",
    ),
    "recipe_create_recipe": MutationSpec(
        create_result_read_tool="recipe_get_recipe",
        warning="La recette sera créée avec l'agrégat complet affiché.",
    ),
    "recipe_update_recipe": MutationSpec(
        read_tool="recipe_get_recipe",
        target_argument="uuid",
        warning="Le remplacement complet écrase les sections absentes du payload.",
    ),
    "recipe_patch_recipe": MutationSpec(
        read_tool="recipe_get_recipe",
        target_argument="uuid",
    ),
    "recipe_patch_ingredient_catalog_assignment": MutationSpec(
        read_tool="recipe_get_ingredient",
        target_argument="ingredient_uuid",
        read_argument="uuid",
        expected_version_argument="expected_version",
    ),
    "planning_create_meal_plan": MutationSpec(
        create_result_read_tool="planning_get_meal_plan",
    ),
    "planning_update_tenant_preferences": MutationSpec(
        read_tool="planning_get_tenant_preferences",
        expected_version_argument="expected_version",
        read_without_arguments=True,
    ),
    "planning_create_household_member": MutationSpec(
        warning="Une nouvelle personne sera ajoutée au foyer.",
    ),
    "planning_update_meal_plan": MutationSpec(
        read_tool="planning_get_meal_plan",
        target_argument="uuid",
        expected_version_argument="expected_version",
    ),
    "planning_patch_meal_plan_slots": MutationSpec(
        read_tool="planning_get_meal_calendar",
        target_argument="uuid",
        expected_version_argument="expected_version",
        read_calendar_dates=True,
    ),
    "planning_patch_calendar": MutationSpec(
        read_tool="planning_get_meal_calendar",
        read_calendar_dates=True,
    ),
    "planning_transition_meal_plan_status": MutationSpec(
        read_tool="planning_get_meal_plan",
        target_argument="uuid",
        expected_version_argument="expected_version",
    ),
    "shopping_create_shopping_list": MutationSpec(
        create_result_read_tool="shopping_get_shopping_list",
    ),
    "shopping_generate_shopping_list_from_meal_plan": MutationSpec(
        create_result_read_tool="shopping_get_shopping_list",
    ),
    "shopping_generate_shopping_list_from_period": MutationSpec(
        create_result_read_tool="shopping_get_shopping_list",
    ),
    "shopping_update_shopping_list": MutationSpec(
        read_tool="shopping_get_shopping_list",
        target_argument="uuid",
        expected_version_argument="expected_version",
    ),
    "shopping_add_manual_shopping_item": MutationSpec(
        read_tool="shopping_get_shopping_list",
        target_argument="uuid",
        expected_version_argument="expected_version",
    ),
    "shopping_set_shopping_item_checked": MutationSpec(
        read_tool="shopping_get_shopping_list",
        target_argument="uuid",
        expected_version_argument="expected_version",
    ),
}

DENIED_TOOL_FRAGMENTS = frozenset(
    {"delete", "purge", "merge", "reject", "sync", "avatar", "generate", "enrich"}
)


def is_read_allowed(name: str) -> bool:
    return name in READ_TOOL_ALLOWLIST


def mutation_spec(name: str) -> MutationSpec | None:
    return MUTATION_ALLOWLIST.get(name)
