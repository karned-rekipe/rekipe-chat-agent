from application.policy import (
    DENIED_TOOL_FRAGMENTS,
    READ_TOOL_ALLOWLIST,
    is_read_allowed,
    mutation_spec,
)


def test_policy_is_exact_and_destructive_tools_are_absent() -> None:
    assert is_read_allowed("recipe_list_recipes")
    assert is_read_allowed("platform_readiness")
    assert not is_read_allowed("recipe_get_profile")
    assert not is_read_allowed("recipe_list_recipes_evil")
    assert mutation_spec("shopping_create_shopping_list") is not None
    recipe_url_creation = mutation_spec("recipe_creator_ai_create_recipe_from_url")
    assert recipe_url_creation is not None
    assert recipe_url_creation.create_result_read_tool == "recipe_get_recipe"
    assert mutation_spec("shopping_purge_all") is None
    planning_patch = mutation_spec("planning_patch_meal_plan_slots")
    assert planning_patch is not None
    assert planning_patch.read_tool == "planning_get_meal_calendar"
    assert planning_patch.read_calendar_dates
    calendar_patch = mutation_spec("planning_patch_calendar")
    assert calendar_patch is not None
    assert calendar_patch.read_tool == "planning_get_meal_calendar"
    assert calendar_patch.read_calendar_dates
    assert calendar_patch.expected_version_argument is None
    preferences = mutation_spec("planning_update_tenant_preferences")
    assert preferences is not None
    assert preferences.read_without_arguments
    assert preferences.expected_version_argument == "expected_version"
    assert mutation_spec("planning_create_household_member") is not None
    exposed = READ_TOOL_ALLOWLIST | {
        "shopping_create_shopping_list",
        "shopping_update_shopping_list",
    }
    assert not any(
        fragment in name for name in exposed for fragment in {"delete", "purge"}
    )
    assert "purge" in DENIED_TOOL_FRAGMENTS
