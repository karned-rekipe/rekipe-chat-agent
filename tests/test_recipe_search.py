from application.recipe_search import rank_recipe_candidates


def test_typo_tolerant_recipe_title_returns_one_clear_candidate() -> None:
    recipes = [
        {"uuid": "madeleine", "name": "Madeleines"},
        {"uuid": "cookies", "name": "Cookies au chocolat"},
        {"uuid": "salad", "name": "Salade César"},
    ]

    candidates = rank_recipe_candidates("madeliens", recipes)

    assert [candidate["uuid"] for candidate in candidates] == ["madeleine"]


def test_recipe_description_and_ingredients_participate_in_ranking() -> None:
    recipes = [
        {
            "uuid": "burger",
            "name": "Burger maison",
            "description": "Un repas végétarien complet.",
            "ingredients": [{"name": "pois chiches"}, {"name": "courgette"}],
        },
        {
            "uuid": "curry",
            "name": "Curry doux",
            "tags": [{"name": "Végétarien"}],
            "ingredients": [{"name": "pois chiches"}],
        },
        {"uuid": "chicken", "name": "Poulet rôti"},
    ]

    candidates = rank_recipe_candidates("recette végé aux pois chiches", recipes)

    assert [candidate["uuid"] for candidate in candidates] == ["burger", "curry"]


def test_close_recipe_titles_are_kept_for_user_selection() -> None:
    recipes = [
        {"uuid": "classic", "name": "Cookies"},
        {"uuid": "karine", "name": "Cookies de Karine"},
        {"uuid": "salad", "name": "Salade César"},
    ]

    candidates = rank_recipe_candidates("cookis", recipes)

    assert [candidate["uuid"] for candidate in candidates] == ["classic", "karine"]


def test_unrelated_recipe_query_returns_no_candidate() -> None:
    assert rank_recipe_candidates(
        "ramen tonkotsu",
        [{"uuid": "salad", "name": "Salade César"}],
    ) == []
