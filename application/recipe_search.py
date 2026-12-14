"""Deterministic, typo-tolerant ranking for the Recipe MCP catalogue."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from typing import Any


_STOP_WORDS = frozenset(
    {
        "a",
        "au",
        "aux",
        "avec",
        "de",
        "des",
        "du",
        "la",
        "le",
        "les",
        "plat",
        "recette",
        "un",
        "une",
    }
)

_TOKEN_ALIASES = {
    "vege": "vegetarien",
    "vegetarienne": "vegetarien",
    "vegetariennes": "vegetarien",
    "vegetariens": "vegetarien",
}


def rank_recipe_candidates(
    query: str,
    recipes: Sequence[Mapping[str, Any]],
    *,
    max_results: int = 5,
) -> list[Mapping[str, Any]]:
    """Return only credible candidates, preserving ambiguity when scores are close."""
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    scored = _scored_candidates(query_tokens, recipes)
    credible = [item for item in scored if item[0] >= 0.48]
    if not credible:
        return []

    return _select_candidates(credible, max_results=max_results)


def _scored_candidates(
    query_tokens: tuple[str, ...],
    recipes: Sequence[Mapping[str, Any]],
) -> list[tuple[float, Mapping[str, Any]]]:
    scored = (
        (_candidate_score(query_tokens, recipe), recipe)
        for recipe in recipes
        if _is_recipe_record(recipe)
    )
    return sorted(
        scored,
        key=lambda item: (-item[0], str(item[1].get("name", "")).casefold()),
    )


def _is_recipe_record(recipe: Mapping[str, Any]) -> bool:
    return isinstance(recipe.get("uuid"), str) and isinstance(recipe.get("name"), str)


def _select_candidates(
    credible: list[tuple[float, Mapping[str, Any]]],
    *,
    max_results: int,
) -> list[Mapping[str, Any]]:

    top_score = credible[0][0]
    second_score = credible[1][0] if len(credible) > 1 else 0.0
    if top_score >= 0.78 and top_score - second_score >= 0.14:
        return [credible[0][1]]

    floor = max(0.52, top_score - 0.12)
    return [recipe for score, recipe in credible if score >= floor][:max_results]


def _candidate_score(
    query_tokens: tuple[str, ...],
    recipe: Mapping[str, Any],
) -> float:
    title_tokens = _tokens(str(recipe.get("name", "")))
    if not title_tokens:
        return 0.0
    query_text = " ".join(query_tokens)
    title_text = " ".join(title_tokens)
    if query_text == title_text:
        return 1.0
    if query_text in title_text or title_text in query_text:
        return 0.95

    query_set = set(query_tokens)
    title_set = set(title_tokens)
    title_overlap = len(query_set & title_set) / len(query_set)
    title_similarity = SequenceMatcher(None, query_text, title_text).ratio()

    searchable_tokens = set(title_tokens)
    for value in _searchable_values(recipe):
        searchable_tokens.update(_tokens(value))
    metadata_overlap = len(query_set & searchable_tokens) / len(query_set)

    title_score = (title_similarity * 0.72) + (title_overlap * 0.28)
    semantic_score = (metadata_overlap * 0.78) + (title_similarity * 0.22)
    return max(title_score, semantic_score)


def _searchable_values(recipe: Mapping[str, Any]) -> list[str]:
    values = [
        value
        for key in ("subtitle", "description", "meal_type", "dish_type")
        if isinstance((value := recipe.get(key)), str)
    ]
    for key in ("tags", "ingredients"):
        items = recipe.get(key)
        if not isinstance(items, list):
            continue
        values.extend(
            str(name)
            for item in items
            if isinstance(item, Mapping) and isinstance((name := item.get("name")), str)
        )
    return values


def _tokens(value: str) -> tuple[str, ...]:
    decomposed = unicodedata.normalize("NFD", value)
    normalized = "".join(
        character.casefold() if character.isalnum() else " "
        for character in decomposed
        if not unicodedata.combining(character)
    )
    tokens: list[str] = []
    for raw_token in normalized.split():
        if raw_token in _STOP_WORDS:
            continue
        token = _TOKEN_ALIASES.get(raw_token, raw_token)
        if len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        tokens.append(_TOKEN_ALIASES.get(token, token))
    return tuple(tokens)
