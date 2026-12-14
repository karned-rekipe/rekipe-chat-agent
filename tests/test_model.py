from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import SecretStr

from adapters.output.model import PydanticAIChatModel, _SYSTEM_PROMPT, _compact_schema
from domain.errors import ModelUnavailableError
from domain.models import (
    AssistantDecision,
    ChatMessage,
    MessageRole,
    ToolCall,
    ToolDefinition,
    ToolObservation,
)
from infrastructure.config import LLMSettings


@pytest.mark.asyncio
async def test_model_decision_and_progressive_chunks() -> None:
    output = AssistantDecision(
        message="Une réponse assez longue pour plusieurs morceaux"
    )
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, requests=1)
    agent = SimpleNamespace(
        run=AsyncMock(return_value=SimpleNamespace(output=output, usage=lambda: usage))
    )
    model = PydanticAIChatModel()
    model._agent = agent  # type: ignore[assignment]
    result = await model.decide(
        history=[ChatMessage(role=MessageRole.USER, content="Bonjour")],
        tools=[ToolDefinition(name="recipe_list_recipes")],
        observations=[],
    )
    chunks = [item async for item in model.stream_text(result.message)]
    assert "".join(chunks).replace("  ", " ").strip() == result.message
    assert model.usage_metadata() == {
        "input_tokens": 10,
        "output_tokens": 5,
        "requests": 1,
    }
    first_prompt = agent.run.await_args_list[0].args[0]
    assert f'"current_date": "{date.today().isoformat()}"' in first_prompt
    await model.decide(
        history=[ChatMessage(role=MessageRole.USER, content="Bonjour")],
        tools=[],
        observations=[
            ToolObservation(
                call=ToolCall(name="recipe_list_recipes"),
                result=[],
            )
        ],
    )
    assert model.usage_metadata() == {
        "input_tokens": 20,
        "output_tokens": 10,
        "requests": 2,
    }
    await model.decide(
        history=[ChatMessage(role=MessageRole.USER, content="Nouveau tour")],
        tools=[],
        observations=[],
    )
    assert model.usage_metadata() == {
        "input_tokens": 10,
        "output_tokens": 5,
        "requests": 1,
    }
    assert _compact_schema({"title": "x", "type": "object", "examples": [1]}) == {
        "type": "object"
    }
    assert _compact_schema(
        {
            "title": "RecipeSnapshot",
            "type": "object",
            "properties": {
                "title": {"title": "Title", "type": "string"},
                "short_description": {"type": "string"},
            },
        }
    ) == {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "short_description": {"type": "string"},
        },
    }


@pytest.mark.asyncio
async def test_model_errors_are_mapped() -> None:
    model = PydanticAIChatModel()
    model._agent = SimpleNamespace(run=AsyncMock(side_effect=RuntimeError("secret")))  # type: ignore[assignment]
    with pytest.raises(ModelUnavailableError):
        await model.decide(
            history=[ChatMessage(role=MessageRole.USER, content="Bonjour")],
            tools=[],
            observations=[],
        )


def test_model_builds_openai_and_anthropic_adapters() -> None:
    openai_settings = LLMSettings(
        model_name="model",
        api_key=SecretStr("secret"),
    )
    with (
        patch("adapters.output.model.OpenAIProvider", return_value="provider"),
        patch("adapters.output.model.OpenAIResponsesModel", return_value="model"),
        patch("adapters.output.model.Agent", return_value=Mock()) as agent,
    ):
        PydanticAIChatModel(lambda: openai_settings)._get_agent()
    assert agent.called
    anthropic_settings = LLMSettings(
        provider="anthropic",
        model_name="model",
        api_key=SecretStr("secret"),
    )
    with (
        patch("adapters.output.model.AnthropicProvider", return_value="provider"),
        patch("adapters.output.model.AnthropicModel", return_value="model"),
        patch("adapters.output.model.Agent", return_value=Mock()) as agent,
    ):
        PydanticAIChatModel(lambda: anthropic_settings)._get_agent()
    assert agent.called


def test_model_requires_a_user_choice_between_multiple_recipe_candidates() -> None:
    assert "plusieurs recettes plausibles" in _SYSTEM_PROMPT
    assert "ne choisis jamais à" in _SYSTEM_PROMPT
    assert "la place de l'utilisateur" in _SYSTEM_PROMPT
    assert "current_date fourni dans le JSON du tour" in _SYSTEM_PROMPT
