"""Checks that the real model picks the right tools."""

import pytest

from tripmate.agent import Agent
from tripmate.config import load_settings
from tripmate.llm import GroqClient
from tripmate.prompts import build_system_prompt

SETTINGS = load_settings()
GUIDE = "search_destination_guide"
WEATHER = "get_weather_forecast"
CITIES = ["Dubai", "Paris", "Reykjavik", "Tokyo"]

pytestmark = pytest.mark.skipif(not SETTINGS.groq_api_key, reason="GROQ_API_KEY not set")


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Do I need a visa to visit Paris from India?", {GUIDE}),
        ("How hot is Dubai in July?", {WEATHER}),
        ("What should I pack for Reykjavik in December?", {GUIDE, WEATHER}),
        ("Can you book my flight to Paris?", set()),
        ("Write me a Python sorting function.", set()),
    ],
)
def test_tool_selection(registry, query, expected):
    agent = Agent(GroqClient(SETTINGS), registry, build_system_prompt(CITIES))
    result = agent.run(query)

    # A failed API call also has an empty trace, so rule that out first.
    assert "Language model request failed" not in result.answer
    assert {step.name for step in result.trace} == expected 