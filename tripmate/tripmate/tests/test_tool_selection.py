"""Tool selection tests.

Part 1 (offline): the agent executes exactly the tools the model asks for.
Part 2 (live): the real model picks the right tools for sample queries.
"""

import json

import pytest

from tests.conftest import ScriptedLLM, requires_key, tool_call
from tripmate.llm import LLMResponse

GUIDE = "search_destination_guide"
WEATHER = "get_weather_forecast"


# ---------- offline: single / multi / no tool ----------
def test_single_tool_flow(make_agent):
    llm = ScriptedLLM(
        LLMResponse("", (tool_call("1", GUIDE, json.dumps({"query": "visa rules for Barcelona", "reason": "visa"})),)),
        LLMResponse("No visa needed for short stays for many nationalities."),
    )
    result = make_agent(llm).run("What are the visa rules for Barcelona?")
    assert [s.name for s in result.trace] == [GUIDE]
    assert result.trace[0].ok and result.trace[0].reason == "visa"


def test_multi_tool_flow_keeps_order(make_agent):
    llm = ScriptedLLM(
        LLMResponse("", (tool_call("1", WEATHER, json.dumps({"city": "Tokyo", "date_or_month": "March", "reason": "weather first"})),)),
        LLMResponse("", (tool_call("2", GUIDE, json.dumps({"query": "packing tips Tokyo", "reason": "packing"})),)),
        LLMResponse("Pack layers."),
    )
    result = make_agent(llm).run("What should I pack for Tokyo in March?")
    assert [s.name for s in result.trace] == [WEATHER, GUIDE]


def test_no_tool_flow(make_agent):
    llm = ScriptedLLM(LLMResponse("I can't book flights, but I can help with visas, weather and packing."))
    result = make_agent(llm).run("Can you book my flight to Barcelona?")
    assert result.trace == [] and "can't book" in result.answer


def test_tool_error_is_passed_back_to_the_model(make_agent):
    llm = ScriptedLLM(
        LLMResponse("", (tool_call("1", WEATHER, json.dumps({"city": "London", "date_or_month": "March", "reason": "x"})),)),
        LLMResponse("I don't have weather data for London."),
    )
    result = make_agent(llm).run("What's the weather in London in March?")
    assert not result.trace[0].ok
    tool_message = llm.calls[1]["messages"][-1]
    assert tool_message["role"] == "tool" and "Unsupported destination" in tool_message["content"]


def test_tools_are_disabled_after_the_round_limit(make_agent):
    looping = LLMResponse("", (tool_call("1", GUIDE, json.dumps({"query": "visa Tokyo", "reason": "x"})),))
    llm = ScriptedLLM(looping, looping, LLMResponse("Final answer."))
    result = make_agent(llm, max_rounds=2).run("visa for Tokyo")
    assert result.answer == "Final answer."
    assert llm.calls[-1]["allow_tools"] is False and len(result.trace) == 2


@pytest.mark.parametrize("bad", ["", "   ", "!!!", None, "x" * 1001])
def test_bad_input_never_reaches_the_model(make_agent, bad):
    llm = ScriptedLLM()
    result = make_agent(llm).run(bad)
    assert llm.calls == [] and result.answer and result.trace == []


# ---------- live: the real model chooses the tools ----------
LIVE_CASES = [
    ("What should I pack for Tokyo in March?", {WEATHER, GUIDE}),
    ("What should I wear in Reykjavik in December?", {WEATHER, GUIDE}),
    ("What's the weather like in Bangkok in July?", {WEATHER}),
    ("What are the visa rules for Barcelona?", {GUIDE}),
    ("What are the local customs in Bangkok?", {GUIDE}),
    ("Can you book my flight to Barcelona?", set()),
    ("Hello! What can you help me with?", set()),
    ("Write me a poem about football", set()),
]


@pytest.mark.live
@requires_key
@pytest.mark.parametrize("query,expected", LIVE_CASES)
def test_live_tool_selection(live_agent, query, expected):
    result = live_agent.run(query)
    assert {step.name for step in result.trace} == expected, result.answer


@pytest.mark.live
@requires_key
def test_live_unsupported_city_is_not_fabricated(live_agent):
    result = live_agent.run("What's the weather in London in March?")
    assert "london" in result.answer.lower()
    assert not any(step.ok for step in result.trace)
