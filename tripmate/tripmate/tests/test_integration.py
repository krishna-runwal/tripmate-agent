"""End-to-end multi-tool flow: agent loop + registry + real tools + real data."""

import json

import pytest

from tests.conftest import ScriptedLLM, requires_key, tool_call
from tripmate.llm import LLMResponse

GUIDE = "search_destination_guide"
WEATHER = "get_weather_forecast"


def test_packing_question_chains_weather_then_guide(make_agent):
    llm = ScriptedLLM(
        LLMResponse("", (tool_call("a", WEATHER, json.dumps({"city": "Tokyo", "date_or_month": "March", "reason": "need season"})),)),
        LLMResponse("", (tool_call("b", GUIDE, json.dumps({"query": "packing tips for Tokyo in March", "reason": "need packing tips"})),)),
        LLMResponse("March in Tokyo is cool (6-14 C). Pack layers and comfortable walking shoes."),
    )
    agent = make_agent(llm)
    result = agent.run("What should I pack for Tokyo in March?")

    # trace: both tools ran, in order, with reasons
    assert [s.name for s in result.trace] == [WEATHER, GUIDE]
    assert all(s.ok and s.reason for s in result.trace)

    # the model's second and third calls saw the real tool outputs
    weather_msg = json.loads(llm.calls[1]["messages"][-1]["content"])["result"]
    assert weather_msg["temp_range_c"] == [6, 14]
    guide_msg = json.loads(llm.calls[2]["messages"][-1]["content"])["result"]
    assert any(item.startswith("Tokyo | Packing Tips") for item in guide_msg)

    # one final answer, and the system prompt lists the supported cities
    assert "Pack layers" in result.answer
    system_prompt = llm.calls[0]["messages"][0]["content"]
    assert all(city in system_prompt for city in ["Bangkok", "Barcelona", "Reykjavik", "Tokyo"])


def test_history_is_kept_between_questions(make_agent):
    llm = ScriptedLLM(LLMResponse("First answer."), LLMResponse("Second answer."))
    agent = make_agent(llm)
    agent.run("Hello")
    agent.run("And what can you do?")
    roles = [m["role"] for m in llm.calls[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


@pytest.mark.live
@requires_key
def test_live_end_to_end_packing(live_agent):
    result = live_agent.run("What should I pack for Tokyo in March?")
    assert {s.name for s in result.trace} == {WEATHER, GUIDE}
    assert all(s.ok for s in result.trace)
    assert len(result.answer) > 50
