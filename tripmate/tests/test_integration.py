"""End-to-end flow: agent -> tools -> final answer."""

from tripmate.agent import Agent
from tripmate.llm import LLMError, LLMResponse, ToolCall

WEATHER_CALL = ToolCall(
    "call_1",
    "get_weather_forecast",
    '{"city": "Tokyo", "date_or_month": "March", "reason": "season"}',
)
GUIDE_CALL = ToolCall(
    "call_2",
    "search_destination_guide",
    '{"query": "Tokyo packing tips", "reason": "local advice"}',
)


class ScriptedLLM:
    """Returns prepared responses and records what the agent sent."""

    def __init__(self, *responses: LLMResponse) -> None:
        self._responses = list(responses)
        self.seen_messages: list[list[dict]] = []

    def complete(self, messages, tools, allow_tools=True) -> LLMResponse:
        self.seen_messages.append(list(messages))
        return self._responses.pop(0)


def test_multi_tool_flow(registry):
    llm = ScriptedLLM(
        LLMResponse("", (WEATHER_CALL,)),
        LLMResponse("", (GUIDE_CALL,)),
        LLMResponse("Pack layers and comfortable shoes."),
    )
    result = Agent(llm, registry, "system").run("What should I pack for Tokyo in March?")

    assert result.answer == "Pack layers and comfortable shoes."
    assert [step.name for step in result.trace] == ["get_weather_forecast", "search_destination_guide"]
    assert all(step.ok for step in result.trace)

    tool_messages = [m for m in llm.seen_messages[-1] if m["role"] == "tool"]
    assert "temp_range_c" in tool_messages[0]["content"]
    assert "Tokyo |" in tool_messages[1]["content"]


def test_tool_failure_is_passed_back_to_model(registry):
    bad_call = ToolCall("call_1", "get_weather_forecast", '{"city": "London", "date_or_month": "March", "reason": "x"}')
    llm = ScriptedLLM(LLMResponse("", (bad_call,)), LLMResponse("London is not supported."))
    result = Agent(llm, registry, "system").run("Weather in London in March?")

    assert result.trace[0].ok is False
    assert "Unsupported destination" in llm.seen_messages[-1][-1]["content"]


def test_model_failure_gives_clear_message(registry):
    class BrokenLLM:
        def complete(self, messages, tools, allow_tools=True):
            raise LLMError("Language model request failed (Timeout).")

    result = Agent(BrokenLLM(), registry, "system").run("Weather in Tokyo?")
    assert "try again" in result.answer 