"""Agent loop: the model chooses tools, we run them, the model writes the answer."""

from dataclasses import dataclass, field
from typing import Protocol
 
from tripmate.llm import LLMError, LLMResponse
from tripmate.logger import log_event
from tripmate.tools.registry import TOOL_SCHEMAS, ToolRegistry, ToolResult

MAX_INPUT_LENGTH = 1000
MAX_HISTORY_MESSAGES = 6
FALLBACK_ANSWER = "Sorry, I couldn't complete that request. Please try rephrasing it."


class LLMClient(Protocol):
    def complete(self, messages: list[dict], tools: list[dict], allow_tools: bool = True) -> LLMResponse: ...


@dataclass
class AgentResult:
    answer: str
    trace: list[ToolResult] = field(default_factory=list)


class Agent:
    def __init__(self, llm: LLMClient, registry: ToolRegistry, system_prompt: str, max_tool_rounds: int = 4) -> None:
        self._llm = llm
        self._registry = registry
        self._system_prompt = system_prompt
        self._max_tool_rounds = max_tool_rounds
        self._history: list[dict] = []

    def run(self, query: str) -> AgentResult:
        query = query.strip() if isinstance(query, str) else ""
        if not any(char.isalnum() for char in query):
            return AgentResult("Please type a travel question, for example: 'What should I pack for Tokyo in March?'")
        if len(query) > MAX_INPUT_LENGTH:
            return AgentResult(f"That message is too long. Please keep it under {MAX_INPUT_LENGTH} characters.")

        log_event("user_query", query=query)
        messages = [
            {"role": "system", "content": self._system_prompt},
            *self._history,
            {"role": "user", "content": query},
        ]
        trace: list[ToolResult] = []

        try:
            answer = self._loop(messages, trace)
        except LLMError as error:
            return AgentResult(f"{error} Please try again shortly.", trace)

        self._history += [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]
        self._history = self._history[-MAX_HISTORY_MESSAGES:]
        log_event("final_answer", tools_used=[step.name for step in trace], answer=answer)
        return AgentResult(answer, trace)

    def _loop(self, messages: list[dict], trace: list[ToolResult]) -> str:
        # The extra round has tools disabled, which forces a written answer.
        for round_number in range(self._max_tool_rounds + 1):
            allow_tools = round_number < self._max_tool_rounds
            response = self._llm.complete(messages, TOOL_SCHEMAS, allow_tools)

            if not response.tool_calls or not allow_tools:
                return response.content or FALLBACK_ANSWER

            log_event("decision", round=round_number + 1, tools=[call.name for call in response.tool_calls])
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments},
                        }
                        for call in response.tool_calls
                    ],
                }
            )
            for call in response.tool_calls:
                result = self._registry.execute(call.name, call.arguments)
                trace.append(result)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result.to_message_content()})
        return FALLBACK_ANSWER  