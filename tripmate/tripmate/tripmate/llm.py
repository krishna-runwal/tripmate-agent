"""Thin wrapper around the Groq chat API."""

import logging
from dataclasses import dataclass

import groq  

from tripmate.config import Settings
from tripmate.logger import log_event


class LLMError(Exception):
    """The model could not be reached or returned an error."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()


class GroqClient:
    def __init__(self, settings: Settings) -> None:
        self._model = settings.groq_model
        self._client = groq.Groq(
            api_key=settings.require_api_key(),
            timeout=settings.request_timeout,
            max_retries=2,
        )

    def complete(self, messages: list[dict], tools: list[dict], allow_tools: bool = True) -> LLMResponse:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=tools,
                tool_choice="auto" if allow_tools else "none",
                temperature=0.2,
            )
        except groq.APIError as error:
            log_event("llm_error", logging.ERROR, error_type=type(error).__name__, error=str(error))
            raise LLMError(f"Language model request failed ({type(error).__name__}).") from error

        message = response.choices[0].message
        calls = tuple(
            ToolCall(call.id, call.function.name, call.function.arguments)
            for call in message.tool_calls or []
        )
        return LLMResponse(content=(message.content or "").strip(), tool_calls=calls)