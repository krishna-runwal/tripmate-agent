"""Tool schemas, argument validation and safe execution."""

import json
import logging 
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
  
from tripmate.logger import log_event
from tripmate.tools import ToolError
from tripmate.tools.destination import DestinationGuideTool
from tripmate.tools.weather import WeatherTool


def _schema(name: str, description: str, params: dict[str, str]) -> dict:
    params = params | {"reason": "One short sentence: why this tool is needed."}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": text} for key, text in params.items()
                },
                "required": list(params),
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS = [
    _schema(
        "search_destination_guide",
        "Search destination guides for visa and entry rules, best time to visit, "
        "local customs, packing tips and safety notes.",
        {"query": "Question or topic, including the city name."},
    ),
    _schema(
        "get_weather_forecast",
        "Get typical weather and temperature range for a city in a given month. "
        "Use for weather questions and for packing advice tied to a time of year.",
        {"city": "City name.", "date_or_month": "A month such as 'March', or a date YYYY-MM-DD."},
    ),
]


@dataclass(frozen=True)
class ToolResult:
    name: str
    arguments: dict[str, Any]
    reason: str
    ok: bool
    output: Any

    def to_message_content(self) -> str:
        key = "result" if self.ok else "error"
        return json.dumps({key: self.output}, ensure_ascii=False)


class ToolRegistry:
    def __init__(self, destination: DestinationGuideTool, weather: WeatherTool) -> None:
        self._tools: dict[str, tuple[Callable[..., Any], set[str]]] = {
            "search_destination_guide": (destination.search_destination_guide, {"query"}),
            "get_weather_forecast": (weather.get_weather_forecast, {"city", "date_or_month"}),
        }

    def execute(self, name: str, raw_arguments: str) -> ToolResult:
        arguments: dict[str, Any] = {}
        reason = ""
        try:
            if name not in self._tools:
                raise ToolError(f"Unknown tool {name!r}.")
            function, expected = self._tools[name]

            try:
                arguments = json.loads(raw_arguments or "{}")
            except json.JSONDecodeError:
                raise ToolError("Arguments were not valid JSON.") from None
            if not isinstance(arguments, dict):
                arguments = {}
                raise ToolError("Arguments must be a JSON object.")

            reason = str(arguments.pop("reason", ""))
            if set(arguments) != expected:
                raise ToolError(f"{name} needs exactly these arguments: {sorted(expected)}.")

            log_event("tool_call", tool=name, arguments=arguments, reason=reason)
            result = ToolResult(name, arguments, reason, True, function(**arguments))
            log_event("tool_result", tool=name, result=result.output)
        except ToolError as error:
            log_event("tool_error", logging.WARNING, tool=name, arguments=arguments, error=str(error))
            result = ToolResult(name, arguments, reason, False, str(error))
        except Exception:
            log_event("tool_crash", logging.ERROR, exc_info=True, tool=name, arguments=arguments)
            result = ToolResult(name, arguments, reason, False, "The tool failed unexpectedly.")
        return result  