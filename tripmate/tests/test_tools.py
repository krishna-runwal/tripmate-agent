"""Unit tests for each tool."""

import json

import pytest

from tripmate.tools import ToolError
from tripmate.tools.weather import WeatherTool


def test_guide_limits_results_to_named_city(destination_tool):
    results = destination_tool.search_destination_guide("Tokyo packing tips")
    assert len(results) == 3
    assert all(text.startswith("Tokyo |") for text in results)


def test_guide_covers_both_cities_in_a_comparison(destination_tool):
    results = destination_tool.search_destination_guide("safety in Paris and Dubai")
    assert {text.split(" |")[0] for text in results} == {"Paris", "Dubai"}


def test_guide_rejects_empty_query(destination_tool):
    with pytest.raises(ToolError):
        destination_tool.search_destination_guide("   ")


@pytest.mark.parametrize("value", ["March", "mar", "15 March 2027", "2027-03", "2027-03-15"])
def test_weather_accepts_date_formats(weather_tool, value):
    result = weather_tool.get_weather_forecast("Tokyo", value)
    assert result["month"] == "March"
    assert result["temp_range_c"] == [6, 14]


@pytest.mark.parametrize("value", ["", "next month", "March to April", "2027-13-01"])
def test_weather_rejects_bad_dates(weather_tool, value):
    with pytest.raises(ToolError):
        weather_tool.get_weather_forecast("Tokyo", value)


def test_weather_rejects_unsupported_city(weather_tool):
    with pytest.raises(ToolError, match="Unsupported destination"):
        weather_tool.get_weather_forecast("London", "March")


def test_weather_reports_missing_data(tmp_path):
    data_file = tmp_path / "weather.json"
    data_file.write_text(json.dumps({"tokyo": {}}), encoding="utf-8")
    with pytest.raises(ToolError, match="No weather data"):
        WeatherTool(data_file).get_weather_forecast("Tokyo", "March")


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("book_flight", "{}"),
        ("get_weather_forecast", "not json"),
        ("get_weather_forecast", "[]"),
        ("get_weather_forecast", '{"city": "Tokyo"}'),
    ],
)
def test_registry_handles_bad_calls(registry, name, arguments):
    assert registry.execute(name, arguments).ok is False


def test_registry_hides_unexpected_errors(registry, monkeypatch):
    def crash(query):
        raise RuntimeError("secret details")

    monkeypatch.setitem(registry._tools, "search_destination_guide", (crash, {"query"}))
    result = registry.execute("search_destination_guide", '{"query": "Tokyo"}')
    assert result.ok is False
    assert "secret" not in result.output  