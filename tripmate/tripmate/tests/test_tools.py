"""Unit tests for each tool, the loader, the registry and input handling."""

import json

import pytest

from tripmate.rag.loader import parse_guide
from tripmate.tools import ToolError
from tripmate.tools.weather import parse_month

SECTIONS = {"Visa & Entry", "Best Time to Visit", "Local Customs", "Packing Tips", "Safety & Health"}


# ---------- loader / chunking ----------
def test_loader_creates_one_chunk_per_section(chunks):
    assert len(chunks) == 20
    assert {c.city for c in chunks} == {"Bangkok", "Barcelona", "Reykjavik", "Tokyo"}
    for city in {c.city for c in chunks}:
        assert {c.section for c in chunks if c.city == city} == SECTIONS


def test_loader_drops_disclaimer_and_title(chunks):
    assert all("simplified reference document" not in c.text for c in chunks)
    assert all("DESTINATION GUIDE" not in c.text for c in chunks)


def test_chunk_render_includes_city_and_section(chunks):
    rendered = next(c for c in chunks if c.city == "Tokyo" and c.section == "Packing Tips").render()
    assert rendered.startswith("Tokyo | Packing Tips:")


def test_parse_guide_ignores_text_before_first_section():
    assert parse_guide("DESTINATION GUIDE: TOKYO, JAPAN\n\nNote: x\n") == []


# ---------- search_destination_guide ----------
def test_guide_returns_list_of_strings(guide_tool):
    results = guide_tool.search_destination_guide("packing tips for Tokyo")
    assert isinstance(results, list) and results and all(isinstance(r, str) for r in results)


def test_guide_is_limited_to_the_city_in_the_query(guide_tool):
    results = guide_tool.search_destination_guide("What are the visa rules for Barcelona?")
    assert len(results) == 3
    assert all(r.startswith("Barcelona |") for r in results)


def test_guide_finds_the_relevant_section(guide_tool):
    results = guide_tool.search_destination_guide("pickpocketing in Barcelona")
    assert results[0].startswith("Barcelona | Safety & Health")


def test_guide_comparison_returns_each_city(guide_tool):
    results = guide_tool.search_destination_guide("Compare customs in Tokyo and Bangkok")
    cities = {r.split(" |")[0] for r in results}
    assert cities == {"Tokyo", "Bangkok"}


@pytest.mark.parametrize("bad", ["", "   ", None, 5])
def test_guide_rejects_bad_query(guide_tool, bad):
    with pytest.raises(ToolError):
        guide_tool.search_destination_guide(bad)


# ---------- get_weather_forecast ----------
def test_weather_returns_expected_schema(weather_tool):
    result = weather_tool.get_weather_forecast("Tokyo", "March")
    assert result["city"] == "Tokyo" and result["month"] == "March"
    assert result["temp_range_c"] == [6, 14]
    assert isinstance(result["conditions"], str)
    assert "rainfall" in result and "source" in result


@pytest.mark.parametrize("value", ["March", "mar", "15 March 2027", "2027-03", "2027-03-15"])
def test_weather_accepts_many_date_formats(weather_tool, value):
    assert weather_tool.get_weather_forecast("Tokyo", value)["month"] == "March"


def test_weather_covers_every_city_and_month(weather_tool):
    for city in ["Tokyo", "Reykjavik", "Bangkok", "Barcelona"]:
        for month in range(1, 13):
            result = weather_tool.get_weather_forecast(city, f"2027-{month:02d}-15")
            low, high = result["temp_range_c"]
            assert low < high


def test_weather_unsupported_city(weather_tool):
    with pytest.raises(ToolError, match="Unsupported destination"):
        weather_tool.get_weather_forecast("London", "March")


def test_weather_missing_month_data(tmp_path):
    from tripmate.tools.weather import WeatherTool

    file = tmp_path / "w.json"
    file.write_text(json.dumps({"tokyo": {"3": {"conditions": "mild"}}}))  # no temp_range_c
    with pytest.raises(ToolError, match="No weather data"):
        WeatherTool(file).get_weather_forecast("Tokyo", "March")


@pytest.mark.parametrize("city,when", [("", "March"), ("Tokyo", ""), ("Tokyo", "someday"), ("Tokyo", "March or April"), ("Tokyo", "2027-13-01")])
def test_weather_rejects_bad_input(weather_tool, city, when):
    with pytest.raises(ToolError):
        weather_tool.get_weather_forecast(city, when)


def test_parse_month_short_names():
    assert parse_month("Sept") == 9


# ---------- registry: validation and safe execution ----------
def test_registry_runs_a_valid_call(registry):
    result = registry.execute(
        "get_weather_forecast", json.dumps({"city": "Bangkok", "date_or_month": "July", "reason": "test"})
    )
    assert result.ok and result.reason == "test" and result.output["month"] == "July"


@pytest.mark.parametrize(
    "name,raw",
    [
        ("book_flight", "{}"),
        ("get_weather_forecast", "not json"),
        ("get_weather_forecast", "[1, 2]"),
        ("get_weather_forecast", json.dumps({"city": "Tokyo"})),
        ("search_destination_guide", json.dumps({"query": "x", "extra": "y"})),
    ],
)
def test_registry_returns_error_instead_of_raising(registry, name, raw):
    result = registry.execute(name, raw)
    assert not result.ok and isinstance(result.output, str)


def test_registry_hides_unexpected_crashes(registry, monkeypatch):
    def boom(**_):
        raise RuntimeError("secret internal detail")

    monkeypatch.setitem(registry._tools, "get_weather_forecast", (boom, {"city", "date_or_month"}))
    result = registry.execute("get_weather_forecast", json.dumps({"city": "Tokyo", "date_or_month": "March"}))
    assert not result.ok and "secret" not in result.output


def test_registry_surfaces_tool_errors_to_the_model(registry):
    result = registry.execute("get_weather_forecast", json.dumps({"city": "London", "date_or_month": "March"}))
    assert not result.ok and "Unsupported destination" in result.output
    assert json.loads(result.to_message_content())["error"]
