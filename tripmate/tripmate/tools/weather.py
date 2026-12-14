"""Weather tool backed by a sample monthly dataset."""

import calendar
import json
import re
from datetime import date
from pathlib import Path  

from tripmate.tools import ToolError

MONTHS = {calendar.month_name[i].lower(): i for i in range(1, 13)}
MONTHS |= {calendar.month_abbr[i].lower(): i for i in range(1, 13)}
MONTHS["sept"] = 9


def parse_month(value: str) -> int:
    """Accept 'March', 'mar', '15 March 2027', '2027-03' or '2027-03-15'."""
    text = value.strip().lower()

    iso = re.fullmatch(r"(\d{4})-(\d{2})(?:-(\d{2}))?", text)
    if iso:
        year, month, day = (int(part) if part else 1 for part in iso.groups())
        try:
            return date(year, month, day).month
        except ValueError:
            raise ToolError(f"{value!r} is not a valid date.") from None

    found = {MONTHS[word] for word in re.findall(r"[a-z]+", text) if word in MONTHS}
    if len(found) != 1:
        raise ToolError(f"Give exactly one month or date, got {value!r}.")
    return found.pop()


class WeatherTool:
    def __init__(self, data_file: Path) -> None:
        data = json.loads(data_file.read_text(encoding="utf-8"))
        self._data = {key: months for key, months in data.items() if not key.startswith("_")}

    def get_weather_forecast(self, city: str, date_or_month: str) -> dict:
        if not isinstance(city, str) or not city.strip():
            raise ToolError("city must be a non-empty string.")
        if not isinstance(date_or_month, str) or not date_or_month.strip():
            raise ToolError("date_or_month must be a non-empty string.")

        key = city.split(",")[0].strip().lower()
        if key not in self._data:
            supported = ", ".join(sorted(name.title() for name in self._data))
            raise ToolError(f"Unsupported destination {city!r}. Supported: {supported}.")

        month = parse_month(date_or_month)
        entry = self._data[key].get(str(month))
        if not entry or "conditions" not in entry or "temp_range_c" not in entry:
            raise ToolError(f"No weather data for {key.title()} in {calendar.month_name[month]}.")

        return {
            "city": key.title(),
            "month": calendar.month_name[month],
            "conditions": entry["conditions"],
            "temp_range_c": entry["temp_range_c"],
            "source": "sample monthly averages, not a live forecast",
        }      