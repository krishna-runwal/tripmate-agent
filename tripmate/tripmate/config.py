"""Application settings loaded from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv  

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


class ConfigError(ValueError):
    """Raised when a setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    embedding_model: str
    top_k: int
    max_tool_rounds: int
    request_timeout: float
    log_level: str
    destinations_dir: Path = DATA_DIR / "destinations"
    weather_file: Path = DATA_DIR / "weather.json"

    def require_api_key(self) -> str:
        if not self.groq_api_key:
            raise ConfigError("GROQ_API_KEY is not set. Add it to your .env file.")
        return self.groq_api_key


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}.") from None
    if value < 1:
        raise ConfigError(f"{name} must be at least 1, got {value}.")
    return value


def load_settings() -> Settings:
    load_dotenv(ROOT_DIR / ".env")
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        top_k=_positive_int("TOP_K", 3),
        max_tool_rounds=_positive_int("MAX_TOOL_ROUNDS", 4),
        request_timeout=float(_positive_int("REQUEST_TIMEOUT", 30)),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )