"""Shared fixtures: an offline fake embedder, a scripted LLM and the live-model setup."""

import os
import zlib
from pathlib import Path

import numpy as np
import pytest
from dotenv import load_dotenv

from tripmate.agent import Agent
from tripmate.config import DATA_DIR, ROOT_DIR, load_settings
from tripmate.llm import LLMResponse, ToolCall
from tripmate.prompts import build_system_prompt
from tripmate.rag.loader import load_chunks
from tripmate.rag.store import VectorStore
from tripmate.tools.destination import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool

load_dotenv(ROOT_DIR / ".env")
HAS_KEY = bool(os.getenv("GROQ_API_KEY", "").strip())
requires_key = pytest.mark.skipif(not HAS_KEY, reason="GROQ_API_KEY is not set")


class FakeEmbedder:
    """Deterministic bag-of-words embedder so tests run offline and instantly."""

    DIM = 512

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.DIM)
        for word in "".join(c.lower() if c.isalnum() else " " for c in text).split():
            vector[zlib.crc32(word.encode()) % self.DIM] += 1
        return vector

    def passage_embed(self, texts):
        return [self._vector(t) for t in texts]

    def query_embed(self, query):
        return [self._vector(query)]


class ScriptedLLM:
    """Replays prepared responses and records what the agent sent."""

    def __init__(self, *responses: LLMResponse) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, messages, tools, allow_tools=True):
        self.calls.append({"messages": [dict(m) for m in messages], "allow_tools": allow_tools})
        return self._responses.pop(0)


def tool_call(call_id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(call_id, name, arguments)


@pytest.fixture(scope="session")
def chunks():
    return load_chunks(DATA_DIR / "destinations")


@pytest.fixture(scope="session")
def fake_store(chunks):
    return VectorStore(chunks, FakeEmbedder())


@pytest.fixture()
def weather_tool():
    return WeatherTool(DATA_DIR / "weather.json")


@pytest.fixture()
def guide_tool(fake_store):
    return DestinationGuideTool(fake_store, top_k=3)


@pytest.fixture()
def registry(guide_tool, weather_tool):
    return ToolRegistry(guide_tool, weather_tool)


@pytest.fixture()
def make_agent(registry, fake_store):
    def _make(llm, max_rounds: int = 4) -> Agent:
        return Agent(llm, registry, build_system_prompt(fake_store.cities), max_rounds)

    return _make


# ---- live model (real Groq + real embeddings) ----
@pytest.fixture(scope="session")
def live_parts():
    from fastembed import TextEmbedding

    from tripmate.llm import GroqClient

    settings = load_settings()
    store = VectorStore(load_chunks(settings.destinations_dir), TextEmbedding(settings.embedding_model))
    registry = ToolRegistry(DestinationGuideTool(store, settings.top_k), WeatherTool(settings.weather_file))
    return GroqClient(settings), registry, build_system_prompt(store.cities), settings.max_tool_rounds


@pytest.fixture()
def live_agent(live_parts):
    llm, registry, prompt, rounds = live_parts
    return Agent(llm, registry, prompt, rounds)  # fresh history for every test
