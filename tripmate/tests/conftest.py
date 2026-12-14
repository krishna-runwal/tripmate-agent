"""Shared fixtures."""

import re
import zlib

import numpy as np
import pytest

from tripmate.config import DATA_DIR
from tripmate.rag.loader import load_chunks
from tripmate.rag.store import VectorStore
from tripmate.tools.destination import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool
  

class FakeEmbedder:
    """Deterministic bag-of-words vectors."""

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(256)
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1
        return vector

    def passage_embed(self, texts: list[str]):
        return (self._vector(text) for text in texts)

    def query_embed(self, query: str):
        return iter([self._vector(query)])


@pytest.fixture
def destination_tool() -> DestinationGuideTool:
    store = VectorStore(load_chunks(DATA_DIR / "destinations"), FakeEmbedder())
    return DestinationGuideTool(store, top_k=3)


@pytest.fixture
def weather_tool() -> WeatherTool:
    return WeatherTool(DATA_DIR / "weather.json")


@pytest.fixture
def registry(destination_tool, weather_tool) -> ToolRegistry:
    return ToolRegistry(destination_tool, weather_tool)  