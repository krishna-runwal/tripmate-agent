"""RAG tool over the destination guides."""

import re

from tripmate.rag.store import VectorStore
from tripmate.tools import ToolError

MAX_QUERY_LENGTH = 500 


class DestinationGuideTool:
    def __init__(self, store: VectorStore, top_k: int = 3) -> None:
        self._store = store
        self._top_k = top_k

    def search_destination_guide(self, query: str) -> list[str]:
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty string.")
        query = query.strip()[:MAX_QUERY_LENGTH]

        mentioned = [
            city
            for city in self._store.cities
            if re.search(rf"\b{re.escape(city)}\b", query, re.IGNORECASE)
        ]
        # With several cities (a comparison), give each one its own results.
        if len(mentioned) > 1:
            chunks = [
                chunk
                for city in mentioned
                for chunk in self._store.search(query, self._top_k, [city])
            ]
        else:
            chunks = self._store.search(query, self._top_k, mentioned or None)
        return [chunk.render() for chunk in chunks]