"""Command-line entry point for TripMate."""

import argparse
import json
import sys

from tripmate.agent import Agent, AgentResult
from tripmate.config import Settings, load_settings
from tripmate.llm import GroqClient
from tripmate.logger import setup_logging
from tripmate.prompts import build_system_prompt
from tripmate.rag.loader import load_chunks
from tripmate.rag.store import VectorStore
from tripmate.tools.destination import DestinationGuideTool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather import WeatherTool


def build_agent(settings: Settings) -> Agent:
    llm = GroqClient(settings)  # fails fast if the API key is missing

    from fastembed import TextEmbedding

    store = VectorStore(load_chunks(settings.destinations_dir), TextEmbedding(settings.embedding_model))
    registry = ToolRegistry(
        DestinationGuideTool(store, settings.top_k),
        WeatherTool(settings.weather_file),
    )
    return Agent(llm, registry, build_system_prompt(store.cities), settings.max_tool_rounds)


def show(result: AgentResult) -> None:
    print("\n--- Reasoning trace ---")
    if not result.trace:
        print("No tools called.")
    for number, step in enumerate(result.trace, 1):
        status = "ok" if step.ok else f"failed: {step.output}"
        print(f"{number}. {step.name}({json.dumps(step.arguments, ensure_ascii=False)})")
        print(f"   why: {step.reason or 'not given'}")
        print(f"   status: {status}")
    print(f"\nTripMate: {result.answer}\n")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="TripMate travel assistant")
    parser.add_argument("query", nargs="?", help="ask one question and exit")
    parser.add_argument("--verbose", action="store_true", help="show structured logs")
    args = parser.parse_args()

    try:
        settings = load_settings()
        setup_logging(settings.log_level if args.verbose else "CRITICAL")
        agent = build_agent(settings)
    except Exception as error:
        print(f"Could not start TripMate: {error}", file=sys.stderr)
        return 1

    if args.query is not None:
        show(agent.run(args.query))
        return 0

    print("TripMate is ready. Type 'exit' to quit.")
    while True:
        try:
            query = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if query.strip().lower() in {"exit", "quit"}:
            return 0
        show(agent.run(query))


if __name__ == "__main__":
    sys.exit(main())  