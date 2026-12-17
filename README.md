# TripMate

An agentic travel assistant. The LLM decides which tools to call for each question, then writes one answer from the results.

**Demo video:** (https://www.loom.com/share/1f0527c73c46460fbb2626e8fe7b7ec6)

Supported destinations: Bangkok, Barcelona, Reykjavik and Tokyo.

## Setup

Requires Python 3.10+ and a free [Groq API key](https://console.groq.com/keys) (no credit card needed).

**Get a key:** sign in at console.groq.com, open **API Keys**, click **Create API Key**, and copy it.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and paste your key:

```
GROQ_API_KEY=your_key_here
```

The first run downloads the embedding model (about 100 MB), so it may take a minute.

```bash
python main.py "What should I pack for Tokyo in March?"   # one question
python main.py                                            # chat mode
python main.py --verbose                                  # with JSON logs
python -m pytest -v                                       # tests
```

## Tests

```bash
python -m pytest -v
```

- `tests/test_tools.py`: unit tests for the weather tool, the guide search tool, the loader and the tool registry (validation and error handling).
- `tests/test_tool_selection.py`: single-tool, multi-tool and no-tool flows with a scripted model (offline), plus sample queries sent to the real model (live).
- `tests/test_integration.py`: full multi-tool flow (weather then guide) through the agent loop, registry, real tools and real data.

Offline tests use a small fake embedder and need no API key or model download. Tests marked `live` call the real Groq model and embedding model, and are skipped when `GROQ_API_KEY` is not set. Live tests may occasionally vary because they depend on the model.

## Architecture

```mermaid
flowchart LR
    U[User] --> CLI[main.py]
    CLI --> A[Agent loop]
    A <--> L[Groq LLM]
    A --> R[Tool registry]
    R --> D[search_destination_guide]
    R --> W[get_weather_forecast]
    D --> V[(In-memory vector store)]
    G[Destination guides] --> V
    W --> J[(weather.json)]
    A --> CLI --> U
```

1. The agent sends the query and tool schemas to the model.
2. The model either answers or requests tool calls.
3. The registry validates arguments, runs the tool and returns a result or a safe error.
4. This repeats for up to `MAX_TOOL_ROUNDS`, after which tools are disabled and the model must answer.

| Layer | Files |
|---|---|
| Interface | `main.py` |
| Orchestration | `agent.py`, `prompts.py`, `llm.py` |
| Tools | `tools/` |
| Retrieval | `rag/` |
| Config and logging | `config.py`, `logger.py` |

## Data

- **Destination guides** (`data/destinations/`): `tokyo.txt`, `reykjavik.txt`, `bangkok.txt`, `barcelona.txt`, the data pack provided for the assessment, used unchanged. Each has 5 sections: Visa & Entry, Best Time to Visit, Local Customs, Packing Tips, Safety & Health.
- **Weather** (`data/weather.json`): a mock lookup table with approximate monthly conditions, temperature range (°C) and rainfall level for the same 4 cities, 12 months each.

## Tool schemas

The full definitions are in `tripmate/tools/registry.py`. Each tool also takes a `reason` argument, which appears in the reasoning trace.

| Tool | Arguments | Description given to the LLM |
|---|---|---|
| `search_destination_guide` | `query` | Search destination guides for visa and entry rules, best time to visit, local customs, packing tips and safety notes. |
| `get_weather_forecast` | `city`, `date_or_month` | Get typical weather and temperature range for a city in a given month. Use for weather questions and for packing advice tied to a time of year. |

## Example runs

Full verbose traces are saved in the `logs/` folder. Logs go to stderr, so save them with `2>&1`:

```bash
python main.py --verbose "What should I pack for Tokyo in March?" > logs/multi_tool_trace.txt 2>&1
```

### 1. Multi-tool (chained)

```text
> What should I pack for Tokyo in March?
1. get_weather_forecast({"city": "Tokyo", "date_or_month": "March"})
   why: Need typical weather for packing advice
2. search_destination_guide({"query": "packing tips for Tokyo in March"})
   why: Need packing advice based on typical weather

TripMate (shortened): For a March trip to Tokyo, the typical weather is cool-mild,
with average highs around 14 °C and lows near 6 °C (sample monthly averages).
Bring layers, a light to medium jacket, easy slip-off walking shoes and a compact umbrella.
```

### 2. Single tool

```text
PASTE THE REAL OUTPUT HERE for:
> What are the visa rules for Barcelona?
```

### 3. Out of scope

```text
> Can you book my flight to Barcelona?
No tools called.

TripMate: I'm sorry, I can't book, pay for, or cancel flights or any other reservations.
I can help with visa requirements, best time to visit, packing, weather and safety.
```

### 4. Unsupported destination

```text
> What's the weather in London in March?
No tools called.

TripMate: I'm sorry, but I don't have weather information for London.
I can help with Bangkok, Barcelona, Reykjavik, or Tokyo.
```

## Design decisions

- **No agent framework:** two tools need only a short tool-calling loop, which is easy to read and test.
- **Groq with `openai/gpt-oss-120b`:** supports tool calling and has a free tier.
- **FastEmbed (`bge-small-en-v1.5`):** runs locally, with no second API key.
- **One chunk per section:** each guide has the same 5 topic sections of 40 to 80 words, giving 20 chunks. Each chunk is prefixed with its city and section name before embedding, and the shared disclaimer line is dropped.
- **In-memory cosine similarity:** a vector database isn't needed for 20 chunks. Results are filtered to cities named in the query.
- **Mock weather data:** keeps the focus on agent logic and makes tests repeatable.

## Assumptions

- The destination guides and weather values are sample data and are not authoritative travel advice.
- Weather values are approximate monthly averages, not forecasts.
- The guides list visa rules only for EU, UK, US, Canadian and Australian travelers, so questions about other nationalities can't be fully answered from the data.
- Chat history lasts only for the current session and keeps the last 3 exchanges.

## Error handling

| Case | Behaviour |
|---|---|
| Empty or very long input | Rejected before calling the model |
| Unsupported city or missing data | The model or tool states it is unavailable |
| Ambiguous query | The prompt tells the model to ask a clarifying question |
| Bad tool call or tool crash | A safe error is returned to the model and logged |
| Groq timeout or API failure | Retried, then a clear message is shown |
| Booking or unrelated request | Declined without calling tools |

## Known limitations

- The model can add details that aren't in the tool results, such as plug types.
- Scope and clarification rules rely on the prompt, so they aren't guaranteed.
- Only 4 cities are supported.
- Tool selection tests depend on a live model and may occasionally vary.

## Future improvements

- A real weather API with timeouts and fallback.
- A check that answers are grounded in tool results.
- Source citations in answers and a web interface.

## Scalability

- **Hundreds of cities:** use a persistent vector database (Chroma, Qdrant or FAISS), filter by city metadata, ingest offline and add reranking.
- **Redundant calls:** cache tool results by normalised arguments, and cache answers to repeated questions with an expiry time.
- **LLM cost:** use a smaller model for simple queries, trim history and retrieved text, use prompt caching and set usage limits.
- **Many tools:** retrieve only the most relevant tool schemas for each query, or group tools under specialised sub-agents.
