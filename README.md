
# TripMate

An agentic travel assistant. The LLM decides which tools to call for each question, then writes one answer from the results.

🎥 **Demo video:** [Watch the Loom walkthrough](https://www.loom.com/share/3ef46a417c8d45c48137482b160fded0)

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

## Tool schemas

The full definitions are in `tripmate/tools/registry.py`. Each tool also takes a `reason` argument, which appears in the reasoning trace.

| Tool | Arguments | Description given to the LLM |
|---|---|---|
| `search_destination_guide` | `query` | Search destination guides for visa and entry rules, best time to visit, local customs, packing tips and safety notes. |
| `get_weather_forecast` | `city`, `date_or_month` | Get typical weather and temperature range for a city in a given month. Use for weather questions and for packing advice tied to a time of year. |

## Example runs

### 1. Multi-tool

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
> Do I need a visa to visit Paris from India?
1. search_destination_guide({"query": "Visa requirements for Indian citizens traveling to Paris, France"})
   why: Determine if a visa is needed

TripMate: Indian passport holders need a Schengen visa to travel to Paris (France).
You'll also need travel insurance as part of the visa application.
```

### 3. Out of scope

```text
> Can you book my flight to Paris?
No tools called.

TripMate: I'm sorry, I can't book, pay for, or cancel flights or any other reservations.
I can help with visa requirements, best time to visit, packing, weather and safety.
```

### 4. Unsupported destination

```text
> What's the weather in London in March?
No tools called.

TripMate: I'm sorry, but I don't have weather information for London.
I can help with Dubai, Paris, Reykjavik, or Tokyo.
```

## Design decisions

- **No agent framework:** two tools need only a short tool-calling loop, which is easy to read and test.
- **Groq with `openai/gpt-oss-120b`:** supports tool calling and has a free tier.
- **FastEmbed (`bge-small-en-v1.5`):** runs locally, with no second API key.
- **One chunk per section:** the guides are short and already split by topic.
- **In-memory cosine similarity:** a vector database isn't needed for 20 chunks. Results are filtered to cities named in the query.
- **Mock weather data:** keeps the focus on agent logic and makes tests repeatable.

## Assumptions

- The destination guides and weather values are unverified sample data.
- Weather values are monthly averages, not forecasts.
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
