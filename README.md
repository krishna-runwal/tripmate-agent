# tripmate-agent
Agentic AI travel assistant. An LLM (Groq) dynamically picks and chains tools per query: a RAG destination guide (FastEmbed + in-memory vector search) and a weather forecast tool. Includes a reasoning trace, scope handling for out-of-scope requests, error handling, structured logging and tests. Built in Python without an agent framework.
