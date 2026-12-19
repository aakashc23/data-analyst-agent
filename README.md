---
title: Data Analyst Agent
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 🔬 Data Analyst Agent

> Based on [ibtihel85/Data-Analyst-Agent](https://github.com/ibtihel85/Data-Analyst-Agent),
> extended with cloud LLM support, a browser chat UI, access-key protection
> and one-command deployment (see [What's new](#whats-new-in-this-version)).

A **CPU-only, open-source** data analyst agent that runs fully locally or in the cloud, powered by:
- **Ollama** for local LLM inference (no cloud, no API keys), **or any OpenAI-compatible API** (Groq, OpenAI, OpenRouter) for cloud deployment
- **MCP (Model Context Protocol)** for structured tool calling
- **ChromaDB + sentence-transformers** for semantic memory and RAG
- **FastAPI** REST API so the agent is usable as a service
- **pandas / matplotlib / DuckDB** for data analysis

---

## What's new in this version

| Feature | Details |
|---------|---------|
| ☁️ **Cloud LLM provider** | `LLM_PROVIDER=openai` runs the agent on any OpenAI-compatible API (Groq's free tier works), so it can be deployed without a local Ollama server. Includes retries for rate limits and cleanup of orphaned tool messages. |
| 💬 **Browser chat UI** | Open `/` for a chat page with sessions, example prompts and dark mode. |
| 🔐 **Access key** | Set `APP_ACCESS_KEY` and `/chat` + `/memory` require an `X-Access-Key` header. Essential on a public deployment because the agent can run Python. |
| 👥 **Separate conversations** | Each API caller gets its own session instead of sharing one conversation; requests are serialised so sessions never mix. |
| 📥 **`ingest.py`** | Document ingestion CLI (txt, md, csv, pdf) referenced by the original docs but missing from the code. |
| 🚀 **Deploy-ready Docker image** | Honours `$PORT`, runs as a non-root user (Hugging Face Spaces, Render, Railway). |
| 🛠 **Fixes** | Dependency pins that broke `mcp` imports, tool-call metrics not being persisted, and a long-term memory failure no longer discards a finished answer. |
| ✅ **Tests** | `tests/test_cloud_and_api.py` covers the new client, provider switch, UI route, access key and sessions. |

---

## Architecture

```
User Query  (CLI  or  POST /chat)
    │
    ▼
[Intent Classifier]         ← regex/keyword pre-routing
    │
    ▼
[Orchestrator Loop]
    │
    ├── LLM turn (Ollama /api/chat + tools array)
    │       │
    │       └── tool_calls detected
    │               │
    │               ▼
    │         [MCP Dispatcher]  ← JSON-RPC over stdio subprocess
    │               │
    │         ┌─────┴──────────────────────────────────────┐
    │         │ filesystem_server │ pdf_server              │
    │         │ web_server        │ vector_server (RAG)     │
    │         │ code_server       │                         │
    │         └────────────────────────────────────────────┘
    │               │
    └── tool results injected → LLM continues
    │
    ▼
[Final Response]
    │
    ├── Short-term memory  (sliding deque, JSON-persisted)
    └── Long-term memory   (ChromaDB vector store, cosine similarity)

                ↑
         ingest.py pre-indexes any local file into the vector store
```

### Project Structure

```
local-data-analyst/
├── orchestrator.py          ← main CLI entry point / agent loop
├── api.py                   ← FastAPI REST API + web UI route
├── ingest.py                ← document ingestion CLI for RAG
├── static/
│   └── index.html           ← browser chat UI
├── config.py                ← all settings (reads .env)
├── requirements.txt
├── .env.example
├── Dockerfile               ← production container (NEW)
├── docker-compose.yml       ← Ollama + agent in one command (NEW)
│
├── llm/
│   ├── __init__.py          ← get_llm_client(): picks provider from LLM_PROVIDER
│   ├── ollama_client.py     ← async Ollama wrapper + tool-call parser
│   └── openai_client.py     ← OpenAI-compatible client (Groq, OpenAI, …)
│
├── mcp_client/
│   └── dispatcher.py        ← JSON-RPC stdio dispatcher
│
├── servers/                 ← MCP tool servers (stdio subprocesses)
│   ├── filesystem_server.py ← tool: file_search
│   ├── pdf_server.py        ← tool: pdf_read
│   ├── web_server.py        ← tool: web_scrape
│   ├── vector_server.py     ← tool: vector_search
│   └── code_server.py       ← tool: code_exec
│
├── memory/
│   ├── short_term.py        ← deque + JSON persistence
│   └── long_term.py         ← ChromaDB + MiniLM embeddings
│
├── tools/
│   └── schemas.py           ← JSON schemas sent to Ollama tools array
│
├── utils/
│   ├── intent_classifier.py ← regex-based pre-routing
│   ├── logger.py            ← Rich-based logger
│   └── metrics.py           ← in-process latency + usage metrics (NEW)
│
├── data/
│   ├── chroma_store/        ← ChromaDB persisted here (auto-created)
│   ├── sessions/            ← Short-term memory JSON (auto-created)
│   └── metrics.json         ← persisted metrics snapshot (auto-created)
│
└── tests/
    ├── test_tools.py
    ├── test_additions.py    ← tests for metrics, ingest, eval
    ├── test_cloud_and_api.py ← tests for cloud client, UI, access key
    └── eval_suite.py        ← integration eval pipeline (NEW)
```

---

## Requirements

| Component | Minimum |
|-----------|---------|
| RAM | 8 GB (16 GB recommended) |
| CPU | 4-core (8-core recommended) |
| Disk | ~5 GB (models + libraries) |
| GPU | **Not required** |
| Python | 3.11+ |

---

## Option A — Run locally (CLI or API)

### 1. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
ollama serve
```

### 2. Install dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.3.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
# Edit .env to change model or paths if needed
```

### 4a. Run the interactive CLI

```bash
python orchestrator.py
```

### 4b. Run the REST API

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Chat UI: http://localhost:8000 · API docs: http://localhost:8000/docs

### Use a cloud LLM instead of Ollama

No Ollama needed — get a free key at https://console.groq.com and put this in `.env`:

```bash
LLM_PROVIDER=openai
LLM_API_KEY=your-groq-key
LLM_MODEL=llama-3.3-70b-versatile
```

---

## Option B — Docker (Ollama + agent in one command)

```bash
# Build and start everything
docker compose up --build

# Pull the model (first time only)
docker compose exec ollama ollama pull llama3.2:3b

# The agent API is now available at http://localhost:8000
```

Other Docker commands:

```bash
# Interactive CLI inside container
docker compose run --rm agent python orchestrator.py

# Ingest documents
docker compose run --rm agent python ingest.py /app/data/host_data

# Run eval suite
docker compose run --rm agent python tests/eval_suite.py
```

---

## REST API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Browser chat UI |
| `POST` | `/chat` | Run a query through the full agent loop |
| `GET` | `/health` | Liveness + LLM status |
| `GET` | `/memory/search?q=...` | Semantic search over long-term memory |
| `GET` | `/metrics` | Latency + usage statistics |
| `DELETE` | `/memory` | Clear all long-term memory |

### Example: POST /chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-Access-Key: $APP_ACCESS_KEY" \
  -d '{"query": "Compute the mean of [10, 20, 30] in Python"}'
```

```json
{
  "response": "The mean of [10, 20, 30] is 20.0.",
  "session_id": "a1b2c3d4",
  "duration_seconds": 4.231,
  "tool_calls_made": 1
}
```

---

## 🚀 Deploy (free) on Hugging Face Spaces

The embedding model and PyTorch need about 2 GB of RAM, so free tiers with
512 MB (Render free, Vercel) are too small. Hugging Face Spaces gives 16 GB for free.

1. Get a free LLM API key at https://console.groq.com.
2. Create a Space at https://huggingface.co/new-space → SDK **Docker** → **Blank** template.
3. In the Space's **Settings → Variables and secrets** add:

   | Name | Type | Value |
   |------|------|-------|
   | `LLM_PROVIDER` | Variable | `openai` |
   | `LLM_MODEL` | Variable | `llama-3.3-70b-versatile` |
   | `PORT` | Variable | `7860` |
   | `LLM_API_KEY` | **Secret** | your Groq key |
   | `APP_ACCESS_KEY` | **Secret** | any password you choose |

4. Push this repo to the Space (use a Hugging Face access token with *write* permission as the password):

   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push --force space main
   ```

   `--force` replaces the placeholder commit Hugging Face creates with the Space.
   The block at the top of this README tells Spaces to build the Dockerfile and use port 7860.

5. Wait for the build (~5–10 min), then open `https://<your-username>-<space-name>.hf.space`
   and enter your `APP_ACCESS_KEY` when asked.

### Alternative: Render / Railway

Create a **Web Service from this GitHub repo** with the **Docker** runtime, pick an
instance with at least 2 GB RAM, and set the same environment variables
(without `PORT`, the platform sets it). Health check path: `/health`.

---

## RAG: Ingesting Documents

Pre-index local documents into ChromaDB so the agent can retrieve them
during analysis:

```bash
# Index a single file
python ingest.py ~/reports/q3_report.pdf

# Index a whole folder (txt, md, csv, pdf)
python ingest.py ~/data/

# Preview without writing
python ingest.py ~/data/ --dry-run

# List what is stored
python ingest.py --list

# Clear the store
python ingest.py --clear
```

After ingestion, ask the agent:

```
You: Summarise the Q3 report findings
```

The agent will call `vector_search` to retrieve relevant chunks before answering.

---

## Running Tests

```bash
# Unit tests (no Ollama required)
pytest tests/test_tools.py tests/test_additions.py tests/test_cloud_and_api.py -v

# Integration eval (requires Ollama running)
python tests/eval_suite.py

# Eval with a specific model
python tests/eval_suite.py --model mistral:7b-instruct-q4_0

# Save eval results to JSON
python tests/eval_suite.py --output eval_results.json

# Run only specific eval cases
python tests/eval_suite.py --cases E01 E02 E05
```

The eval suite scores each of 10 fixed queries on:
- **Tool accuracy** (60%) — were the expected tools called?
- **Keyword coverage** (40%) — does the response contain expected terms?

---

## Metrics

The agent tracks latency and usage automatically. Access via:

```bash
# API
curl http://localhost:8000/metrics

# Direct file (also written to disk on every request)
cat data/metrics.json
```

---

## How MCP Works Here

Each tool runs as a **Python subprocess** communicating via **stdio JSON-RPC**:

1. `orchestrator.py` creates an `MCPDispatcher`
2. When a tool is needed, the dispatcher spawns the relevant `servers/*.py` subprocess (if not already running)
3. A JSON-RPC `tools/call` request is sent via stdin
4. The server executes the tool and writes the result to stdout
5. The dispatcher reads the response and injects it into the conversation

Servers are kept alive across multiple tool calls within a session to avoid subprocess startup overhead.

---

## Changing the Model

```bash
# In .env
OLLAMA_MODEL=mistral:7b-instruct-q4_0

# Or inline
OLLAMA_MODEL=phi3:mini python orchestrator.py
OLLAMA_MODEL=phi3:mini uvicorn api:app --port 8000
```

---

## Offline Operation

After initial setup, the agent runs **fully offline**:

| Component | Offline? |
|-----------|---------|
| LLM (Ollama) | ✅ Local inference |
| Embeddings (MiniLM) | ✅ Cached in `~/.cache/torch/` |
| ChromaDB | ✅ Local file store |
| web_scrape tool | ⚠️ Requires internet (by design) |
| All other tools | ✅ Local only |
