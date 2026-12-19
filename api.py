"""
api.py

FastAPI REST API for the Local Data Analyst Agent.
Exposes the agent over HTTP so it can be used as a service,
not just an interactive CLI.

Endpoints:
  GET  /                — browser chat UI
  POST /chat            — single-turn query, returns agent response (+ charts)
  POST /datasets        — upload a CSV/Excel/JSON/Parquet file, returns an instant profile
  POST /datasets/sample — load the bundled demo dataset (no upload needed)
  GET  /datasets/{id}   — profile of an uploaded dataset
  GET  /sessions/{id}/history — questions, answers and charts of a session (JSON)
  GET  /sessions/{id}/report  — Markdown report of a session
  GET  /charts/{file}   — chart images created by the agent
  GET  /health          — liveness + LLM status
  GET  /memory/search   — semantic search over long-term ChromaDB memory
  GET  /metrics         — latency and usage statistics
  DELETE /memory        — clear all long-term memory (dev/test utility)

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any

import json
import re
import secrets
import shutil
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import cfg
from llm import get_llm_client
from llm.openai_client import LLMError
from mcp_client.dispatcher import MCPDispatcher
from memory.long_term import LongTermMemory
from memory.short_term import ShortTermMemory
from orchestrator import DataAnalystAgent, SYSTEM_PROMPT
from utils.logger import get_logger
from utils.metrics import metrics_store
from utils import profiler, report

log = get_logger(__name__)

# ── Shared agent instance (created once at startup) ───────────────────────────

_agent: DataAnalystAgent | None = None
# The agent holds one conversation at a time, so requests take turns.
_agent_lock = asyncio.Lock()
_STATIC_DIR = Path(__file__).parent / "static"
_SAMPLE_DATASET = Path(__file__).parent / "sample_data" / "retail_sales.csv"


def require_access_key(x_access_key: str | None = Header(default=None)) -> None:
    """Reject the request unless it carries APP_ACCESS_KEY (when one is configured)."""
    expected = cfg.APP_ACCESS_KEY
    if not expected:
        return
    if not x_access_key or not secrets.compare_digest(x_access_key, expected):
        raise HTTPException(status_code=401, detail="Missing or wrong access key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start up the shared agent; shut it down on exit."""
    global _agent
    log.info("API startup: initialising agent…")
    _agent = DataAnalystAgent()
    yield
    log.info("API shutdown: cleaning up agent…")
    if _agent:
        await _agent.shutdown()


app = FastAPI(
    title="Data Analyst Agent API",
    description=(
        "REST interface for the data analyst agent, powered by a local (Ollama) "
        "or hosted (OpenAI-compatible) LLM, MCP tool calling, and ChromaDB RAG memory."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

cfg.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
# Chart names are random UUIDs, so they are served without the access key
# (this lets <img> tags load them directly).
app.mount("/charts", StaticFiles(directory=str(cfg.CHARTS_DIR)), name="charts")
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ── Request / Response schemas ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000, description="User query")
    session_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="Optional session ID to continue an existing conversation",
    )
    dataset_id: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{12}$",
        description="Optional uploaded dataset to analyse (from POST /datasets)",
    )


class ChatResponse(BaseModel):
    response: str
    session_id: str
    duration_seconds: float
    tool_calls_made: int
    charts: list[str] = Field(default_factory=list, description="URLs of charts created for this answer")


class DatasetResponse(BaseModel):
    dataset_id: str
    name: str
    profile: dict[str, Any]


class HistoryEntry(BaseModel):
    time: str
    question: str
    answer: str
    charts: list[str]
    dataset: str | None = None


# ── Uploaded datasets ─────────────────────────────────────────────────────────
# Each upload lives in data/uploads/<dataset_id>/ with the file and meta.json.

_DATASET_ID_RE = re.compile(r"^[a-f0-9]{12}$")


def _safe_filename(name: str) -> str:
    base = Path(name or "dataset").name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._") or "dataset"
    return stem[:80] + Path(base).suffix.lower()


def _dataset_dir(dataset_id: str) -> Path:
    if not _DATASET_ID_RE.match(dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset id")
    return cfg.UPLOADS_DIR / dataset_id


def _load_dataset_meta(dataset_id: str) -> dict[str, Any]:
    meta_path = _dataset_dir(dataset_id) / "meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    return json.loads(meta_path.read_text(encoding="utf-8"))


class HealthResponse(BaseModel):
    status: str
    provider: str
    llm_reachable: bool
    model: str
    memory_chunks: int
    access_key_required: bool
    detail: str | None = None


class MemoryResult(BaseModel):
    text: str
    metadata: dict[str, Any]


class MetricsResponse(BaseModel):
    total_requests: int
    total_tool_calls: int
    avg_latency_seconds: float
    p95_latency_seconds: float
    errors: int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Browser chat UI."""
    return FileResponse(_STATIC_DIR / "index.html")


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_access_key)])
async def chat(req: ChatRequest) -> ChatResponse:
    """
    Run a single query through the full agent loop:
    intent classification → tool calls → LLM synthesis → memory persistence.
    """
    if _agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialised")

    context = None
    dataset_name = None
    if req.dataset_id:
        meta = _load_dataset_meta(req.dataset_id)
        dataset_name = meta["name"]
        context = profiler.llm_context(Path(meta["path"]), meta["profile"], meta["name"])

    async with _agent_lock:
        # Continue the given session, or start a new one so that different
        # callers never share a conversation.
        _agent.st_memory = ShortTermMemory(session_id=req.session_id)
        if len(_agent.st_memory) == 0:
            _agent.st_memory.add("system", SYSTEM_PROMPT)

        t0 = time.perf_counter()
        tool_calls_before = metrics_store.total_tool_calls

        try:
            response = await _agent.run_query(req.query, context=context)
        except LLMError as exc:
            metrics_store.record_error()
            log.error(f"LLM error: {exc.status} {exc}")
            raise HTTPException(
                status_code=502,
                detail=f"The language model returned an error (HTTP {exc.status}): {exc}",
            )
        except Exception as exc:
            metrics_store.record_error()
            log.error(f"Chat endpoint error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"The agent failed to answer ({type(exc).__name__}: {str(exc)[:300]})",
            )

        duration = round(time.perf_counter() - t0, 3)
        tool_calls_made = metrics_store.total_tool_calls - tool_calls_before
        metrics_store.record_request(latency=duration)
        session_id = _agent.st_memory.session_id
        charts = list(getattr(_agent, "last_charts", []) or [])

        try:
            report.append_entry(session_id, req.query, response, charts, dataset_name)
        except Exception as exc:  # the report log is a convenience; never fail the answer
            log.warning(f"Could not update session report: {exc}")

        return ChatResponse(
            response=response,
            session_id=session_id,
            duration_seconds=duration,
            tool_calls_made=tool_calls_made,
            charts=[f"/charts/{c}" for c in charts],
        )


@app.post("/datasets", response_model=DatasetResponse, dependencies=[Depends(require_access_key)])
async def upload_dataset(file: UploadFile = File(...)) -> DatasetResponse:
    """
    Upload a dataset (CSV, TSV, Excel, JSON or Parquet). Returns an instant
    profile computed without the LLM: column types, statistics, missing
    values, correlations, data-quality warnings and suggested questions.
    """
    name = _safe_filename(file.filename or "")
    suffix = Path(name).suffix
    if suffix not in profiler.SUPPORTED_DATASET_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix or '?'}'. "
                   f"Use one of: {', '.join(sorted(profiler.SUPPORTED_DATASET_EXTENSIONS))}",
        )

    dataset_id = uuid.uuid4().hex[:12]
    folder = _dataset_dir(dataset_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = (folder / name).resolve()

    limit = cfg.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(status_code=413, detail=f"File is larger than {cfg.MAX_UPLOAD_MB} MB")
                out.write(chunk)
        if written == 0:
            raise HTTPException(status_code=400, detail="The file is empty")
        try:
            profile = await asyncio.to_thread(profiler.profile_file, path)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not read this file as a table: {exc}")
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise

    return _register_dataset(dataset_id, name, path, profile)


def _register_dataset(dataset_id: str, name: str, path: Path, profile: dict[str, Any]) -> DatasetResponse:
    meta = {"dataset_id": dataset_id, "name": name, "path": str(path), "profile": profile}
    (_dataset_dir(dataset_id) / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    log.info(f"Dataset ready: {name} ({profile['rows']}×{profile['columns']}) → {dataset_id}")
    return DatasetResponse(dataset_id=dataset_id, name=name, profile=profile)


@app.post("/datasets/sample", response_model=DatasetResponse, dependencies=[Depends(require_access_key)])
async def load_sample_dataset() -> DatasetResponse:
    """Load the bundled demo dataset (600 retail orders) so the app can be tried without a file."""
    if not _SAMPLE_DATASET.exists():
        raise HTTPException(status_code=404, detail="The sample dataset is not installed")
    dataset_id = uuid.uuid4().hex[:12]
    folder = _dataset_dir(dataset_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = (folder / _SAMPLE_DATASET.name).resolve()
    shutil.copyfile(_SAMPLE_DATASET, path)
    profile = await asyncio.to_thread(profiler.profile_file, path)
    return _register_dataset(dataset_id, _SAMPLE_DATASET.name, path, profile)


@app.get("/datasets/{dataset_id}", response_model=DatasetResponse, dependencies=[Depends(require_access_key)])
async def get_dataset(dataset_id: str) -> DatasetResponse:
    """Profile of a previously uploaded dataset."""
    meta = _load_dataset_meta(dataset_id)
    return DatasetResponse(dataset_id=dataset_id, name=meta["name"], profile=meta["profile"])


@app.get(
    "/sessions/{session_id}/history",
    response_model=list[HistoryEntry],
    dependencies=[Depends(require_access_key)],
)
async def session_history(session_id: str) -> list[HistoryEntry]:
    """Every question, answer and chart in a session, so the UI can restore it after a reload."""
    if not report.is_valid_session_id(session_id):
        raise HTTPException(status_code=400, detail="Invalid session id")
    return [
        HistoryEntry(
            time=e.get("time", ""),
            question=e.get("question", ""),
            answer=e.get("answer", ""),
            charts=[f"/charts/{c}" for c in e.get("charts", [])],
            dataset=e.get("dataset"),
        )
        for e in report.load_entries(session_id)
    ]


@app.get(
    "/sessions/{session_id}/report",
    response_class=PlainTextResponse,
    dependencies=[Depends(require_access_key)],
)
async def session_report(session_id: str, request: Request) -> PlainTextResponse:
    """Markdown report of every question, answer and chart in a session."""
    if not report.is_valid_session_id(session_id):
        raise HTTPException(status_code=400, detail="Invalid session id")
    markdown = report.render_markdown(session_id, base_url=str(request.base_url))
    return PlainTextResponse(
        markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="analysis-report-{session_id}.md"'},
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + readiness check — verifies the LLM is reachable."""
    llm = get_llm_client()
    llm_ok = await llm.health_check()
    lt = LongTermMemory()
    try:
        chunk_count = lt.count()
    except Exception:
        chunk_count = -1

    return HealthResponse(
        status="ok" if llm_ok else "degraded",
        provider=cfg.LLM_PROVIDER,
        llm_reachable=llm_ok,
        model=getattr(llm, "model", None) or cfg.active_model,
        memory_chunks=chunk_count,
        access_key_required=bool(cfg.APP_ACCESS_KEY),
        detail=(getattr(llm, "notice", None) if llm_ok
                else (getattr(llm, "last_error", None) or "The language model is not reachable.")),
    )


@app.get("/memory/search", response_model=list[MemoryResult], dependencies=[Depends(require_access_key)])
async def memory_search(
    q: str = Query(..., description="Natural language search query"),
    top_k: int = Query(default=5, ge=1, le=20),
) -> list[MemoryResult]:
    """Semantic search over long-term ChromaDB memory."""
    lt = LongTermMemory()
    results = lt.search(query=q, top_k=top_k)
    return [MemoryResult(text=r["text"], metadata=r["metadata"]) for r in results]


@app.delete("/memory", dependencies=[Depends(require_access_key)])
async def clear_memory() -> dict[str, str]:
    """
    Delete all long-term memory chunks from ChromaDB.
    Intended for development / testing — use with care in production.
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(cfg.CHROMA_PERSIST_DIR))
    try:
        client.delete_collection(cfg.CHROMA_COLLECTION)
        return {"status": "cleared", "collection": cfg.CHROMA_COLLECTION}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    """Latency and usage statistics accumulated since last server start."""
    return MetricsResponse(
        total_requests=metrics_store.total_requests,
        total_tool_calls=metrics_store.total_tool_calls,
        avg_latency_seconds=metrics_store.avg_latency,
        p95_latency_seconds=metrics_store.p95_latency,
        errors=metrics_store.errors,
    )
