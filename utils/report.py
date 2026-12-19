"""
utils/report.py

Per-session analysis log and Markdown report export.

Every answered question is appended to data/sessions/report_<session>.json
(question, answer, charts, dataset, time). Unlike short-term memory, this log
is never trimmed, so the exported report covers the whole conversation.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import cfg

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def is_valid_session_id(session_id: str) -> bool:
    return bool(SESSION_ID_RE.match(session_id or ""))


def _log_path(session_id: str) -> Path:
    if not is_valid_session_id(session_id):
        raise ValueError("Invalid session id")
    return cfg.SESSION_MEMORY_DIR / f"report_{session_id}.json"


def load_entries(session_id: str) -> list[dict[str, Any]]:
    path = _log_path(session_id)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def append_entry(
    session_id: str,
    question: str,
    answer: str,
    charts: list[str] | None = None,
    dataset: str | None = None,
) -> None:
    entries = load_entries(session_id)
    entries.append(
        {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": question,
            "answer": answer,
            "charts": charts or [],
            "dataset": dataset,
        }
    )
    path = _log_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def render_markdown(session_id: str, base_url: str = "") -> str:
    """Render the session log as a Markdown report. Chart links use *base_url*."""
    entries = load_entries(session_id)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Data Analysis Report",
        "",
        f"*Session `{session_id}` · generated {now} · model `{cfg.active_model}`*",
        "",
    ]
    datasets = sorted({e["dataset"] for e in entries if e.get("dataset")})
    if datasets:
        lines += ["**Datasets:** " + ", ".join(f"`{d}`" for d in datasets), ""]
    if not entries:
        lines.append("_No questions have been answered in this session yet._")
        return "\n".join(lines) + "\n"

    for i, e in enumerate(entries, 1):
        lines += [f"## {i}. {e['question'].strip().splitlines()[0][:120]}", ""]
        if "\n" in e["question"].strip() or len(e["question"]) > 120:
            lines += ["> " + e["question"].strip().replace("\n", "\n> "), ""]
        lines += [e["answer"].strip() or "_(no answer)_", ""]
        for c in e.get("charts", []):
            lines += [f"![Chart]({base_url.rstrip('/')}/charts/{c})", ""]
    return "\n".join(lines)
