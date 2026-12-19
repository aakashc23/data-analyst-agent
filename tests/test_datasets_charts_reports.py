"""
tests/test_datasets_charts_reports.py

Tests for dataset upload + instant profiling, chart capture from code_exec,
dataset-aware chat and Markdown report export. No LLM is needed.
"""
from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@pytest.fixture
def sales_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "order_id": [f"A{i:04d}" for i in range(n)],
        "date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
        "region": rng.choice(["North", "South", "East"], n),
        "units": rng.integers(1, 40, n),
    })
    df["revenue"] = df["units"] * 20.0
    df["empty_col"] = None
    df.loc[3, "units"] = 5000  # outlier
    return pd.concat([df, df.iloc[:2]], ignore_index=True)  # 2 duplicates


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    from config import cfg

    monkeypatch.setattr(cfg, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(cfg, "CHARTS_DIR", tmp_path / "charts")
    monkeypatch.setattr(cfg, "SESSION_MEMORY_DIR", tmp_path / "sessions")
    monkeypatch.setattr(cfg, "APP_ACCESS_KEY", "")
    for d in ("uploads", "charts", "sessions"):
        (tmp_path / d).mkdir()
    return tmp_path


# ── Profiler ──────────────────────────────────────────────────────────────────

class TestProfiler:
    def test_profile_contents(self, sales_df):
        from utils.profiler import profile_dataframe

        p = profile_dataframe(sales_df)
        assert p["rows"] == 122 and p["columns"] == 6
        assert p["duplicate_rows"] == 2
        kinds = {c["name"]: c["kind"] for c in p["column_profiles"]}
        assert kinds == {
            "order_id": "categorical", "date": "datetime", "region": "categorical",
            "units": "numeric", "revenue": "numeric", "empty_col": "categorical",
        }
        units = next(c for c in p["column_profiles"] if c["name"] == "units")
        assert units["max"] == 5000
        assert p["correlations"][0]["a"] in {"units", "revenue"}
        text = " ".join(p["warnings"])
        assert "duplicate" in text
        assert "empty_col" in text
        assert "outlier" in text
        assert "order_id" in text  # looks like an ID
        assert p["suggested_questions"]
        json.dumps(p)  # must be JSON-safe

    def test_preview_blanks_missing_values(self, sales_df):
        from utils.profiler import profile_dataframe

        preview = profile_dataframe(sales_df)["preview"]
        assert len(preview) == 5
        assert preview[0]["empty_col"] == ""

    @pytest.mark.parametrize("suffix", [".csv", ".tsv", ".xlsx", ".json", ".parquet"])
    def test_load_every_format(self, tmp_path, sales_df, suffix):
        from utils.profiler import load_dataset

        df = sales_df.drop(columns=["empty_col"])
        path = tmp_path / f"data{suffix}"
        if suffix == ".csv":
            df.to_csv(path, index=False)
        elif suffix == ".tsv":
            df.to_csv(path, sep="\t", index=False)
        elif suffix == ".xlsx":
            df.to_excel(path, index=False)
        elif suffix == ".json":
            df.to_json(path, orient="records")
        else:
            df.to_parquet(path)
        loaded = load_dataset(path)
        assert loaded.shape == df.shape

    def test_semicolon_csv_is_sniffed(self, tmp_path):
        from utils.profiler import load_dataset

        path = tmp_path / "eu.csv"
        path.write_text("a;b\n1;2\n3;4\n")
        assert list(load_dataset(path).columns) == ["a", "b"]

    def test_llm_context_has_schema_and_loader(self, tmp_path, sales_df):
        from utils.profiler import llm_context, profile_dataframe

        ctx = llm_context(tmp_path / "s.csv", profile_dataframe(sales_df), "s.csv")
        assert "122 rows" in ctx
        assert "revenue (numeric)" in ctx
        assert "pd.read_csv(" in ctx


# ── Chart capture in code_exec ────────────────────────────────────────────────

class TestChartCapture:
    def test_saved_and_unsaved_figures_are_captured(self, isolated_dirs):
        from servers.code_server import call_tool

        code = (
            "import matplotlib.pyplot as plt\n"
            "plt.plot([1, 2, 3]); plt.title('saved'); plt.savefig('/tmp/daa_test_saved.png')\n"
            "plt.figure(); plt.bar(['a', 'b'], [3, 4]); plt.title('not saved')\n"
            "print('done')\n"
        )
        result = json.loads(run(call_tool("code_exec", {"code": code}))[0].text)
        assert result["exit_code"] == 0, result["stderr"]
        assert "done" in result["stdout"]
        charts = result["charts"]
        assert len(charts) == 2  # one saved, one auto-exported, no duplicates
        for name in charts:
            assert (isolated_dirs / "charts" / name).stat().st_size > 0

    def test_no_charts_key_without_plots(self, isolated_dirs):
        from servers.code_server import call_tool

        result = json.loads(run(call_tool("code_exec", {"code": "print(1 + 1)"}))[0].text)
        assert result["stdout"].strip() == "2"
        assert "charts" not in result

    def test_charts_in_tool_result_helper(self):
        from orchestrator import _charts_in

        assert _charts_in(json.dumps({"charts": ["a.png", 3]})) == ["a.png"]
        assert _charts_in("not json") == []
        assert _charts_in(json.dumps([1, 2])) == []


# ── Reports ───────────────────────────────────────────────────────────────────

class TestReport:
    def test_render_markdown(self, isolated_dirs):
        from utils import report

        report.append_entry("s1", "Average revenue by region?", "North leads.", ["c1.png"], "sales.csv")
        report.append_entry("s1", "Any outliers?", "One in units.")
        md = report.render_markdown("s1", base_url="http://host/")
        assert "# Data Analysis Report" in md
        assert "## 1. Average revenue by region?" in md
        assert "## 2. Any outliers?" in md
        assert "![Chart](http://host/charts/c1.png)" in md
        assert "`sales.csv`" in md

    def test_rejects_path_traversal(self):
        from utils import report

        assert not report.is_valid_session_id("../etc/passwd")
        with pytest.raises(ValueError):
            report.load_entries("../x")


# ── API: upload, dataset chat, charts, report ─────────────────────────────────

@pytest.fixture
def client(isolated_dirs, monkeypatch):
    from fastapi.testclient import TestClient

    import api

    seen: dict = {}

    async def fake_run_query(self, query, context=None):
        seen["context"] = context
        chart = isolated_dirs / "charts" / "abc123.png"
        chart.write_bytes(b"\x89PNG fake")
        self.last_charts = ["abc123.png"]
        return f"answer to: {query}"

    monkeypatch.setattr(api.DataAnalystAgent, "run_query", fake_run_query)
    # The /charts mount was created at import; point it at the test folder.
    for route in api.app.routes:
        if getattr(route, "name", "") == "charts":
            monkeypatch.setattr(route.app, "directory", str(isolated_dirs / "charts"))
            monkeypatch.setattr(route.app, "all_directories", [str(isolated_dirs / "charts")])
    with TestClient(api.app) as c:
        c.seen = seen
        yield c


class TestDatasetAPI:
    def _upload(self, client, df, name="sales.csv"):
        buf = io.BytesIO(df.to_csv(index=False).encode())
        return client.post("/datasets", files={"file": (name, buf, "text/csv")})

    def test_upload_and_fetch_profile(self, client, sales_df):
        r = self._upload(client, sales_df)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["name"] == "sales.csv"
        assert body["profile"]["rows"] == 122
        again = client.get(f"/datasets/{body['dataset_id']}")
        assert again.json()["profile"]["columns"] == 6

    def test_rejects_unsupported_and_empty(self, client):
        r = client.post("/datasets", files={"file": ("x.exe", io.BytesIO(b"MZ"), "application/octet-stream")})
        assert r.status_code == 415
        r = client.post("/datasets", files={"file": ("x.csv", io.BytesIO(b""), "text/csv")})
        assert r.status_code == 400

    def test_rejects_too_large(self, client, monkeypatch):
        from config import cfg

        monkeypatch.setattr(cfg, "MAX_UPLOAD_MB", 0)
        r = client.post("/datasets", files={"file": ("x.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
        assert r.status_code == 413

    def test_unreadable_table_is_422(self, client):
        r = client.post("/datasets", files={"file": ("x.parquet", io.BytesIO(b"not parquet"), "application/octet-stream")})
        assert r.status_code == 422

    def test_filename_is_sanitised(self, client, sales_df):
        body = self._upload(client, sales_df, name="../../evil name!.csv").json()
        assert body["name"] == "evil_name.csv"

    def test_chat_with_dataset_gets_context_and_charts(self, client, sales_df):
        ds = self._upload(client, sales_df).json()["dataset_id"]
        r = client.post("/chat", json={"query": "Revenue by region?", "dataset_id": ds})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["charts"] == ["/charts/abc123.png"]
        assert "sales.csv" in client.seen["context"]
        assert "revenue (numeric)" in client.seen["context"]
        assert client.get(body["charts"][0]).status_code == 200

        rep = client.get(f"/sessions/{body['session_id']}/report")
        assert rep.status_code == 200
        assert "attachment" in rep.headers["content-disposition"]
        assert "## 1. Revenue by region?" in rep.text
        assert "/charts/abc123.png" in rep.text

    def test_unknown_or_invalid_dataset(self, client):
        assert client.post("/chat", json={"query": "x", "dataset_id": "0123456789ab"}).status_code == 404
        assert client.post("/chat", json={"query": "x", "dataset_id": "../../etc"}).status_code == 422

    def test_invalid_session_ids_rejected(self, client):
        assert client.post("/chat", json={"query": "x", "session_id": "../../x"}).status_code == 422
        assert client.get("/sessions/bad.id/report").status_code == 400

    def test_new_routes_need_access_key(self, client, monkeypatch, sales_df):
        from config import cfg

        monkeypatch.setattr(cfg, "APP_ACCESS_KEY", "k")
        assert self._upload(client, sales_df).status_code == 401
        assert client.get("/sessions/abc/report").status_code == 401
        assert client.get("/datasets/0123456789ab").status_code == 401


# ── Sample dataset, history, static assets ────────────────────────────────────

class TestSampleHistoryStatic:
    def test_sample_dataset(self, client):
        r = client.post("/datasets/sample")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["name"] == "retail_sales.csv"
        p = body["profile"]
        assert p["rows"] == 603 and p["columns"] == 12
        assert any("duplicate" in w for w in p["warnings"])
        assert p["suggested_questions"][0].startswith("Compare the total revenue")
        # The sample can be analysed like any upload
        chat = client.post("/chat", json={"query": "Revenue by region?", "dataset_id": body["dataset_id"]})
        assert chat.status_code == 200
        assert "retail_sales.csv" in client.seen["context"]

    def test_history_round_trip(self, client):
        first = client.post("/chat", json={"query": "First question"}).json()
        sid = first["session_id"]
        client.post("/chat", json={"query": "Second question", "session_id": sid})
        hist = client.get(f"/sessions/{sid}/history")
        assert hist.status_code == 200
        entries = hist.json()
        assert [e["question"] for e in entries] == ["First question", "Second question"]
        assert entries[0]["answer"] == "answer to: First question"
        assert entries[0]["charts"] == ["/charts/abc123.png"]

    def test_history_unknown_and_invalid(self, client):
        assert client.get("/sessions/doesnotexist/history").json() == []
        assert client.get("/sessions/bad.id/history").status_code == 400

    def test_history_and_sample_need_key(self, client, monkeypatch):
        from config import cfg

        monkeypatch.setattr(cfg, "APP_ACCESS_KEY", "k")
        assert client.post("/datasets/sample").status_code == 401
        assert client.get("/sessions/abc/history").status_code == 401

    def test_static_assets_served(self, client):
        page = client.get("/").text
        for asset in ("/static/styles.css", "/static/app.js", "/static/markdown.js"):
            assert asset in page
            r = client.get(asset)
            assert r.status_code == 200 and len(r.content) > 1000


class TestSuggestedQuestions:
    def test_prefers_business_metric(self):
        from utils.profiler import _suggested_questions

        cols = [
            {"name": "region", "kind": "categorical", "unique": 4},
            {"name": "units", "kind": "numeric", "unique": 20},
            {"name": "revenue", "kind": "numeric", "unique": 90},
            {"name": "rating", "kind": "numeric", "unique": 30},
            {"name": "returned", "kind": "boolean", "unique": 2},
        ]
        qs = _suggested_questions(cols, [])
        assert qs[0] == "Compare the total revenue across region and plot it as a bar chart."
        assert any("returned = True" in q for q in qs)
