"""
utils/profiler.py

Instant, LLM-free dataset profiling.

Given a tabular file (CSV, Excel, JSON, Parquet) it returns a JSON-safe
summary: shape, per-column types and statistics, missing values, the
strongest correlations, data-quality warnings and suggested questions.
The profile is shown to the user right after upload and a compact version
is given to the LLM so it knows the schema before writing any code.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_DATASET_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"}

_MAX_TOP_VALUES = 5
_MAX_CORRELATIONS = 5
_HIGH_MISSING_PCT = 30.0
_STRONG_CORRELATION = 0.7


def load_dataset(path: Path) -> pd.DataFrame:
    """Read a supported tabular file into a DataFrame."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, sep=None, engine="python")  # sniff , ; | separators
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset type '{suffix}'. Use one of: {sorted(SUPPORTED_DATASET_EXTENSIONS)}")


def pandas_read_snippet(path: Path) -> str:
    """The pandas call the LLM should use to load this file."""
    suffix = Path(path).suffix.lower()
    p = repr(str(path))
    return {
        ".csv": f"pd.read_csv({p}, sep=None, engine='python')",
        ".tsv": f"pd.read_csv({p}, sep='\\t')",
        ".xlsx": f"pd.read_excel({p})",
        ".xls": f"pd.read_excel({p})",
        ".json": f"pd.read_json({p})",
        ".parquet": f"pd.read_parquet({p})",
    }[suffix]


def _num(value: Any) -> float | None:
    """Convert numpy/pandas scalars to a JSON-safe rounded float (NaN → None)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, 4)


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    # Text that parses as dates (e.g. "2024-01-31") is reported as datetime
    sample = series.dropna().astype(str).head(50)
    if len(sample) >= 3:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.9 and sample.str.contains(r"[-/:]").mean() >= 0.9:
            return "datetime"
    return "categorical"


def _column_profile(name: str, series: pd.Series, n_rows: int) -> dict[str, Any]:
    missing = int(series.isna().sum())
    kind = _kind(series)
    col: dict[str, Any] = {
        "name": str(name),
        "dtype": str(series.dtype),
        "kind": kind,
        "missing": missing,
        "missing_pct": round(100 * missing / n_rows, 2) if n_rows else 0.0,
        "unique": int(series.nunique(dropna=True)),
    }
    non_null = series.dropna()
    if kind == "numeric" and len(non_null):
        col.update(
            mean=_num(non_null.mean()),
            std=_num(non_null.std()),
            min=_num(non_null.min()),
            median=_num(non_null.median()),
            max=_num(non_null.max()),
        )
    elif kind == "datetime" and len(non_null):
        dates = pd.to_datetime(non_null, errors="coerce", format="mixed").dropna()
        if len(dates):
            col.update(min=str(dates.min().date()), max=str(dates.max().date()))
    else:
        top = non_null.astype(str).value_counts().head(_MAX_TOP_VALUES)
        col["top_values"] = [{"value": v, "count": int(c)} for v, c in top.items()]
    return col


def _top_correlations(df: pd.DataFrame) -> list[dict[str, Any]]:
    numeric = df.select_dtypes(include="number")
    numeric = numeric.loc[:, numeric.nunique() > 1]
    if numeric.shape[1] < 2:
        return []
    corr = numeric.corr()
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = _num(corr.loc[a, b])
            if r is not None:
                pairs.append({"a": str(a), "b": str(b), "r": r})
    pairs.sort(key=lambda p: abs(p["r"]), reverse=True)
    return pairs[:_MAX_CORRELATIONS]


def _warnings(df: pd.DataFrame, columns: list[dict], correlations: list[dict]) -> list[str]:
    out: list[str] = []
    n = len(df)
    dupes = int(df.duplicated().sum())
    if dupes:
        out.append(f"{dupes} duplicate row(s) ({round(100 * dupes / n, 1)}%).")
    for c in columns:
        if c["missing_pct"] >= _HIGH_MISSING_PCT:
            out.append(f"Column '{c['name']}' is {c['missing_pct']}% empty.")
        if c["unique"] <= 1 and n > 1:
            out.append(f"Column '{c['name']}' has a single value and carries no information.")
        if c["kind"] == "categorical" and n >= 20 and c["unique"] >= 0.95 * n:
            out.append(f"Column '{c['name']}' is unique on (almost) every row; it looks like an ID.")
        if c["kind"] == "numeric" and c.get("std"):
            series = df[c["name"]].dropna()
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outliers = int(((series < q1 - 3 * iqr) | (series > q3 + 3 * iqr)).sum())
                if outliers:
                    out.append(f"Column '{c['name']}' has {outliers} extreme outlier(s).")
    for p in correlations:
        if abs(p["r"]) >= 0.98:
            out.append(f"'{p['a']}' and '{p['b']}' are almost identical (r={p['r']}).")
    return out


# Column names that usually hold the outcome a business cares about,
# in priority order.
_METRIC_HINTS = (
    "revenue", "sales", "profit", "amount", "total", "income", "salary",
    "price", "cost", "spend", "value", "score", "quantity", "units", "count",
)


def _pick_metric(numeric: list[str]) -> str:
    lowered = {n: n.lower() for n in numeric}
    for hint in _METRIC_HINTS:
        for name, low in lowered.items():
            if hint in low:
                return name
    return numeric[-1]  # the last numeric column is often the outcome


def _suggested_questions(columns: list[dict], correlations: list[dict]) -> list[str]:
    numeric = [c["name"] for c in columns if c["kind"] == "numeric" and c["unique"] > 1]
    groups = [c["name"] for c in columns if c["kind"] == "categorical" and 1 < c["unique"] <= 30]
    flags = [c["name"] for c in columns if c["kind"] == "boolean" and c["unique"] == 2]
    dates = [c["name"] for c in columns if c["kind"] == "datetime"]
    metric = _pick_metric(numeric) if numeric else None

    qs: list[str] = []
    if metric and groups:
        qs.append(f"Compare the total {metric} across {groups[0]} and plot it as a bar chart.")
    if metric and dates:
        qs.append(f"Show how {metric} changes month by month over {dates[0]} as a line chart.")
    if flags and groups:
        qs.append(f"What share of rows have {flags[0]} = True, and how does it differ by {groups[-1]}?")
    strong = [p for p in correlations if abs(p["r"]) >= _STRONG_CORRELATION]
    if strong:
        qs.append(f"Plot {strong[0]['a']} against {strong[0]['b']} and explain their relationship.")
    if metric:
        qs.append(f"Plot the distribution of {metric} and point out any outliers.")
    if len(groups) >= 2:
        qs.append(f"Which {groups[-1]} values are most common?")
    qs.append("Summarise the three most important insights in this dataset.")
    return qs[:4]


def _preview(df: pd.DataFrame, rows: int = 5) -> list[dict[str, str]]:
    """First rows as strings: missing values become '' and floats are rounded."""
    out: list[dict[str, str]] = []
    for record in df.head(rows).to_dict(orient="records"):
        row: dict[str, str] = {}
        for key, value in record.items():
            if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NaT:
                row[str(key)] = ""
            elif isinstance(value, float):
                row[str(key)] = f"{value:.4g}" if abs(value) >= 1e6 else str(round(value, 4))
            else:
                row[str(key)] = str(value)
        out.append(row)
    return out


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    n_rows, n_cols = df.shape
    columns = [_column_profile(name, df[name], n_rows) for name in df.columns]
    correlations = _top_correlations(df)
    return {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()) if n_rows else 0,
        "column_profiles": columns,
        "correlations": correlations,
        "warnings": _warnings(df, columns, correlations),
        "suggested_questions": _suggested_questions(columns, correlations),
        "preview": _preview(df),
    }


def profile_file(path: Path) -> dict[str, Any]:
    return profile_dataframe(load_dataset(path))


def llm_context(path: Path, profile: dict[str, Any], name: str) -> str:
    """Compact schema description that is given to the LLM with each question."""
    cols = ", ".join(f"{c['name']} ({c['kind']})" for c in profile["column_profiles"][:40])
    if len(profile["column_profiles"]) > 40:
        cols += ", …"
    return (
        f"The user uploaded the dataset '{name}' "
        f"({profile['rows']} rows × {profile['columns']} columns).\n"
        f"Columns: {cols}\n"
        f"Load it inside code_exec with: df = {pandas_read_snippet(path)}\n"
        "Answer using code_exec on this file. Charts you save with plt.savefig "
        "are shown to the user automatically."
    )
