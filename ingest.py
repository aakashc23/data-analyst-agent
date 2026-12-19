"""
ingest.py

Index local documents (txt, md, csv, pdf) into the ChromaDB vector store so
the agent can retrieve them with the `vector_search` tool.

Usage:
    python ingest.py <file-or-folder> [--dry-run]
    python ingest.py --list
    python ingest.py --clear
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".pdf"}
_MAX_CSV_ROWS = 500


def discover_files(target: Path) -> list[Path]:
    """Return every supported file at *target* (a file or a folder, searched recursively)."""
    target = Path(target)
    if not target.exists():
        return []
    if target.is_file():
        return [target] if target.suffix.lower() in SUPPORTED_EXTENSIONS else []
    return sorted(
        p for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def extract_text(path: Path) -> str:
    """Extract plain text from a supported file."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".csv":
        import pandas as pd

        df = pd.read_csv(path, nrows=_MAX_CSV_ROWS)
        header = f"CSV file {path.name}: {len(df.columns)} columns ({', '.join(map(str, df.columns))})"
        return header + "\n" + df.to_csv(index=False)

    if suffix == ".pdf":
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            return "\n\n".join(page.extract_text() or "" for page in pdf.pages)

    raise ValueError(f"Unsupported file type: {suffix}")


def _memory():
    from memory.long_term import LongTermMemory

    return LongTermMemory()


def ingest(target: Path, dry_run: bool = False) -> int:
    files = discover_files(target)
    if not files:
        print(f"No supported files found at {target}")
        return 0

    lt = None if dry_run else _memory()
    total_chunks = 0
    for f in files:
        try:
            text = extract_text(f)
        except Exception as exc:  # keep going if one file is broken
            print(f"  ✗ {f} ({exc})")
            continue
        if not text.strip():
            print(f"  - {f} (empty, skipped)")
            continue
        if dry_run:
            print(f"  • {f} ({len(text):,} chars)")
            continue
        chunks = lt.store(
            text=text,
            session_id="ingest",
            role="document",
            metadata={"source": str(f)},
        )
        total_chunks += chunks
        print(f"  ✓ {f} → {chunks} chunks")

    if not dry_run:
        print(f"\nIndexed {len(files)} file(s), {total_chunks} chunk(s).")
    return total_chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index documents into the agent's vector store")
    parser.add_argument("target", nargs="?", help="File or folder to ingest")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be ingested")
    parser.add_argument("--list", action="store_true", help="Show how many chunks are stored")
    parser.add_argument("--clear", action="store_true", help="Delete the whole vector store collection")
    args = parser.parse_args(argv)

    if args.list:
        print(f"Chunks stored: {_memory().count()}")
        return 0

    if args.clear:
        import chromadb
        from config import cfg

        client = chromadb.PersistentClient(path=str(cfg.CHROMA_PERSIST_DIR))
        try:
            client.delete_collection(cfg.CHROMA_COLLECTION)
            print(f"Cleared collection '{cfg.CHROMA_COLLECTION}'.")
        except Exception as exc:
            print(f"Nothing to clear ({exc}).")
        return 0

    if not args.target:
        parser.print_help()
        return 1

    ingest(Path(args.target).expanduser(), dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
