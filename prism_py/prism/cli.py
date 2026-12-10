"""Command line interface for Kaio Prism v2.

Examples:
    python -m prism ingest notes.md --title "Cardiology notes"
    python -m prism query "What is the function of the left ventricle?"
    python -m prism documents
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .config import Config
from .service import RagService


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prism", description="Kaio Prism v2 CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest a PDF, Markdown, or text file")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--title", default=None)
    ingest.add_argument("--module-id", default=None)
    ingest.add_argument("--rag-module-id", default=None)
    ingest.add_argument("--semester-id", default=None)
    ingest.add_argument("--document-id", default=None)

    query = subparsers.add_parser("query", help="Ask a question against the corpus")
    query.add_argument("question")
    query.add_argument("--module-id", default=None)
    query.add_argument("--rag-module-id", default=None)
    query.add_argument("--document-id", default=None)
    query.add_argument("--limit", type=int, default=None)

    subparsers.add_parser("documents", help="List ingested documents")
    return parser


async def _run(args: argparse.Namespace) -> int:
    service = RagService.from_config(Config.from_env())
    if args.command == "ingest":
        path: Path = args.path
        if not path.exists():
            print(json.dumps({"error": f"file not found: {path}"}), file=sys.stderr)
            return 2
        document = await service.ingest_bytes(
            path.name,
            path.read_bytes(),
            title=args.title,
            module_id=args.module_id,
            rag_module_id=args.rag_module_id,
            semester_id=args.semester_id,
            document_id=args.document_id,
        )
        print(json.dumps(document.public_dict(), indent=2, ensure_ascii=False))
        return 0
    if args.command == "query":
        response = await service.search(
            args.question,
            module_id=args.module_id,
            rag_module_id=args.rag_module_id,
            document_id=args.document_id,
            limit=args.limit,
        )
        print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))
        return 0
    if args.command == "documents":
        documents = await service.list_documents()
        print(
            json.dumps(
                [document.public_dict() for document in documents],
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    return 2


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m prism`` and the console script."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:  # pragma: no cover
        return 130


__all__ = ["main"]
