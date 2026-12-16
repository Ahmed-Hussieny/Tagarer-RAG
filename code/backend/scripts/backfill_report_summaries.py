"""Build full-document summaries for the shared report catalog.

Use a persistent manifest so interrupted corpus backfills can resume safely:
  python scripts/backfill_report_summaries.py --manifest /path/to/progress.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import async_session  # noqa: E402
from app.core.rag import _summarize_chunk_batches  # noqa: E402
from app.core.retrieval import get_document_chunks  # noqa: E402
from app.core.tasks import _update_document  # noqa: E402

logger = logging.getLogger("report-summary-backfill")


async def _shared_documents() -> list[dict[str, str]]:
    async with async_session() as session:
        rows = (
            await session.execute(
                text(
                    "SELECT id, original_filename FROM documents "
                    "WHERE is_shared IS TRUE AND status = 'indexed' ORDER BY id"
                )
            )
        ).all()
    return [{"id": row.id, "name": row.original_filename} for row in rows]


async def _backfill(manifest_path: Path, limit: int = 0, offset: int = 0) -> int:
    documents = await _shared_documents()
    if limit:
        documents = documents[offset : offset + limit]
    elif offset:
        documents = documents[offset:]

    completed: set[str] = set()
    if manifest_path.exists():
        try:
            completed = set(json.loads(manifest_path.read_text()).get("completed_ids", []))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read manifest {manifest_path}: {exc}") from exc

    pending = [doc for doc in documents if doc["id"] not in completed]
    total = len(documents)
    print(f"Preparing full summaries for {len(pending)} of {total} selected shared reports.")

    for index, doc in enumerate(pending, start=1):
        try:
            chunks = await get_document_chunks(doc["id"], user_id=None)
            summary = await _summarize_chunk_batches(chunks, model=None)
            if not summary:
                logger.error("No summary returned for %s (%s)", doc["id"], doc["name"])
                continue
            await _update_document(doc["id"], summary=summary)
            completed.add(doc["id"])
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps({"completed_ids": sorted(completed)}, indent=2))
            print(f"[{index}/{len(pending)}] summarized: {doc['name']}")
        except Exception:
            logger.exception("Failed to summarize %s (%s); it will be retried", doc["id"], doc["name"])
    failed = len(documents) - len(completed.intersection(doc["id"] for doc in documents))
    print(f"Backfill finished: {len(completed.intersection(doc['id'] for doc in documents))}/{total} complete; {failed} remaining.")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Persistent JSON checkpoint used to resume safely")
    parser.add_argument("--limit", type=int, default=0, help="Maximum documents to select (0 means all)")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many indexed shared reports")
    args = parser.parse_args()
    if args.limit < 0 or args.offset < 0:
        parser.error("--limit and --offset must be non-negative")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return asyncio.run(_backfill(args.manifest.expanduser().resolve(), args.limit, args.offset))


if __name__ == "__main__":
    raise SystemExit(main())
