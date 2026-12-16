"""Indexing concurrency safeguards."""

import asyncio

from app.core import tasks


async def test_index_document_limits_parallel_indexing(monkeypatch):
    active = 0
    peak = 0

    async def fake_pipeline(document_id, s3_key, filename):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {"document_id": document_id, "status": "indexed"}

    monkeypatch.setattr(tasks, "index_pipeline", fake_pipeline)
    results = await asyncio.gather(
        *(tasks.index_document(str(index), "key", "file.txt") for index in range(8))
    )

    assert peak <= 2
    assert len(results) == 8
