"""Full TXT ingestion and retrieval regression tests."""
from unittest.mock import AsyncMock

import pytest
from app.core import library_store as store
from app.core import rag


def add_report():
    text = "<<<PAGE 3/4>>>\nاستضافت مدينة أسوان معرض الواحات للكتاب.\n<<<END PAGE 3>>>"
    pair = ("معرض الواحات.txt", text.encode())
    assert store.ingest([pair])[0]["status"] == "added"
    assert store.ingest([pair])[0]["status"] == "duplicate"
    return store.catalog(public=False)["items"][0]["id"]


def test_publication_and_withdrawal():
    ident = add_report()
    assert not store.visible([ident])
    assert not store.passages("معرض الواحات", None, 3)
    assert not store.full_report(ident)
    revision = store.version()
    assert store.visibility(ident, True, revision) == 1
    assert store.visibility(ident, False, revision) is None
    assert store.catalog("الواحات")["total"] == 1
    assert store.passages("معرض الواحات", None, 3)[0]["source_page"] == 3
    assert store.visibility(ident, False, store.version()) == 1
    assert store.visibility("all", True, store.version(), True) == 0
    assert not store.passages("معرض الواحات", ident, 3)
    assert not store.titles(0, 10)[0]


@pytest.mark.asyncio
async def test_selected_report_excludes_other_documents(monkeypatch):
    ident = add_report()
    store.visibility(ident, True, store.version())

    async def answer(query, context, **options):
        assert "أسوان" in context
        return {"answer": "أسوان [Doc 1]"}

    monkeypatch.setattr(rag, "generate_answer", answer)
    data = await rag.rag_query("أين أقيم المعرض؟", user_id="qa", report_id=ident)
    assert data["sources"][0]["page"] == 3
    assert data["sources"][0]["document_id"] == ident


@pytest.mark.asyncio
async def test_general_search_keeps_native_sources(monkeypatch):
    ident = add_report()
    store.visibility(ident, True, store.version())

    async def native(**kwargs):
        return [{"text": "مستند خاص", "document_id": "own", "chunk_index": 2}]

    async def answer(query, context, **options):
        assert "أسوان" in context and "مستند خاص" in context
        return {"answer": "أسوان [Doc 2]"}

    monkeypatch.setattr(rag, "hybrid_search", native)
    monkeypatch.setattr(rag, "generate_answer", answer)
    data = await rag.rag_query("معرض الواحات", user_id="qa")
    assert data["sources"][0]["document_id"] == ident


@pytest.mark.asyncio
async def test_publisher_count_uses_published_metadata_and_skips_search(monkeypatch):
    def report(title, body):
        return (f"========\nDOCUMENT METADATA\n========\nName: {title}\nSource: البنك المركزي السعودي\n"
                f"========\n\n<<<PAGE 1/1>>>\n{body}\n<<<END PAGE 1>>>").encode()

    assert store.ingest([("issued.txt", report("التقرير المالي", "بيانات مالية"))])[0]["status"] == "added"
    id1 = store.catalog("التقرير المالي", public=False)["items"][0]["id"]
    assert store.ingest([("draft.txt", report("تقرير آخر", "بيانات أخرى"))])[0]["status"] == "added"
    store.visibility(id1, True, store.version())
    monkeypatch.setattr(rag, "hybrid_search", AsyncMock(side_effect=AssertionError("Unexpected search")))
    result = await rag.rag_query("كم لديك تقارير من البنك المركزي؟")
    assert result["sources"] == []
    assert "البنك المركزي السعودي — 1" in result["answer"]
