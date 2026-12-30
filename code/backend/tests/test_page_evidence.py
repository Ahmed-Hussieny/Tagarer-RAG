import pytest

from app.core import library_store, page_evidence, rag


def publish(name, pages):
    text = "\n".join(f"<<<PAGE {page}>>>\n{body}\n<<<END PAGE {page}>>>" for page, body in pages)
    item = library_store.ingest([(name + ".txt", text.encode())])[0]
    assert item["status"] == "added"
    return library_store.catalog(name, public=False)["items"][0]["id"]


def test_bilingual_nomination_uses_original_page_without_edition_as_observation():
    name = "التقرير السنوي لشركة التربية والتعليم لعام 2025"
    ident = publish(name, [
        (1,"التقرير السنوي لعام 2025. عدد المدن 5."),
        (2,"إجمالي عدد الطلبة في عام 2024 بلغ 22.5 ألف طالب."),
        (3,"تقرير أولي. الطاقة الاستيعابية لعام 2025 تساوي 34 ألف طالب."),
    ])
    draft = publish("تعليم", [(1,"إجمالي عدد الطلبة في عام 2024 بلغ 900 ألف طالب.")])
    assert library_store.visibility(ident, True, library_store.version()) == 1
    rows = page_evidence.search("How many pupils did the learning and education company report for 2024?")
    assert rows[0]["document_id"] == ident and rows[0]["source_page"] == 2
    assert rows[0]["evidence_candidate"]
    assert all(row["document_id"] != draft for row in rows)
    assert page_evidence.search("How many pupils in 2024?", draft) == []


def test_native_reranking_preserves_page_and_statistical_basis():
    def page(index,text):
        return dict(document_id="d", chunk_index=index, source_page=index,
                    document_title="Quarterly GDP report", text=text, retrieval_score=0.8)
    ranked = page_evidence.rank_passages("Saudi nominal GDP in Q1 2022, in billion USD?", [
        page(1,"Saudi Arabia GDP at constant prices Q1 2022 USD 180 billion."),
        page(2,"Saudi Arabia GDP at current prices Q1 2022 USD 210 billion."),
    ])
    assert ranked[0]["source_page"] == 2 and ranked[0]["evidence_candidate"]
    assert not ranked[1]["evidence_candidate"]


def test_expansion_retains_table_labels_and_original_page():
    rows = [
        {"body":"Period | 2022 | 2023 |"},
        {"body":"2022 | 2023 | Public expenditures | 100 | 110 |"},
    ]
    assert page_evidence._stitch(rows) == "Period | 2022 | 2023 | Public expenditures | 100 | 110 |"
    assert not page_evidence.prioritize([], [
        dict(document_id="u", chunk_index=0, source_page=None, evidence_candidate=True),
    ], [], 6)


@pytest.mark.asyncio
async def test_feature_reserves_supported_page_in_live_context(monkeypatch):
    ident = publish("تقرير البطالة السنوي", [(1,"بلغ معدل البطالة في السعودية عام 2021 نحو ٤٪.")])
    library_store.visibility(ident, True, library_store.version())
    monkeypatch.setenv("PAGE_EVIDENCE_RETRIEVAL","1")

    async def no_native(**kwargs):
        return []

    async def generate(**kwargs):
        assert "PDF page: 1" in kwargs["context"]
        return {"answer":"بلغ المعدل في عام 2021 نحو ٤٪ [Doc 1]."}

    monkeypatch.setattr(rag,"hybrid_search",no_native)
    monkeypatch.setattr(rag,"generate_answer",generate)
    monkeypatch.setattr(rag.indicators,"plan",lambda _:None)
    result = await rag.rag_query("كم بلغ معدل البطالة في السعودية عام 2021؟",user_id="reader")
    assert result["sources"][0]["page"] == 1
