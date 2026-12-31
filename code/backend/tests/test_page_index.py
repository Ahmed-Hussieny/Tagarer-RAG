import pytest

from app.core import library_store, page_index, rag, report_library


def publish(filename, name, pages, year="2023", source=""):
    rule = "=" * 20
    head = f"{rule}\nDOCUMENT METADATA\n{rule}\nName: {name}\nYear: {year}\nSource: {source or '-'}\n{rule}\n"
    body = "\n".join(f"<<<PAGE {n}>>>\n{text}\n<<<END PAGE {n}>>>" for n, text in pages)
    item = library_store.ingest([(filename, (head + body).encode())])[0]
    assert item["status"] == "added", item
    ident = library_store.catalog(name, public=False)["items"][0]["id"]
    assert library_store.visibility(ident, True, library_store.version()) == 1
    return ident


@pytest.fixture
def index(monkeypatch, tmp_path):
    target = tmp_path / "reports.sqlite"
    monkeypatch.setattr(report_library, "DEFAULT", target)
    monkeypatch.setattr(library_store, "DEFAULT", target)
    monkeypatch.delenv("PAGE_INDEX_PATH", raising=False)
    monkeypatch.setenv("PAGE_INDEX_RETRIEVAL", "1")
    with report_library.database(create=True):
        pass
    return target


def test_stemming_joins_inflections_and_keeps_numbers():
    assert page_index.stem("السعودية") == page_index.stem("السعوديين")
    assert page_index.stem("الايرادات") == page_index.stem("ايرادات")
    assert page_index.tokens("١٢٬٤٩٦٬٦٢٩ و 3,734.5") == ["12496629", "و", "3734.5"]


def test_deep_page_is_found_in_arabic_and_english(index):
    filler = [(n, f"صفحة تمهيدية رقم {n} عن أعمال اللجنة والاجتماعات.") for n in range(1, 180)]
    ident = publish("a.txt", "التقرير السنوي للهيئة", [
        *filler, (180, "بلغ عدد المصانع القائمة 10,966 مصنعا في عام 2022."),
        (181, "بلغ عدد المصانع القائمة 9,100 مصنع في عام 2019."),
    ])
    page_index.build()
    rows = page_index.search("كم عدد المصانع القائمة في 2022؟")
    assert (rows[0]["document_id"], rows[0]["source_page"]) == (ident, 180)
    assert page_index.search("How many factories in 2022?")[0]["source_page"] == 180


def test_unpublished_or_stale_index_returns_nothing(index):
    ident = publish("b.txt", "تقرير الطاقة", [(1, "بلغ إنتاج الغاز الطبيعي 490 مليار متر مكعب في 2018.")])
    page_index.build()
    assert page_index.search("إنتاج الغاز الطبيعي 2018")
    assert library_store.visibility(ident, False, library_store.version()) == 1
    assert page_index.search("إنتاج الغاز الطبيعي 2018") == []


def test_layout_is_recovered_only_from_the_matching_file(index, tmp_path):
    table = "المؤشر | 2021 | 2022\nالإيرادات | 10 | 20\nالمصروفات | 30 | 40"
    raw = f"<<<PAGE 1>>>\n{table}\n<<<END PAGE 1>>>"
    assert library_store.ingest([("c.txt", raw.encode())])[0]["status"] == "added"
    library_store.visibility(library_store.catalog("c", public=False)["items"][0]["id"], True, library_store.version())
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "c.txt").write_text(raw, encoding="utf8")
    assert page_index.build(corpus)["table_layouts"] == 1
    assert page_index.search("المصروفات 2022")[0]["text"] == table
    (corpus / "c.txt").write_text(raw.replace("40", "41"), encoding="utf8")
    assert page_index.build(corpus)["table_layouts"] == 0


def test_focus_keeps_table_header_with_the_selected_row(index):
    table = "| البند | 2021 | 2022 |\n" + "\n".join(f"| بند {n} | {n} | {n + 1} |" for n in range(200))
    table += "\n| تعويضات العاملين | 125,172 | 126,547 |"
    row = dict(document_id="d", chunk_index=0, source_page=1, document_title="t", text=table)
    kept = page_index.contexts("كم بلغت تعويضات العاملين 2022؟", [row], budget=600, count_tokens=rag.count_tokens)
    assert "| البند | 2021 | 2022 |" in kept[0]["text"] and "126,547" in kept[0]["text"]
    assert rag.count_tokens(kept[0]["text"]) <= 600


def _national_answer():
    return {"answer": "عدد السكان 2022 — 32 مليون", "sources": [dict(
        document_id="lib_x", document_name="x", document_title="التقرير السنوي لرؤية السعودية",
        chunk_index=0, snippet="عدد السكان في السعودية 32 مليون")]}


def test_scope_gap_rejects_a_figure_for_another_entity(index):
    publish("d.txt", "التقرير السنوي لرؤية السعودية",
            [(n, "بلغ عدد السكان في السعودية 32 مليونا.") for n in range(1, 30)] + [(30, "التجارة مع نيوزيلندا")])
    page_index.build()
    assert page_index.scope_gap("كم عدد السكان في السعودية 2022؟", _national_answer()) == []
    assert page_index.scope_gap("كم عدد سكان مجلس التعاون 2022؟", _national_answer())
    assert page_index.scope_gap("كم عدد السكان في نيوزيلندا 2022؟", _national_answer())


@pytest.mark.asyncio
async def test_mismatched_direct_answer_falls_back_to_page_evidence(index, monkeypatch):
    publish("e.txt", "إحصاءات مجلس التعاون", [(4, "بلغ إجمالي عدد سكان دول مجلس التعاون 55.9 مليون في عام 2022.")])
    page_index.build()
    seen = {}

    async def no_native(**kwargs):
        seen["lang"] = kwargs["lang"]
        return []

    async def generate(**kwargs):
        seen["context"] = kwargs["context"]
        return {"answer": "بلغ عدد السكان 55.9 مليون في 2022 [Doc 1]."}

    async def investigate(*_):
        return _national_answer()

    monkeypatch.setattr(rag, "hybrid_search", no_native)
    monkeypatch.setattr(rag, "generate_answer", generate)
    monkeypatch.setattr(rag.indicators, "investigate", investigate)
    result = await rag.rag_query("كم عدد سكان مجلس التعاون في 2022؟", user_id="reader")
    assert "55.9" in seen["context"] and seen["lang"] == "auto"
    assert result["sources"][0]["page"] == 4 and "32" not in result["answer"]


def test_private_uploads_keep_a_place_after_two_pages():
    pages = [dict(document_id="lib_a", chunk_index=n, source_page=n) for n in range(1, 9)]
    private = [dict(document_id="upload", chunk_index=0)]
    assert page_index.merge(pages, private, 5)[2]["document_id"] == "upload"


FACTORIES = "كم عدد المصانع القائمة في السعودية حتى نهاية مايو 2023؟"
CARD_HISTORY = [
    {"role": "user", "content": "كم عدد النساء في السعودية وفقًا لتعداد 2022؟"},
    {"role": "assistant", "content": "الإناث 12,496,629 (38.8%) [1].\n\n[1] تقرير تعداد السعودية للسكان لعام 2022م — ص. 4"},
]


def test_history_hides_card_numbers_from_the_model():
    sent = rag.build_rag_prompt(FACTORIES, "context", history=CARD_HISTORY)
    assert sent[2]["content"] == "الإناث 12,496,629 (38.8%)."


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "accepted"), [
    ("بلغ عدد المصانع القائمة 10,966 مصنعًا [1].", True),
    ("بلغ عدد المصانع القائمة 10,966 مصنعًا [Doc 1].", True),
    ("بلغ عدد المصانع القائمة 10,966 مصنعًا.", True),
    ("بلغ عدد المصانع القائمة 10,966 مصنعًا (Doc 1).", True),
    ("بلغ عدد المصانع القائمة 10,966 مصنعًا [Doc 1, PDF page: 7].", True),
    ("بلغ عدد المصانع القائمة 10,966 مصنعًا [Doc 1, Chunk 99].", True),
    ("بلغ عدد المصانع القائمة 77,777 مصنعًا [1].", False),
    ("بلغ عدد المصانع القائمة 77,777 مصنعًا.", False),
    ("تجاوزت صادرات التمور السعودية حاجز 10,966 طنا.", False),
])
async def test_unresolved_citation_is_recovered_only_for_supported_figures(index, monkeypatch, answer, accepted):
    publish("f.txt", "النشرة الشهرية للصناعة والتعدين - مايو 2023م",
            [(7, "إجمالي المؤشرات حتى نهاية مايو 2023 المصانع القائمة 10,966 ارتفاع نسبة التغير الشهري 0.86 %")])
    page_index.build()

    async def no_native(**_):
        return []

    async def generate(**_):
        return {"answer": answer}

    monkeypatch.setattr(rag, "hybrid_search", no_native)
    monkeypatch.setattr(rag, "generate_answer", generate)
    result = await rag.rag_query(FACTORIES, user_id="reader", history=CARD_HISTORY)
    assert result["answer"].startswith("بلغ عدد المصانع القائمة 10,966") is accepted
    if accepted:
        assert result["sources"][0]["page"] == 7
    else:
        assert "77,777" not in result["answer"]


@pytest.mark.asyncio
async def test_shared_text_search_is_skipped_only_with_a_current_index(index, monkeypatch):
    ident = publish("g.txt", "نشرة الصناعة", [(7, "المصانع القائمة 10,966 حتى نهاية مايو 2023")])
    page_index.build()
    calls = []

    async def native(**kwargs):
        calls.append(kwargs.get("shared_lexical", True))
        return []

    async def generate(**_):
        return {"answer": "بلغ عدد المصانع القائمة 10,966 [Doc 1]."}

    monkeypatch.setattr(rag, "hybrid_search", native)
    monkeypatch.setattr(rag, "generate_answer", generate)
    await rag.rag_query(FACTORIES, user_id="reader")
    assert calls[0] is False
    publish("h.txt", "تقرير آخر", [(1, "المصانع القائمة 5")])  # the index is now stale
    assert ident and not page_index.ready()
    calls.clear()
    await rag.rag_query(FACTORIES, user_id="reader")
    assert calls[0] is True


@pytest.mark.asyncio
async def test_private_only_text_search_never_scans_the_shared_corpus(monkeypatch):
    from app.core import retrieval

    async def none(_):
        return []

    monkeypatch.setattr(retrieval, "_own_documents", none)
    monkeypatch.setattr(retrieval, "async_session", lambda: pytest.fail("no query expected"))
    assert await retrieval._fts_leg("عدد السعودية", 5, None, "reader", own_only=True) == []


def test_report_copies_after_the_pages_keep_room_for_the_sentence_with_the_figure(index):
    filler = "تتناول هذه الفقرة أعمال الشركة ومشروعاتها وموظفيها دون أرقام محددة في السياق العام. " * 40
    pages = [dict(document_id=f"p{n}", chunk_index=0, source_page=n, document_title="تقرير", text=filler) for n in range(10)]
    copies = [dict(document_id=f"c{n}", chunk_index=0, source_page=n, document_title="تقرير", copy_of="x",
                   text=filler[:900] + "بلغت نسبة السعودة في الشركة 94.5% عام 2021. " + filler[:900]) for n in range(3)]
    question = "كم نسبة السعودة في الشركة عام 2021؟"
    kept = page_index.contexts(question, pages + copies, budget=6000, copies=1500, count_tokens=rag.count_tokens)
    alone = page_index.contexts(question, pages, budget=6000, count_tokens=rag.count_tokens)
    assert [row["text"] for row in kept[:10]] == [row["text"] for row in alone]  # the pages lose nothing
    assert [row["document_id"] for row in kept[10:]] == ["c0", "c1", "c2"]
    assert all("94.5%" in row["text"] for row in kept[10:])
    assert sum(rag.count_tokens(row["text"]) for row in kept) <= 7500


def test_a_shorter_list_keeps_the_report_copies_that_follow_the_pages():
    rows = [dict(document_id=f"p{n}") for n in range(10)] + [dict(document_id=f"c{n}", copy_of="x") for n in range(3)]
    assert [row["document_id"] for row in page_index.shorten(rows, 8)] == [*(f"p{n}" for n in range(8)), "c0", "c1", "c2"]
    assert page_index.shorten(rows[:10], 8) == rows[:8]


async def test_report_copies_reach_the_model_when_a_question_is_split_by_year(index, monkeypatch):
    """The whole route: a question about two years keeps eight pages, and the copies behind them."""
    publish("s.txt", "تقرير السكان", [(1, "عدد السكان في المملكة 2024 و2030 بلغ 35 مليون")])
    page_index.build()
    pages = [dict(document_id=f"p{n}", chunk_index=n, source_page=n, document_title="تقرير", score=1.0, retrieval_score=1.0,
                  text=f"صفحة {n}: عدد السكان في 2024 و2030 هو {30 + n} مليون") for n in range(1, 11)]
    copy = dict(document_id="copy", chunk_index=33, source_page=33, copy_of="x", document_title="استراتيجية", score=0.6, retrieval_score=0.6,
                text="يرتفع عدد السكان إلى 39.5 مليون في 2030 مقارنة بعام 2024")
    seen = {}

    async def native(**_):
        return []

    async def model(query, **_):
        return {"answer": "لا يتوفر", "model": "x", "usage": {}}

    def assemble(rows, max_tokens=3000):
        seen["rows"] = [row["document_id"] for row in rows]
        return assembled(rows, max_tokens=max_tokens)

    assembled = rag.assemble_context
    monkeypatch.setenv("PAGE_INDEX_RETRIEVAL", "1")
    monkeypatch.setattr(rag, "hybrid_search", native)
    monkeypatch.setattr(rag, "generate_answer", model)
    monkeypatch.setattr(rag, "assemble_context", assemble)
    monkeypatch.setattr(rag.page_index, "search", lambda *a, **k: list(pages))
    monkeypatch.setattr(rag.page_index, "merge", lambda *a, **k: [*pages, copy])
    await rag.rag_query("إذا استمر معدل نمو السكان المسجل عام 2024، فكم سيبلغ عدد سكان المملكة عام 2030؟", top_k=8, user_id="u")
    assert seen["rows"][-1] == "copy" and len(seen["rows"]) == 9
