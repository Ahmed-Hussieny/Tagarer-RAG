import pytest

from app.core import fiscal_revenue, library_store, rag


def annual(
    year, non_oil, total, *, header="الربع الأول | الربع الثاني | الربع الثالث | الربع الرابع | الإجمالي"
):
    def cells(value):
        quarter, remainder = divmod(value, 4)
        return " | ".join(f"{v:,}" for v in [quarter, quarter, quarter, quarter + remainder, value])

    return (
        f"الإيرادات الفعلية حتى الربع الرابع من السنة المالية 1444/1445هـ ({year}م) (مليون ريال) "
        f"الإيرادات* | {header} الإيرادات غير النفطية {cells(non_oil)} الإجمالي {cells(total)}"
    )


@pytest.mark.parametrize(
    "body",
    [
        annual(2023, 457728, 1212290, header="حتى الربع الرابع 2023م حتى الربع الرابع 2022م نسبة التغير"),
        annual(2023, 457728, 1212290).replace("حتى الربع الرابع", "للربع الرابع"),
        annual(2023, 457728, 1212290).replace("457,728", "900,000"),
    ],
)
def test_reject_unaligned_or_partial_table(body):
    assert fiscal_revenue.extract(dict(body=body, year="2023")) is None


@pytest.mark.asyncio
async def test_fiscal_questions_use_evidence_without_generation(monkeypatch):
    items = []
    for year, non_oil, total, page in [(2022, 410891, 1268164, 7), (2023, 457728, 1212290, 8)]:
        body = annual(year, non_oil, total)
        items.append(
            (f"وزارة المالية {year}.txt", f"<<<PAGE {page}>>>\n{body}\n<<<END PAGE {page}>>>".encode())
        )
    assert all(item["status"] == "added" for item in library_store.ingest(items))
    library_store.visibility("all", True, library_store.version(), True)
    with library_store.database() as db:
        rows = db.execute("SELECT id, filename FROM docs").fetchall()
        for doc, filename in rows:
            db.execute("UPDATE docs SET source='وزارة المالية',year=? WHERE id=?", (filename[-8:-4], doc))
        db.commit()

    async def unexpected(*args, **kwargs):
        pytest.fail("annual, documented values should bypass generation and hybrid retrieval")

    monkeypatch.setattr(rag, "generate_answer", unexpected)
    monkeypatch.setattr(rag, "hybrid_search", unexpected)
    checks = [
        (
            "كم بلغت الإيرادات النفطية وغير النفطية للمملكة في عام 2023؟",
            ["754.562", "457.728", "1,212.290"],
            [8],
        ),
        ("احسب نسبة الإيرادات غير النفطية من إجمالي الإيرادات الحكومية لعام 2023.", ["37.76%"], [8]),
        (
            "قارن الإيرادات غير النفطية بين عامي 2022 و2023، واحسب نسبة نموها.",
            ["410.891", "457.728", "46.837", "+11.40%"],
            [7, 8],
        ),
    ]
    for question, expected, pages in checks:
        result = await rag.rag_query(question, user_id="test-only")
        assert all(value in result["answer"] for value in expected)
        assert [s["page"] for s in result["sources"]] == pages
    assert fiscal_revenue.answer("كم الإيرادات غير النفطية حتى الربع الثالث 2023؟", "ar") is None
