import pytest
from app.core import demographic_evidence as d, library_store as lib, rag

TITLE = "تقرير تعداد السعودية للسكان لعام 2021م"
BODY = (
    "الشكل البياني 2: توزيع السكان حسب النوع الذكور 600,000 (%60.0) الإناث 400,000 (%40.0) "
    "توزيع السكان السعوديين حسب النوع الذكور 300,000 (%50) الإناث 300,000 (%50) "
    "توزيع السكان غير السعوديين حسب النوع الذكور 300,000 (%75) الإناث 100,000 (%25)"
)


def test_scope_and_arithmetic():
    parsed = d.parse_distribution(BODY)
    assert parsed["all"].female == 400000
    assert "all" not in d.parse_distribution(BODY.replace("(%40.0)", "(%49.3)"))
    assert d.parse_distribution(BODY.replace("300,000 (%75) الإناث 100,000 (%25)", "300,000 (%73.2) الإناث 110,000 (%26.8)")) == {}
    assert d.intent("عدد النساء في الرياض وفق التعداد؟") is None
    assert d.intent("كم كان معدل بطالة النساء في السعودية؟") is None


@pytest.mark.asyncio
async def test_national_population_bilingual_and_periods(monkeypatch):
    data = f"<<<PAGE 4>>>\n{BODY}\n<<<END PAGE 4>>>"
    assert lib.ingest([(TITLE + ".txt", data.encode())])[0]["status"] == "added"
    lib.visibility("all", True, lib.version(), True)
    with lib.database() as db:
        db.execute("UPDATE docs SET source='الهيئة العامة للإحصاء',year='2021'")
        db.commit()

    async def unexpected(*args, **kwargs):
        raise AssertionError("population route must not require an external call")

    monkeypatch.setattr(rag, "hybrid_search", unexpected)
    for question, expected in [
        ("كم عدد النساء في السعودية وفقًا لتعداد 2021؟", "400,000"),
        ("ما توزيع سكان المملكة حسب الجنس وفقًا للهيئة العامة للإحصاء؟", "600,000"),
        ("How many females were in Saudi Arabia in 2021?", "400,000"),
        ("كم عدد السعوديات وغير السعوديات المقيمات في المملكة؟", "100,000"),
    ]:
        result = await rag.rag_query(question, user_id="isolated")
        assert expected in result["answer"]
        assert result["sources"][0]["page"] == 4
    missing = await rag.rag_query("كم عدد الإناث في المملكة العربية السعودية عام 2024؟", user_id="isolated")
    assert "2024" in missing["answer"] and "400,000" not in missing["answer"] and not missing["sources"]
    named = await rag.rag_query(
        "ما أحدث تقرير للتقديرات السكانية صادر عن الهيئة العامة للإحصاء؟", user_id="isolated"
    )
    assert not named["sources"]
