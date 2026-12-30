import json

from app.core import build_info, rag


def test_report_names_the_build_without_leaking_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("POSTGRES_PASSWORD", "hidden")
    monkeypatch.setenv("PAGE_INDEX_RETRIEVAL", "1")
    report = json.dumps(build_info.describe())
    assert build_info.code() in report and "PAGE_INDEX_RETRIEVAL" in report
    assert "sk-secret" not in report and "hidden" not in report


def test_excerpt_shows_every_figure_of_the_answer():
    text = ("شهدت المدن في الربع الثاني نمواً الرياض عدد الصفقات 18,500 القيمة 26.6 مليار جدة 9,392 القيمة 14.5 مليار. " + "نص آخر لا صلة له. " * 30
            + "وفي الربع الثالث الرياض عدد الصفقات 24,000 نسبة النمو 31% جدة عدد الصفقات 9,000")
    excerpt = rag.evidence_snippet(text, "قارن الرياض وجدة", "الرياض 24,000 وجدة 9,000، وفي الربع الثاني 26.6 مليار [1]")
    assert all(figure in excerpt for figure in ("24,000", "9,000", "26.6")) and len(excerpt) <= 500
