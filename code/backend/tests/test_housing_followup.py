from app.core import economic_evidence as econ


def test_followups_use_user_anchor_and_retrieve_both_years(monkeypatch):
    sources = dict(
        doc="lib_example",
        part=1,
        page=20,
        filename="example.txt",
        title="تقرير الإسكان",
        source="ناشر",
        year="2025",
    )

    def housing(q, scope, ar):
        if "2023" in q:
            return ["بلغت النسبة 63.74% في 2023 [1]."], [econ.Evidence({**sources, "page": 15}, "نص")]
        return ["بلغت النسبة 65.4% في 2024 [1]."], [
            econ.Evidence(sources, "رفع نسبة تملك المساكن للأسر السعودية إلى 70% بحلول عام 2030.")
        ]

    monkeypatch.setattr(econ, "_housing", housing)
    history = [dict(role="user", content="كم بلغت نسبة تملك المساكن في المملكة عام 2024؟")]
    for q, expected in [
        ("وكم كانت في العام السابق؟", "63.74%"),
        ("وكم نسبة الزيادة بينهما؟", "+1.66 نقطة مئوية"),
        ("وكم يتبقى لتحقيق مستهدف 2030؟", "4.6 نقطة مئوية"),
        ("اعرض النتائج السابقة في جدول موثق بالمصادر.", "| 2023 | 63.74% |"),
    ]:
        result = econ.housing_followup(q, history, None)
        assert expected in result["answer"]
        assert result["sources"]
        history.extend([dict(role="assistant", content="قيمة غير موثوقة 100%"), dict(role="user", content=q)])
    history.append(dict(role="user", content="ما عدد المطارات؟"))
    assert econ.housing_followup("وكم كانت في العام السابق؟", history, None) is None


def test_single_observed_gdp_does_not_answer_with_forecast(monkeypatch):
    source = dict(
        doc="lib_gdp",
        part=1,
        page=23,
        filename="gdp.txt",
        title="تقرير",
        source="ناشر",
        year="2024",
        body="نمو إجمالي الناتج المحلي الحقيقي في المملكة (%) 2024 1.3 2023 0.8- 2022 7.5",
    )
    monkeypatch.setattr(econ, "_rows", lambda *args: [source])
    query = "ما معدل نمو الناتج المحلي الإجمالي الحقيقي للمملكة خلال 2023؟"
    assert "-0.8%" in econ._gdp(econ.norm(query), None, True, econ.date(2026, 1, 1))[0][0]
    assert econ._gdp("ما توقع نمو الاقتصاد السعودي عام 2023؟", None, True, econ.date(2026, 1, 1)) is None
