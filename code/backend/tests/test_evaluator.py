"""The evaluator must not reward an answer for merely containing the expected figures."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parents[1] / "evaluation" / "regression"
sys.path.insert(0, str(HERE))
import grade as grading  # noqa: E402
import evidence  # noqa: E402
import paired  # noqa: E402

CASES = {key[1]: case for key, case in paired.references().items()}
ONE = [["تقرير", 1]]


def verdict(ident, answer, sources=ONE):
    return grading.grade(CASES[ident], answer, sources)


@pytest.mark.parametrize("ident, answer, tag", [
    ("inflation_2024", "بلغ التضخم 1.7% في الربع الأول 2024، و1.5% في الربع الثاني 2024 [1].", "partial_period"),
    ("inflation_2024", "بلغ معدل التضخم 1.7% عام 2021 [1]. ولا بيانات أحدث عن 2024.", "other_period"),
    ("inflation_2024", "بلغ معدل التضخم 1.7 نقطة أساس تقريبًا عام 2024.", "uncited"),
    ("real_vs_nominal_2024", "معدل نمو الناتج الاسمي غير مذكور. قيمته 4,649 مليار ريال [1]، والنمو الحقيقي 2.0% عام 2024 [1].", "library_gap"),
    ("Q044", "بلغت الاستثمارات الموقعة 110 مليارات ريال [1]. ولا تتوفر بيانات عن بقية السؤال.", "says_incomplete"),
    ("gdp_current_2024", "بلغ الناتج المحلي 4,649 مليون ريال عام 2024 [1].", "wrong_scale"),
])
def test_expected_figure_in_an_incomplete_or_wrong_statement_is_not_correct(ident, answer, tag):
    outcome, tags = verdict(ident, answer)
    assert outcome != "correct" and tag in tags


def test_comparison_needs_both_years():
    assert verdict("tourism_2019_2024", "بلغ إنفاق السياح الوافدين 153.6 مليار ريال عام 2024 [1].")[0] == "partial"
    assert verdict("tourism_2019_2024", "بلغ الإنفاق 103.4 مليار ريال عام 2019 [1]، و153.6 مليار ريال عام 2024 [1].")[0] == "correct"


def test_complete_answers_still_count():
    assert verdict("inflation_2024", "بلغ متوسط معدل التضخم السنوي 1.7% خلال عام 2024 مقارنة بعام 2023 [1].")[0] == "correct"
    assert verdict("Q124", "بلغت نسبة غير المواطنين 46% عام 2023 [1].")[0] == "correct"
    assert verdict("Q067", "بلغ عدد الشكاوى 977 شكوى عام 2014 [1].")[0] == "correct"
    assert verdict("tourism_spend_2024", "لا يتوفر الإجمالي. أنفق القادمون من الخارج 153.61 مليار ريال عام 2024 [1].")[0] == "partial"


def test_same_question_has_the_same_reference_in_both_sets():
    assert CASES["Q003"]["question"] == CASES["fdi_q1_2023_en"]["question"] and CASES["Q003"]["need"] == CASES["fdi_q1_2023_en"]["need"]


def test_marker_must_point_to_a_source():
    right = "بلغت الاستثمارات الموقعة 110 مليارات ريال [1]."
    assert verdict("Q044", right)[0] == "correct"
    assert verdict("Q044", right.replace("[1]", "[4]")) == ("partial", ["uncited"])


def test_written_arithmetic_is_recomputed():
    good, bad = "457.7 ÷ 1,212.3 × 100 ≈ 37.8% [1].", "النسبة 37.8% [1]. الإجمالي 457.7 + 754.6 = 1,300.0 [1]."
    assert verdict("nonoil_share_2023", good) == ("correct", [])
    assert "calculation_error" in verdict("nonoil_share_2023", bad)[1]


def test_decimal_comma_and_extra_decimals_are_the_same_figure():
    assert grading.has("593.4", "بعقود تساوي 593,4 مليون") and grading.has("153.6", "153.61")
    assert not grading.has("153.6", "153.68") and not grading.has("593.4", "1,593.4") and not grading.has("4.4", "4,412")


def saved(tmp_path, name, answers, **extra):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(dict(type="answer", set="heldout", case=case, answer=text, sources=ONE, model="m", code=name, **extra))
                              for case, text in answers.items()), "utf8")
    return str(path)


RIGHT = {"Q044": "وقعت استثمارات بقيمة 110 مليارات ريال [1].", "Q067": "سُجلت 977 شكوى [1]."}


def test_gate_rejects_one_lost_answer_whatever_the_total(tmp_path):
    before = saved(tmp_path, "a", RIGHT | {"Q124": "غير متوفر.", "Q009": "غير متوفر."})
    after = saved(tmp_path, "b", RIGHT | {"Q067": "لا يتوفر العدد.", "Q124": "النسبة 46% [1].", "Q009": "النسبة 7.0% [1]."})
    assert paired.main([before, after]) is True
    assert paired.main([before, saved(tmp_path, "c", RIGHT | {"Q124": "النسبة 46% [1].", "Q009": "غير متوفر."})]) is False


def test_gate_rejects_another_model_and_questions_left_out(tmp_path):
    before = saved(tmp_path, "a", RIGHT)
    other = Path(saved(tmp_path, "b", RIGHT))
    other.write_text(other.read_text("utf8").replace('"model": "m"', '"model": "x"'), "utf8")
    assert paired.main([before, str(other)]) is True
    part = saved(tmp_path, "c", {"Q044": RIGHT["Q044"]})
    assert paired.main([before, part]) is True and paired.main([before, part, "--subset"]) is False


def test_evidence_is_looked_for_where_the_answer_came_from():
    spec = importlib.util.spec_from_file_location("live_paths", HERE.parent / "live" / "run.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    passage = type("C", (), {"text": "977 شكوى"})()
    case, sources = CASES["Q067"], [dict(snippet="977 شكوى")]
    assert live.reached(case, [passage], [], 1) and not live.reached(case, [], sources, 1)
    assert live.reached(case, [], sources, 0) and not live.reached(case, [passage], [], 0)
    assert live.reached(CASES["population_2035"], [], [], 1) is None


def test_base_year_and_side_remark_do_not_make_a_right_answer_incomplete():
    assert verdict("Q133", "الهدف خفض كثافة الطاقة 25% بحلول 2035، مقارنة بالمستويات المسجلة في عام 2010م [1].") == ("correct", [])
    assert verdict("Q053", "بلغ العدد 59,174 ألف سائح في 2017، وتراجع بنسبة 0.9% عن عام 2016م [1].") == ("correct", [])
    full = "بلغ عدد المستشفيات الحكومية 349 مستشفى والخاصة 150 مستشفى في 2023 [1]."
    assert verdict("hospitals", full + " إذا كنت تقصد كتابًا سعوديًا تحديدًا فالمتاح لا يعرض رقمًا أحدث [1].")[0] == "correct"
    assert verdict("hospitals", full + " لا يتوفر توزيعها حسب المناطق [1].")[0] == "partial"
    assert verdict("women_participation", "ارتفعت من 17.7% في 2016 إلى 23.2% في 2019 [1].")[0] == "partial"


def test_acceptance_questions_are_frozen_new_and_answerable_by_an_ideal_answer():
    folder = HERE.parent / "acceptance"
    text = (folder / "cases.json").read_bytes()
    assert __import__("hashlib").sha256(text).hexdigest() == (folder / "FROZEN").read_text().strip()
    cases = json.loads(text)
    assert len(cases) >= 100 and len({case["id"] for case in cases}) == len(cases)
    asked = {case["question"] for case in CASES.values()}
    for case in cases:
        assert case["conversation"] or case["question"] not in asked
        if case["answerable"] == "no":
            assert grading.grade(case, "لا تتوفر بيانات عن ذلك.", [])[0] == "abstained_ok"
            continue
        unit = "%" if case["unit"] == "%" else ""
        ideal = "\n".join(f"القيمة هي {fact.split('|')[0]}{unit} [1]." for fact in case["need"])
        assert grading.grade(case, ideal, ONE) == ("correct", []), case["id"]


def test_replay_gate_rejects_an_empty_comparison(tmp_path):
    import subprocess

    row = [dict(id="1", case="x", outcome="correct", tags=[])]
    for name, rows in (("empty", []), ("full", row)):
        (tmp_path / f"{name}.json").write_text(json.dumps(rows), "utf8")
    run = lambda *names: subprocess.run([sys.executable, str(HERE / "gate.py"), *(str(tmp_path / f"{n}.json") for n in names)], capture_output=True).returncode  # noqa: E731
    assert run("empty", "empty") and run("full", "empty") and run("empty", "full") and not run("full", "full")


@pytest.mark.parametrize("reference, answer, counts", [
    ("164.56", "164.6", True), ("164.56", "164.5", False), ("164.56", "165", False), ("46.1", "46", False), ("99.7", "100", False),
    ("2.38", "2.4", False), ("153.6", "153.61", True), ("153.6", "153.7", False), ("12,496,629", "12.5 مليون", True),
    ("12,496,629", "12.4 مليون", False), ("21.8", "21,802 مليون", True), ("21.8", "21,902 مليون", False), ("21.8", "21,802 طن", False), ("12,496,629", "12 مليون", False), ("4,843,800", "4,843,900", False),
])
def test_rounding_counts_only_within_the_last_digit_shown(reference, answer, counts):
    assert grading.has(reference, f"بلغ {answer} في السنة") is counts


def test_a_figure_worked_out_from_printed_ones_is_complete():
    total = "لا يوجد رقم مباشر للإجمالي. المحلي 61.2 مليار ريال والوافد 103.4 مليار ريال في 2019 [1]. وبجمعهما يكون الإجمالي 164.6 مليار ريال في 2019 [1]."
    assert verdict("Q057", total) == ("correct", [])
    assert verdict("Q057", total.replace("164.6", "165.6"))[0] != "correct"
    assert verdict("Q057", "لا تتوفر بيانات كاملة. بلغ الإنفاق 164.6 مليار ريال في 2019 [1].") == ("partial", ["says_incomplete"])


def test_a_count_from_a_rounded_share_must_be_called_an_estimate():
    answer = "الإناث 38.6% من 56,003,014 نسمة في 2018، أي {} نسمة [1]."
    assert verdict("Q123", answer.format("نحو 21.6 مليون"))[0] == "correct"
    assert verdict("Q123", answer.format("21,617,163")) == ("partial", ["false_precision"])


def test_evidence_status_tells_the_reference_page_from_another_one():
    case = CASES["Q057"]
    title, page = case["reference"][0]
    assert evidence.status(case, [(title, page, "الإنفاق 164.56 مليار ريال 2019")]) == "exact_reference"
    assert evidence.status(case, [("تقرير آخر 2019", 3, "الإنفاق 164.56 مليار")]) == "verified_alternative"
    assert evidence.status(case, [("تقرير", 3, "المحلي 61.2 مليار"), ("تقرير", 4, "الوافد 103.4 مليار")]) == "sufficient_derived"
    assert evidence.status(case, [("تقرير", 3, "المحلي 61.2 مليار")]) == "partial"
    assert evidence.status(case, [("تقرير", 3, "لا شيء")]) == "missing"
    assert evidence.status(CASES["fu_compare_2024"], []) == "not_applicable"


def test_library_inventory_only_reads(tmp_path):
    import sqlite3
    spec = importlib.util.spec_from_file_location("inventory", HERE.parent / "inventory" / "inventory.py")
    inventory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inventory)
    path = tmp_path / "reports.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE docs(id,title,source,year,published,pages)")
        db.execute("CREATE TABLE passages(doc,page,part,body)")
        db.execute("INSERT INTO docs VALUES('lib_aaaaaaaaaaaabb','تقرير التضخم للربع الرابع لعام 2024م','البنك المركزي السعودي','2024',1,1)")
    library = inventory.connect(path)
    lines = list(inventory.report(library, None, {"aaaaaaaaaaaa": "تقرير", "cccccccccccc": "تقرير غائب"}))
    assert any(line.startswith("PRESENT") and "inflation report" in line for line in lines)
    assert any(line.startswith("MISSING") and "population" in line for line in lines) and "  - تقرير غائب" in lines
    with pytest.raises(sqlite3.OperationalError):
        library.execute("DELETE FROM docs")
