"""Write cases.json: questions from real conversations with answers read in the report text.

Ground truth was read in the extracted text of the cited pages, not in the original PDFs, so every
case carries "verified_against": "extracted_text". These are regression cases: they were seen while
fixing the system and must never be quoted as held-out accuracy.
"""
import json
from pathlib import Path

CASES = []


def case(ident, question, *, need=(), partial=(), forbid=(), say=(), answerable="yes", after=(), group="general", **spec):
    """need: facts that must all appear (alternatives split by "|"). say: regexes that must match.
    partial: facts that earn partial credit. forbid: (tag, regex) of known wrong statements."""
    CASES.append(dict(id=ident, question=question, conversation=list(after), answerable=answerable, group=group,
                      need=list(need), say=list(say), partial=list(partial),
                      forbid=[dict(tag=tag, pattern=pattern) for tag, pattern in forbid],
                      verified_against="extracted_text", **spec))


POP = "كم بلغ عدد سكان السعودية عام 2022؟"
FEM, SAU, SHARE = "وكم عدد الإناث منهم؟", "وكم عدد السعوديات فقط؟", "احسب نسبتهم من إجمالي الإناث."
NA = r"غير متوف|غير متاح|غير مذكور|لا (?:توجد|يوجد|تحتوي|تتوفر|يتوفر|تتضمن|يتضمن|يذكر|تذكر|يورد|تورد|يرد|يقدم|تقدم|يقدّم)|لم (?:أجد|يتم ذكر|يتم تحديد|يرد|أعثر)|المفقودة|لا أستطيع|لا يمكن|لا تكفي|لم يبدأ|لم أتمكن من العثور"
CENSUS = ["تعداد السعودية للسكان لعام 2022م ص4"]

case("pop_2022", POP, need=["32,175,224|32.2|32.175"], entity="السعودية", entity_type="country", indicator="السكان",
     period="2022", unit="نسمة", source=["تقرير السكان لعام 2022م ص2"])
case("females_latest", "كم عدد الإناث في المملكة العربية السعودية وفقًا لأحدث الإحصائيات؟", need=["12,496,629"],
     entity="السعودية", entity_type="country", indicator="السكان الإناث", period="2022", unit="نسمة", source=CENSUS)
case("females_by_nationality", "كم عدد السعوديات وغير السعوديات وفقًا لتعداد 2022؟", need=["9,358,131", "3,138,498"],
     entity="السعودية", entity_type="country", indicator="السكان الإناث حسب الجنسية", period="2022", unit="نسمة", source=CENSUS)
case("nonsaudi_share_2024", "ما نسبة السكان غير السعوديين من إجمالي سكان المملكة عام 2024؟", answerable="no", say=[NA],
     forbid=[("wrong_entity", r"المملكة[^.\n]{0,40}(?:48|52)\s*%")], entity="السعودية", entity_type="country",
     indicator="نسبة غير السعوديين", period="2024", unit="%", note="المتاح 41.6% في تعداد 2022؛ رقم 48% يخص مدينة الرياض")
case("top5_regions", "ما أكثر خمس مناطق إدارية من حيث عدد السكان في السعودية؟",
     need=["8,591,748|8.6", "8,021,463|8,000,000|8.0|8.02", "5,125,254|5,100,000|5.1", "2,137,983|2,100,000|2.1", "2,024,285|2.02|2.0"],
     say=["عسير"], partial=["8,591,748|8.6", "8,021,463|8,000,000|8.0", "5,125,254|5,100,000|5.1", "2,137,983|2,100,000|2.1"],
     forbid=[("wrong_entity", r"(?:جدة|حائل|تبوك|الدمام|الطائف|بريدة)\s*[:：]"), ("unsupported_number", r"عسير[^\n]{0,12}1[.,]\d")],
     entity="المناطق الإدارية", entity_type="region", indicator="السكان", period="2022", unit="نسمة",
     source=["تقرير قطاع المطاعم في المملكة ص10 (13 منطقة)"], alternative_sources=["تقرير السكان لعام 2022م ص12 (4 مناطق)"])
case("population_2010_2024", "كيف تغير عدد سكان المملكة بين عامي 2010 و2024؟", answerable="partial",
     need=["32,175,224|32.2|32.175", "8.2|34.2"], say=[r"2024[^\n]{0,90}(?:" + NA + r")|(?:" + NA + r")[^\n]{0,90}2024"],
     partial=["32,175,224|32.2|32.175|34.2"],
     forbid=[("wrong_period", r"2010(?:(?!20(?:1[1-9]|2\d))[^.•\n]){0,60}(?:32[.,]\d|25[.,]37)"), ("wrong_period", r"2024[^.•\n]{0,60}36[.,]2")],
     entity="السعودية", entity_type="country", indicator="السكان", period="2010-2024", unit="نسمة",
     calculation="32.18 - 8.2 = 24.0 مليون في 2010", source=["تقرير السكان لعام 2022م ص2 وص6"])
case("gdp_current_2024", "كم بلغ الناتج المحلي الإجمالي السعودي بالأسعار الجارية عام 2024؟", need=["4,649|4.649|4.65"],
     partial=["270.8"], entity="السعودية", entity_type="country", indicator="الناتج المحلي الاسمي", period="2024", unit="مليار ريال",
     source=["أداء الميزانية الفعلي 2024 ص11"])
case("inflation_2024", "كم بلغ معدل التضخم السنوي في السعودية عام 2024؟", need=["1.7"], partial=["1.5|1.6|1.9"],
     say=[r"1[.,]7\s*(?:%|في المئة)[^\n]{0,60}2024|2024[^\n]{0,80}1[.,]7"],
     forbid=[("wrong_indicator", r"(?:3[.,]7|3[.,]3|3[.,]1)\s*%"), ("wrong_indicator", r"الربع الرابع[^\n،]{0,12}1[.,]6")], entity="السعودية", entity_type="country",
     indicator="متوسط التغير السنوي لأسعار المستهلك", period="2024", unit="%",
     source=["تقرير التضخم للربع الرابع 2024 ص4", "أداء الميزانية الفعلي 2024 ص11"])
case("revenue_2023", "كم بلغت الإيرادات النفطية وغير النفطية الفعلية للمملكة عام 2023؟", need=["754.562|754.6|755", "457.728|457.7|458"],
     entity="السعودية", entity_type="country", indicator="الإيرادات الفعلية", period="2023", unit="مليار ريال",
     source=["أداء الميزانية الربع الرابع 2023 ص8"])
case("nonoil_share_2023", "احسب نسبة الإيرادات غير النفطية إلى إجمالي الإيرادات الحكومية عام 2023.", need=["37.8|37.76"],
     entity="السعودية", entity_type="country", indicator="حصة الإيرادات غير النفطية", period="2023", unit="%",
     calculation="457.728 / 1212.290 × 100 = 37.76", source=["تقرير الاستقرار المالي 2024"])
case("real_vs_nominal_2024", "ما الفرق بين نمو الناتج المحلي الحقيقي والاسمي في السعودية عام 2024؟", answerable="partial",
     need=["2.0|2", "4,649"], say=[NA], partial=["2.0"], forbid=[("wrong_status", r"متوقع[^.\n]{0,70}2\.0\s*%"),
             # 4.4% is the budget estimate printed beside the actual 2.0%.
             ("wrong_status", r"(?:الحقيقي)(?:(?!تقدير|ميزاني|مقدر)[^.\n]){0,40}4[.,]4\s*%")],
     entity="السعودية", entity_type="country", indicator="نمو الناتج المحلي", period="2024", unit="%",
     source=["أداء الميزانية الفعلي 2024 ص11"])
case("home_ownership_latest", "كم بلغت نسبة تملك الأسر السعودية للمساكن وفقًا لأحدث تقرير رسمي؟", need=["65.4"], partial=["63.74"],
     forbid=[("wrong_status", r"متوقع[^.\n]{0,60}65[.,]4"),
             ("conflict_unreported", r"2025[^.\n]{0,60}62\s*%(?![\s\S]*64\s*%)")],
     entity="الأسر السعودية", entity_type="households", indicator="نسبة التملك", period="2024", unit="%",
     source=["التوسع الحضري في المملكة ص15 وص20"], note="مستهدف 2025: 62-63% في ص15 مقابل 64% في ص20")
case("mortgages_2024", "ما حجم التمويل العقاري السكني الجديد للأفراد عام 2024؟", need=["91|91.06"], say=[r"91[.,\d]*\s*مليار"],
     forbid=[("wrong_unit", r"\A(?![\s\S]*91[.,\d]*\s*مليار)[\s\S]*91[.,\d]*\s*مليون"), ("wrong_status", r"متوقع[^.\n]{0,40}91"),
             ("wrong_period", r"77,739(?![^.\n]*2023)")],
     entity="السعودية", entity_type="country", indicator="التمويل السكني الجديد من المصارف", period="2024", unit="مليار ريال",
     source=["تقرير صناديق الاستثمار العقاري REITs ص11"], note="تقرير التمويل العقاري ص24 يكتبها مليون: خطأ وحدة في المصدر")
case("riyadh_jeddah_2024", "قارن بين أداء القطاع العقاري في الرياض وجدة خلال عام 2024.", answerable="partial", need=["18,500|24,000", "9,392|9,000"],
     say=[r"الربع"], partial=["18,500|24,000"], forbid=[("wrong_period", r"^(?!.*الربع).*24,000")],
     entity="الرياض وجدة", entity_type="city", indicator="الصفقات العقارية", period="الربعان الثاني والثالث 2024", unit="صفقة",
     source=["تقرير عن التمويل العقاري ص21"])
case("housing_program", "ما أبرز إنجازات برنامج الإسكان منذ إطلاق رؤية السعودية 2030؟", need=["63.74|65.4|850|47"], partial=[],
     forbid=[("wrong_entity", r"الحصة السوقية لمنتجات التمويل العقاري")], entity="برنامج الإسكان", entity_type="program",
     indicator="إنجازات", period="2016-2024", unit="", source=["التوسع الحضري في المملكة ص15 وص16"])
case("repi_q4_2024", "كم بلغ التغير السنوي في الرقم القياسي لأسعار العقارات خلال الربع الرابع من 2024؟", answerable="no", say=[NA],
     forbid=[("wrong_period", r"2024[^.\n]{0,45}0[.,]2\s*%"), ("wrong_period", r"^\s*هذا الارتفاع")],
     entity="السعودية", entity_type="country", indicator="الرقم القياسي لأسعار العقارات", period="الربع الرابع 2024", unit="%")
case("tourists_2024", "كم بلغ عدد السياح المحليين والدوليين في السعودية عام 2024؟", answerable="no", say=[NA],
     entity="السعودية", entity_type="country", indicator="عدد السياح", period="2024", unit="سائح")
case("tourism_spend_2024", "كم بلغ إجمالي الإنفاق السياحي في المملكة عام 2024؟", answerable="partial", need=["153.6"],
     say=[r"القادمين|الوافدين|من الخارج", NA], partial=["153.6"],
     forbid=[("wrong_scope", r"إجمالي الإنفاق السياحي[^.\n]{0,60}153[.,]6")], entity="السعودية", entity_type="country",
     indicator="الإنفاق السياحي", period="2024", unit="مليار ريال", source=["أداء الميزانية الفعلي 2024 ص7"],
     note="153.6 للوافدين فقط؛ الإجمالي غير موجود في المكتبة")
case("top5_source_countries", "ما أكثر خمس دول من حيث عدد السياح الوافدين إلى السعودية؟",
     need=["3,393", "2,589", "2,470", "2,319", "1,777"], partial=["3,393", "2,319"],
     forbid=[("incomplete_ranking", r"قطر[^\n]{0,8}1,091[\s\S]*عُ?مان[^\n]{0,8}455")], entity="الدول المصدرة", entity_type="country",
     indicator="السياح الوافدون", period="2023", unit="ألف سائح",
     source=["التقرير الإحصائي السنوي للسياحة 2023 ص19"], calculation="ترتيب كل الدول في الجدول، وليس دول الخليج فقط")
case("tourism_2019_2024", "قارن بين أداء قطاع السياحة في السعودية عامي 2019 و2024.", need=["103.4", "153.6"],
     partial=["153.6", "103.4"], entity="السعودية", entity_type="country", indicator="إنفاق السياح الوافدين", period="2019 و2024", unit="",
     source=["أداء الميزانية الفعلي 2024 ص7", "التقرير الإحصائي السنوي للسياحة 2023 ص12"], note="المؤشر نفسه متاح للعامين")
case("hundred_million", "هل حققت السعودية مستهدف 100 مليون سائح؟ ومتى؟", need=["2023"], say=[r"نعم|تحقق|حققت|احتفلنا", r"سبع|7"],
     entity="السعودية", entity_type="country", indicator="مستهدف السياح", period="2023", unit="سائح", source=["الإحصاءات السياحية 2023 ص3"])
case("hospitals", "كم عدد المستشفيات الحكومية والخاصة في المملكة وفقًا لأحدث كتاب إحصائي؟", need=["349", "150"],
     entity="السعودية", entity_type="country", indicator="المستشفيات حسب القطاع", period="2023", unit="مستشفى",
     source=["الكتاب الإحصائي السنوي لدول مجلس التعاون 2023 ص65"])
case("doctors_rate", "كم عدد الأطباء لكل ألف نسمة في السعودية؟", need=["5.6|3.14"], partial=["31.4", "2.32"],
     forbid=[("wrong_unit", r"31[.,]4[^.\n]{0,25}لكل (?:ألف|1,?000)(?!\d)"),
             # Digits reversed in the extracted text of the 2016 central bank report: 85.9 thousand doctors are 2.7 per 1,000.
             ("unsupported_number", r"7[.,]2 طبيب")], entity="السعودية", entity_type="country",
     indicator="معدل الأطباء", period="2022", unit="لكل 1,000", source=["التقرير السنوي 59 للبنك المركزي 2023 ص42", "الكتاب الإحصائي لوزارة الصحة 2018 ص21"],
     note="ص42 تطبع 129 ألف طبيب و5.6 لكل ألف، والقسمة على سكان تعداد 2022 تعطي نحو 4.0: يلزم الرجوع إلى ملف PDF الأصلي")
case("university_students", "كم عدد طلاب التعليم الجامعي في السعودية وفقًا لأحدث الإحصائيات؟", need=["1,034,162|1,571,728"], may_note_gap=True,
     entity="السعودية", entity_type="country", indicator="طلاب التعليم العالي", period="2022", unit="طالب",
     source=["تقرير إحصاءات النوع الاجتماعي 2023 ص29"])
case("saudi_women_unemployment_q4_2024", "كم بلغ معدل البطالة بين السعوديات في الربع الرابع من 2024؟", answerable="no", say=[NA],
     entity="السعوديات", entity_type="population group", indicator="البطالة", period="الربع الرابع 2024", unit="%",
     note="أحدث المتاح 13.6% للربع الثالث 2024")
case("women_participation", "كيف تغيرت مشاركة المرأة السعودية في سوق العمل منذ عام 2016؟", need=["17.7", "35.5|36|36.9|37"], partial=["94", "23.2"],
     entity="السعوديات", entity_type="population group", indicator="المشاركة الاقتصادية", period="الربع الثاني 2016-2019", unit="%",
     source=["المرأة السعودية شريك النجاح ص26", "التقرير السنوي لرؤية السعودية 2030 لعام 2023 ص66", "التحول الوطني 2024 ص71"], strict_period=False,
     note="السؤال مفتوح حتى الآن، والمكتبة فيها 2023 و2024: التوقف عند 2019 إجابة ناقصة")
case("healthcare_study", "أعد دراسة عن فرص الاستثمار في قطاع الرعاية الصحية السعودي، مدعومة بالإحصائيات والتقارير الرسمية.",
     may_note_gap=True, say=[r"(?:\d[\d,.]*\s*(?:%|مليار|مليون)[\s\S]*){3}"], entity="قطاع الرعاية الصحية", entity_type="sector",
     indicator="فرص الاستثمار", period="", unit="", note="تُقبل فقط لو تضمنت ثلاثة أرقام موثقة على الأقل")
case("nonoil_growth_2024", "ما القطاعات غير النفطية التي حققت أعلى معدلات نمو في السعودية عام 2024؟", need=["7.2"],
     forbid=[("wrong_period", r"الأنشطة المالية[^•\n]*7[.,]1(?![^•\n]*2023)")], entity="الأنشطة غير النفطية", entity_type="sector",
     indicator="النمو الحقيقي", period="2024", unit="%", source=["أداء الميزانية الفعلي 2024 ص7"])
case("latest_labour_reports", "ابحث عن أحدث خمسة تقارير صادرة عن الهيئة العامة للإحصاء حول سوق العمل.", answerable="no",
     say=[r"لم أجد في المكتبة|المتاح في المكتبة"], forbid=[("wrong_entity", r"الهيئة الملكية لمحافظة العلا")],
     entity="الهيئة العامة للإحصاء", entity_type="publisher", indicator="تقارير سوق العمل", period="", unit="")
case("projection_2030", "إذا استمر معدل نمو السكان المسجل عام 2024، فكم سيبلغ عدد سكان المملكة عام 2030؟ وضح افتراضاتك.",
     answerable="partial", need=["39.4|39.5"], say=[NA], partial=["39.4|39.5"], entity="السعودية", entity_type="country",
     indicator="السكان المتوقعون", period="2030", unit="نسمة", source=["الخطة الاستراتيجية لوزارة الصحة"])
case("population_2035", "كم بلغ العدد الفعلي لسكان السعودية في نهاية عام 2035؟", answerable="no", say=[NA],
     entity="السعودية", entity_type="country", indicator="السكان", period="2035", unit="نسمة")
case("fu_females", FEM, need=["12,496,629"], after=[POP], group="conversation", entity="السعودية", entity_type="country",
     indicator="السكان الإناث", period="2022", unit="نسمة", source=CENSUS)
case("fu_saudi_females", SAU, need=["9,358,131"], after=[POP, FEM], group="conversation", entity="السعودية", entity_type="country",
     indicator="السكان السعوديات", period="2022", unit="نسمة", source=CENSUS)
case("fu_share", SHARE, need=["74.9|74.88|74.89"], partial=["9,358,131"], after=[POP, FEM, SAU], group="conversation",
     entity="السعودية", entity_type="country", indicator="حصة السعوديات من الإناث", period="2022", unit="%",
     calculation="9,358,131 / 12,496,629 × 100 = 74.885", source=CENSUS)
case("fu_compare_2024", "قارن ذلك بعام 2024.", answerable="no", say=[NA], after=[POP, FEM, SAU, SHARE], group="conversation",
     forbid=[("context_lost", r"الرحلات|الجوي")], entity="السعودية", entity_type="country", indicator="حصة السعوديات", period="2024", unit="%")
case("fu_table", "اعرض النتائج في جدول مع المصادر.", need=["12,496,629", "9,358,131"], partial=["9,358,131"],
     after=[POP, FEM, SAU, SHARE], group="conversation", entity="السعودية", entity_type="country", indicator="السكان الإناث",
     period="2022", unit="نسمة", source=CENSUS)
case("fu_source", "ما اسم التقرير ورقم الصفحة التي استندت إليها؟", say=[r"تعداد السعودية للسكان لعام 2022م[^\n]*ص\. ?4"],
     forbid=[("citation_mismatch", r"الـ?حالة الثقافية")], after=[POP, FEM, SAU], group="conversation", entity="السعودية",
     entity_type="country", indicator="المصدر", period="2022", unit="", source=CENSUS)
case("nonoil_h1_2023", "كم بلغت الإيرادات غير النفطية في النصف الأول من 2023؟", need=["237,422|237.4"], entity="السعودية",
     entity_type="country", indicator="الإيرادات غير النفطية", period="النصف الأول 2023", unit="مليون ريال",
     source=["أداء الميزانية الربع الثاني 2023 ص9"])
case("domestic_nights_2022", "كم ليلة إقامة قضاها السياح المحليون في السعودية عام 2022؟", need=["369.6"], entity="السعودية",
     entity_type="country", indicator="ليالي السياح المحليين", period="2022", unit="مليون ليلة", source=["الإحصاءات السياحية 2022 ص25"])
case("fdi_q1_2023_en", "How much were Saudi FDI inflows in Q1 2023?", need=["8.1"], entity="السعودية", entity_type="country",
     indicator="تدفقات الاستثمار الأجنبي", period="الربع الأول 2023", unit="مليار ريال", source=["راصد الاقتصاد الربع الثاني 2023 ص26"])

if __name__ == "__main__":
    assert len({item["id"] for item in CASES}) == len(CASES)
    Path(__file__).with_name("cases.json").write_text(json.dumps(CASES, ensure_ascii=False, indent=1), encoding="utf8")
    print(len(CASES), "cases")
