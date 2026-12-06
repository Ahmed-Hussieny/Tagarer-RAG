#!/usr/bin/env python3
"""Generate the fictional Najd Logistics Holding corpus used by the scenario.

Everything here is invented: Najd Logistics Holding, its subsidiaries, competitors,
the regulator (National Freight Regulatory Authority, NFRA) and the market research
firm (Ridge Analytics Partners) do not exist. Figures are internally consistent on
purpose so ground_truth.json can be graded against them.

Run once:  python scripts/scenario/build_corpus.py
Writes into scripts/scenario/corpus/ (generated files are overwritten).
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent / "corpus"

TEXT: dict[str, str] = {}

TEXT["board_minutes_2026_q2_en.md"] = """# Board of Directors - Minutes of Meeting

**Company:** Najd Logistics Holding (NLH)
**Date:** 20 July 2026
**Attendees:** Tariq Al-Mansouri (Chairman), Khaled Nasser (CEO), Huda Bin Saleh (CFO), Mona Qasim (Board Secretary)

## Item 1 - Q2 2026 preliminary results
The CFO presented the preliminary Q2 2026 results: group revenue of SAR 412.6 million and group EBITDA of SAR 71.9 million.
The Board noted that the figures are preliminary and subject to the month-end accrual review.

## Item 2 - Dammam cold storage expansion (Najd Cold Chain Co.)
The Board approved capital expenditure of **SAR 42.0 million** for Phase 2 of the Dammam cold storage expansion,
adding 6,000 pallet positions. Commissioning is targeted for Q1 2027.

## Item 3 - Market position
Management estimates that Najd Logistics Holding holds a **16.1%** share of the Saudi road freight market.
The Board asked management to reconcile this estimate against third-party market data before the next meeting.

## Item 4 - Jeddah warehouse lease
Management will open renewal discussions for Jeddah Dry Store 3 ahead of the non-renewal notice deadline.

## Item 5 - Dammam temperature incident
The Board requested a full written post-incident review of the 14 May 2026 temperature excursion at the Dammam hub.

## Action items
- CFO: deliver revised Q2 figures after the accrual review.
- CEO: confirm Phase 2 contractor shortlist by 31 August 2026.
- Board Secretary: circulate these minutes within five working days.
"""

TEXT["board_minutes_2026_q2_ar.txt"] = """محضر اجتماع مجلس إدارة مجموعة نجد اللوجستية القابضة
التاريخ: ٢٠ يوليو ٢٠٢٦
الحضور: رئيس المجلس، الرئيس التنفيذي، المدير المالي، أمينة المجلس

البند الأول: الأداء المالي
استعرض المجلس النتائج الأولية للربع الثاني من عام ٢٠٢٦، وقرر إحالتها إلى المراجعة النهائية بعد تسوية المستحقات.

البند الثاني: شراء الشاحنات المبردة
وافق المجلس على شراء ٣٥ شاحنة مبردة لشركة نجد للسلسلة المبردة، بقيمة إجمالية قدرها ٣٨٫٥ مليون ريال.

البند الثالث: توزيعات الأرباح
أقر المجلس توزيع أرباح مرحلية بقيمة ٠٫٤٠ ريال للسهم الواحد.

البند الرابع: التوطين والتوظيف
أوصى المجلس بتوظيف ١٢٠ مواطناً سعودياً في مراكز الشحن خلال الربع الرابع من عام ٢٠٢٦.

البند الخامس: حادثة الدمام
طلب المجلس من الإدارة إعداد تقرير شامل عن حادثة ارتفاع درجة الحرارة في مركز الدمام بتاريخ ١٤ مايو ٢٠٢٦.
"""

TEXT["q2_2026_quarterly_report_preliminary_en.txt"] = """NAJD LOGISTICS HOLDING - Q2 2026 QUARTERLY REPORT (PRELIMINARY)
Issued: 28 July 2026
Status: PRELIMINARY - superseded by the revised report dated 19 August 2026

Group summary (SAR million)
  Group revenue ............ 412.6
  Group EBITDA ............. 71.9

Segment revenue (SAR million)
  Najd Freight Co. ......... 274.1
  Najd Cold Chain Co. ...... 99.8
  Najd Warehousing Co. ..... 56.3
  Eliminations ............. -17.6
  Holding costs (EBITDA) ... -2.9

Najd Freight Co. EBITDA: 39.7 (preliminary).
Figures are subject to the month-end accrual review.
"""

TEXT["q2_2026_quarterly_report_revised_en.md"] = """# Najd Logistics Holding - Q2 2026 Quarterly Report (REVISED)

**Issued:** 19 August 2026
**Supersedes:** the preliminary Q2 2026 report dated 28 July 2026. Use the figures in this document.

## Why the figures changed
A duplicate fuel-surcharge accrual of **SAR 14.4 million** booked at Najd Freight Co. in June 2026 was reversed
during the accrual review. Revenue and EBITDA of Najd Freight Co. were reduced accordingly.

## Group results (SAR million)

| Metric | Preliminary (28 Jul 2026) | Revised (19 Aug 2026) |
|---|---|---|
| Group revenue | 412.6 | **398.2** |
| Group EBITDA | 71.9 | **66.4** |
| Group net income | n/a | 30.4 |

## Segment results (revised, SAR million)

| Segment | Revenue | EBITDA | Net income |
|---|---|---|---|
| Najd Freight Co. | 259.7 | 34.2 | 16.0 |
| Najd Cold Chain Co. | 99.8 | 20.1 | 7.2 |
| Najd Warehousing Co. | 56.3 | 15.0 | 9.4 |
| Eliminations | -17.6 | - | - |
| Holding costs | - | -2.9 | -2.2 |

Najd Freight Co. EBITDA was 39.7 in the preliminary report and is 34.2 after revision.
"""

TEXT["competitor_hijaz_express_profile_en.md"] = """# Competitor Profile: Hijaz Express Logistics

**Headquarters:** Jeddah, Saudi Arabia
**Segment:** Road freight, general cargo and refrigerated transport
**Chief Executive:** Nasser Al-Zahrani

## Key facts
- FY2025 revenue: **SAR 1.84 billion**
- Heavy truck fleet: 1,900 vehicles
- Market share: see the Ridge Analytics market review (2026)

## Strategy
Hijaz Express has announced its intention to enter the Dammam refrigerated transport and cold chain market in **2027**,
starting with a 4,000 pallet-position facility. Analysts view this as a direct challenge to Najd Cold Chain Co. in the
Eastern Province.

## Risks noted by analysts
- Driver recruitment in the Eastern Province
- Fuel price pass-through renegotiations with large shippers
"""

TEXT["saudi_cold_storage_outlook_ar.md"] = """# توقعات سوق التخزين المبرد ٢٠٢٦–٢٠٣٠

- من المتوقع أن يصل الطلب على مواقع التخزين المبرد (منصات الشحن) إلى ٢٫٦ مليون موقع بحلول عام ٢٠٣٠.
- يُتوقع أن تكون منطقة الدمام الأسرع نمواً بنسبة ٣٨٪ خلال الفترة من ٢٠٢٦ إلى ٢٠٣٠.
- معدل النمو السنوي المركب المتوقع للسوق ٩٫١٪ للفترة نفسها، بحسب تقدير شركة ريدج للتحليلات.
- تبقى الشاحنات المبردة وسعة التخزين البارد عنق الزجاجة الرئيسي أمام شركات النقل في المنطقة الشرقية.
"""

TEXT["customer_sla_standard_v4_en.md"] = """# Customer Service Level Agreement - Standard Contract v4

**Applies to:** Najd Freight Co. road freight contracts
**Effective date:** 1 October 2025

## 1. On-time delivery commitment
Najd Freight Co. commits to an on-time delivery rate of **95.0%** per calendar quarter, measured across all
consignments delivered under the contract.

## 2. Service credits
If the quarterly on-time delivery rate falls below the commitment in clause 1, the customer is entitled to a
service credit of **3%** of the quarterly fees for the affected contract.

## 3. Credit cap
Total service credits in any calendar quarter shall not exceed **10%** of the quarterly fees.

## 4. Measurement
On-time delivery is measured against the agreed delivery window in the consignment note.
"""

TEXT["nfra_circular_2026_07_ar.txt"] = """الهيئة الوطنية لتنظيم النقل البري للبضائع
تعميم رقم: NFRA-C-2026-07
تاريخ الإصدار: ٥ يوليو ٢٠٢٦
الموضوع: متطلبات حفظ سجلات درجات الحرارة لناقلي السلسلة المبردة

أولاً: يلتزم الناقل المرخص بتسجيل درجة حرارة وحدات التبريد في المركبات والمستودعات المبردة كل ٥ دقائق على الأقل.
ثانياً: يجب على الناقل الاحتفاظ بسجلات درجات الحرارة مدة ٣٦ شهراً على الأقل. ويبدأ سريان هذا الحكم اعتباراً من ١ يناير ٢٠٢٧.
ثالثاً: تُفرض غرامة قدرها ٥٠٬٠٠٠ ريال عن كل مخالفة لأحكام هذا التعميم.
رابعاً: تُطبق أحكام هذا التعميم على جميع الناقلين المرخصين في فئة السلسلة المبردة.
"""

TEXT["cold_chain_incident_summary_ar.md"] = """# ملخص حادثة الدمام - ١٤ مايو ٢٠٢٦

## الوقائع
- تم تسجيل الإنذار الحراري الساعة ٠٢:١٠ صباحاً في منطقة التبريد DM-2.
- لم يُقرأ الإنذار إلا بعد ١٥٥ دقيقة، أي في الساعة ٠٤:٤٥ صباحاً.
- بلغت أعلى درجة حرارة مسجلة ٩٫٨ درجة مئوية، مقابل النطاق المعتمد من ٢ إلى ٤ درجات.

## السبب الفني
- تعطّل الريليه RLY-740 المسؤول عن تشغيل ضاغط التبريد، بعد انقطاع قصير في التيار الكهربائي.

## الإجراءات
- استبدال الريليه RLY-740 في الوحدات الثماني عشرة المماثلة.
- رفع الإنذارات الحرارية إلى مناوب الطوارئ خلال ١٥ دقيقة.

## الأثر
- أُتلفت ١١ منصة من منتجات الألبان، والمطالبة التأمينية قيد الدراسة.
"""

TEXT["competitor_gulf_bridge_financials_en.csv"] = """company,fiscal_year,period,metric,value_sar_million
Gulf Bridge Carriers,FY2025,Q1,revenue,262.0
Gulf Bridge Carriers,FY2025,Q2,revenue,271.5
Gulf Bridge Carriers,FY2025,Q3,revenue,283.9
Gulf Bridge Carriers,FY2025,Q4,revenue,301.0
Gulf Bridge Carriers,FY2025,FY,revenue,1118.4
Gulf Bridge Carriers,FY2025,Q1,ebitda,31.0
Gulf Bridge Carriers,FY2025,Q2,ebitda,33.4
Gulf Bridge Carriers,FY2025,Q3,ebitda,35.1
Gulf Bridge Carriers,FY2025,Q4,ebitda,39.7
Gulf Bridge Carriers,FY2025,FY,ebitda,139.2
"""

TEXT["quarterly_pnl_2026_q1_en.csv"] = """entity,revenue_sar_m,ebitda_sar_m,net_income_sar_m
Najd Freight Co.,268.4,41.2,18.6
Najd Cold Chain Co.,96.3,19.5,7.9
Najd Warehousing Co.,54.1,14.8,9.2
Eliminations,-21.0,0.0,0.0
Holding costs,0.0,-3.1,-2.4
Group total,397.8,72.4,33.3
"""

TEXT["quarterly_pnl_2026_q2_en.csv"] = """entity,revenue_sar_m,ebitda_sar_m,net_income_sar_m,basis
Najd Freight Co.,259.7,34.2,16.0,revised 2026-08-19
Najd Cold Chain Co.,99.8,20.1,7.2,revised 2026-08-19
Najd Warehousing Co.,56.3,15.0,9.4,revised 2026-08-19
Eliminations,-17.6,0.0,0.0,revised 2026-08-19
Holding costs,0.0,-2.9,-2.2,revised 2026-08-19
Group total,398.2,66.4,30.4,revised 2026-08-19
"""

TEXT["najd_freight_kpi_2026_q2_en.csv"] = """entity,metric,unit,value,period
Najd Freight Co.,heavy trucks operated (internal fleet register),count,1285,Q2 2026
Najd Freight Co.,drivers employed,count,1410,Q2 2026
Najd Freight Co.,on-time delivery rate,percent,94.8,Q2 2026
Najd Freight Co.,cost per km,SAR,2.31,Q2 2026
Najd Cold Chain Co.,reefer trucks,count,210,Q2 2026
Najd Cold Chain Co.,on-time delivery rate,percent,96.2,Q2 2026
Najd Warehousing Co.,occupied pallet positions,count,88400,Q2 2026
Najd Warehousing Co.,total pallet capacity,count,102000,Q2 2026
Najd Warehousing Co.,utilization,percent,86.7,Q2 2026
"""

DOCX_LEASE = [
    ("title", "Warehouse Lease Agreement - Jeddah Dry Store 3"),
    ("p", 'Landlord: Al-Rawabi Real Estate Co. (the "Landlord")'),
    ("p", "Tenant: Najd Warehousing Co., a subsidiary of Najd Logistics Holding (the \"Tenant\")"),
    ("p", "Premises: Jeddah Dry Store 3, Industrial Area 2, Jeddah, Kingdom of Saudi Arabia"),
    ("h", "1. Term"),
    ("p", "The lease commences on 1 March 2024 and expires on 28 February 2027, unless renewed under clause 4."),
    ("h", "2. Rent"),
    ("p", "The annual rent is SAR 1,250,000, payable quarterly in advance (SAR 312,500 per quarter)."),
    ("h", "3. Security deposit"),
    ("p", "The Tenant shall deposit SAR 125,000 with the Landlord, refundable within 30 days of expiry, less any agreed deductions."),
    ("h", "4. Renewal option and notice"),
    ("p", "The Tenant has one option to renew the lease for a further three (3) years. On renewal, the annual rent increases by 5%."),
    ("p", "To exercise its non-renewal right, either party must give written notice at least 90 days before expiry, i.e. no later than 30 November 2026."),
    ("h", "5. Maintenance"),
    ("p", "The Landlord maintains the building structure and roof. The Tenant maintains racking, forklifts and internal fittings."),
    ("h", "6. Governing law"),
    ("p", "This agreement is governed by the laws of the Kingdom of Saudi Arabia. Disputes are subject to the courts of Jeddah."),
]


def build_pdfs() -> None:
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()

    def doc(path: Path, title: str) -> SimpleDocTemplate:
        return SimpleDocTemplate(str(path), pagesize=(595, 842), title=title, author="Scenario fixture")

    d = doc(OUT / "cold_chain_incident_postmortem_2026_05_en.pdf", "Post-Incident Review Dammam 2026-05-14")
    story = [
        Paragraph("Post-Incident Review: Dammam Hub Temperature Excursion", styles["Title"]),
        Paragraph("Date of incident: 14 May 2026 | Site: Dammam hub, Najd Cold Chain Co. | Zone: DM-2", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("1. Summary", styles["Heading2"]),
        Paragraph(
            "A reefer zone in the Dammam hub (set point 2-4 degrees C) exceeded its temperature limit. The peak recorded "
            "temperature was 9.8 degrees C. The temperature alarm triggered at 02:10 and was first acknowledged at 04:45.",
            styles["Normal"],
        ),
        Paragraph("2. Impact", styles["Heading2"]),
        Paragraph(
            "Eleven (11) pallets of dairy products were written off. The estimated financial loss is SAR 318,000. "
            "An insurance claim has been lodged and is pending assessment.",
            styles["Normal"],
        ),
        Paragraph("3. Root cause", styles["Heading2"]),
        Paragraph(
            "A short power dip caused the refrigeration controller (firmware version 3.2.1) to fail to restart the "
            "compressor cycle. The vendor advisory confirms this firmware behaviour.",
            styles["Normal"],
        ),
        Paragraph("4. Corrective actions", styles["Heading2"]),
    ]
    for item in [
        "Upgrade controller firmware to version 3.2.4 on all 18 reefer units at Dammam (completed 30 June 2026).",
        "Escalate unacknowledged temperature alarms to the on-call supervisor within 15 minutes.",
        "Add a weekly alarm-acknowledgement audit to the cold chain operations review.",
    ]:
        story.append(Paragraph("- " + item, styles["Normal"]))
    d.build(story)

    d = doc(OUT / "ridge_market_review_2026_en.pdf", "Saudi Road Freight and Cold Chain Market Review 2026")
    rows = [
        ["Operator (road freight)", "Share 2026 (est.)", "Notes"],
        ["Hijaz Express Logistics", "18.7%", "Largest national network"],
        ["Najd Logistics Holding", "14.2%", "Ridge estimate from registration data"],
        ["Gulf Bridge Carriers", "9.5%", "Strong in Eastern Province"],
        ["Other operators", "57.6%", "Fragmented regional carriers"],
    ]
    table = Table(rows, colWidths=[220, 110, 200])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ]))
    story = [
        Paragraph("Saudi Road Freight and Cold Chain Market Review 2026", styles["Title"]),
        Paragraph("Published by Ridge Analytics Partners, 2 September 2026. Fictional research firm.", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("1. Market size", styles["Heading2"]),
        Paragraph("The Saudi road freight market was valued at SAR 9.8 billion in 2025.", styles["Normal"]),
        Paragraph("2. Market shares", styles["Heading2"]),
        table,
        Spacer(1, 12),
        Paragraph("3. Cold chain outlook", styles["Heading2"]),
        Paragraph("The cold chain segment is forecast to grow at a compound annual growth rate of 9.1 percent over 2026-2030.", styles["Normal"]),
        Paragraph("4. Fleet estimates", styles["Heading2"]),
        Paragraph(
            "Ridge estimates Najd Logistics Holding's heavy truck fleet at 1,240 vehicles as of June 2026, derived from "
            "vehicle registration data. This excludes vehicles under short-term hire.",
            styles["Normal"],
        ),
    ]
    d.build(story)


def build_docx() -> None:
    from docx import Document

    doc = Document()
    for kind, text in DOCX_LEASE:
        if kind == "title":
            doc.add_heading(text, level=0)
        elif kind == "h":
            doc.add_heading(text, level=1)
        else:
            doc.add_paragraph(text)
    doc.core_properties.author = "Scenario fixture"
    doc.save(str(OUT / "warehouse_lease_jeddah_store3_en.docx"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in TEXT.items():
        (OUT / name).write_text(body, encoding="utf-8")
    build_docx()
    build_pdfs()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    total = sum(p.stat().st_size for p in files)
    print(f"Wrote {len(files)} files to {OUT} ({total / 1024:.1f} KB)")
    for p in files:
        print(f"  {p.name}  {p.stat().st_size} B")


if __name__ == "__main__":
    main()
