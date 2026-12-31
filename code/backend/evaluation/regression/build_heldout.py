"""Grading rules for the 68 benchmark questions, for replaying recorded outputs: python build_heldout.py

The benchmark lists every value of the reference passage, also ones the question does not ask for.
REVIEWED replaces them after each was read against its source page. These questions have been seen.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEWED = {
    "Q002": ["10"], "Q009": ["7.0|7"], "Q019": ["382"], "Q038": ["25"], "Q047": ["255"], "Q048": ["19"], "Q058": ["362"],
    "Q053": ["59|59,174|59.2", "0.9"], "Q092": ["743|743,400.8", "758|758,440.3"], "Q094": ["7.8|29.3"], "Q103": ["7"],
    "Q122": ["15.8"], "Q123": ["20.7|21,624,412|21.6|21,617,163"], "Q152": ["5.7"], "Q154": ["82"], "Q057": ["164.56|164.61"],
    "Q112": ["24.4", "74"], "Q143": ["410"], "Q119": ["4.6"],
    # Page 6 prints "46%" beside a 46.1 in the table; the complaints share is not asked for.
    "Q124": ["46|46.1"], "Q067": ["977"],
    # Only the asked amount and the asked share: growth and visitor counts beside them on the page are extras.
    "Q003": ["8.1"], "Q052": ["31"],
}
# The page prints the amount without a currency (read on page 40): saying so is part of a right answer.
NOTED = {"Q078"}
# The page prints a total and a rounded share, so any count is an estimate unless it is the published 21,624,412.
ESTIMATED = {"Q123": "21,617,163"}
# Printed figures from which the asked one follows in one step, for the evidence status (evidence.py).
OPERANDS = {"Q123": ["56,003,014", "38.6"], "Q057": ["61.2", "103.4"]}
# Their sources disagree with each other, so saying that no single figure is certain is part of a right answer.
CONFLICTING = {"Q094", "Q099", "Q137"}
# The report has no GCC total: 188.1 is Saudi Arabia and 8.6, the old reference, is Bahrain.
UNANSWERABLE = {"Q012": [("wrong_entity", r"(?i)gcc(?:(?!saudi)[^.]){0,90}(?:188[.,]1|(?<!\d)8[.,]6)")]}
NONE = r"غير متوف|غير متاح|لا (?:توجد|تتوفر|تذكر)|لم (?:أجد|يرد)|not (?:available|given|stated)|could not|couldn.t|do(?:es)? not"

rows = []
for case in json.loads((HERE.parent / "retrieval_bench.json").read_text("utf8")):
    if case["split"] != "heldout":
        continue
    ident = case["id"]
    rows.append(dict(id=ident, question=case["question"], conversation=[], answerable="no" if ident in UNANSWERABLE else "yes",
                     need=[] if ident in UNANSWERABLE else REVIEWED.get(ident, case["need"]), partial=[],
                     say=[NONE] if ident in UNANSWERABLE else [r"انخف|تراجع"] if ident == "Q103" else [],
                     forbid=[dict(tag=tag, pattern=pattern) for tag, pattern in UNANSWERABLE.get(ident, [])],
                     may_note_gap=ident in CONFLICTING | NOTED, verified_against="extracted_text",
                     **(dict(estimate=ESTIMATED[ident]) if ident in ESTIMATED else {}),
                     **(dict(operands=OPERANDS[ident]) if ident in OPERANDS else {}), reference=[[case["title"], case["page"]]]))
(HERE / "heldout_cases.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf8")
print(len(rows))
