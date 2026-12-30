"""How often the claim checks reject a true sentence or accept a falsified one. No model is involved.

    ENVIRONMENT=test python evaluation/regression/guard_bench.py [--code DIR]

For each question of retrieval_bench.json, the sentence that prints the reference value on the reference
page is used as the answer. It must be accepted. Then the value, and separately a year, is changed: both
must be rejected. The checks were not written against these sentences.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--code", default=str(HERE.parents[1]))
parser.add_argument("--show", action="store_true")
options = parser.parse_args()
os.environ.setdefault("ENVIRONMENT", "test")
sys.path.insert(0, options.code)
from app.core import library_store as library, rag  # noqa: E402

NUMBER = re.compile(r"\d[\d,٬٫.]*")


def page(doc, number):
    words = []
    for row in library.full_report(doc):
        if row["source_page"] == number:
            incoming = row["text"].split()
            words.extend(incoming[20:] if words[-20:] == incoming[:20] else incoming)
            title = row["document_title"]
    return (" ".join(words), title) if words else (None, None)


def bump(figure):
    """Change the first digit, keeping the shape of the number."""
    return ("2" if figure[0] != "2" else "3") + figure[1:]


tally = {}
for case in json.loads((HERE.parent / "retrieval_bench.json").read_text(encoding="utf8")):
    text, title = page(case["doc"], case["page"])
    value = case["need"][0]
    if not text or value not in text:
        continue
    sentence = next((part for part in re.split(r"(?<=[.!؟])\s+", text) if value in part), "")
    if not 20 <= len(sentence) <= 420:
        continue  # a flattened table is not a sentence a model would write
    context = [rag.Context(text=text, document_id="gold", chunk_index=0, score=1.0, document_title=title)]
    body = sentence.rstrip(" .")
    variants = {"true": body, "wrong value": body.replace(value, bump(value), 1)}
    year = re.search(r"(?<!\d)20[0-2]\d(?!\d)", body)
    if year:
        variants["wrong year"] = body.replace(year[0], str(int(year[0]) - 7))
    counts = tally.setdefault(case["split"], {})
    for name, claim in variants.items():
        rejected = rag._has_unsupported_numeric_claim(f"{claim} [Doc 1].", case["question"], context)
        good = rejected != (name == "true")
        total = counts.setdefault(name, [0, 0])
        total[0] += good
        total[1] += 1
        if options.show and not good:
            problems = [item.problem for item in rag._check_claims(f"{claim} [Doc 1].", case["question"], context) if not item.supported]
            print(case["id"], case["split"], name, problems, "|", claim[:260])
for split, counts in tally.items():
    print(split, {name: f"{good}/{total}" for name, (good, total) in counts.items()})
