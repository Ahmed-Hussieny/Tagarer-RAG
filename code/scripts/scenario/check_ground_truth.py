#!/usr/bin/env python3
"""Offline self-check: ground_truth.json vs the generated corpus. No network, no backend.

Verifies that
  * ground_truth.json loads, ids are unique, types/langs are valid;
  * every expected_source exists in corpus/ (matched by exact filename);
  * every expected_fact appears in the named source files, or is a declared
    arithmetic derivation whose inputs do appear in the sources.

    python scripts/scenario/check_ground_truth.py
Exit code 1 on any problem.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grading import fact_found  # noqa: E402

CORPUS = HERE / "corpus"
VALID_TYPES = {"single-fact", "multi-doc", "arabic", "table-lookup", "temporal/superseded", "conflict-detection", "unanswerable"}

# Facts that are computed, not quoted: fact -> (components that must appear in the sources)
DERIVED = {
    "796.0": ["397.8", "398.2"],           # Q1 group revenue + Q2 revised group revenue
    "721.6": ["1.84", "1118.4"],           # Hijaz FY2025 (SAR 1.84bn) - Gulf Bridge FY2025
    "80.5": ["42.0", "38.5"],              # Dammam capex + reefer purchase
    "245": ["210", "35"],                  # reefer fleet 210 + 35 approved trucks
}


def read_text(path: Path) -> str:
    if path.suffix == ".pdf":
        from pypdf import PdfReader  # pypdf is in backend/requirements.txt

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    if path.suffix == ".docx":
        from docx import Document

        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8")


def main() -> int:
    problems: list[str] = []
    gt = json.loads((HERE / "ground_truth.json").read_text(encoding="utf-8"))["questions"]
    ids = [q["id"] for q in gt]
    if len(ids) != len(set(ids)):
        problems.append("duplicate question ids")
    corpus_files = {p.name: p for p in CORPUS.iterdir() if p.is_file()}
    corpus_text = {name: read_text(path) for name, path in corpus_files.items()}

    for q in gt:
        for key in ("id", "persona", "lang", "type", "question", "expected_facts", "expected_sources", "abstain"):
            if key not in q:
                problems.append(f"{q.get('id', '?')}: missing field {key}")
        if q.get("type") not in VALID_TYPES:
            problems.append(f"{q['id']}: bad type {q.get('type')}")
        if q.get("lang") not in ("en", "ar"):
            problems.append(f"{q['id']}: bad lang {q.get('lang')}")
        for src in q.get("expected_sources", []):
            if src not in corpus_files:
                problems.append(f"{q['id']}: expected_source not in corpus/: {src}")
        if q.get("abstain") and (q.get("expected_facts") or q.get("expected_sources")):
            problems.append(f"{q['id']}: unanswerable question must have no facts/sources")
        if q.get("type") == "unanswerable" and not q.get("abstain"):
            problems.append(f"{q['id']}: unanswerable type without abstain=true")
        sources = [s for s in q.get("expected_sources", []) if s in corpus_text]
        blob = "\n".join(corpus_text[s] for s in sources)
        for fact in q.get("expected_facts", []):
            if fact_found(fact, blob):
                continue
            comps = DERIVED.get(fact)
            if comps is None:
                problems.append(f"{q['id']}: fact {fact!r} not found in {q.get('expected_sources')}")
                continue
            # Derived facts: components must be in the sources and the sum/difference must hold.
            for c in comps:
                if not fact_found(c, blob):
                    problems.append(f"{q['id']}: derivation input {c!r} for {fact!r} not in sources")
    # Derivation arithmetic sanity
    assert abs(397.8 + 398.2 - 796.0) < 1e-9
    assert abs(1840 - 1118.4 - 721.6) < 1e-9 and abs(42.0 + 38.5 - 80.5) < 1e-9 and 210 + 35 == 245

    types = Counter(q["type"] for q in gt)
    langs = Counter(q["lang"] for q in gt)
    personas = Counter(q["persona"] for q in gt)
    print(f"questions: {len(gt)}  types: {dict(types)}")
    print(f"langs: {dict(langs)}  personas: {dict(personas)}")
    print(f"corpus files: {len(corpus_files)}")
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  - " + p)
        return 1
    print("OK: ground truth consistent with corpus")
    return 0


if __name__ == "__main__":
    sys.exit(main())
