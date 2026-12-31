"""Freeze the acceptance questions: python build.py CORPUS_FOLDER

Every reference figure must be printed on its page, in a document that no development question used. The file
is written only when all of them pass, together with a fingerprint: a change after the first paid run is visible.
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "regression"), str(HERE)]
from app.core.report_library import norm, parse  # noqa: E402
from grade import has  # noqa: E402
import questions  # noqa: E402

NA = (r"غير متوف|غير متاح|غير مذكور|غير موجود|لا (?:توجد|يوجد|تحتوي|تتوفر|يتوفر|تتضمن|يتضمن|يذكر|تذكر|يقدم|تقدم|تعرض|يعرض|أستطيع|يمكن|تكفي)|لم (?:أجد|يرد|أتمكن|أعثر|يبدأ)"
      r"|(?i:not (?:available|given|stated|provided)|cannot|could not|can.t|do(?:es)? not|no (?:data|figure|information))")
FILES = json.loads((HERE / "files.json").read_text("utf8"))


def main(corpus):
    regression = HERE.parent / "regression"
    seen = {norm(case["question"]) for name in ("cases.json", "heldout_cases.json") for case in json.loads((regression / name).read_text("utf8"))}
    bench = json.loads((HERE.parent / "retrieval_bench.json").read_text("utf8"))
    seen |= {norm(case["question"]) for case in bench}
    pages_used = {(case["doc"], case["page"]) for case in bench}
    documents, rows, faults = {}, [], []

    def report(number):
        if number not in documents:
            name = FILES[str(number)]
            documents[number] = parse((Path(corpus) / name).read_bytes(), name)
        return documents[number]

    def add(sector, kind, conversation, question, need, evidence, unit, answerable="yes", say=()):
        ident = f"A{len(rows) + 1:03d}"
        if norm(question) in seen and not conversation:
            faults.append(f"{ident}: asked before: {question}")
        proof = []
        for number, page, printed in evidence:
            document = report(number)
            text = document["pages"].get(page, "")
            faults.extend(f"{ident}: {figure} is not on page {page} of {document['title']}" for figure in printed if not has(figure, text))
            if (document["id"], page) in pages_used:
                faults.append(f"{ident}: page {page} of {document['title']} was used in development")
            proof.append(dict(doc=document["id"], title=document["title"], page=page, printed=printed))
        rows.append(dict(id=ident, question=question, conversation=conversation, answerable=answerable, group=kind, sector=sector, need=need, say=list(say),
                         partial=[], forbid=[], unit=unit, period="", evidence=proof, verified_against="extracted_text"))

    for sector, kind, question, need, evidence, unit in questions.FACTS:
        add(sector, kind, [], question, need, evidence, unit)
    for sector, before, question, need, evidence, unit in questions.FOLLOW:
        add(sector, "followup", before, question, need, evidence, unit)
    for sector, question in questions.NONE:
        add(sector, "unanswerable", [], question, [], [], "", "no", [NA])
    if faults:
        print(*faults, sep="\n")
        raise SystemExit(f"{len(faults)} faults, nothing written")
    body = json.dumps(rows, ensure_ascii=False, indent=1)
    (HERE / "cases.json").write_text(body, "utf8")
    (HERE / "FROZEN").write_text(hashlib.sha256(body.encode()).hexdigest() + "\n", "utf8")
    print(len(rows), "questions frozen", hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main(sys.argv[1])
