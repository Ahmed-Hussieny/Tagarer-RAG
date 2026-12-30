"""Replay recorded production model outputs through the current pipeline on the real report library.

    ENVIRONMENT=test PAGE_INDEX_RETRIEVAL=1 python evaluation/regression/replay.py LABEL [--code DIR]

What is real: the library, retrieval, routing, the recorded wording of the production model, validation
and formatting. What is not: the model is NOT called, so this measures what the pipeline lets through,
not live answer accuracy. The passages the model cited are put back at the numbers it used. The recorded
trace keeps 600 characters; longer outputs are marked "truncated".
"""
import argparse
import asyncio
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("label")
parser.add_argument("--code", default=str(HERE.parents[1]))
parser.add_argument("--output", default=str(HERE / "results"))
options = parser.parse_args()
os.environ.setdefault("ENVIRONMENT", "test")
sys.path.insert(0, options.code)
sys.path.insert(1, str(HERE))
from app.core import library_store as library, rag  # noqa: E402
from app.core.report_library import norm  # noqa: E402
from grade import grade  # noqa: E402

real_assemble = rag.assemble_context
state = {}


@lru_cache(maxsize=None)
def catalog():
    with library.database() as db:
        return [(row["id"], norm(row["title"])) for row in db.execute("SELECT id,title FROM docs WHERE published=1")]


def evidence(spec):
    """The page a recorded answer cited, by page number or by a phrase printed on it."""
    wanted = norm(spec["title"])
    found = [ident for ident, title in sorted(catalog(), key=lambda item: len(item[1])) if wanted in title]
    assert found, spec
    rows = library.full_report(found[0])
    page = spec.get("page") or next((row["source_page"] for row in rows if norm(spec["contains"]) in norm(row["text"])), None)
    chosen = [row for row in rows if row["source_page"] == page] if page else [
        row for row in rows if "contains" in spec and norm(spec["contains"]) in norm(row["text"])][:1]
    assert chosen, spec
    words = []
    for row in chosen:  # passages of a page overlap by twenty words
        incoming = row["text"].split()
        words.extend(incoming[20:] if words[-20:] == incoming[:20] else incoming)
    return dict(chosen[0], text=" ".join(words))


def assemble(results, max_tokens=3000):
    text, contexts = real_assemble(results, max_tokens=max_tokens)
    state["retrieved"] = [dict(title=c.document_title, page=c.source_page, part=c.chunk_index) for c in contexts]
    for number, spec in state["docs"].items():
        _, fixed = real_assemble([evidence(spec)], max_tokens=6000)
        while len(contexts) < int(number):
            contexts.append(rag.Context(text="-", document_id=f"filler{len(contexts)}", chunk_index=0, score=0.0))
        # Passages are identified by document and chunk, so the retrieved copy must give way.
        for index, ctx in enumerate(contexts):
            if (ctx.document_id, ctx.chunk_index) == (fixed[0].document_id, fixed[0].chunk_index):
                contexts[index] = rag.Context(text="-", document_id=f"moved{index}", chunk_index=0, score=0.0)
        contexts[int(number) - 1] = fixed[0]
    return text, contexts


async def model(query, **_):
    state["calls"] += 1
    text = state["replies"].pop(0) if state["replies"] else state["last"]
    state["last"] = text
    return {"answer": text, "model": "recorded", "usage": {}}


async def no_native(**_):
    return []


async def main():
    rag.assemble_context, rag.generate_answer, rag.hybrid_search = assemble, model, no_native
    cases = {item["id"]: item for item in json.loads((HERE / "cases.json").read_text(encoding="utf8"))}
    live = {(row["round"], row["case"]): row for row in json.loads((HERE / "recorded/live.json").read_text(encoding="utf8"))}
    rows = []
    for item in json.loads((HERE / "recorded/model_outputs.json").read_text(encoding="utf8")):
        case = cases[item["case"]]
        history = []
        for question in case["conversation"]:
            history.append({"role": "user", "content": question})
            source = dict(evidence(dict(title="تقرير تعداد السعودية للسكان لعام 2022م", page=4)), page=4)
            history.append({"role": "assistant", "content": "-", "sources": [source]})
        replies = [item["raw"]] + ([item["repair"]] if item["repair"] else [])
        state.update(docs=item["docs"], replies=replies, last=item["raw"], calls=0, retrieved=[])
        started = time.time()
        result = await rag.rag_query(case["question"], user_id="replay", history=history or None)
        outcome, tags = grade(case, result["answer"])
        before = live.get((item["round"], item["case"]))
        rows.append(dict(id=item["id"], case=item["case"], round=item["round"], truncated=item["truncated"], origin="replay",
                         outcome=outcome, tags=tags, live_outcome=grade(case, before["answer"])[0] if before else None,
                         model_calls=state["calls"], ms=round((time.time() - started) * 1000), retrieved=state["retrieved"],
                         raw=item["raw"], answer=result["answer"],
                         sources=[[s["document_title"], s.get("page")] for s in result["sources"]]))
    out = Path(options.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{options.label}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8")
    tally = {}
    for row in rows:
        tally[row["outcome"]] = tally.get(row["outcome"], 0) + 1
    print(options.label, tally)


asyncio.run(main())
