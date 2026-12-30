"""Measure evidence retrieval without any paid model call.

    cd code/backend && ENVIRONMENT=test python evaluation/run_retrieval_bench.py LABEL

Runs the real rag_query() path. The language model is stubbed and the native
PostgreSQL lane is off, so the score is the text-library lane alone.

usable_ctx  every reference value is inside the text handed to the model
evid@k      the reference page, or a passage with all reference values, in the top k
Options: PAGE_INDEX_RETRIEVAL=1, PAGE_EVIDENCE_RETRIEVAL=1. Do not tune on "heldout".
"""
import asyncio
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
os.environ.setdefault("ENVIRONMENT", "test")
sys.path.insert(0, os.environ.get("BENCH_CODE", str(HERE.parent)))
from app.core import rag  # noqa: E402
from app.core.report_library import norm  # noqa: E402

captured = {}
assemble = rag.assemble_context


def plain(text):
    text = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", norm(text))
    return re.sub(r"(?<=\d)[٫,](?=\d{1,2}(?!\d))", ".", text)


def has(need, text):
    text = plain(text)
    return all(re.search(r"(?<![\d.])" + re.escape(plain(v)) + (r"(?!\d)" if plain(v)[-1].isdigit() else ""), text)
               for v in need)


def record(results, max_tokens=3000):
    text, contexts = assemble(results, max_tokens=max_tokens)
    captured["candidates"] = [(r["document_id"], r.get("source_page"), r["text"]) for r in results]
    captured["contexts"] = [(c.document_id, c.source_page, c.text) for c in contexts]
    return text, contexts


async def no_native(**_):
    return []


async def no_model(**_):
    return {"answer": "لم أجد [Doc 1].", "usage": {}}


async def main(label):
    rag.assemble_context, rag.hybrid_search, rag.generate_answer = record, no_native, no_model
    rows = []
    for case in json.loads((HERE / "retrieval_bench.json").read_text(encoding="utf8")):
        captured.clear()
        started = time.time()
        result = await rag.rag_query(case["question"], user_id="bench")
        need, gold = case["need"], (case["doc"], case["page"])
        distinctive = len(need) > 1 or len(re.sub(r"\D", "", need[0])) >= 4
        candidates, contexts = captured.get("candidates", []), captured.get("contexts", [])
        row = {k: case[k] for k in ("id", "split", "sector", "type", "lang", "question")}
        row.update(ms=round((time.time() - started) * 1000), direct="contexts" not in captured)
        if row["direct"]:
            row["mode"] = ("direct_ok" if has(need, result["answer"])
                           else "direct_other" if result["sources"] else "direct_abstain")
            row["answer"] = result["answer"][:300]
        row["doc_rank"] = next((i for i, c in enumerate(candidates, 1) if c[0] == gold[0]), None)
        row["evidence_rank"] = next((i for i, c in enumerate(candidates, 1)
                                     if c[:2] == gold or distinctive and has(need, c[2])), None)
        row["context_rank"] = next((i for i, c in enumerate(contexts, 1)
                                    if (c[:2] == gold or distinctive) and has(need, c[2])), None)
        rows.append(row)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{label}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8")
    for split in ("dev", "heldout"):
        part = [r for r in rows if r["split"] == split]
        def share(key, top=99):
            return sum((r[key] or 999) <= top or r.get("mode") == "direct_ok" for r in part) / len(part)
        mrr = sum(1 / r["evidence_rank"] if r["evidence_rank"] else float(r.get("mode") == "direct_ok") for r in part)
        times = sorted(r["ms"] for r in part)
        print(f"{label:14}{split:8} n={len(part)} doc@10={share('doc_rank', 10):.1%} evid@5={share('evidence_rank', 5):.1%} "
              f"evid@10={share('evidence_rank', 10):.1%} usable_ctx={share('context_rank'):.1%} MRR={mrr / len(part):.3f} "
              f"wrong_direct={sum(r.get('mode') == 'direct_other' for r in part)} "
              f"p50={statistics.median(times):.0f}ms p95={times[int(.95 * (len(part) - 1))]}ms")


asyncio.run(main(sys.argv[1]))
