"""Live answer accuracy: the real pipeline, library and model, with a separate key and a hard budget.

    bash backend/evaluation/live/run.sh             estimate only, nothing is spent
    bash backend/evaluation/live/run.sh --execute   run, stop before USD 1

The answer function is called directly: no HTTP route, account, credit, chat history, cache or query log
is involved, and the database connection is read only. Every outgoing request passes through Meter, which
replaces the credentials and refuses a request that could exceed the budget. Results are JSON lines on
stdout; previous results on stdin are counted against the budget and are not asked again.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
KEY = "TAQAREER_EVAL_OPENAI_API_KEY"
HOST = "https://api.openai.com/v1"
# USD per million tokens: input, output. Cached input is billed at the full price here, so spending is never understated.
PRICES = {"gpt-5.4-mini": (0.75, 4.50), "gpt-4o-mini": (0.15, 0.60), "text-embedding-3-small": (0.02, 0.0)}
LIMIT = 1.0


class BudgetReached(RuntimeError):
    pass


class Meter:
    """Stands in for httpx.Client.post. `send` performs the request; without it nothing leaves the process."""

    def __init__(self, budget, spent=0.0, key="", send=None, log=lambda row: None):
        self.budget, self.spent, self.key, self.send, self.log = budget, spent, key, send, log
        self.reserved, self.stopped, self.calls, self.lock = 0.0, "", [], threading.Lock()

    @staticmethod
    def ceiling(payload):
        price = PRICES[payload["model"]]
        size = len(json.dumps(payload, ensure_ascii=False).encode()) + 200  # a token is at least one byte
        return (size * price[0] + (payload.get("max_completion_tokens") or payload.get("max_tokens") or 0) * price[1]) / 1e6

    def post(self, client, url, *, json=None, headers=None, **_):
        import httpx

        if url not in (HOST + "/chat/completions", HOST + "/embeddings"):
            raise RuntimeError("The evaluation may only call the OpenAI API")
        request = httpx.Request("POST", url)
        if self.send is None:
            return httpx.Response(200, json=self.pretend(json), request=request)
        ceiling = self.ceiling(json)
        with self.lock:
            if self.stopped or self.spent + self.reserved + ceiling > self.budget:
                self.stopped = self.stopped or "budget"
                raise BudgetReached(self.stopped)
            self.reserved += ceiling
        cost, data = ceiling, {}  # an unanswered request may still be billed: count its ceiling
        try:
            response = self.send(client, url, json=json, headers={"Authorization": "Bearer " + self.key})
            if response.status_code != 200:
                self.stopped = f"HTTP {response.status_code}"
                raise BudgetReached(self.stopped)
            data = response.json()
            usage = data.get("usage") or {}
            if "prompt_tokens" in usage:
                price = PRICES[json["model"]]
                cost = (usage["prompt_tokens"] * price[0] + usage.get("completion_tokens", 0) * price[1]) / 1e6
            return response
        except httpx.HTTPError as exc:
            self.stopped = type(exc).__name__
            raise BudgetReached(self.stopped) from None
        finally:
            with self.lock:
                self.reserved -= ceiling
                self.spent += cost
            row = dict(type="call", model=json["model"], usd=round(cost, 8), usage=data.get("usage"),
                       finish=((data.get("choices") or [{}])[0]).get("finish_reason"))
            self.calls.append(row)
            self.log(row)

    def pretend(self, payload):
        from app.core.nlp import count_tokens

        if "input" in payload:
            return {"data": [{"embedding": [0.01] * 1536} for _ in payload["input"]]}
        tokens = sum(count_tokens(m["content"]) for m in payload["messages"])
        self.calls.append(dict(model=payload["model"], tokens=tokens))
        return {"choices": [{"message": {"content": "لم أجد [Doc 1]."}}], "usage": {"prompt_tokens": tokens}}


def questions(sets):
    folder = HERE.parent
    rows = []
    if "regression" in sets:
        rows += [dict(case, set="regression") for case in json.loads((folder / "regression/cases.json").read_text("utf8"))]
    if "acceptance" in sets:
        text = (folder / "acceptance/cases.json").read_bytes()
        if hashlib.sha256(text).hexdigest() != (folder / "acceptance/FROZEN").read_text().strip():
            raise SystemExit("The acceptance questions changed after they were frozen")
        rows += [dict(case, set="acceptance") for case in json.loads(text)]
    if "heldout" in sets:
        sources = {case["id"]: case for case in json.loads((folder / "retrieval_bench.json").read_text("utf8"))}
        held = [dict(case, set="heldout", printed=sources[case["id"]]["need"])
                for case in json.loads((folder / "regression/heldout_cases.json").read_text("utf8"))]
        # A fixed shuffle: if the budget ends early, the part that ran is still an unbiased sample.
        rows += sorted(held, key=lambda case: hashlib.sha256(case["id"].encode()).hexdigest())
    return rows


def reached(case, contexts, sources, calls):
    """Whether the figures that were asked for were in front of whoever wrote the answer; None when there is none to look for.

    An answer written without the model never uses the assembled passages: its evidence is the text of its own sources.
    """
    if not case["need"]:
        return None
    from grade import has  # the grader's own reading: alternatives, "593,4", 153.61 for 153.6

    text = "\n".join([c.text for c in contexts] if calls else [str(source.get("snippet") or "") for source in sources])
    return all(has(value, text) for value in case["need"])


def summary(rows):
    # The latest answer to a question counts, so a re-run after a fix replaces the earlier one.
    answers = list({(row["model"], row["set"], row["case"]): row for row in rows if row.get("type") == "answer"}.values())
    done = {(row["model"], row["set"], row["case"]) for row in answers}
    failed = {(row["model"], row["set"], row["case"]) for row in rows if row.get("type") == "error"} - done
    lines = [f"no answer because of an error: {model} | {name} | {case}" for model, name, case in sorted(failed)]
    for model in sorted({row["model"] for row in answers}):
        for name in ("regression", "heldout", "acceptance"):
            chosen = [row for row in answers if row["model"] == model and row["set"] == name]
            if not chosen:
                continue
            tally = {}
            for row in chosen:
                tally[row["outcome"]] = tally.get(row["outcome"], 0) + 1
            times = sorted(row["ms"] for row in chosen)
            lines.append(f"{model} | {name} | {len(chosen)} answers | {tally} | median {times[len(times) // 2] / 1000:.1f}s, "
                         f"slowest {times[-1] / 1000:.1f}s | cut by length {sum('length' in row['finish'] for row in chosen)}")
            asked = [row for row in chosen if row["calls"] and row["evidence_in_context"] is not None]
            if asked:
                got = [row for row in asked if row["evidence_in_context"]]
                good = sum(row["outcome"].startswith("correct") for row in got)
                direct = sum(not row["calls"] for row in chosen)
                lines.append(f"    answered from the text without the model {direct}; evidence reached the model {len(got)}/{len(asked)}; answered correctly when it did {good}/{len(got)}")
    lines.append(f"spent so far: USD {sum(row['usd'] for row in rows if row.get('type') == 'call'):.4f}")
    return "\n".join(lines)


async def ask(question, conversation, model, memory):
    """One chat turn as the chat route performs it; earlier turns are asked once per model and reused."""
    from app.api.chat import choose_chat_top_k
    from app.core import rag

    history = []
    for index, earlier in enumerate(conversation):
        spot = (model, *conversation[:index + 1])
        if spot not in memory:
            memory[spot] = await ask(earlier, conversation[:index], model, memory)
        past = memory[spot]
        history += [{"role": "user", "content": earlier},
                    {"role": "assistant", "content": past["answer"], "sources": past.get("sources"), "response_kind": past.get("response_kind")}]
    previous = history[-1]["sources"] if history and rag.is_source_followup(question) else None
    return await rag.rag_query(query=question, top_k=choose_chat_top_k(question), lang="auto", history=history or None, use_hybrid=True,
                               use_hyde=False, user_id=str(uuid.UUID(int=0)), previous_sources=previous, model=model)


async def main(options, earlier, out=print):
    import httpx
    from sqlalchemy.ext.asyncio import create_async_engine

    from app.core import build_info, database, rag
    from app.core.config import settings

    sys.path.insert(0, str(HERE.parent / "regression"))
    from evidence import status as evidence_status
    from grade import VERSION as GRADER, grade
    index = (build_info.describe()["page_index"] or {}).get("revision")

    key = os.environ.pop(KEY, "").strip()
    if options.execute:
        if not key:
            raise SystemExit(f"{KEY} is not set")
        if key == settings.OPENAI_API_KEY:
            raise SystemExit("This is the production key. Use a key from a separate project.")
    settings.AI_PROVIDER, settings.OPENAI_API_KEY, settings.OPENAI_BASE_URL = "openai", "", HOST
    settings.LLM_FAST_MODEL = settings.LLM_BIG_MODEL = ""
    database.async_session.configure(bind=create_async_engine(
        settings.DATABASE_URL, connect_args={"server_settings": {"default_transaction_read_only": "on"}}))

    rows = list(earlier)

    def log(row):
        rows.append(row)
        out(json.dumps(row, ensure_ascii=False))

    spent = sum(row["usd"] for row in earlier if row.get("type") == "call")
    meter = Meter(options.budget, spent, key, httpx.Client.post if options.execute else None, log)
    real_post, real_assemble, real_generate = httpx.Client.post, rag.assemble_context, rag.generate_answer
    seen = {}

    def assemble(results, max_tokens=3000):
        text, contexts = real_assemble(results, max_tokens=max_tokens)
        seen["contexts"] = contexts
        return text, contexts

    async def generate(*args, **kwargs):
        response = await real_generate(*args, **kwargs)
        seen.setdefault("raw", []).append(response["answer"])
        return response

    httpx.Client.post = lambda client, url, **kwargs: meter.post(client, url, **kwargs)
    rag.assemble_context, rag.generate_answer = assemble, generate
    memory, estimate = {}, {}
    done = {(row["model"], row["set"], row["case"]) for row in earlier if row.get("type") == "answer" and row["case"] not in options.cases}
    chosen = [case for case in questions(options.sets) if not options.cases or case["id"] in options.cases]
    try:
        for number, case in enumerate(chosen, 1):
            for model in options.models:
                if (model, case["set"], case["id"]) in done:
                    continue
                settings.OPENAI_LLM_MODEL = model
                try:
                    for turn in range(len(case["conversation"])):  # earlier turns first, so they are not timed below
                        spot = (model, *case["conversation"][:turn + 1])
                        if spot not in memory:
                            memory[spot] = await ask(case["conversation"][turn], case["conversation"][:turn], model, memory)
                    seen.clear()
                    first, started = len(meter.calls), time.monotonic()
                    result = await ask(case["question"], case["conversation"], model, memory)
                except Exception as exc:
                    if meter.stopped:
                        break
                    if options.execute:
                        log(dict(type="error", model=model, set=case["set"], case=case["id"], kind=type(exc).__name__))
                    print(f"{case['id']}: {type(exc).__name__}", file=sys.stderr)
                    continue
                if meter.stopped:
                    break  # a refused repair would leave a weaker answer than customers get
                if not options.execute:
                    continue
                answer, sources, contexts = result.get("answer") or "", result.get("sources") or [], seen.get("contexts", [])
                outcome, tags = grade(case, answer, sources)
                calls = [row for row in meter.calls[first:] if row["model"] == model]
                log(dict(type="answer", model=model, set=case["set"], case=case["id"], question=case["question"], outcome=outcome, tags=tags,
                         ms=round((time.monotonic() - started) * 1000), calls=len(calls), finish=[row["finish"] or "" for row in calls],
                         usd=round(sum(row["usd"] for row in meter.calls[first:]), 8), answer=answer, raw=seen.get("raw", []),
                         sources=[[s.get("document_title"), s.get("page", s.get("source_page"))] for s in sources],
                         contexts=[[c.document_title, c.source_page] for c in contexts],
                         evidence_in_context=reached(case, contexts, sources, calls),
                         evidence=evidence_status(case, [(c.document_title, c.source_page, c.text) for c in contexts] if calls else
                                                  [(s.get("document_title"), s.get("page", s.get("source_page")), str(s.get("snippet") or "")) for s in sources]),
                         path="model" if calls else "direct", need=case["need"], code=build_info.code(), grader=GRADER, index=index))
                print(f"{number}/{len(chosen)} {case['id']} {outcome} USD {meter.spent:.4f}", file=sys.stderr)
            if meter.stopped:
                break
    finally:
        httpx.Client.post, rag.assemble_context, rag.generate_answer = real_post, real_assemble, real_generate
    if options.execute:
        if meter.stopped:
            print(f"Stopped: {meter.stopped}", file=sys.stderr)
        print(summary(rows), file=sys.stderr)
        return meter
    for row in meter.calls:
        tokens, calls = estimate.get(row["model"], (0, 0))
        estimate[row["model"]] = tokens + row["tokens"], calls + 1
    for model, (tokens, calls) in estimate.items():
        price, output = PRICES[model], 1500 if model.startswith("gpt-5") else 500  # output length is an assumption
        print(f"{model}: {len(chosen)} questions, {calls} model calls, {tokens} input tokens, about USD "
              f"{(tokens * price[0] + calls * output * price[1]) / 1e6:.2f} (repairs and answer length vary)", file=sys.stderr)
    print(f"Nothing was sent or spent. With --execute it stops before USD {options.budget:.2f}; already used {spent:.4f}.", file=sys.stderr)
    return meter


def arguments(values=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--models", nargs="+", default=["gpt-5.4-mini"], choices=["gpt-5.4-mini", "gpt-4o-mini"])
    parser.add_argument("--sets", nargs="+", default=["regression", "heldout"], choices=["regression", "heldout", "acceptance"])
    parser.add_argument("--cases", nargs="+", default=[], help="ask only these, again even if already answered")
    parser.add_argument("--budget", type=float, default=LIMIT)
    options = parser.parse_args(values)
    if not 0 < options.budget <= LIMIT:
        parser.error("the approved budget is at most USD 1")
    return options


if __name__ == "__main__":
    chosen_options = arguments()
    os.environ["RESEARCH_TRACE"] = "0"
    sys.path.insert(0, str(HERE.parents[1]))
    previous = [] if sys.stdin.isatty() else [json.loads(line) for line in sys.stdin if line.strip()]
    asyncio.run(main(chosen_options, previous, out=lambda line: print(line, flush=True)))
