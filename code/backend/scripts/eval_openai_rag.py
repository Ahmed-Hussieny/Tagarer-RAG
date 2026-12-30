"""Run an isolated five-arm RAG benchmark with the public OpenAI API."""

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import re
from time import perf_counter

import httpx

from app.core.rag import build_rag_prompt


def grade(answer, ref, matching_docs):
    if ref.get("unavailable"):
        cue = r"لم (?:أجد|اجد|أوثق|اوثق|يتوفر|تتوفر)|لا (?:تتضمن|توجد|تتوفر)|غير متاح|لا يكفي"
        return bool(re.search(cue, answer)) and not re.search(r"\d[٬,]\d{3}", answer)
    number = answer.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"))
    number = re.sub(r"(?<=\d)[,٬](?=\d{3}(?!\d))", "", number)
    cited = {int(index) for index in re.findall(r"\[Doc\s+(\d+)(?:\]|,)", answer, re.I)}
    return all(
        re.search(r"(?<![\d.])" + re.escape(value) + r"(?![\d.])", number) for value in ref["required"]
    ) and bool(cited.intersection(matching_docs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("prices", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--current",
        default=os.getenv("TAQAREER_EVAL_CURRENT_MODEL"),
        required=not os.getenv("TAQAREER_EVAL_CURRENT_MODEL"),
    )
    parser.add_argument(
        "--stronger",
        default=os.getenv("TAQAREER_EVAL_STRONGER_MODEL"),
        required=not os.getenv("TAQAREER_EVAL_STRONGER_MODEL"),
    )
    parser.add_argument("--budget-usd", type=Decimal, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    prices = json.loads(args.prices.read_text(), parse_float=Decimal)
    if not args.budget_usd.is_finite() or not 0 < args.budget_usd <= 1:
        parser.error("the evaluation budget must be positive and at most USD 1")
    cap = 1100
    jobs = [
        (variant, model, case, context, build_rag_prompt(case["question"], case.get(context, "")))
        for case in cases
        for variant, model, context in [
            ("current_existing", args.current, "existing"),
            ("current_verified", args.current, "verified"),
            ("current_improved", args.current, "improved"),
            ("stronger_verified", args.stronger, "verified"),
            ("stronger_improved", args.stronger, "improved"),
        ]
    ]
    # UTF-8 bytes bound textual token count conservatively; leave room for message framing.
    def request_ceiling(model, messages):
        price = prices[model]
        return (price["input"] * (sum(len(m["content"].encode()) for m in messages) + 200)
                + price["output"] * cap) / 1_000_000

    ceiling = sum(request_ceiling(model, messages) for _, model, _, _, messages in jobs)
    print(f"{len(jobs)} calls; conservative estimate up to USD {ceiling:.4f}")
    if not args.execute:
        return
    if ceiling > args.budget_usd:
        parser.error("estimated cost exceeds the budget")
    key = os.environ.get("TAQAREER_EVAL_OPENAI_API_KEY")
    if not key:
        parser.error("set a sandbox-project key in TAQAREER_EVAL_OPENAI_API_KEY")
    with httpx.Client(
        base_url="https://api.openai.com/v1",
        timeout=90,
        trust_env=False,
        headers={"Authorization": "Bearer " + key},
    ) as client:
        for model in (args.current, args.stronger):
            response = client.get(f"/models/{model}")
            if response.status_code != 200:
                raise SystemExit(f"Model {model} unavailable to test project (HTTP {response.status_code}).")
        spent = Decimal(0)
        with args.out.open("x") as out:
            for variant, model, case, context, messages in jobs:
                reservation = request_ceiling(model, messages)
                if spent + reservation > args.budget_usd:
                    raise SystemExit("Remaining budget cannot cover the next request.")
                started = perf_counter()
                response = client.post(
                    "/chat/completions",
                    json=dict(
                        model=model,
                        messages=messages,
                        reasoning_effort="medium",
                        max_completion_tokens=cap,
                    ),
                )
                row = dict(
                    id=case["id"],
                    variant=variant,
                    model=model,
                    http=response.status_code,
                    latency_ms=round((perf_counter() - started) * 1000),
                )
                if response.is_success:
                    data = response.json()
                    choice = data["choices"][0]
                    answer = choice["message"]["content"] or ""
                    usage = data["usage"]
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    p = prices[model]
                    usd = (
                        p["input"] * (usage["prompt_tokens"] - cached)
                        + p["cached"] * cached
                        + p["output"] * usage["completion_tokens"]
                    ) / 1_000_000
                    spent += usd
                    row.update(
                        response_model=data["model"],
                        answer=answer,
                        usage=usage,
                        usd=str(usd),
                        finish_reason=choice["finish_reason"],
                        reference_screen=grade(answer, case["reference"], case.get(context + "_matching_docs", [1])),
                        expected_source_labels=case.get(context + "_matching_docs", [1]),
                    )
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                if not response.is_success:
                    # Billing is unknown for a failed response. Stop without retrying it.
                    raise SystemExit(f"Stopped at HTTP {response.status_code}; see completed rows.")
                if spent > args.budget_usd:
                    raise SystemExit("Reported usage exceeds the budget; stopped.")
    for arm in {job[0] for job in jobs}:
        rows = [json.loads(line) for line in args.out.read_text().splitlines()]
        selected = [row for row in rows if row["variant"] == arm]
        successes = sum(bool(row.get("reference_screen")) for row in selected)
        cost = sum(Decimal(row.get("usd", "0")) for row in selected)
        print(
            arm,
            "reference-screen",
            successes,
            "/",
            len(selected),
            "USD per pass",
            cost / successes if successes else "unavailable",
        )


if __name__ == "__main__":
    main()
