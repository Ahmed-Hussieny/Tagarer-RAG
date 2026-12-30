"""The paid evaluation must keep to its budget, its own key and the OpenAI host."""
import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from app.core import rag
from app.core.config import settings
from tests.test_page_index import index, publish  # noqa: F401

PATH = Path(__file__).resolve().parents[1] / "evaluation" / "live" / "run.py"
spec = importlib.util.spec_from_file_location("live_eval", PATH)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)
CHAT = live.HOST + "/chat/completions"
PAYLOAD = dict(model="gpt-5.4-mini", messages=[{"role": "user", "content": "س" * 100}], max_completion_tokens=2048)


def reply(content, prompt=1000, completion=100, status=200):
    def send(client, url, *, json, headers):
        send.headers.append(headers)
        body = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}}
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))
    send.headers = []
    return send


def test_budget_is_never_exceeded_and_real_usage_is_counted():
    meter = live.Meter(0.05, key="eval", send=reply("x"))
    with pytest.raises(live.BudgetReached):
        for _ in range(1000):
            meter.post(None, CHAT, json=PAYLOAD, headers={"Authorization": "Bearer production"})
    assert meter.spent == pytest.approx(len(meter.calls) * 0.0012) and len(meter.calls) > 20
    assert meter.spent <= 0.05 and meter.stopped == "budget"
    assert {h["Authorization"] for h in meter.send.headers} == {"Bearer eval"}


def test_failed_request_counts_its_ceiling_and_stops_everything():
    meter = live.Meter(1, key="eval", send=reply("x", status=500))
    for _ in range(2):
        with pytest.raises(live.BudgetReached):
            meter.post(None, CHAT, json=PAYLOAD)
    assert meter.stopped == "HTTP 500" and len(meter.send.headers) == 1
    assert meter.spent == pytest.approx(live.Meter.ceiling(PAYLOAD))


def test_only_openai_is_reachable_and_the_limit_cannot_be_raised():
    with pytest.raises(RuntimeError):
        live.Meter(1, send=reply("x")).post(None, "https://example.test/v1/chat/completions", json=PAYLOAD)
    with pytest.raises(SystemExit):
        live.arguments(["--budget", "2"])


def test_reviewed_references_replace_values_the_question_does_not_ask_for():
    cases = {case["id"]: case for case in live.questions(["heldout"])}
    assert len(cases) == 68 and cases["Q009"]["need"] == ["7.0|7"] and cases["Q009"]["printed"] == ["7.0", "4.0"]


@pytest.fixture
def ready(index, monkeypatch):  # noqa: F811
    publish("a.txt", "تقرير المصانع", [(1, "تأثر قطاع المصانع بالتمويل الصناعي، وبلغ عدد المصانع القائمة 10,966 مصنعا في عام 2022 بفضل التمويل.")])
    case = dict(id="Q1", set="heldout", question="اشرح كيف أثر التمويل الصناعي على المصانع القائمة في عام 2022", need=["10,966"], printed=["10,966"], conversation=[], answerable="yes", partial=[], say=[], forbid=[])

    async def no_native(**_):
        return []

    monkeypatch.setattr(rag, "hybrid_search", no_native)
    monkeypatch.setattr(live, "questions", lambda sets: [case])
    for name in ("AI_PROVIDER", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_LLM_MODEL", "LLM_FAST_MODEL", "LLM_BIG_MODEL"):
        monkeypatch.setattr(settings, name, getattr(settings, name))
    from app.core import database
    bind = database.async_session.kw["bind"]
    yield case
    database.async_session.configure(bind=bind)


def test_whole_run_is_recorded_and_resumed(ready, monkeypatch):
    send = reply("بلغ عدد المصانع القائمة 10,966 مصنعا في عام 2022 [Doc 1].")
    monkeypatch.setattr(httpx.Client, "post", send)
    monkeypatch.setenv(live.KEY, "eval")
    lines = []
    asyncio.run(live.main(live.arguments(["--execute"]), [], out=lines.append))
    rows = [json.loads(line) for line in lines]
    answer = rows[-1]
    assert answer["outcome"] == "correct" and answer["evidence_in_context"] and answer["model"] == "gpt-5.4-mini"
    assert sum(row["usd"] for row in rows if row["type"] == "call") == pytest.approx(answer["usd"]) and "eval" not in "".join(lines)
    assert httpx.Client.post is send
    monkeypatch.setenv(live.KEY, "eval")
    again = []
    meter = asyncio.run(live.main(live.arguments(["--execute"]), rows, out=again.append))
    monkeypatch.setenv(live.KEY, "eval")
    forced = []
    asyncio.run(live.main(live.arguments(["--execute", "--cases", "Q1"]), rows, out=forced.append))
    assert json.loads(forced[-1])["type"] == "answer"
    assert again == [] and meter.spent == pytest.approx(answer["usd"])


def test_estimate_sends_nothing_and_production_key_is_refused(ready, monkeypatch):
    send = reply("x")
    monkeypatch.setattr(httpx.Client, "post", send)
    lines = []
    meter = asyncio.run(live.main(live.arguments([]), [], out=lines.append))
    assert lines == [] and send.headers == [] and meter.calls and meter.calls[0]["tokens"] > 100
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "same")
    monkeypatch.setenv(live.KEY, "same")
    with pytest.raises(SystemExit, match="production"):
        asyncio.run(live.main(live.arguments(["--execute"]), []))
    assert send.headers == []
