"""End-to-end checks of money and privacy on a real PostgreSQL and Redis: python evaluation/ops/check.py

Runs the real routes with a recorded model and local embeddings, so nothing is sent or paid. It creates users and
documents, therefore it refuses any database whose name does not end in "_check".
"""
import asyncio
from datetime import UTC, datetime, timedelta
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import uuid

os.environ.setdefault("ENVIRONMENT", "test")
os.environ["RATE_LIMIT_ENABLED"] = "false"
work = tempfile.mkdtemp()
os.environ["FULL_TXT_LIBRARY"] = str(Path(work) / "reports.sqlite")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(work)
import httpx  # noqa: E402
import jwt  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.core import embeddings, rag, retrieval, tasks  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.database import async_session  # noqa: E402
from app.core.llm import LLMProviderError  # noqa: E402
import app.api.qa as qa  # noqa: E402
from app.main import app  # noqa: E402

if not settings.POSTGRES_DB.endswith("_check"):
    raise SystemExit("Refusing to run: POSTGRES_DB must be a throwaway database ending in _check")
SECRET = "بلغت ميزانية مشروع زمردة الداخلي 73,914 ريال في عام 2024، ومدير المشروع هو سالم التجريبي."
QUESTION = "كم بلغت ميزانية مشروع زمردة الداخلي في عام 2024؟"
CHAT, ASK = "/api/v1/chat/ask", "/api/v1/qa/ask"
results, calls = [], []


def vector(value):
    out = [0.001] * settings.EMBEDDING_DIMENSIONS
    for word in value.split():
        out[int(hashlib.sha256(word.encode()).hexdigest(), 16) % len(out)] += 1.0
    return out


async def model(query, context="", *args, **kwargs):
    calls.append(f"{query}\n{context}\n{args}\n{kwargs}")
    if model.error:
        raise LLMProviderError("down")
    await asyncio.sleep(0.05)
    found = "73,914" in calls[-1]
    return dict(answer="بلغت ميزانية المشروع 73,914 ريال في 2024 [Doc 1]." if found else "لا يتوفر ذلك في الوثائق.", model="recorded", usage={})


model.error = False


def check(name, passed, detail=""):
    results.append(passed)
    print("PASS" if passed else "FAIL", name, detail)


async def main():
    for module in (embeddings, retrieval, qa):
        module.generate_embedding = vector
    tasks.generate_embeddings_batch = lambda chunks, *a, **k: [vector(chunk) for chunk in chunks]
    rag.generate_answer = model
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://check", timeout=60)

    async def person(balance, role="user"):
        ident = str(uuid.uuid4())
        token = jwt.encode(dict(sub=ident, email=f"{ident}@check.invalid", role=role, type="access", exp=datetime.now(UTC) + timedelta(hours=1)),
                           settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)
        head = {"Authorization": f"Bearer {token}"}
        await client.get("/api/v1/wallet/balance", headers=head)
        async with async_session() as db:
            await db.execute(text("update users set credit_balance=:b where id=:i"), dict(b=balance, i=ident))
            await db.commit()
        return ident, head

    async def money(ident):
        async with async_session() as db:
            balance = (await db.execute(text("select credit_balance from users where id=:i"), dict(i=ident))).scalar()
            count, total = (await db.execute(text("select count(*),coalesce(sum(amount),0) from transactions where user_id=:i"), dict(i=ident))).one()
        return float(balance), count, float(total)

    async def chat(head, message, session=None):
        return await client.post(CHAT, headers=head, json=dict(message=message, **({"session_id": session} if session else {})))

    a, head_a = await person(20)
    b, head_b = await person(20)
    sent = await client.post("/api/v1/upload/", headers=head_a, files={"file": ("zumurruda.txt", SECRET.encode(), "text/plain")})
    check("upload a private file", sent.status_code == 201, str(sent.status_code))
    document = sent.json().get("id")
    await asyncio.sleep(0.5)

    # Document permissions
    calls.clear()
    own = await chat(head_a, QUESTION, "s1")
    check("the owner gets an answer from the file", own.status_code == 200 and "73,914" in own.json()["answer"], own.text[:160])
    calls.clear()
    other = await chat(head_b, QUESTION, "s1")
    leaked = any("73,914" in call or "سالم" in call for call in calls) or "73,914" in other.text or "سالم" in other.text
    check("another account gets nothing of it, in the answer, the sources or the model input", other.status_code == 200 and not leaked, other.text[:160])
    named = await chat(head_b, "لخص ملف zumurruda.txt")
    check("another account cannot summarise it by file name", "73,914" not in named.text and "سالم" not in named.text, str(named.status_code))
    check("another account cannot read its chunks", await retrieval.get_document_chunks(document, b) == [])
    for method, path in (("get", f"/api/v1/users/me/documents/{document}"), ("delete", f"/api/v1/upload/{document}"), ("get", f"/api/v1/export/insights/{document}"), ("get", f"/api/v1/export/insights/{document}.csv")):
        answer = await getattr(client, method)(path, headers=head_b)
        mine = answer if method == "delete" else await getattr(client, method)(path, headers=head_a)  # the owner deletes it further down
        check(f"another account gets 404 for {method} {path.split('/')[3]}", answer.status_code == 404 and (method == "delete" or mine.status_code == 200),
              f"{answer.status_code}, owner {mine.status_code}")
    mine = await client.get("/api/v1/search/", headers=head_a, params=dict(q="ميزانية مشروع زمردة"))
    check("the owner's search does list it", "73,914" in mine.text or "zumurruda" in mine.text, f"{mine.status_code} {mine.text[:120]}")
    search = await client.get("/api/v1/search/", headers=head_b, params=dict(q="ميزانية مشروع زمردة"), follow_redirects=True)
    check("another account's search does not list it", "73,914" not in search.text and "zumurruda" not in search.text, str(search.status_code))

    # Session isolation: the same session id under another account
    calls.clear()
    await chat(head_b, "وكم كانت في العام السابق؟", "s1")
    check("a session id gives no access to another account's conversation", not any("73,914" in call for call in calls))

    # Answer cache
    first = await client.post(ASK, headers=head_a, json=dict(query=QUESTION))
    again = await client.post(ASK, headers=head_a, json=dict(query=QUESTION))
    foreign = await client.post(ASK, headers=head_b, json=dict(query=QUESTION))
    check("the cache replays an answer to its own user", first.status_code == again.status_code == 200 and again.json().get("cache_hit") is True, again.text[:120])
    check("the cache does not replay it to another account", "73,914" not in foreign.text and not foreign.json().get("cache_hit"), foreign.text[:120])
    removed = await client.delete(f"/api/v1/upload/{document}", headers=head_a)
    gone = await chat(head_a, QUESTION, "s9")
    stale = await client.post(ASK, headers=head_a, json=dict(query=QUESTION))
    check("a deleted file is no longer used in chat", removed.status_code == 204 and "73,914" not in gone.text, gone.text[:120])
    check("a deleted file is no longer served from the cache", "73,914" not in stale.text, stale.text[:160])

    # Credits
    c, head_c = await person(5)
    answers = await asyncio.gather(*(chat(head_c, f"كم عدد السكان في المدينة رقم {n}؟") for n in range(12)))
    codes = sorted(answer.status_code for answer in answers)
    balance, count, total = await money(c)
    charged = sum(answer.json().get("credit_cost", 0) for answer in answers if answer.status_code == 200)
    check("12 questions at once with 5 credits never overdraw", balance >= 0 and abs(5 - total - balance) < 1e-6 and charged == total,
          f"balance {balance}, charges {count}, codes {codes}")
    d, head_d = await person(3)
    await client.post("/api/v1/upload/", headers=head_d, files={"file": ("copy.txt", SECRET.encode(), "text/plain")})
    await asyncio.sleep(0.5)
    model.error = True
    failed = await chat(head_d, QUESTION)
    model.error = False
    balance, count, _ = await money(d)
    check("a failed model call is not charged", failed.status_code == 502 and balance == 3 and not count, f"{failed.status_code}, balance {balance}")
    e, head_e = await person(0)
    calls.clear()
    broke = await chat(head_e, QUESTION)
    check("chat without credit: 402 before the model is called", broke.status_code == 402 and not calls, str(broke.status_code))
    await client.post("/api/v1/upload/", headers=head_e, files={"file": ("copy.txt", SECRET.encode(), "text/plain")})
    await asyncio.sleep(0.5)
    broke = await client.post(ASK, headers=head_e, json=dict(query=QUESTION))
    check("one-off question without credit: 402 before the model is called", broke.status_code == 402 and not calls, f"{broke.status_code}, model calls {len(calls)}")
    key, admin = str(uuid.uuid4()), (await person(0, "admin"))[1]
    same = await asyncio.gather(*(client.post("/api/v1/wallet/recharge", headers=admin, json=dict(target_user_id=e, amount=10, idempotency_key=key)) for _ in range(6)))
    balance, count, _ = await money(e)
    check("the same recharge sent six times at once is added once", balance == 10 and count == 1, f"balance {balance}, codes {sorted(r.status_code for r in same)}")
    denied = await client.post("/api/v1/wallet/recharge", headers=head_e, json=dict(target_user_id=e, amount=10, idempotency_key="x" * 12))
    check("a customer cannot recharge an account", denied.status_code == 403, str(denied.status_code))
    print(f"{sum(results)}/{len(results)} passed")
    return all(results)


if __name__ == "__main__":
    sys.exit(not asyncio.run(main()))
