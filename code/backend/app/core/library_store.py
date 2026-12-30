"""One SQLite corpus per deployment. Draft material is never a customer candidate."""
import re
import sqlite3
import time
from pathlib import Path
from app.core.report_library import DEFAULT, database, add, parse, bump, norm, clean, LIMIT

def is_report(doc):
    return isinstance(doc,str) and doc.startswith("lib_")

def version():
    if not DEFAULT.exists():return ""
    with database() as db:
        return db.execute("SELECT revision FROM state WHERE id=1").fetchone()[0]

def visible(ids):
    if not ids:return True
    if not DEFAULT.exists():return False
    with database() as db:
        return all(db.execute("SELECT 1 FROM docs WHERE id=? AND published=1",(ident,)).fetchone() for ident in ids)


def published_ids(ids: set[str]) -> set[str]:
    if not ids or not DEFAULT.exists():
        return set()
    with database() as db:
        placeholders = ",".join("?" for _ in ids)
        return {row[0] for row in db.execute(
            f"SELECT id FROM docs WHERE published=1 AND id IN ({placeholders})", tuple(ids)
        )}

def ingest(files):
    results=[]
    with database(create=True) as db:
        db.execute("BEGIN IMMEDIATE")
        for name,body in files:
            note={"filename":name[:250]}
            try:
                if not name.lower().endswith(".txt") or "/" in name or "\\" in name or name.startswith(".") or len(name)>250:
                    raise ValueError("name")
                report=parse(body,name)
                status,n=add(db,report)
                note.update(status=status,flags=report["flags"],chunks=n)
            except UnicodeError:
                note.update(status="encoding")
            except ValueError as e:
                note.update(status=str(e)[:60])
            results.append(note)
        if any(item['status']=="added" for item in results):bump(db)
        db.commit()
    return results

def filters(q,public):
    tokens=tuple(dict.fromkeys(re.findall(r"\w+",norm(q))))[:10]
    where=" AND ".join(["published=1" if public else "1"]+["instr(norm_title,?)>0"]*len(tokens))
    return where,tokens

def catalog(q="",offset=0,public=True):
    if not DEFAULT.exists():
        return dict(items=[],total=0,**({} if public else dict(published=0,drafts=0,revision="")))
    where,tokens=filters(q,public)
    with database() as db:
        db.execute("BEGIN")
        fields="id,title,year,category,source,pages,total"
        if not public:fields+=",filename,published,flags,chunks"
        result=dict(items=[dict(r) for r in db.execute(
            "SELECT "+fields+" FROM docs WHERE "+where+(" ORDER BY (instr(norm_title,?)>0) DESC,(instr(title,?)>0) DESC,created DESC,id" if tokens else " ORDER BY created DESC,id")+" LIMIT 15 OFFSET ?",(*tokens,*([norm(q),q] if tokens else []),offset))])
        result["total"]=db.execute("SELECT count(*) FROM docs WHERE "+where,tokens).fetchone()[0]
        if not public:
            result["published"]=db.execute("SELECT count(*) FROM docs WHERE published=1").fetchone()[0]
            result["drafts"]=db.execute("SELECT count(*) FROM docs WHERE published=0").fetchone()[0]
            result["revision"]=db.execute("SELECT revision FROM state").fetchone()[0]
        return result

def visibility(ident,published,revision,all_docs=False):
    # Prevent bulk confirmation from applying to files added after review.
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT revision FROM state").fetchone()[0]!=revision:return None
        target=1 if published else -1
        if all_docs:
            n=db.execute("UPDATE docs SET published=? WHERE published=?",(target,0 if published else 1)).rowcount
        else:
            n=db.execute("UPDATE docs SET published=? WHERE id=? AND published!=?",(target,ident,target)).rowcount
        if n:bump(db)
        db.commit()
        return n

SKIP=set(norm("هو هي هم الذي التي ماذا كانت كان هل لماذا أين متى إلى على وما وكيف هذا هذه ذلك حال حسب التقرير تقرير تقارير عام لعام فيه عنه عن من إلى في مع ما كم اين ايه مين فين عايز اريد اعرف عند قبل بعد ممكن فقط the this that what who where when which was were from with how for and are").split())
def keywords(q):
    words=re.findall(r"\w{3,}",norm(q))
    keys=[]
    for w in words:
        if w in SKIP:continue
        if w.startswith("ال") and len(w)>4:w=w[2:]
        if w not in keys:keys.append(w[:48])
    return keys[:10]

def label(row):
    name=row["title"]
    if row["year"] and row["year"] not in name:name+=" · "+row["year"]
    return name

def entry(row,score):
    return dict(id="txt-"+str(row["id"]),document_id=row["doc"],chunk_index=row["part"],
                page=row["page"],text=row["body"],file=label(row),similarity=score,
                unpaged="unpaged" in row["flags"], filename=row["filename"],
                publisher=row["source"], edition_year=row["year"])

def find(q,scope=None,count=8,*,required_year=""):
    if not DEFAULT.exists():return []
    keys=keywords(q)
    with database() as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM docs WHERE published=1 LIMIT 1").fetchone():return []
        base="""SELECT p.id,p.doc,p.page,p.part,p.body,d.title,d.year,d.flags,d.filename,d.source
                FROM passages p JOIN docs d ON d.id=p.doc """
        if scope:
            # Work on one authorized document without ranking the whole collection.
            import heapq
            sql=base+" WHERE d.id=? AND d.published=1"
            def ranked():
                for row in db.execute(sql,(scope,)):
                    body=norm(row["body"])
                    if required_year and required_year not in body:continue
                    hits=sum(k in body for k in keys)
                    density=sum(min(3,body.count(k)) for k in keys)
                    score=(hits+.07*density)/max(1,len(keys))
                    yield score,-row["part"],row
            return [entry(r,min(.85,.36+.44*s)) for s,_,r in heapq.nlargest(count,ranked())]
        if not keys:return []
        # Query terms are built solely from word tokens. Restrict first, then rank.
        opts=['("'+k+'" OR "ال'+k+'")' if re.search("[ء-ي]",k) else '"'+k+'"' for k in keys]
        patterns=[" AND ".join(opts)]
        if len(opts)>2:patterns.append(" AND ".join(opts[-min(3,len(opts)-1):]))
        if len(opts)>1:patterns.append(" OR ".join(opts))
        sql=base+""" JOIN terms ON terms.rowid=p.id
            WHERE terms MATCH ? AND d.published=1 ORDER BY rank LIMIT ?"""
        output=[]
        seen=set()
        deadline=time.monotonic()+2.8
        db.set_progress_handler(lambda: int(time.monotonic()>deadline),5000)
        try:
            for match in patterns:
                if required_year and re.fullmatch(r"\d{4}", required_year):
                    match=f'({match}) AND "{required_year}"'
                for row in db.execute(sql,(match,max(24,count*3))):
                    k=row["doc"],row["page"]
                    if k in seen:continue
                    body=norm(row["body"])
                    coverage=sum(term in body for term in keys)/len(keys)
                    if coverage<.27 and len(keys)>2:continue
                    seen.add(k)
                    output.append(entry(row,.32+.45*coverage))
                    if len(output)>=count:return output
                if len(output)>=min(count,3):break
        except sqlite3.OperationalError as e:
            if "interrupted" not in str(e):raise
        finally:
            db.set_progress_handler(None,0)
        return output


def as_full(item):
    """Use the standard Full context and citation contract."""
    return dict(document_id=item["document_id"], document_name=item["filename"],
                document_title=item["file"], chunk_index=item["chunk_index"],
                source_page=None if item["unpaged"] else item["page"],
                text=item["text"], retrieval_score=item["similarity"],
                publisher=item["publisher"], edition_year=item["edition_year"],
                language="ar")


def passages(question, scope, limit):
    return [as_full(row) for row in find(question, scope, limit)]


def research_passages(
    question: str, year: str, scope: str | None = None, limit: int = 16, *, subject: str = "",
) -> list[dict]:
    matches = [as_full(row) for row in find(question, scope, limit, required_year=year)]
    if scope or not subject or not year or not DEFAULT.exists():
        return matches
    if subject == "اقتصاد":
        # Official bulletins commonly use "real GDP" rather than "economic growth".
        wording = question.replace("معدل نمو الناتج المحلي الإجمالي", "الناتج المحلي الإجمالي الحقيقي")
        if wording != question:
            matches.extend(as_full(row) for row in find(wording, None, limit, required_year=year))
        if "السعودية" in question and not any(term in question for term in ("الربع", "النصف")):
            for direction in ("ارتفاع", "انخفاض"):
                annual = f"الناتج المحلي الإجمالي للمملكة {direction} سنوي {year}"
                matches.extend(as_full(row) for row in find(annual, None, limit, required_year=year))
    # Nominate subject reports from the catalog as a separate lane. Some of
    # their evidence uses table headings or OCR variants that FTS may miss.
    with database() as db:
        reports = db.execute(
            """SELECT id FROM docs WHERE published=1
               AND instr(norm_title,?)>0 AND (year=? OR instr(title,?)>0)
               ORDER BY CASE WHEN source IN (
                    'الهيئة العامة للإحصاء', 'البنك المركزي السعودي', 'وزارة الاقتصاد والتخطيط',
                    'المركز الإحصائي لدول مجلس التعاون لدول الخليج العربية'
               ) THEN 0 ELSE 1 END, instr(title,?) DESC, length(title), id LIMIT 5""",
            (norm(subject), year, year, year),
        ).fetchall()
    for report in reports:
        matches.extend(as_full(row) for row in find(question, report["id"], 3, required_year=year))
    return matches


_QUESTION_FILLERS = frozenset(
    "بلغ بلغت بلغته قيمة قيمه نسبة نسبه احسب مثل حسب وفقا قارن تقدم اذكر بين طلب مقارنة "
    "مقارنة compare please change calculate according between give amount figure value rate".split()
)


def recovery_passages(question, scope=None, limit=8):
    """Bounded lexical retry for missed evidence. Keep hard scope and prefer page-level matches."""
    normalized = norm(question)
    normalized = re.sub(r"\b(?:و|ب|ل)ال(?=\w)", "ال", normalized)
    quoted = re.findall(r'[«"]([^»"]+)[»"]', normalized)
    keys = [key for key in keywords(normalized) if key not in _QUESTION_FILLERS]
    years = [key for key in keys if re.fullmatch(r"(?:19|20)\d{2}", key)]
    subject = " ".join(key for key in keys if key not in years)
    query = quoted[0] if quoted else subject
    if not query:
        return []
    # Preserve tables spanning a pair of years by seeking each period separately.
    candidates = {}
    for year in (years[:2] or [""]):
        for item in find(query, scope, limit, required_year=year):
            if item["similarity"] >= 0.54:
                candidates.setdefault((item["document_id"], item["chunk_index"]), item)
    return [as_full(item) for item in list(candidates.values())[:limit]]


def statistical_passages(question: str, limit: int = 3) -> list[dict]:
    """Search common statistical wording alongside customers' conversational phrasing."""
    query = norm(question)
    years = " ".join(dict.fromkeys(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", query)))
    saudi = "السعودية" if re.search(r"السعود|المملكة(?:\s|$)|\bsaudi\b", query) else ""
    if re.search(r"مسكن|مساكن|منازل|منزل|بيت|بيوت|home", query) and re.search(r"ملك|ملكي|own", query):
        terms = f"الأسر {saudi} تملك مسكنا واحدا"
    elif re.search(r"النمو الاقتصادي|نمو اقتصادي|gdp|economic growth", query):
        terms = f"الناتج المحلي الإجمالي معدل النمو {saudi}"
    elif re.search(r"نمو السكان|النمو السكاني|عدد السكان|عدد سكان|population growth|population of", query):
        terms = f"إجمالي السكان معدل النمو السكاني {saudi}"
    else:
        return []
    return [row for row in passages(f"{terms} {years}", None, limit)
            if row["retrieval_score"] >= 0.62 and (not years or any(year in norm(row["text"]) for year in years.split()))]


def report_ids(title):
    if not title or not DEFAULT.exists():
        return []
    return [dict(document_id=row["id"], document_name=row["title"], document_title=row["title"])
            for row in catalog(title)["items"]]


def full_report(ident):
    if not DEFAULT.exists():
        return []
    with database() as db:
        rows = db.execute("""SELECT p.*, d.title, d.year, d.flags, d.filename, d.source FROM passages p
          JOIN docs d ON p.doc=d.id WHERE d.id=? AND d.published=1 ORDER BY p.part""", (ident,))
        return [as_full(entry(row, 1.0)) for row in rows]


def with_pages(rows):
    """Give a copy of a published report, found by the other search lane, the report's own page.

    Rows that are not a word-for-word copy of a published page are returned unchanged.
    """
    if not DEFAULT.exists():
        return rows
    output, chosen = [], {}
    with database() as db:
        for row in rows:
            words = (row.get("text") or "").split()
            if is_report(row["document_id"]) or row.get("source_page") or len(words) < 12:
                output.append(row)
                continue
            starts = {round(step * (len(words) - 8) / 7) for step in range(8)}
            phrases = [" ".join(words[start:start + 8]) for start in sorted(starts)]
            best = (0, None, None)
            title = norm(row.get("document_title") or "").strip()
            for doc in db.execute("SELECT * FROM docs WHERE published=1 AND ?<>'' AND instr(norm_title,?)=1 ORDER BY length(title) LIMIT 4",
                                  (title, title)).fetchall():
                if norm(doc["title"]).strip() != title:
                    continue
                pages = chosen.setdefault(doc["id"], None)
                if pages is None:
                    pages = {}
                    for page, part, body in db.execute("SELECT page,part,body FROM passages WHERE doc=? ORDER BY part", (doc["id"],)):
                        first, text = pages.get(page, (part, ""))
                        have, new = text.split(), body.split()
                        pages[page] = first, " ".join([*have, *(new[20:] if have[-20:] == new[:20] else new)])
                    chosen[doc["id"]] = pages
                for page, (first, text) in pages.items():
                    hits = sum(phrase in text for phrase in phrases)
                    if hits > best[0]:
                        best = hits, doc, (page, first, text)
            hits, doc, place = best
            if hits < max(2, len(phrases) // 3) or "unpaged" in (doc["flags"] or ""):
                output.append(row)
                continue
            output.append(dict(row, document_id=doc["id"], document_name=doc["filename"], document_title=label(doc), copy_of=row["document_id"],
                               chunk_index=place[1], source_page=place[0], text=place[2], publisher=doc["source"], edition_year=doc["year"]))
    return output


def titles(offset, limit):
    if not DEFAULT.exists():
        return [], 0
    with database() as db:
        db.execute("BEGIN")
        total = db.execute("SELECT count(*) FROM docs WHERE published=1").fetchone()[0]
        rows = db.execute("""SELECT title,year FROM docs WHERE published=1
            ORDER BY created DESC,id LIMIT ? OFFSET ?""", (limit, offset))
        return [{"document_title": label(row)} for row in rows], total


def publisher_counts(publisher: str) -> list[tuple[str, int]]:
    """Count published TXT reports by issuer metadata, never by mentions in report text."""
    query = norm(publisher).removeprefix("the ").strip()
    query = {"saudi central bank": "البنك المركزي السعودي", "sama": "البنك المركزي السعودي"}.get(query, query)
    if len(query) < 3 or not DEFAULT.exists():
        return []
    with database() as db:
        rows = db.execute(
            "SELECT source, count(*) FROM docs WHERE published=1 AND source<>'' GROUP BY source "
            "ORDER BY count(*) DESC, source"
        )
        return [(source, count) for source, count in rows if query in norm(source)]
