"""Offline OCR text library. Only ingest plain text, never follow embedded URLs."""
import hashlib
import os
import re
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

_backend = Path(__file__).resolve().parents[2]
_storage = (_backend.parent if _backend.name == "backend" else _backend) / "storage"
DEFAULT = Path(os.environ.get("FULL_TXT_LIBRARY", _storage / "library/reports.sqlite"))
PAGE = re.compile(r"(?im)^[ \t]*<<<PAGE[ \t]+(\d{1,6})(?:/(\d{1,6}))?>>>[ \t]*$")
END = re.compile(r"(?im)^[ \t]*<<<END PAGE[ \t]+(\d{1,6})>>>[ \t]*$")
ALT = re.compile(r"(?im)^[ \t]*[-=]{2,}\s*(?:صفحة|الصفحة|page)[ \t]+(\d{1,6})(?:/(\d{1,6}))?\s*[-=]{2,}[ \t]*$")
META = re.compile(r"(?im)^={8,}[ \t]*\nDOCUMENT METADATA[ \t]*\n={8,}[ \t]*\n(.{0,4000}?(?:\n[^=\n][^\n]{0,4000}){0,18})\n={8,}[ \t]*$")
DIAC = re.compile("[ـً-ٰٟ\u200b-\u200f\ufeff]")
TRANS = str.maketrans("أإآٱى٠١٢٣٤٥٦٧٨٩","ااااي0123456789")
BAD = re.compile(r"(?i)^(?:\[?(?:ocr (?:error|failed)|error processing page|insufficient_quota|no text (?:found|detected)|page (?:is )?blank|خطأ في (?:قراءة|معالجة)|لا يوجد نص)(?:\b.*)?|i.m sorry, (?:but )?i can.t.{0,180})$")
LIMIT=12*1024*1024

def norm(s):
    return DIAC.sub("",s).translate(TRANS).lower()

def clean(s):
    return " ".join(s.split())

def decode(data):
    if not data or len(data)>LIMIT:raise ValueError("empty" if not data else "oversize")
    if data.startswith((b"\xff\xfe",b"\xfe\xff")):
        t=data.decode("utf-16")
    else:
        try:t=data.decode("utf-8-sig")
        except UnicodeDecodeError:t=data.decode("cp1256")
    if "\0" in t or "\ufffd" in t or any(ord(c)<32 and c not in "\r\n\t\f" for c in t[:8192]):
        raise ValueError("encoding")
    return t.replace("\r\n","\n").replace("\r","\n")

def parse(data,name,fallback=None):
    text=decode(data)
    if not text.strip():raise ValueError("empty")
    meta=fallback or {}
    hdr={}
    blocks=list(META.finditer(text[:100000]))
    for b in blocks:
        for line in b[1].splitlines():
            k,_,v=line.partition(":")
            if v.strip():hdr.setdefault(k.lower().strip(),clean(v))
    title=clean(hdr.get("name") or meta.get("name") or Path(name).stem)[:340]
    year=clean(hdr.get("year") or meta.get("year",""))[:16]
    category=clean(hdr.get("classification") or meta.get("classification",""))[:160]
    source=clean(meta.get("source") or hdr.get("source",""))[:200]
    if not title:raise ValueError("name")
    flags=[]
    starts=list(PAGE.finditer(text)) or list(ALT.finditer(text))
    entries=[]
    totals=set()
    if starts:
        if text[:starts[0].start()].count('DOCUMENT METADATA')>1:flags.append("repeated_header")
        for i,start in enumerate(starts):
            n=int(start[1])
            if start[2]:totals.add(int(start[2]))
            if not 1<=n<=100000:raise ValueError("page_number")
            raw=text[start.end():starts[i+1].start() if i+1<len(starts) else len(text)]
            end=END.search(raw)
            if end:
                if int(end[1])!=n:flags.append("end_mismatch")
                raw=raw[:end.start()]
            elif start.re==PAGE:flags.append("missing_end")
            entries.append((n,raw))
    else:
        if '<<<PAGE' in text or '<<<END PAGE' in text:raise ValueError("broken_markers")
        text=META.sub("",text)
        entries=list(enumerate(text.strip("\n").rstrip("\f").split("\f"),1))
        if len(entries)==1:flags.append("unpaged")
    pages={}
    repeated=conflict=skipped=0
    for n,raw in entries:
        s=clean(raw)
        if not s or not any(c.isalnum() for c in s) or BAD.match(s):
            skipped+=1
            continue
        if n in pages:
            repeated+=1
            if s!=pages[n]:conflict+=1
            if len(s)<=len(pages[n]):continue
        pages[n]=s
    if not pages:raise ValueError("no_text")
    if repeated:flags.append("repeat_page")
    if conflict:flags.append("conflicting_ocr")
    if skipped:flags.append("unreadable")
    total=max([n for n,_ in entries]+list(totals))
    if len(totals)>1 or total>100000:flags.append("inconsistent_total")
    missing=total-len(set(n for n,_ in entries))
    if missing:flags.append("missing_pages")
    digest=hashlib.sha256()
    for n,s in sorted(pages.items()):digest.update((str(n)+"\t"+s+"\n").encode())
    return dict(id="lib_"+digest.hexdigest(),filename=name,title=title,year=year,source=source,
        category=category,pages=pages,total=total,missing=missing,repeated=repeated,conflict=conflict,
        skipped=skipped,flags=",".join(dict.fromkeys(flags)))

def pieces(pages):
    for page,body in sorted(pages.items()):
        words=body.split()
        for start in range(0,len(words),112):
            s=" ".join(words[start:start+132])
            for i in range(0,len(s),1800):
                yield page,s[i:i+1800]
            if start+132>=len(words):break

DDL="""
CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), revision TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS docs (
 id TEXT PRIMARY KEY, filename TEXT UNIQUE NOT NULL, title TEXT NOT NULL, year TEXT, source TEXT,
 category TEXT, norm_title TEXT, pages INTEGER, total INTEGER, flags TEXT,
 published INTEGER NOT NULL DEFAULT 0, created INTEGER NOT NULL, chunks INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS aliases(filename TEXT PRIMARY KEY,doc TEXT NOT NULL REFERENCES docs(id));
CREATE TABLE IF NOT EXISTS passages (
 id INTEGER PRIMARY KEY, doc TEXT NOT NULL REFERENCES docs(id),
 page INTEGER NOT NULL, part INTEGER NOT NULL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS by_doc ON passages(doc,part);
CREATE INDEX IF NOT EXISTS visibility ON docs(published,created);
CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(tokens,content='',detail=full);
PRAGMA user_version=1;
"""

@contextmanager
def database(path=None,create=False):
    path=DEFAULT if path is None else Path(path)
    if not create and not path.is_file():raise FileNotFoundError(path)
    if create:path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    # URI mode lets sidecar indexes attach read-only whatever the SQLite build defaults to.
    with closing(sqlite3.connect(path.resolve().as_uri(),uri=True,timeout=30)) as db:
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        if create:
            db.executescript(DDL)
            db.execute("INSERT OR IGNORE INTO state VALUES (1,?)",(uuid.uuid4().hex,))
            db.commit()
        if db.execute('PRAGMA user_version').fetchone()[0]!=1:raise RuntimeError("Unsupported library")
        yield db

def bump(db):
    db.execute("UPDATE state SET revision=? WHERE id=1",(uuid.uuid4().hex,))

def add(db,report):
    rid,name=report["id"],report["filename"]
    old=db.execute("SELECT doc FROM aliases WHERE filename=?",(name,)).fetchone()
    if old:return ("duplicate" if old[0]==rid else "changed_name"),0
    if db.execute("SELECT 1 FROM docs WHERE id=?",(rid,)).fetchone():
        db.execute("INSERT INTO aliases VALUES (?,?)",(name,rid))
        return "duplicate",0
    parts=list(pieces(report["pages"]))
    title,year,source,category=(report[k] for k in ("title","year","source","category"))
    db.execute("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,0,?,?)",
               (rid,name,title,year,source,category,norm(" ".join([title,year,source,category,name])),
                len(report["pages"]),report["total"],report["flags"],time.time_ns(),len(parts)))
    db.execute("INSERT INTO aliases VALUES (?,?)",(name,rid))
    first=db.execute("SELECT coalesce(max(id),0)+1 FROM passages").fetchone()[0]
    db.executemany("INSERT INTO passages VALUES (?,?,?,?,?)",
        ((first+i,rid,n,i,s) for i,(n,s) in enumerate(parts)))
    db.executemany("INSERT INTO terms(rowid,tokens) VALUES (?,?)",
        ((first+i,norm(s)) for i,(_,s) in enumerate(parts)))
    return "added",len(parts)
