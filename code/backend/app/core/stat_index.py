"""Build a disposable statistical sidecar. The published TXT library remains authoritative."""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
from pathlib import Path
from contextlib import closing

from app.core import library_store as library
from app.core.report_library import norm

VERSION = 4
DIGIT = re.compile(r"\d")
DATES = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
KEY = re.compile(
    r"(?<!\w)[وفب]?(?:عدد|اجمالي|حجم|قيمه|قيمة|معدل|نسبة|مؤشر|متوسط|كمية|رصيد|تدفقات|صافي|مجموع|total|number of|average|rate of)\s+[^\W\d_]{2,}(?:\s+[^\W\d_]{2,}){0,4}",
    re.I,
)
NUM = r"[+−-]?\d{1,12}(?:[,٬]\d{3})*(?:[.٫]\d+)?[%٪]?"
YEAR = r"(?:19|20)\d{2}[peم]?"
PAIR = re.compile(rf"(?<![\w.])({YEAR})\s+({NUM})(?![\d.٫])")
LABEL = re.compile(r"[\w\s/()،%+.,-]{2,100}$")
COLUMN = re.compile(rf"(?:\b{YEAR}\s*\|\s*){{1,9}}{YEAR}\s*\|")
UNITS = re.compile(
    r"بالمليون|بالملايين|مليون|مليار|بالف|بالالف|الف |ريال|دولار|%|٪|طن|نسمة|مئوية|million|billion|percent|sar\b|usd\b"
)


def path():
    return library.DEFAULT.with_name("statistics.sqlite")


GROUP_HEADER = re.compile(
    r"\|\s*([^|]{5,110}?)\s+((?:(?:19|20)\d{2}\s*\|\s*){2,12}(?:19|20)\d{2})\s+(?=ذكور\s*\|)"
)
GROUP_ROW = re.compile(r"(ذكور|اناث|الاجمالي)\s*\|\s*")


def grouped(s):
    # Some OCR exports put the first row label directly after the last year.
    for header in GROUP_HEADER.finditer(s):
        years = DATES.findall(header[2])
        if len(years) != len(set(years)):
            continue
        pos = header.end()
        for group in ("ذكور", "اناث", "الاجمالي"):
            row = GROUP_ROW.match(s, pos)
            if not row or row[1] != group:
                break
            pos = row.end()
            values = []
            for i in range(len(years)):
                m = re.match(
                    r"(" + NUM + r"|-)(?![.\d])" + (r"\s*\|\s*" if i < len(years) - 1 else r"\s*"), s[pos:]
                )
                if not m:
                    break
                values.append(m[1])
                pos += m.end()
            if len(values) != len(years) or s[pos : pos + 1] == "|":
                break
            for y, value in zip(years, values):
                if value != "-":
                    yield ("grouped", header[1].strip(), y, value, group, header.start())


def tables(s):
    # Only consecutive year/value pairs. Reject runs of years without values.
    run = []

    def series():
        if len(run) < 2:
            return
        name = LABEL.search(s[max(0, run[0].start() - 100) : run[0].start()].rstrip())
        if not name:
            return
        for m in run:
            yield ("series", name[0].strip(), m[1][:4], m[2], m[1][4:], run[0].start())

    for m in PAIR.finditer(s):
        if run and (s[run[-1].end() : m.start()].strip() or int(m[1][:4]) - int(run[-1][1][:4]) != 1):
            yield from series()
            run = []
        if DATES.fullmatch(m[2]):
            yield from series()
            run = []
        else:
            run.append(m)
    yield from series()
    # OCR may flatten Markdown table rows. Require explicit delimiters and exact width.
    if "|" not in s:
        return
    if "ذكور" in s:
        yield from grouped(s)
    for h in COLUMN.finditer(s):
        if re.search(r"(?:الربع|النصف|quarter|half)[^|]{0,24}\|\s*$", s[max(0, h.start() - 60) : h.start()]):
            continue
        marks = re.findall(YEAR, h[0])
        years = [v[:4] for v in marks]
        if len(set(years)) != len(years):
            continue
        cells = [v.strip() for v in s[h.end() :].strip("| ").split("|")]
        while cells and re.fullmatch(r"[-: ]*", cells[0]):
            cells.pop(0)
        width = len(years) + 1
        change = bool(cells and re.match(r"نسبة التغي[ري]|نسبة النمو|التغير", cells[0]))
        k = 0
        while k + width <= len(cells):
            if not cells[k]:
                k += 1
                continue
            name, *values = cells[k : k + width]
            if change:
                if not k:
                    name = re.sub(
                        r"^(?:نسبة التغير|نسبة التغيير|نسبة النمو|التغير)(?: عن العام السابق)?(?: \(٪?%?\))?\s+",
                        "",
                        name,
                    )
                else:
                    prev = re.match(r"^(?:\(?[-+−]?(?:[%٪]\d+(?:\.\d+)?|\d+(?:\.\d+)?[%٪])\)?)\s+(.+)$", name)
                    if not prev:
                        break
                    name = prev[1]
            if (
                not name
                or len(name) > 100
                or not re.search(r"[^\W\d_]", name)
                or not all(re.fullmatch(rf"{NUM}|\({NUM}\)", v) for v in values)
            ):
                break
            if re.match(r"[\d.,]+م? ", name):
                break
            k += width
            for mark, v in zip(marks, values):
                yield ("columns", name, mark[:4], v, mark[4:], h.start())


def build():
    dest = path()
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".statistics-")
    os.close(fd)
    try:
        with library.database() as db, closing(sqlite3.connect(tmp)) as out:
            db.execute("BEGIN")
            revision = db.execute("SELECT revision FROM state WHERE id=1").fetchone()[0]
            out.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE meta(version INTEGER,revision TEXT);
            CREATE TABLE coverage(doc TEXT PRIMARY KEY,passages INTEGER,numbered INTEGER);
            CREATE TABLE signals(pid INTEGER PRIMARY KEY, kind TEXT, years TEXT, units TEXT);
            CREATE TABLE labels(pid INTEGER, label TEXT);
            CREATE TABLE cells(pid INTEGER, layout TEXT, label TEXT, year TEXT, value TEXT, marker TEXT, block INTEGER);
            """)
            out.execute("INSERT INTO meta VALUES(?,?)", (VERSION, revision))
            counts = {}
            for pid, doc, body in db.execute(
                "SELECT p.id,p.doc,p.body FROM passages p CROSS JOIN docs d ON d.id=p.doc WHERE d.published=1 ORDER BY p.id"
            ):
                c = counts.setdefault(doc, [0, 0])
                c[0] += 1
                if pid % 100000 == 0:
                    print("scanned", pid, flush=True)
                if not DIGIT.search(body):
                    continue
                c[1] += 1
                s = norm(body)
                years = set(DATES.findall(s))
                cells = list(tables(s)) if len(years) > 1 else []
                kind = (
                    "aligned"
                    if cells
                    else "table_candidate"
                    if s.count("|") >= 3 or len(years) >= 3
                    else "text"
                )
                out.execute(
                    "INSERT INTO signals VALUES(?,?,?,?)",
                    (pid, kind, " ".join(sorted(years)), " ".join(sorted(set(UNITS.findall(s))))),
                )
                out.executemany("INSERT INTO labels VALUES(?,?)", [(pid, v) for v in set(KEY.findall(s))])
                out.executemany("INSERT INTO cells VALUES(?,?,?,?,?,?,?)", [(pid, *cell) for cell in cells])
            out.executemany("INSERT INTO coverage VALUES(?,?,?)", [(doc, *c) for doc, c in counts.items()])
            out.executescript(
                "CREATE INDEX cell_pid ON cells(pid);CREATE INDEX cell_lookup ON cells(year,label);CREATE INDEX label_lookup ON labels(label,pid);"
            )
            for table in ("coverage", "signals", "cells", "labels"):
                print(table, out.execute("SELECT count(*) FROM " + table).fetchone()[0], flush=True)
            if out.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError("Invalid index")
        if library.version() != revision:
            raise RuntimeError("Publication changed, rebuild required")
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


def attach(db):
    """Only use an index built from this exact publication snapshot."""
    if not path().is_file():
        return False
    try:
        db.execute("ATTACH DATABASE ? AS stats", (path().resolve().as_uri() + "?mode=ro",))
        return bool(
            db.execute(
                "SELECT 1 FROM stats.meta JOIN main.state ON meta.revision=state.revision WHERE meta.version=?",
                (VERSION,),
            ).fetchone()
        )
    except sqlite3.Error:
        return False


if __name__ == "__main__":
    build()
