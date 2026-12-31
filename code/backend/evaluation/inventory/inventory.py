"""Read-only check of the report library on this machine: python evaluation/inventory/inventory.py

Opens the library and the page index read-only, sends nothing, changes nothing and calls no model.
Prints how this library differs from the one the quality report was written against, and which of the
statistical publications the questions need are present, published, readable and indexed.
"""
from pathlib import Path
import re
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

# What each topic needs: (topic, publisher, words of the title, newest year wanted).
WANTED = [
    ("population estimates", r"الهيئة العامة للإحصاء", r"تقديرات السكان|التقديرات السكانية", 2024),
    ("annual national accounts", r"الهيئة العامة للإحصاء", r"الحسابات القومية|الناتج المحلي", 2024),
    ("consumer price index", r"الهيئة العامة للإحصاء", r"أسعار المستهلك", 2024),
    ("inflation report", r"البنك المركزي", r"التضخم", 2024),
    ("residential mortgages (monthly bulletin)", r"البنك المركزي", r"النشرة الإحصائية", 2025),
    ("tourism statistics", r"سياح", r"الإحصاءات السياح|التقرير الإحصائي", 2024),
    ("housing program", r"", r"لبرنامج الا?إ?سكان", 2024),
    ("labour market", r"الهيئة العامة للإحصاء", r"سوق العمل|القوى العاملة", 2024),
    ("health yearbook", r"وزارة الصحة", r"الكتاب الإحصائي", 2023),
    ("real estate price index", r"الهيئة العامة للإحصاء", r"أسعار العقار", 2024),
]


def connect(path):
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def quality(library, doc):
    """(pages with text, pages under 200 characters): empty or thin pages point to a poor extraction."""
    sizes = [size for (size,) in library.execute("SELECT SUM(LENGTH(body)) FROM passages WHERE doc=? GROUP BY page", (doc,))]
    return len(sizes), sum(size < 200 for size in sizes)


def report(library, index, snapshot):
    docs = library.execute("SELECT id,title,source,year,published,pages FROM docs").fetchall()
    here = {row[0].removeprefix("lib_")[:12]: row for row in docs}
    yield f"documents {len(docs)}, published {sum(bool(row[4]) for row in docs)}"
    extra, absent = sorted(set(here) - set(snapshot)), sorted(set(snapshot) - set(here))
    yield f"compared with the reviewed library ({len(snapshot)}): only here {len(extra)}, only there {len(absent)}"
    yield from (f"  + {here[key][1][:110]} | published {bool(here[key][4])}" for key in extra[:100])
    yield from (f"  - {snapshot[key][:110]}" for key in absent[:100])
    yield from (f"  not published: {row[1][:110]}" for row in docs if not row[4])
    for topic, publisher, words, wanted in WANTED:
        found = []
        for doc, title, source, year, published, pages in docs:
            if re.search(words, title or "") and (not publisher or re.search(publisher, f"{source or ''} {title}")):
                newest = max([int(value) for value in re.findall(r"20[0-3]\d", title)] or [int(year) if str(year or "").isdigit() else 0])
                found.append((newest, title, doc, published, pages))
        found.sort(reverse=True)
        state = "PRESENT" if found and found[0][0] >= wanted else "OLDER ONLY" if found else "MISSING"
        yield f"{state:<11}{topic} (wanted {wanted}): {len(found)} found"
        for newest, title, doc, published, pages in found[:2]:
            text, thin = quality(library, doc)
            indexed = index.execute("SELECT COUNT(*) FROM pg WHERE doc=?", (doc,)).fetchone()[0] if index else "?"
            yield f"    {newest} {title[:90]} | published {bool(published)} | pages {pages}, with text {text}, thin {thin}, indexed {indexed}"


def main():
    from app.core import page_index, report_library

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else report_library.DEFAULT
    pages = Path(sys.argv[2]) if len(sys.argv) > 2 else page_index.path()
    library = connect(path)
    index = connect(pages) if pages.exists() else None
    snapshot = dict(line.split("\t", 1) for line in (HERE / "library_snapshot.tsv").read_text("utf8").splitlines())
    print("library revision", library.execute("SELECT revision FROM state").fetchone()[0][:12],
          "| page index", index.execute("SELECT revision FROM meta").fetchone()[0][:12] if index else "missing")
    print(*report(library, index, snapshot), sep="\n")


if __name__ == "__main__":
    main()
