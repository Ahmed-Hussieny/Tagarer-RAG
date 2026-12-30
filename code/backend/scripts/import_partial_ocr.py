"""Stage readable pages of interrupted OCR runs (*.txt.part) as unpublished drafts.

Dry run by default: reports what is recoverable and what still needs OCR.
With --library FILE the pages are added to that library with published=0, so an
administrator still reviews and publishes them. Nothing is removed or replaced.
"""
import argparse
import csv
from pathlib import Path

from app.core.report_library import META, add, bump, clean, database, parse


def inspect(folder: Path):
    for source in sorted(folder.glob("*.txt.part")) + sorted(folder.glob("*.txt")):
        name = source.name.removesuffix(".part")
        partial = source.name.endswith(".part")
        if not partial and source.stat().st_size:
            continue
        if partial and (folder / name).exists() and (folder / name).stat().st_size:
            continue
        data = source.read_bytes()
        fields = {}
        for block in META.finditer(data[:20000].decode("utf-8", "replace")):
            for line in block[1].splitlines():
                key, _, value = line.partition(":")
                if value.strip():
                    fields.setdefault(key.strip().lower(), clean(value))
        report, state = None, "no_pages" if data else "empty_file"
        if b"<<<PAGE" in data:
            try:
                report, state = parse(data, name), "partial"
            except ValueError as error:
                state = f"rejected: {error}"
        yield dict(file=name, title=fields.get("name", ""), year=fields.get("year", ""),
                   category=fields.get("classification", ""), url=fields.get("url", ""), state=state,
                   pages=len(report["pages"]) if report else 0, total=report["total"] if report else 0), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--inventory", type=Path, help="write a CSV of every report that needs OCR")
    parser.add_argument("--library", type=Path, help="add recoverable pages to this library as drafts")
    args = parser.parse_args()
    rows, reports = [], []
    for row, report in inspect(args.folder):
        rows.append(row)
        if report:
            reports.append(report)
    if args.inventory and rows:
        with args.inventory.open("w", newline="", encoding="utf-8-sig") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    states = {}
    for row in rows:
        states[row["state"]] = states.get(row["state"], 0) + 1
    print(states, "recoverable pages:", sum(row["pages"] for row in rows))
    if args.library:
        with database(args.library) as db:
            db.execute("BEGIN IMMEDIATE")
            outcome = {}
            for report in reports:
                report["flags"] = ",".join(filter(None, [report["flags"], "partial_ocr"]))
                status, _ = add(db, report)
                outcome[status] = outcome.get(status, 0) + 1
            if outcome.get("added"):
                bump(db)
            db.commit()
        print("drafts:", outcome)


if __name__ == "__main__":
    main()
