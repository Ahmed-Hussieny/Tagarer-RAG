"""Mandatory gate for a code change: python paired.py BEFORE.jsonl AFTER.jsonl  (exit code 1 = reject the change).

Both files are saved live runs (evaluation/live/run.py). Every answer is graded again here with today's grader,
so an old verdict never counts. Only the same questions are compared, one by one: a better total does not make
up for one answer that was right and no longer is. --revision picks one code fingerprint when a file holds several.
"""
import argparse
import json
from pathlib import Path
import sys

from grade import CRITICAL, SCORE, VERSION, grade

HERE = Path(__file__).resolve().parent
GOOD = {"correct", "abstained_ok"}


def references():
    return {(name, case["id"]): case for name, path in (("regression", "cases.json"), ("heldout", "heldout_cases.json"))
            for case in json.loads((HERE / path).read_text("utf8"))}


def load(path, revision=None):
    answers = {}
    for line in Path(path).read_text("utf8").splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("type") == "answer" and (not revision or row.get("code") == revision):
            answers[row["set"], row["case"]] = row
    return answers


def compare(before, after, cases):
    """(rows, reasons to reject). A row is (case, outcome before, outcome after, tags after)."""
    rows, reject = [], []
    for key in sorted(set(before) & set(after)):
        old, new = before[key], after[key]
        for name in ("model", "index"):  # an answer of another model or index says nothing about the code
            if old.get(name) and new.get(name) and old[name] != new[name]:
                reject.append(f"{key[1]}: different {name}")
        (was, had), (now, tags) = (grade(cases[key], row["answer"], row["sources"]) for row in (old, new))
        rows.append((key[1], was, now, tags))
        fresh = sorted((set(tags) - set(had)) & CRITICAL)
        if fresh:
            reject.append(f"{key[1]}: new {', '.join(fresh)}")
        elif was in GOOD and now not in GOOD:
            reject.append(f"{key[1]}: {was} -> {now} {','.join(tags)}")
        elif SCORE[now] < SCORE[was]:
            reject.append(f"{key[1]}: {was} -> {now}")
    missing = [key[1] for key, row in before.items() if key not in after and grade(cases[key], row["answer"], row["sources"])[0] in GOOD]
    if missing:
        reject.append(f"right before and not asked again ({len(missing)}): {', '.join(sorted(missing)[:8])}…")
    if not rows:
        reject.append("no question in common")
    return rows, reject


def main(arguments=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--revision", help="code fingerprint to take from AFTER")
    parser.add_argument("--subset", action="store_true", help="only a part was asked again: report, do not accept a release")
    options = parser.parse_args(arguments)
    rows, reject = compare(load(options.before), load(options.after, options.revision), references())
    if options.subset:
        reject = [reason for reason in reject if not reason.startswith("right before and not asked")]
    for name, was, now, tags in rows:
        if was != now:
            print(f"{name:<24}{was:>16} -> {now:<16}{','.join(tags)}")
    tally = [sum(row[place] in GOOD for row in rows) for place in (1, 2)]
    print(f"grader {VERSION} | {len(rows)} paired questions | right {tally[0]} -> {tally[1]}")
    print(*(f"REJECT  {reason}" for reason in reject), sep="\n")
    print("GATE:", "REJECT" if reject else "PASS (subset only, not a release decision)" if options.subset else "PASS")
    return bool(reject)


if __name__ == "__main__":
    sys.exit(main())
