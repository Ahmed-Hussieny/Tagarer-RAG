"""Regression gate: python gate.py BEFORE.json AFTER.json  (exit code 1 = reject the change).

Rejects when a result that was right becomes wrong, or when a new critical error tag appears.
"""
import json
import sys

from grade import CRITICAL, SCORE

before, after = ({row["id"]: row for row in json.load(open(path, encoding="utf8"))} for path in sys.argv[1:3])
critical, softer, better = [], [], []
for ident, new in after.items():
    old = before.get(ident)
    if old is None:
        continue
    change = SCORE[new["outcome"]] - SCORE[old["outcome"]]
    fresh = sorted((set(new["tags"]) - set(old["tags"])) & CRITICAL)
    line = f"{ident:<16}{new['case']:<34}{old['outcome']:>17} -> {new['outcome']:<17}{','.join(new['tags'])}"
    if fresh or (new["outcome"] == "incorrect" and change < 0) or (old["outcome"] in {"correct", "abstained_ok"} and change < 0):
        critical.append(line)
    elif change < 0:
        softer.append(line)
    elif change > 0:
        better.append(line)
missing = sorted(set(before) - set(after))
if not set(before) & set(after):
    raise SystemExit("GATE: REJECT  nothing to compare")  # an empty run must never look like a pass
for title, lines in (("IMPROVED", better), ("LOWER BUT NOT CRITICAL", softer), ("CRITICAL REGRESSIONS", critical)):
    print(f"{title}: {len(lines)}")
    print(*("  " + line for line in lines), sep="\n")
if missing:
    print("MISSING CASES:", ", ".join(missing))
score = [sum(SCORE[row["outcome"]] for row in rows.values()) for rows in (before, after)]
print(f"score {score[0]:+.1f} -> {score[1]:+.1f}   GATE: {'REJECT' if critical or missing else 'PASS'}")
sys.exit(bool(critical or missing))
