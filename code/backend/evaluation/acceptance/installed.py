"""Free check in the serving container: are the reports behind the acceptance questions published there, with the same pages?"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "regression")]
from app.core import library_store as library  # noqa: E402
from grade import has  # noqa: E402

missing = set()
for case in json.loads((HERE / "cases.json").read_text("utf8")):
    for item in case["evidence"]:
        rows = library.full_report(item["doc"]) if library.visible([item["doc"]]) else []
        text = " ".join(row["text"] for row in rows if row["source_page"] == item["page"])
        if not all(has(figure, text) for figure in item["printed"]):
            missing.add((case["id"], item["title"], item["page"], "report not published" if not rows else "figure not on the page"))
print(*sorted(missing), sep="\n")
print("ready" if not missing else f"{len(missing)} faults")
sys.exit(bool(missing))
