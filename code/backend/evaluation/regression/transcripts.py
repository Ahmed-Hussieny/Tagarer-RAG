"""Turn exported chats into recorded live results: python transcripts.py ROUND=FILE ... > recorded/live.json"""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent


def parse(path):
    turns = [part.strip() for part in re.split(r"─{8,}", Path(path).read_text(encoding="utf8"))]
    asked, question = [], None
    for turn in turns:
        head, _, body = turn.partition("\n")
        if "أنت ·" in head or "أنت ·" in turn.split("\n\n")[-1]:
            question = turn.split("\n")[-1].strip()
        elif "مساعد تقارير ·" in head and question:
            answer, _, sources = body.partition("\nالمصادر:\n")
            yield question, list(asked), answer.strip(), re.findall(r"(?m)^- ((?:تقرير : )?.+?): ", sources)
            asked.append(question)


def main(arguments):
    cases = {}
    for item in json.loads((HERE / "cases.json").read_text(encoding="utf8")):
        cases.setdefault(item["question"], item["id"])
    rows, unknown = [], []
    for argument in arguments:
        name, _, path = argument.partition("=")
        for question, _asked, answer, sources in parse(path):
            ident = cases.get(question)
            if ident:
                rows.append(dict(round=name, case=ident, question=question, answer=answer, sources=sources, origin="live"))
            else:
                unknown.append(question)
    json.dump(rows, sys.stdout, ensure_ascii=False, indent=1)
    print(len(rows), "answers;", "no case for:", sorted(set(unknown)), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
