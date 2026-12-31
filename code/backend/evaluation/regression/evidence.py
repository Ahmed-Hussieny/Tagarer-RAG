"""What the passages given to the model were worth for one question, whatever the answer then said.

exact_reference       the reference page is there and holds every asked figure
verified_alternative  another page (or several together) holds every asked figure and names the asked year
sufficient_derived    the asked figure is not printed there, but every figure it is worked out from is
partial               some of the figures only
missing               none of them
not_applicable        nothing to look for: no reference figure, or the right answer is that the library has none
"""
import re

from grade import has

STATUSES = ("exact_reference", "verified_alternative", "sufficient_derived", "partial", "missing", "not_applicable")
_YEAR = re.compile(r"(?<![\d.,])(?:19|20)\d\d(?![\d]|[.,]\d)")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _references(case):
    """[(words of the title, page)]. Regression cases write "short title ص26", the benchmark [title, page]."""
    for row in case.get("reference", []):
        yield row[0].split(), row[1]
    listed = case.get("source") or []
    for row in [listed] if isinstance(listed, str) else listed:
        if match := re.search(r"^(.*?)\s*ص\s*(\d+)", str(row)):
            yield match[1].split(), int(match[2])


def status(case, passages):
    """passages: [(title, page, text)] as they were given to the model."""
    if not case["need"]:
        return "not_applicable"
    texts = [text.translate(_DIGITS) for _, _, text in passages]
    together = "\n".join(texts)
    for (title, page, _), text in zip(passages, texts):
        if all(has(fact, text) for fact in case["need"]) and any(
                page == at and all(word in (title or "") for word in words) for words, at in _references(case)):
            return "exact_reference"
    if all(has(fact, together) for fact in case["need"]):
        years = set(_YEAR.findall(case["question"].translate(_DIGITS)))
        holders = [f"{title or ''} {text}" for (title, _, _), text in zip(passages, texts) if any(has(fact, text) for fact in case["need"])]
        return "verified_alternative" if not years or any(year in holder for holder in holders for year in years) else "partial"
    if case.get("operands") and all(has(fact, together) for fact in case["operands"]):
        return "sufficient_derived"
    return "partial" if any(has(fact, together) for fact in [*case["need"], *case["partial"], *case.get("operands", [])]) else "missing"
