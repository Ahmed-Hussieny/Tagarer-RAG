"""Grade one final answer against a case. Pure text rules, so a result can always be re-checked by hand."""
import re

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_EXCERPT = re.compile(r"لا تكفي المقاطع المتاحة|لم أجد في المقاطع|لم أتمكن من توثيق سلسلة|لم أجد في التقارير المفهرسة|لم أجد أدلة|do not establish every")
CRITICAL = {"wrong_period", "wrong_entity", "wrong_indicator", "wrong_unit", "wrong_scope", "unsupported_number", "incomplete_ranking",
            "context_lost", "calculation_error", "wrong_status"}
MINOR = {"conflict_unreported", "citation_mismatch"}


def _plain(text):
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.translate(_DIGITS))


def has(fact, text):
    text = _plain(text)
    return any(re.search(rf"(?<![\d.]){re.escape(_plain(form))}(?![\d]|\.\d)", text) for form in fact.split("|"))


def grade(case, answer):
    """Return (outcome, tags). Outcomes: correct, partial, incorrect, abstained_ok, false_abstention."""
    text = re.sub(r"\[\d{1,2}\]", " ", answer.translate(_DIGITS))  # "[2]" is a source marker, not the figure 2
    # A visible warning describes a flaw that is still in the answer, so it never counts as correct.
    warned = bool(re.search(r"(?m)^تنبيه:", text))
    body = re.sub(r"(?m)^تنبيه:.*$", "", text)
    excerpt = bool(_EXCERPT.search(body))
    # A quoted passage is not a claim, unless it is about another subject altogether.
    tags = [rule["tag"] for rule in case["forbid"] if (not excerpt or rule["tag"] == "context_lost")
            and re.search(rule["pattern"], body, re.MULTILINE)]
    facts = [has(fact, body) for fact in case["need"]]
    said = [bool(re.search(pattern, body)) for pattern in case["say"]]
    if warned:
        tags.append("warning_shown")
    if set(tags) & CRITICAL:
        return "incorrect", sorted(set(tags))
    if case["answerable"] == "no":
        return ("abstained_ok", tags) if all(said) else ("incorrect", [*tags, "should_abstain"])
    if excerpt:
        return "false_abstention", tags
    if all(facts) and all(said) and not tags:
        return "correct", tags
    if any(has(fact, body) for fact in [*case["need"], *case["partial"]]) or (said and any(said) and not case["need"]):
        return "partial", tags
    return "incorrect", [*tags, "missing_answer"]


SCORE = {"correct": 1.0, "abstained_ok": 1.0, "partial": 0.5, "false_abstention": 0.0, "incorrect": -1.0}
