"""Turn an elliptical turn ("وكم عدد الإناث منهم؟") into a question that can be searched alone."""
from dataclasses import dataclass
import re

from app.core.report_library import norm

_WORDS = r"(?<![\w])(?:{})(?![\w])"
_POINTER = re.compile(_WORDS.format(
    "منهم|منهن|منها|نسبتهم|نسبتهن|نسبتها|نسبته|عددهم|عددهن|بينهم|بينهما|ذلك|هذه النتائج|هذه الارقام|هذا الرقم|هذا العدد|هذه النسبه|"
    "النتائج|النتيجه|them|those|these results|these figures|this figure|that figure|the results|compare (?:that|this|it)"))
_JOINED = re.compile(r"^(?:طيب |طب )?(?:و(?:كم|ما|ماذا|هل|كيف|اين|متي|لماذا|ايهما|ايهم)|and (?:how|what|which|why|when))(?![\w])")
# These work on the previous result itself, so its sources must be in front of the model.
_OPERATION = re.compile(
    r"^(?:و)?(?:احسب|قارن|اعرض|رتب|حول|ضع|لخص|استخرج|وضح|calculate|compare|show|list|put|convert)(?![\w])|"
    + _WORDS.format("نسبتهم|نسبتهن|نسبتها|نسبته|النتائج|النتيجه|هذه الارقام|هذا الرقم|هذا العدد|the results|these figures"))
_TOPICAL = 12  # longer turns name their own subject


@dataclass(frozen=True)
class FollowUp:
    text: str
    uses_previous_result: bool


def _plain(text: str) -> str:
    return " ".join(norm(text).replace("ة", "ه").replace("ى", "ي").strip(" ؟?!.،").split())


def is_followup(text: str) -> bool:
    plain = _plain(text)
    return len(plain.split()) <= _TOPICAL and bool(_POINTER.search(plain) or _JOINED.search(plain))


def resolve(question: str, history: list[dict] | None) -> FollowUp | None:
    """Join the turn with the question that opened the topic. None when it stands alone."""
    if not history or not is_followup(question):
        return None
    turns = [message.get("content", "") for message in history if message.get("role") == "user"]
    opening = next((index for index in range(len(turns) - 1, -1, -1) if not is_followup(turns[index])), None)
    if opening is None:
        return None
    operation = bool(_OPERATION.search(_plain(question)))
    parts = [turns[opening]]
    if operation:
        # "Their share" refers to the last group mentioned, not only to the opening question.
        refinements = [turn for turn in turns[opening + 1:] if not _OPERATION.search(_plain(turn))]
        parts += refinements[-1:]
    return FollowUp(" ".join([*parts, question])[-900:], operation)


def previous_sources(history: list[dict] | None, limit: int = 4) -> list[dict]:
    """Sources cited by the latest answers of this conversation, newest first."""
    found: dict[tuple, dict] = {}
    for message in reversed(history or []):
        if message.get("role") == "user" and not is_followup(message.get("content", "")) and found:
            break
        if message.get("role") == "assistant":
            for source in message.get("sources") or []:
                if source.get("scope") != "report":
                    found.setdefault((source.get("document_id"), source.get("chunk_index")), source)
    return list(found.values())[:limit]
