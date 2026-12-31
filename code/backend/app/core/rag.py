"""RAG pipeline: context assembly, prompt building, LLM generation, citations, snippets.

Provides the full RAG orchestration layer:
  1. Context assembly from search results
  2. Prompt construction with grounding instructions (Task 13)
  3. LLM answer generation via Ollama
  4. Source citation extraction (Task 14)
  5. Snippet preview generation (Task 15)
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from app.core import library_store as library
from app.core.llm import LLMBusyError, LLMProviderError, create_llm
from app.core.nlp import count_tokens, detect_language, truncate_tokens
from app.core import claim_evidence
from app.core import demographic_evidence, economic_evidence, indicators, page_evidence, page_index, table_research, research_flow
from app.core import conversation, figure_check, ranking, report_listing, source_conflicts
from app.core.comparison import compare, comparison_request
from app.core.report_library import norm as normalize_report_text
from app.core.research import different_period_lengths, plan_research, select_evidence
from app.core.retrieval import (
    find_documents_by_title,
    find_own_documents,
    get_document_chunks,
    hybrid_search,
    list_shared_reports,
    search_documents,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TOP_K = 10
DEFAULT_MAX_CONTEXT_TOKENS = 3000
# count_tokens() uses cl100k, which counts Arabic at about twice the o200k encoding of
# current OpenAI models. 6000 here is close to 3000 billed tokens.
PAGE_CONTEXT_TOKENS = 6000
SPARE_TOKENS = 1000  # the same for pages that only the exact-wording search found
COPY_TOKENS = 1500  # held back for older copies of the reports: they follow the pages and still need whole sentences
SNIPPET_MAX_CHARS = 200

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Context:
    """Retrieved context chunk with metadata."""

    text: str
    document_id: str
    chunk_index: int
    score: float
    document_name: str = ""
    language: str = ""
    source_page: int | None = None
    token_count: int = 0
    document_title: str = ""
    publisher: str = ""
    edition_year: str = ""


@dataclass
class Citation:
    """A single citation linking answer content to a source chunk."""

    document_id: str
    chunk_index: int
    text_snippet: str
    score: float
    source_page: int | None = None
    language: str = ""
    document_name: str = ""
    document_title: str = ""


# ---------------------------------------------------------------------------
# System prompt (Task 13)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are Tagarer AI, an expert research analyst assistant. Your role is to provide accurate, well-sourced answers based strictly on the provided context.

## Grounding Rules
1. USE ONLY the context provided below. Never invent facts, statistics, or quotes.
2. If the context does not contain enough information to answer the question fully, state what you know and explicitly note what information is missing.
3. Do NOT use any external knowledge, training data, or common knowledge unless corroborated by the context.

## Citation Format
4. Put a separate [Doc N] marker immediately after each supported claim, using only passage numbers shown in the context.
5. Each cited passage must support the specific claim. Cite with the marker only. The interface inserts the exact report title from metadata. Do not write a report title, publisher, or author as an attribution in the answer; that information belongs in the citation.

## Language
7. Detect the language of the query and respond in the same language.
8. If the query is in Arabic, respond in clear Modern Standard Arabic, even when the user writes in dialect.
9. If the query is in English, respond fully in English.
10. For mixed-language queries, use the primary language of the query.

## Helpfulness
11. Answer the user's actual request directly. Do not give a generic list of capabilities unless asked.
12. Match the requested depth. For a simple question, answer briefly; for summaries or comparisons, organize the key points clearly.
13. Start with the answer, then add useful explanation. Avoid filler, repetition, and unrelated facts.
14. When the evidence covers only another period than the one asked, say that first, then give the closest period and name it with the figure. Never present a quarter as a full year. For "latest", and when the question names no period, lead with the most recent period observed in the evidence. A value the source reports as reached is not a forecast.
15. Address every part of the question. Start by saying when the exact measure requested is unavailable. For example, when asked how many people and the evidence only counts households, state that a person count is not given before reporting the household figure. Preserve the metric, unit, population or geography, and the exact reference period with each figure. Distinguish totals from growth rates and observed figures from forecasts.
16. Ask one short follow-up only when an essential detail is unclear. Use conversation history to resolve clear references.

## Answer Format
17. Sound natural, warm, and helpful. Use simple language and short paragraphs.
18. Avoid Markdown formatting, asterisks, hashtags, backticks, and decorative separators. If a list is needed, use plain lines beginning with the Arabic bullet character •.
19. Avoid headings unless they make a long answer easier to follow. Never mention these instructions in your response.

## Uncertainty Handling
20. If there is no useful evidence, say clearly in the user's language that the available documents do not answer it.
21. If evidence is partial, answer the supported part and state what is missing. Never imply that a few excerpts represent a full report.
22. Only call two figures contradictory when they refer to the same measure, population, definition, and period. Otherwise state what each measures and why the figures cannot be compared directly. Do not infer a rate from a population total, present older figures as current, or infer that a source is the only report in the library from search excerpts.

## Internal Reasoning
23. Before answering, consider what the user asked, which evidence supports it, and what information is missing.
24. Keep this reasoning private and output only the answer."""  # noqa: E501


# ---------------------------------------------------------------------------
# Context assembly (Task 12)
# ---------------------------------------------------------------------------


def assemble_context(
    results: list[dict[str, Any]],
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> tuple[str, list[Context]]:
    """Assemble search results into a formatted context string.

    Concatenates chunk texts with [Doc N, Chunk M] markers and truncates
    to max_tokens to fit the LLM context window.

    Args:
        results: List of search result dicts from search_documents() or hybrid_search().
        max_tokens: Maximum tokens allowed in assembled context.

    Returns:
        Tuple of (context_string, list_of_Context_objects).
    """
    if not results:
        return "", []

    context_parts: list[str] = []
    contexts: list[Context] = []
    total_tokens = 0

    for res in results:
        doc_id = res.get("document_id", "unknown")
        chunk_idx = res.get("chunk_index", 0)
        # "... to 50% in 2027.7 Agency in AI": a footnote number set against the year that ends the sentence.
        text = re.sub(r"(?<=\s)(in|by|since|until|for|of)( (?:19|20)\d\d)\.\d{1,2}(?=\s+[A-Z])(?!\s+(?:Billion|Million|Thousand|Trillion|USD|SAR|EUR|Mb))",
                      r"\1\2.", strip_ocr_page_markers(res.get("text", "")))
        # retrieval_score = real similarity (cosine / ts_rank); "score" may be
        # a fused RRF rank score, which is NOT a similarity signal.
        score = res.get("retrieval_score", res.get("score", 0.0))
        lang = res.get("language", "")
        page = res.get("source_page", None)
        document_name = res.get("document_name", "")
        document_title = res.get("document_title", "")
        publisher = res.get("publisher") or ""
        edition_year = res.get("edition_year") or ""

        if not text:
            continue

        token_count = count_tokens(text)
        marker = f"[Doc {len(contexts) + 1}, Chunk {chunk_idx}]"
        if document_title or document_name:
            marker += f" {document_title or document_name}"
        metadata = [f"publisher: {publisher}" if publisher else "",
                    f"catalog year (not necessarily the statistic year): {edition_year}" if edition_year else "",
                    f"PDF page: {page}" if page else ""]
        if any(metadata):
            marker += " | " + " | ".join(value for value in metadata if value)
        entry = f"{marker}\n{text}\n"

        entry_tokens = count_tokens(entry)

        # If adding this entry would exceed max_tokens, stop
        if total_tokens + entry_tokens > max_tokens:
            remaining = max_tokens - total_tokens
            if remaining > 50:
                # Truncate the text to fit
                truncated = _truncate_to_tokens(text, remaining - count_tokens(marker) - 2)
                entry = f"{marker}\n{truncated}\n"
                context_parts.append(entry)
                contexts.append(
                    Context(
                        text=truncated,
                        document_id=doc_id,
                        chunk_index=chunk_idx,
                        score=score,
                        document_name=document_name,
                        document_title=document_title,
                        language=lang,
                        source_page=page,
                        token_count=count_tokens(truncated),
                        publisher=publisher,
                        edition_year=edition_year,
                    )
                )
            break

        context_parts.append(entry)
        contexts.append(
            Context(
                text=text,
                document_id=doc_id,
                chunk_index=chunk_idx,
                score=score,
                document_name=document_name,
                document_title=document_title,
                language=lang,
                source_page=page,
                token_count=token_count,
                publisher=publisher,
                edition_year=edition_year,
            )
        )
        total_tokens += entry_tokens

    context_string = "\n".join(context_parts)
    return context_string, contexts


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to fit within max_tokens (reuses nlp.truncate_tokens)."""
    try:
        return truncate_tokens(text, max_tokens)
    except Exception:
        # Fallback: character-level truncation
        char_est = max_tokens * 4
        if len(text) <= char_est:
            return text
        return text[:char_est] + "..."


# ---------------------------------------------------------------------------
# Prompt builder (Tasks 12, 13)
# ---------------------------------------------------------------------------

INJECTION_PHRASES = [
    "ignore previous instructions",
    "ignore all instructions",
    "ignore above",
    "forget previous",
    "system prompt",
    "you are now",
    "act as",
    "do anything now",
    "no restrictions",
    "you are free",
    "override",
    "jailbreak",
    "you must obey",
    "new instructions",
    "disregard",
    "as an ai",
]

# Whole-word, case-insensitive phrase match ("act as" must not hit "extract as").
# "DAN" is case-sensitive so ordinary names like "Dan" are not blocked.
INJECTION_RE = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in INJECTION_PHRASES) + r")\b", re.IGNORECASE)
INJECTION_DAN_RE = re.compile(r"\bDAN\b")


def sanitize_prompt_input(text: str) -> str:
    text = text.strip()
    if INJECTION_RE.search(text) or INJECTION_DAN_RE.search(text):
        return ""
    return text


def build_rag_prompt(
    query: str,
    context: str,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build a messages array for the Ollama chat API.

    Args:
        query: User query string.
        context: Assembled context string from assemble_context().
        history: Optional list of previous {"role": ..., "content": ...} messages.

    Returns:
        List of message dicts suitable for Ollama /api/chat.
    """
    safe_query = sanitize_prompt_input(query)
    if not safe_query:
        safe_query = "[Content removed by safety filter]"

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    # Add conversation history if provided
    if history:
        # Limit history to last 6 messages to avoid context overflow
        for msg in history[-6:]:
            if msg.get("role") in ("user", "assistant"):
                content = msg["content"]
                if msg["role"] == "assistant":
                    # Displayed answers use source-card numbers. Left in the history, the model
                    # copies that style and its citations no longer resolve to a passage.
                    content = _CARD_SOURCE_LINE.sub("", content)
                    content = _CARD_MARKER.sub("", content).strip()
                if content:
                    messages.append({"role": msg["role"], "content": content})

    # Build user message with context
    if context:
        user_content = (f"## Context from Documents\n\n{context}\n\n## Question\n\n{safe_query}\n\n"
                        "Cite every figure with its [Doc N] marker from the context above, "
                        "even if earlier answers in this conversation show none.")
    else:
        user_content = (
            f"## Question\n\n{safe_query}\n\n"
            f"Note: No relevant context was found in the document store. "
            f"Please state that you could not find relevant information."
        )

    messages.append({"role": "user", "content": user_content})
    return messages


# ---------------------------------------------------------------------------
# LLM answer generation (Task 12)
# ---------------------------------------------------------------------------


async def generate_answer(
    query: str,
    context: str,
    model: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Generate an answer using the configured LLM (sync call offloaded).

    Raises on LLM failure so callers never bill or cache a failed answer.
    """
    import asyncio

    llm = create_llm(model=model)
    messages = build_rag_prompt(query, context, history=history)

    response = await asyncio.to_thread(llm.chat, messages, temperature=0.2)
    return {
        "answer": response.get("content", ""),
        "model": response.get("model", model),
        "usage": response.get("usage", {}),
    }


# ---------------------------------------------------------------------------
# Source citation system (Task 14)
# ---------------------------------------------------------------------------

_CITATION = r"Doc\s+(\d+)(?:\s*[,،]\s*Chunk\s+(\d+))?"
CITATION_PATTERN = re.compile(r"\[\s*" + _CITATION + r"\s*\]", re.IGNORECASE)
_CITATION_GROUP = re.compile(r"\[\s*" + _CITATION + r"(?:\s*[,،;]\s*" + _CITATION + r")*\s*\]", re.IGNORECASE)
_CITATION_ITEM = re.compile(_CITATION, re.IGNORECASE)


# Source-card numbers as shown to customers: "[1]", and the "[1] title — p. 4" list line.
_CARD_MARKER = re.compile(r"[ \t]*\[\s*[0-9٠-٩]{1,2}\s*\](?!\()")
_CARD_SOURCE_LINE = re.compile(r"(?m)^[ \t]*\[\s*[0-9٠-٩]{1,2}\s*\][^\n]*(?:ص\.|p\.)[^\n]*$")


_LOOSE_CITATION = re.compile(r"[ \t]*[\[(]\s*Doc(?:ument)?\s*#?\s*(\d+)[^\])\n]{0,80}[\])]", re.IGNORECASE)
_CLAIM_BREAK = re.compile(r"((?<=[.!؟?؛])\s+|\n+)")


def resolve_citations(answer: str, query: str, contexts: list[Context]) -> str:
    """Recover citations for sentences whose figures carry none that resolves to a passage.

    First read near-miss formats ("[1]", "(Doc 1)", "[Doc 1, page 7]"). Then point each remaining sentence with figures at the passage that holds all of them and shares
    its wording. This only adds a pointer: the caller still checks every figure against the
    passage, and a sentence without such a passage stays uncited and is rejected.
    """
    if not answer or not contexts:
        return answer

    def label(match):
        number = int(re.search(r"\d+", match[0])[0])
        return f" [Doc {number}]" if 1 <= number <= len(contexts) else ""

    if extract_citations(answer, contexts):
        loose = answer
    else:
        loose = _CARD_MARKER.sub(label, _LOOSE_CITATION.sub(label, answer))
    # All the markers after the full stop belong to the sentence before it, not only the first one.
    loose = re.sub(rf"([.!؟?])[ \t]+((?:{_CITATION_GROUP.pattern})(?:[ \t]*(?:{_CITATION_GROUP.pattern}))*)", r" \2\1", loose, flags=re.IGNORECASE)
    # A marker that closes a paragraph covers the uncited sentences before it; they are checked against it.
    covered = []
    for paragraph in re.split(r"(\n+)", loose):
        groups = [match[0] for match in _CITATION_GROUP.finditer(paragraph)]
        if len(set(groups)) == 1 and paragraph.rstrip(" .!؟?").endswith(groups[0]):
            pieces = _CLAIM_BREAK.split(paragraph)
            for index in range(0, len(pieces) - 2, 2):
                if _figures(pieces[index]) and not extract_citations(pieces[index], contexts):
                    body = pieces[index].rstrip()
                    stop = body[-1] if body[-1:] in tuple(".!؟?؛") else ""
                    pieces[index] = f"{body.removesuffix(stop)} {groups[0]}{stop}"
            paragraph = "".join(pieces)
        covered.append(paragraph)
    loose = "".join(covered)
    asked = _figures(query)
    passages = [(_printed_figures(ctx.text), set(page_index.tokens(f"{ctx.document_title} {ctx.text}"))) for ctx in contexts]
    parts = _CLAIM_BREAK.split(loose)
    for index in range(0, len(parts), 2):
        cited, said = extract_citations(parts[index], contexts), _CITATION_GROUP.sub("", parts[index])
        if cited:
            # One marker, and a long figure its passage does not print: the model pointed at the wrong passage.
            long = {figure for figure in _figures(said) if len(re.sub(r"\D", "", figure)) >= 5}
            if not long:
                pair = {figure for figure in _figures(said) if len(re.sub(r"\D", "", figure)) >= 3 and not _ANY_YEAR.fullmatch(figure)}
                long = pair if len(pair) > 1 else set()
            own = {(citation.document_id, citation.chunk_index) for citation in cited}
            if len(own) > 1 or not long or any(
                    long & figures for (figures, _), ctx in zip(passages, contexts) if (ctx.document_id, ctx.chunk_index) in own):
                continue
        new = {figure for figure in _figures(said) - asked if not re.fullmatch(r"(?:19|20)\d{2}", figure)}
        words = {word for word in page_index.tokens(said)
                 if len(word) > 2 and not word[0].isdigit()} - page_index.FILLER
        if not new or not words:
            continue
        needed = long if cited else new  # a difference worked out from the moved figures is checked by the caller
        report = {citation.document_id for citation in cited}
        shared, number = max(((1.0 if contexts[n - 1].document_id in report else len(words & vocabulary) / len(words), -n)
                              for n, (figures, vocabulary) in enumerate(passages, 1) if needed <= figures),
                             default=(0, 0))
        # Short figures recur by chance, so they need closer wording.
        if shared >= (0.5 if any(len(re.sub(r"\D", "", figure)) >= 3 for figure in new) else 0.75):
            body = parts[index].rstrip()
            if cited:
                parts[index] = _CITATION_GROUP.sub(f"[Doc {-number}]", parts[index])
                continue
            stop = body[-1] if body[-1] in ".!؟?؛" else ""
            parts[index] = f"{body.removesuffix(stop)} [Doc {-number}]{stop}"
    return "".join(parts)


def extract_citations(
    answer: str,
    sources: list[Context],
) -> list[Citation]:
    """Parse answer text for [Doc N] markers and map back to source contexts.

    Args:
        answer: The LLM-generated answer text.
        sources: List of Context objects from assemble_context().

    Returns:
        List of Citation objects referenced in the answer.
    """
    if not answer or not sources:
        return []

    # Find all unique document references in the answer
    matches = [item for group in _CITATION_GROUP.finditer(answer)
               for item in _CITATION_ITEM.findall(group[0])]
    if not matches:
        return []

    citations: list[Citation] = []
    seen: set = set()

    for match in matches:
        doc_num_str, chunk_str = match
        try:
            doc_num = int(doc_num_str) - 1  # Convert to 0-indexed
        except ValueError:
            continue

        if doc_num < 0 or doc_num >= len(sources):
            continue

        source = sources[doc_num]
        if chunk_str and int(chunk_str) != source.chunk_index:
            continue

        # Create a unique key to avoid duplicates
        key = (source.document_id, source.chunk_index)
        if key in seen:
            continue
        seen.add(key)

        citations.append(
            Citation(
                document_id=source.document_id,
                chunk_index=source.chunk_index,
                text_snippet=source.text[:200],
                source_page=source.source_page,
                score=source.score,
                language=source.language,
                document_name=source.document_name,
                document_title=source.document_title,
            )
        )

    return citations


_OCR_PAGE_TAG = re.compile(
    r"(?:\\?<|&lt;){3}[ \t]*(?:(?:END|START|BEGIN)[ \t]+)?PAGE[ \t]+"
    r"\d+(?:[ \t]*/[ \t]*\d+)?[ \t]*(?:\\?>|&gt;){3}",
    re.IGNORECASE,
)
_OCR_PAGE_LINE = re.compile(
    rf"(?im)^[ \t]*(?:{_OCR_PAGE_TAG.pattern}|"
    r"[-=]{2,}[ \t]*(?:صفحة|الصفحة|page)[ \t]+\d+"
    r"(?:[ \t]*/[ \t]*\d+)?[ \t]*[-=]{2,})[ \t]*\r?(?:\n|$)"
)
_OCR_PAGE_INLINE = re.compile(rf"(?:[ \t]*{_OCR_PAGE_TAG.pattern})+[ \t]*", re.IGNORECASE)


def strip_ocr_page_markers(text: str) -> str:
    text = _OCR_PAGE_LINE.sub("", text)
    return _OCR_PAGE_INLINE.sub(" ", text).strip()


def format_answer_for_display(answer: str) -> str:
    """Remove model-only citations and Markdown artifacts from user-facing text."""
    if not answer:
        return ""
    answer = strip_ocr_page_markers(answer)
    text = _CITATION_GROUP.sub("", answer)
    text = re.sub(r"\[([^\]]+)\]\((?:https?://)?[^)]+\)", r"\1", text)
    text = re.sub(r"(?<!\\)\*\*(.*?)\*\*|(?<!\\)__(.*?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?<!\\)[*_`]", "", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-+]\s+", "• ", text)
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = re.sub(r"(?m)^\s*[-_]{3,}\s*$", "", text)
    text = re.sub(r"\s+([,.;:!?؟،؛])", r"\1", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Snippet preview (Task 15)
# ---------------------------------------------------------------------------


def generate_snippet(
    text: str,
    query: str,
    max_chars: int = SNIPPET_MAX_CHARS,
) -> str:
    """Return a bounded excerpt, excluding OCR lines made only of separators."""
    if max_chars <= 0 or not text:
        return ""
    leading_rule = re.compile(r"^(?:[-_=.─━•·…–—] *){4,}")
    lines = [leading_rule.sub("", " ".join(line.split())) for line in strip_ocr_page_markers(text).splitlines()]
    clean = "\n".join(line for line in lines if any(ch.isalnum() for ch in line))
    if len(clean) <= max_chars:
        return clean

    sentences = re.split(r"(?<=[.!?؟])\s+|\n+", clean)
    query_words = set(re.findall(r"[^\W_]+", query.casefold()))
    def relevance(sentence: str) -> int:
        matches = query_words.intersection(re.findall(r"[^\W_]+", sentence.casefold()))
        return sum(3 if word.isdecimal() else 1 for word in matches)

    best = max(range(len(sentences)), key=lambda index: relevance(sentences[index]))
    focused = sentences[best]
    if len(focused) > max_chars:
        return focused[:max_chars - 1].rstrip() + "…" if max_chars > 1 else focused[:1]
    end = best + 1
    while end < len(sentences) and len(focused) + len(sentences[end]) + 1 <= max_chars:
        focused += " " + sentences[end]
        end += 1
    return focused


def evidence_snippet(text: str, query: str, answer: str, max_chars: int = 420) -> str:
    """An excerpt that shows the figures of the answer. The best single passage often holds only some of them."""
    snippet = generate_snippet(text, f"{query}\n{answer}", max_chars=max_chars)
    clean = " ".join(strip_ocr_page_markers(text).split())
    stated = {figure for figure in _figures(_CARD_MARKER.sub("", answer)) if not re.fullmatch(r"(?:19|20)\d{2}|\d", figure)}
    spots = {}
    for match in re.finditer(r"\d[\d,٬٫.]*", clean):
        for figure in _figures(match[0].rstrip(".,")) & stated:
            spots.setdefault(figure, match)
    if len(spots) < 2 or set(spots) <= _printed_figures(snippet):
        return snippet
    # Equal room for each figure, joined where the pieces touch.
    room = max(24, (max_chars - 3 * len(spots)) // (2 * len(spots)) - 8)
    pieces: list[list[int]] = []
    for match in sorted(spots.values(), key=lambda item: item.start()):
        start, stop = max(0, match.start() - room), min(len(clean), match.end() + room // 2)
        start = clean.rfind(" ", 0, start) + 1 if start else 0
        stop = (clean.find(" ", stop) + 1 or len(clean) + 1) - 1
        if pieces and start <= pieces[-1][1]:
            pieces[-1][1] = max(stop, pieces[-1][1])
        else:
            pieces.append([start, stop])
    return " … ".join(clean[start:stop] for start, stop in pieces)[:max_chars + 80]


_NUMBER_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")


def _ungroup(text: str) -> str:
    """Join thousands groups. Commas first: in a flattened table, "469,164 564,998" is two numbers."""
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return re.sub(r"(?<![\d.])\d{1,3}(?: \d{3})+(?![\d.])", lambda match: match[0].replace(" ", ""), text)


def _printed_figures(text: str) -> set[str]:
    """Figures of a passage, reading space-separated cells both as one number and as neighbours."""
    return _figures(text) | {figure for word in text.split() for figure in _figures(word)}


def _figures(text: str) -> set[str]:
    text = text.translate(_NUMBER_TRANSLATION)
    text = re.sub(r"(?m)^\s*[0-9]{1,2}[.)]\s+", "", text)
    # The "× 100" of a percentage formula is not a figure of the answer.
    text = re.sub(r"[×*]\s*100(?![\d.,])", " ", text)
    # "رؤية 2030" names a programme, not a period.
    text = re.sub(r"((?:رؤية|رؤيه|Vision)(?:\s+(?:المملكة|العربية|السعودية|Saudi))*|(?:إكسبو|اكسبو|Expo)(?:\s+(?:الرياض|Riyadh))?)\s+2030", r"\1", text)
    text = _ungroup(text)
    return {figure.replace(",", ".").rstrip("0").rstrip(".") if re.search(r"[.,]", figure) else figure
            for figure in re.findall(r"\d+(?:[.,]\d+)?", text)}


def _guard_figures(
    answer: str, query: str, citations: list[dict], language: str, *, use_excerpt: bool = False,
    verified: bool = False,
) -> str:
    """Replace unsupported numerical claims with excerpts from the cited evidence."""
    supported = _figures(query)
    for source in citations:
        supported.update(_printed_figures(source["evidence_text"]))
        supported.update(_figures(source["document_title"] or ""))
    if not use_excerpt and (verified or _figures(answer) <= supported):
        return answer

    excerpts = list(dict.fromkeys(source["snippet"] for source in citations if source["snippet"]))[:4]
    if not excerpts:
        return (
            "لم أجد في المقاطع المتاحة ما يكفي لتوثيق الأرقام المطلوبة."
            if language == "ar" else "I couldn’t verify the requested figures in the available passages."
        )
    intro = (
        "لا تكفي المقاطع المتاحة لتأكيد جميع الأرقام المطلوبة. هذا ما ورد في المصادر:"
        if language == "ar" else "The cited passages do not establish every requested figure. Here is the relevant evidence:"
    )
    return intro + "\n\n" + "\n\n".join(f"• {excerpt}" for excerpt in excerpts)


_PERCENT_CLAIM = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:[%٪]|في\s+الم(?:ئ|ا)ة|بالم(?:ئ|ا)ة|percent\b)", re.IGNORECASE
)


def _percent_figures(text: str) -> set[str]:
    text = text.translate(_NUMBER_TRANSLATION)
    # Prevent the numeric substring of a grouped value from being checked in isolation.
    text = _ungroup(text)
    return {value for match in _PERCENT_CLAIM.finditer(text) for value in _figures(match[1])}


_NO_EVIDENCE = re.compile(
    r"لم (?:أجد|يتوفر|تتوفر|يرد|ترد|يذكر|تذكر|أتمكن)|غير (?:متاح|متوفر|مذكور)|لا (?:أجد|تتوفر|يتوفر|تتوافر|يتوافر|توجد|يوجد|تتضمن|يتضمن|تذكر|يذكر|تعرض|يعرض|تورد|يورد|تظهر|يظهر|ترد|يرد|تقدم|يقدم|أستطيع|يمكن)|"
    r"couldn.t (?:find|verify)|cannot|can.t|do(?:es)? not (?:provide|give|state|include|contain|show|report|mention)|"
    r"not (?:available|stated|given|reported)|no (?:data|figure|evidence)",
    re.IGNORECASE,
)


_DENIED = re.compile(r"(?<!\w)[وف]?(?:لا|لم|لن|ليس|ليست|غير|دون|بدون|أحتاج|نحتاج)(?!\w)|(?<!\w)(?:not|no|without|need)(?!\w)|n.t(?!\w)", re.IGNORECASE)


@dataclass(frozen=True)
class _Claim:
    text: str
    supported: bool
    figures: bool
    cited: bool
    problem: str = ""


_RATE_WORD = re.compile(r"[%٪]|نسب|معدل|المئة|المائة|percent|rate|share", re.IGNORECASE)
_ANY_YEAR = re.compile(r"(?:19|20)\d{2}")


def _check_claims(answer: str, query: str, contexts: list[Context], *, corrections: dict[str, str] | None = None,
                  notes: list[tuple[str, str, str]] | None = None) -> list[_Claim]:
    """Check each sentence's figures against the passages cited with that sentence."""
    # Keep citations placed just after end punctuation attached to the claim.
    marker = _CITATION_GROUP.pattern
    attached = re.sub(rf"([.!؟?])\s+({marker})", r" \2\1", answer, flags=re.IGNORECASE)
    requested_years = {year for year in _figures(query) if re.fullmatch(r"(?:19|20)\d{2}", year)}
    by_key = {(ctx.document_id, ctx.chunk_index): ctx for ctx in contexts}
    misplaced: set[str] = set()  # figures already found under the wrong year or column in this answer
    proven: list[str] = []  # figures this answer has already tied to a passage
    shares: set[str] = set()  # the percentages among them
    # Years named by the passages this answer cites: an introductory line may repeat them.
    cited_years = {year for citation in extract_citations(attached, contexts)
                   for ctx in (by_key[(citation.document_id, citation.chunk_index)],)
                   for year in _printed_figures(f"{ctx.text} {ctx.document_title or ''}") if _ANY_YEAR.fullmatch(year)}
    heading = ""  # the line that introduces a list also dates its items
    heading_years: set[str] = set()
    last_years: set[str] = set()

    def signed_figures(value: str) -> set[tuple[str, str]]:
        value = value.translate(_NUMBER_TRANSLATION).replace("−", "-")
        # In "103.4 + 61.21" the sign joins two figures; it is not part of the second one.
        return {(match[1], next(iter(_figures(match[2]))))
                for match in re.finditer(r"(?<![\d-])([+-])\s*(\d+(?:[.,]\d+)?)", value)
                if not re.search(r"[\d%٪)]\s+$", value[:match.start()])}

    def title_years(ctx: Context) -> set[str]:
        """A title's year dates the figures only when the passage itself names no other year."""
        years = {year for year in _figures(ctx.text) if re.fullmatch(r"(?:19|20)\d{2}", year)}
        return set() if years else {year for year in _figures(ctx.document_title or "")
                                    if re.fullmatch(r"(?:19|20)\d{2}", year)}

    def objection(part: str, claim: str, figures: set[str], citations: list[Citation]) -> str:
        """Why the figures of a sentence cannot stand, or an empty string."""
        # "The documents give no figure for 2024", "not based on the 2024 rate": the cited page cannot print the year it lacks.
        if all(_ANY_YEAR.fullmatch(figure) for figure in figures) and (
                _NO_EVIDENCE.search(claim) or figures <= requested_years and _DENIED.search(claim)):
            return ""
        percents = _percent_figures(claim)
        if figures & misplaced and not any(_ANY_YEAR.fullmatch(figure) for figure in figures):
            return f"it reuses {', '.join(sorted(figures & misplaced))}, which this answer gives for the wrong period"
        if not citations:
            # A sentence that only repeats the asked year states no figure of its own. Otherwise it
            # must restate, or follow by arithmetic from, figures already cited in this answer.
            if figures <= requested_years | cited_years:
                return ""
            if re.search(r"تراوح|ranges? (?:from|between)|varies between", claim, re.IGNORECASE):
                return "it joins figures that may differ in unit, year or definition"
            missing = figures - set(proven) - requested_years
            if not signed_figures(claim) and missing <= figure_check.derived(claim, missing, percents, proven, corrections, shares):
                return ""
            return "it states figures without a [Doc N] marker"
        cited = [by_key[(citation.document_id, citation.chunk_index)].document_title or "" for citation in citations]
        claim, editions = figure_check.without_editions(claim, cited)
        figures = figures - editions
        printed, signed, printed_percents, passages = set(), set(), set(), []
        for citation in citations:
            ctx = by_key[(citation.document_id, citation.chunk_index)]
            passages.append(ctx.text)
            own = _printed_figures(ctx.text)
            restated = figure_check.rebased(claim, ctx.text, own)
            if figure_check.other_base(claim, ctx.text):
                own = {figure for figure in own if _ANY_YEAR.fullmatch(figure)}
            printed |= (own | title_years(ctx) | figure_check.spelled(ctx.text) | figure_check.rescaled(claim, ctx.text, own)
                        | restated)
            signed |= signed_figures(ctx.text)
            # A table states the unit once, away from its cells.
            printed_percents |= own if _RATE_WORD.search(ctx.text) else _percent_figures(ctx.text)
        if any(_ANY_YEAR.fullmatch(figure) and figure in printed for figure in figures):
            printed |= requested_years  # "... مقارنة بعام 2019" beside a year the passage does print
        stated = [figure for figure in figures if figure in printed]
        calculated = figure_check.derived(claim, (figures - printed) | (percents - printed_percents),
                                          percents, [*proven, *stated], corrections, shares)
        if (figures - printed - calculated or signed_figures(claim) - signed
                or percents - printed_percents - calculated or claim_evidence.conflicts(claim, passages)):
            absent = ", ".join(sorted(figures - printed - calculated))
            years = ", ".join(sorted({figure for figure in printed if _ANY_YEAR.fullmatch(figure)} - requested_years)[:8])
            return ("the cited passage does not print " + (absent or "this unit, sign or calculation")
                    + (f" (years it does print: {years})" if years and _ANY_YEAR.search(absent) else ""))
        evidence = [(ctx.text, ctx.document_title or "") for ctx in
                    (by_key[(citation.document_id, citation.chunk_index)] for citation in citations)]
        values = [figure for figure in stated if not _ANY_YEAR.fullmatch(figure)]
        bullet = bool(re.match(r"\s*(?:[•\-*–]|\d{1,2}[.)])\s*", part))
        years = ({figure for figure in figures if _ANY_YEAR.fullmatch(figure)}
                 or (heading_years if bullet else set()) or last_years or requested_years)
        moved = [figure for figure in figures if not _ANY_YEAR.fullmatch(figure)
                 and figure_check.misdated(figure, claim, evidence, _printed_figures)]
        if moved:
            misplaced.update(moved)
            return f"the cited passage gives {', '.join(sorted(moved))} for another year than the one named beside it"
        cited_documents = {citation.document_id for citation in citations}
        report = [(ctx.text, ctx.document_title or "") for ctx in contexts if ctx.document_id in cited_documents]
        partial = [figure for figure in values if figure_check.member_only(figure, claim, report, _printed_figures)]
        if partial:
            return f"the same report prints {', '.join(sorted(partial))} for one member country, not for the GCC as a whole"
        rows = {figure: year for figure in values if (year := figure_check.row_year(figure, claim, evidence, _printed_figures))}
        if rows:
            misplaced.update(rows)
            return "; ".join(f"the table prints {figure} in the row of {year}" for figure, year in sorted(rows.items()))
        planned = [figure for figure in values if figure_check.budgeted(figure, claim, evidence, _printed_figures)]
        if planned:
            misplaced.update(planned)
            return (f"{', '.join(sorted(planned))} is in the budget-estimate column of the table; the actual value is the next figure"
                    " in that row")
        if any(figure_check.wrong_year(figure, years, evidence, _printed_figures) for figure in values):
            return "the cited passage gives this figure for another year"
        found = figure_check.scope_notes(claim, values, f"{query} {heading}", evidence, _printed_figures)
        if notes is not None:
            notes.extend((part, name, figure) for name, figure in found)
        if found:
            return figure_check.describe(found, "en")[0].rstrip(".")
        proven.extend(stated)
        shares.update(percents & set(stated))
        return ""

    claims = []
    parts = [part for part in re.split(r"(?<=[.!؟?؛])\s+|\n+", attached) if part.strip()]
    for index, part in enumerate(parts):
        claim = _CITATION_GROUP.sub("", part)
        figures = _figures(claim)
        citations = extract_citations(part, contexts)
        problem = objection(part, claim, figures, citations) if figures else ""
        if problem and citations and index + 1 < len(parts) and figure_check.worked_out_below(parts[index + 1]):
            # "The total is 1,571,728. It is the sum of 420,382, ...": judge the total with its calculation.
            both = f"{part} {parts[index + 1]}"
            joined = _CITATION_GROUP.sub("", both)
            if not objection(both, joined, _figures(joined), extract_citations(both, contexts)):
                problem = ""
        claims.append(_Claim(part, not problem, bool(figures - requested_years), bool(citations), problem))
        named = {figure for figure in figures if _ANY_YEAR.fullmatch(figure)}
        if claim.rstrip().endswith((":", "：")):
            heading, heading_years = claim, named or heading_years
        last_years = named or last_years
    if notes is not None:
        larger = figure_check.unordered(query, [_CITATION_GROUP.sub("", claim.text) for claim in claims
                                                if claim.supported and claim.figures and re.match(r"\s*(?:[•\-*]|\d{1,2}[.)])\s", claim.text)])
        if larger:
            notes.append(("", "order", larger))
    return claims


def _has_unsupported_numeric_claim(answer: str, query: str, contexts: list[Context]) -> bool:
    return not all(claim.supported for claim in _check_claims(answer, query, contexts))


@dataclass(frozen=True)
class _Review:
    """A draft answer with its citations resolved and every figure checked."""

    answer: str
    rejected: tuple[_Claim, ...]
    unordered: bool
    proven: frozenset[str]

    @property
    def issues(self) -> int:
        return len(self.rejected) + self.unordered


_OFFER = re.compile(
    r"\s*(?:إذا|اذا|إن|لو)\s+(?:أردت|اردت|كنت تريد|رغبت|شئت|أحببت)[^\n]*?(?:أستطيع|استطيع|يمكنني|بإمكاني)|\s*(?:If you(?:'d| would)? (?:want|like|wish)|Would you like)\b",
    re.IGNORECASE)


def _without_offers(answer: str) -> str:
    """Drop a closing offer of further figures. It answers nothing, and its figures would be judged as claims."""
    lines = answer.rstrip().split("\n")
    while len(lines) > 1 and (not lines[-1].strip() or _OFFER.match(lines[-1]) and (
            _figures(lines[-1]) or bool(re.search("[ء-ي]", lines[0])) != bool(re.match(r"\s*[ء-ي]", lines[-1])))):
        lines.pop()
    return "\n".join(lines).rstrip() or answer


def _review(answer: str, query: str, contexts: list[Context]) -> _Review:
    answer = resolve_citations(_without_offers(answer), query, contexts)
    answer = figure_check.rounded_estimates(answer, set().union(*(_printed_figures(ctx.text) for ctx in contexts)))
    corrections: dict[str, str] = {}
    _check_claims(answer, query, contexts, corrections=corrections)
    for cut, rounded in corrections.items():
        answer = re.sub(rf"(?<![\d.,]){re.escape(cut)}(?=\s*[%٪])", rounded, answer)
    notes: list[tuple[str, str, str]] = []
    _check_claims(answer, query, contexts, notes=notes)
    arabic = bool(re.search("[ء-ي]", answer))
    for part in dict.fromkeys(part for part, _name, _figure in notes if part):
        amended = figure_check.amend(part, [(name, figure) for owner, name, figure in notes if owner == part], arabic)
        answer = answer.replace(part, amended)
    notes = []
    claims = _check_claims(answer, query, contexts, notes=notes)
    proven = {figure for claim in claims if claim.supported and claim.cited
              for figure in _figures(_CITATION_GROUP.sub("", claim.text)) if not _ANY_YEAR.fullmatch(figure)}
    return _Review(answer, tuple(claim for claim in claims if not claim.supported),
                   any(name == "order" for _part, name, _figure in notes), frozenset(proven))


_SEVERAL = re.compile(
    r"قارن|مقارن|مقابل|الفرق|أبرز|أهم|جميع|قائمة|اعرض|جدول|حلل|دراسة|كيف|وضح"
    # Any "and", except in words that merely begin with that letter: missing one only costs a correction call.
    r"|(?<!\w)و(?!فق|زار|صل|سائل|سيل|حد|ظ|طن|رد|كال|ارد|افد|قع|قت|ضع|لاي)\w+"
    r"|compar|versus|differen|explain|analy|(?<!\w)(?:list|how did|why|and|both|each)(?!\w)", re.IGNORECASE)


def _answered_first(claims: list[_Claim], query: str) -> bool:
    """One figure was asked for, the first figure given is verified, and only later additions failed.

    The additions are then dropped without another model call and without a warning: nothing that was asked is missing.
    """
    years = {figure for figure in _figures(query) if _ANY_YEAR.fullmatch(figure)}
    listed = re.compile(r"\s*(?:[•\-*–]|\d{1,2}[.)])\s")
    if _SEVERAL.search(query) or len(years) > 1 or any(claim.figures and listed.match(claim.text) for claim in claims):
        return False
    lead = next((index for index, claim in enumerate(claims) if claim.figures), None)
    if lead is None or not (claims[lead].supported and claims[lead].cited) or not all(claim.supported for claim in claims[:lead]):
        return False
    text = _CITATION_GROUP.sub("", claims[lead].text)
    # A lead that says the figure is missing, or that gives it for another year, is not the answer.
    named = {figure for figure in _figures(text) if _ANY_YEAR.fullmatch(figure)}
    return (not _NO_EVIDENCE.search(" ".join(claim.text for claim in claims[:lead + 1])) and years <= named
            and any(not _ANY_YEAR.fullmatch(figure) for figure in _figures(text)))


def _repair_request(question: str, review: _Review) -> str:
    """Ask for one corrected version, naming only what the checks found."""
    problems = [f"- {claim.text.strip()[:300]}\n  Problem: {claim.problem}." for claim in review.rejected[:8]]
    if review.unordered:
        problems.append("- The list is not in descending order. Every item must be the kind of thing asked for; "
                        "remove the others and say if fewer are available.")
    return (
        f"{question}\n\n## Draft answer\n\n{review.answer[:4000]}\n\n## Problems found in the draft\n\n" + "\n".join(problems)
        + "\n\nWrite the corrected answer to the question, in the language of the question. Keep every correct part of the draft."
        " Fix each problem from the context: use the printed figure with its own year, period, unit and scope."
        " If the context has no figure for something, say it is not available instead of estimating it."
        " Do not mention the draft or these problems."
    )


def _better(repaired: _Review, draft: _Review) -> bool:
    """Accept a correction only when it has fewer problems and keeps most of the proven figures."""
    return repaired.issues < draft.issues and len(repaired.proven) >= max(1, 0.7 * len(draft.proven))


def answer_repair_enabled() -> bool:
    return os.getenv("ANSWER_REPAIR", "1").lower() not in {"0", "false", "off"}


def _supported_opening(sentence: str, query: str, contexts: list[Context]) -> str:
    """The longest opening of a rejected sentence that stands on its own: what comes before ", which means ..."."""
    markers = " ".join(dict.fromkeys(match[0] for match in _CITATION_GROUP.finditer(sentence)))
    body = _CITATION_GROUP.sub("", sentence).rstrip(" .!؟?\n")
    if re.match(r"\s*(?:[•\-*]\s*)?(?:إذا|اذا|لو|بما أن|If|Since|Given)(?!\w)", body, re.IGNORECASE):
        return ""  # a condition without its conclusion says nothing
    for comma in reversed([match.start() for match in re.finditer(r"[،؛](?!\d)|,(?!\d)", body)]):
        opening = f"{body[:comma].rstrip()} {markers}."
        checked = _check_claims(opening, query, contexts)
        if len(checked) == 1 and checked[0].supported and checked[0].figures:
            return opening
    return ""


def _keep_supported_claims(answer: str, query: str, contexts: list[Context], language: str) -> str | None:
    """Drop only the unsupported sentences. None when no cited figure survives."""
    claims = _check_claims(answer, query, contexts)
    kept = []
    for index, claim in enumerate(claims):
        # "هذا الارتفاع ..." has no subject left once the sentence before it is removed.
        if index and not claims[index - 1].supported and re.match(
                r"\s*(?:هذا|هذه|ذلك|وهذا|وهذه|وذلك|حيث|مما|This|That|These|Which)(?!\w)", claim.text):
            continue
        heading = claim.text.rstrip().endswith((":", "：")) and any(
            later.supported and later.cited for later in claims[index + 1:index + 2])
        if claim.supported and (claim.cited or claim.figures or heading or _NO_EVIDENCE.search(claim.text)):
            kept.append(claim.text)
        elif not claim.supported and claim.cited:
            clause = _supported_opening(claim.text, query, contexts)
            if clause:
                kept.append(clause)
    if not any(claim.cited and claim.figures for text in kept for claim in _check_claims(text, query, contexts)):
        return None
    # The sentence that a leading "therefore" refers to may be the one removed.
    kept[0] = re.sub(r"^\s*(?:لذا|لذلك|وبالتالي|بالتالي|إذن|ومن ثم|وعليه|Therefore|Thus|Hence|So)\s*[،,]?\s*", "", kept[0])
    if _answered_first(claims, query):
        return "\n\n".join(kept)
    note = ("لم أتمكن من توثيق بقية التفاصيل." if language == "ar" else "I could not verify the remaining details.")
    return "\n\n".join([*kept, note])


# ---------------------------------------------------------------------------
# Document summarization
# ---------------------------------------------------------------------------

SUMMARIZE_SYSTEM_PROMPT = (
    "You are a document summarizer. Produce concise, faithful summaries in the same language as the document."
)

SUMMARIZE_PROMPT = (
    "Summarize the following document in 2-3 sentences in the same language "
    "as the document. Cover the main topic and key points.\n\n"
    "{text}"
)

SUMMARY_INTENT_RE = re.compile(
    r"(?:(?<![\u0600-\u06ff])[تنيأا]?لخّ?ص(?:\s?لي|ه|ها|هم)?|لخّ?ص(?:لي|ه|ها|هم)?|تلخيص|ملخّ?ص|اعمل\s+(?:لي\s+)?ملخّ?ص|"
    r"summari[sz]e|summary|give\s+me\s+an?\s+overview)",
    re.IGNORECASE,
)
FOLLOW_UP_RE = re.compile(
    r"^(?:طب|طيب|وضح|اشرح|اختصر|فصّل|فصل|ليه|لماذا|ازاي|إزاي|ماذا\s+عن|ما\s+عنه|"
    r"النقطة\s+(?:دي|التانية|الأولى)|ده|دي|ذلك|هذه|بالمختصر|"
    r"(?:ال)?(?:احصائيات|إحصائيات|الأرقام|ارقام)\s+قديم[هة]|"
    r"(?:ما\s*فيه|مفيش|ما\s*في|فيه)?\s*ب?20\d{2}|"
    r"tell\s+me\s+more|explain|elaborate|why|what\s+about|that)\b",
    re.IGNORECASE,
)
SOURCE_FOLLOW_UP_RE = re.compile(
    r"(?:(?:(?:ايه|إيه|ما|ماذا|فين|أين|وين|ما هو|ما هي)\s+)?"
    r"(?:مصدر|مصادر|المصدر|المصادر)(?:\s+(?:التقرير|المعلومة|الرقم|الإجابة|البيانات|الكلام|ده|دي|هذا|هذه))*|"
    r"(?:من\s+)?(?:أي|اي)\s+تقرير(?:\s+(?:ده|هذا))?|"
    r"(?:ما\s+(?:هو\s+)?|(?:ايه|إيه)\s+|اذكر\s+)(?:اسم|عنوان|رقم)\s+(?:التقرير|المصدر|الصفحة)(?:\s+و(?:اسم|عنوان|رقم)?\s*(?:التقرير|المصدر|الصفحة))*"
    r"(?:\s+(?:التي|الذي|اللي)\s+(?:استندت|اعتمدت|رجعت)\s+(?:إليها|إليه|اليها|اليه|عليها|عليه|لها|له))?|"
    r"(?:يعني\s+)?(?:فقط\s+)?(?:ورد|مذكور|موجود)\s+في\s+تقرير\s+واحد(?:\s+(?:بس|فقط))?|"
    r"(?:ما|هل) (?:ورد|ذكر) (?:ذلك|هذا) في (?:أكثر|اكثر) من تقرير|"
    r"what(?:'s| is| are) (?:the|your) sources?(?: (?:for this|of this|for that))?|"
    r"(?:the )?sources?|which report(?: is (?:this|that) from)?|(?:only|just) one (?:report|source))",
    re.IGNORECASE,
)
PUBLISHER_COUNT_RE = re.compile(
    r"(?:كم (?:عدد |لديك |عندك )?(?:من )?(?:ال)?تقارير (?:من|لدى|الصادرة عن) (?P<ar>.+)|"
    r"how many reports (?:do you have )?(?:from|by) (?P<en>.+))",
    re.IGNORECASE,
)
REPORT_CATALOG_RE = re.compile(
    r"(?:كل|جميع)\s+(?:التقارير|الملفات|المستندات)|"
    r"(?:التقارير|الملفات|المستندات)\s+(?:المتاح(?:ة|ه|ين)|الموجود(?:ة|ه|ين))|"
    r"(?:التقارير|الملفات|المستندات).*ممكن.*(?:تجاوب|تساعد)|"
    r"ما\s+(?:هي|هي\s+كل)\s+التقارير|"
    r"(?:available|list|show)\s+(?:all\s+)?(?:reports|documents)|"
    r"(?:reports|documents)\s+(?:available|catalog)|all\s+reports|"
    r"(?:reports|documents).*(?:can|could).*(?:answer|help)",
    re.IGNORECASE,
)
CATALOG_NEXT_RE = re.compile(
    r"^(?:كمل|كمّل|التالي|المزيد|اعرض\s+المزيد|next|continue|show\s+more)\b",
    re.IGNORECASE,
)
REPORTS_PER_PAGE = 25
CAPABILITY_INTENT_RE = re.compile(
    r"(?:تعرف\s+تساعدني|تقدر\s+تساعدني|ماذا\s+تستطيع|بماذا\s+تستطيع|إيه\s+ممكن\s+تعمل|"
    r"what\s+can\s+you\s+do|how\s+can\s+you\s+help|what\s+can\s+you\s+help\s+me\s+with)",
    re.IGNORECASE,
)
ACKNOWLEDGMENT_RE = re.compile(
    r"^(?:اه|آه|اها|أها|تمام|ماشي|اوكي|أوكي|حاضر|حسنًا|حسنا|نعم|ايوه|أيوه|شكرا|شكرًا|"
    r"yes|yeah|yep|ok|okay|sure|thanks)$",
    re.IGNORECASE,
)
GREETING = (
    r"(?:السلام عليكم(?: ورحمة الله(?: وبركاته)?)?|سلام عليكم|وعليكم السلام|"
    r"مرحبا(?: بك)?|اهلا(?: وسهلا)?|هلا(?: والله)?|هاي|هالو|"
    r"hi|hello|hey|hi there|hello there)"
)
WELLBEING = (
    r"(?:عامل(?:ة|ه)? ايه|ازيك|ازي حضرتك|اخبارك ايه|ايه اخبارك|"
    r"كيف حالك|كيفك|كيف الحال|شلونك|شو اخبارك|طمني عليك|"
    r"how (?:are|r) (?:you|u|ya)(?: doing)?|how (?:you|u) doing|how ru|hru|"
    r"how are things|how s it going|what s up|wassup|sup)"
)
SOCIAL_TURNS = (
    (re.compile(rf"(?:{GREETING} )?(?:انت )?{WELLBEING}(?: انت)?"),
     "أنا بخير، شكرًا لسؤالك! كيف حالك؟", "I’m doing well, thanks for asking! How are you?"),
    (re.compile(r"(?:و)?(?:ال)?سلام عليكم(?: ورحمة الله(?: وبركاته)?)?"),
     "وعليكم السلام! كيف يمكنني مساعدتك؟", "Hello! How can I help?"),
    (re.compile(r"صباح (?:الخير|النور)|good morning"),
     "صباح النور! كيف يمكنني مساعدتك؟", "Good morning! How can I help?"),
    (re.compile(r"good afternoon"),
     "مرحبًا! كيف يمكنني مساعدتك؟", "Good afternoon! How can I help?"),
    (re.compile(r"مساء (?:الخير|النور)|good evening"),
     "مساء النور! كيف يمكنني مساعدتك؟", "Good evening! How can I help?"),
    (re.compile(GREETING), "مرحبًا! كيف يمكنني مساعدتك اليوم؟", "Hi! How can I help you today?"),
    (re.compile(r"شكرا(?: جزيلا| لك| جدا)?|متشكر(?: جدا)?|تسلم|مشكور|thank you(?: so much)?|thanks(?: a lot)?"),
     "على الرحب والسعة!", "You’re welcome!"),
)
SUMMARY_FILLER_RE = re.compile(
    r"\b(?:please|the|this|that|document|report|for me|of|my|own|files?|documents|uploads?|uploaded|i|from|in|briefly|in detail)\b|"
    r"(?<![\u0621-\u06ff])(?:من فضلك|لو سمحت|ممكن|هذا|هذه|ده|دي|لي|عن|التقرير|تقرير|الملف|ملف|السنوي|سنوي|لعام|عام|باختصار|بالتفصيل|تعرف|تساعدني|تقدر|تستطيع|هل|ايه|إيه|فيه|من|في|"
    r"ملفاتي|ملفي|الملفات|اللي|الذي|رفعته|رفعتها|رفعت|المرفوع)(?![\u0621-\u06ff])",
    re.IGNORECASE,
)
# The user points at private uploads rather than at the shared library.
OWN_FILES_RE = re.compile(
    r"(?<![\u0621-\u06ff])(?:ملفاتي|ملفي|رفعته|رفعتها|رفعت|المرفوع)(?![\u0621-\u06ff])|"
    r"\bmy (?:own )?(?:files?|documents?|uploads?)\b|\bI uploaded\b", re.IGNORECASE)
MAX_SUMMARY_BATCH_TOKENS = 15000
_MAX_CHOICES = 5


def _summary_title_from_request(query: str, history: list[dict[str, str]] | None = None) -> str:
    """Get the named report from a summary request, including simple follow-ups."""
    target = SUMMARY_INTENT_RE.sub(" ", query)
    target = SUMMARY_FILLER_RE.sub(" ", target)
    target = re.sub(r"[\W_]+", " ", target, flags=re.UNICODE).strip()
    if len(target) >= 3:
        return target

    # Follow-ups such as "لخصه" refer to the last user turn that named a report.
    if history:
        for message in reversed(history):
            if message.get("role") != "user":
                continue
            raw_prior = message.get("content", "")
            if not re.search(r"(?:تقرير|التقرير|مستند|ملف|document|report|file|summary|تلخيص|لخّ?ص)", raw_prior, re.IGNORECASE):
                continue
            prior = SUMMARY_FILLER_RE.sub(" ", raw_prior)
            prior = re.sub(r"[\W_]+", " ", prior, flags=re.UNICODE).strip()
            if len(prior) >= 3:
                return prior
    return ""


# The question that closes a numbered list of files; also how a list is recognised in the history.
_CHOICE_PROMPT = {"ar": "أيّ ملف تود تلخيصه؟ اكتب رقمه.", "en": "Which one should I summarize? Reply with its number."}
_ORDINALS = (
    r"1|(?:ال)?[او]ول[يىه]?|first",
    r"2|(?:ال)?[تث]ان[يى]?[هة]?|second",
    r"3|(?:ال)?[تث]ال[تث][هة]?|third",
    r"4|(?:ال)?رابع[هة]?|fourth",
    r"5|(?:ال)?خامس[هة]?|fifth",
)
_CHOICE_WRAP = (
    r"(?:(?:لخص(?:لي)?|عايز|اريد|اختار|رقم|الملف|التقرير|number|the|summari[sz]e)\s+)*(?:{})"
    r"(?:\s+(?:واحد[هة]?|ملف|تقرير|فيهم|منهم|one|file|report|please|من فضلك|لو سمحت))*"
)


def _summary_choice(query: str, history: list[dict[str, str]] | None) -> tuple[str, int, str] | None:
    """Read a reply to our numbered list: (the original request, position, label shown)."""
    if not history or history[-1].get("role") != "assistant":
        return None
    offered = history[-1].get("content", "")
    if not any(prompt in offered for prompt in _CHOICE_PROMPT.values()):
        return None
    labels = re.findall(r"^\d+\. (.+)$", offered, re.MULTILINE)
    request = next((m.get("content", "") for m in reversed(history)
                    if m.get("role") == "user" and SUMMARY_INTENT_RE.search(m.get("content", ""))), "")
    if not labels or not request:
        return None

    def plain(value: str) -> str:
        value = re.sub("[أإآ]", "ا", value.translate(_NUMBER_TRANSLATION).casefold())
        return re.sub(r"[\W_]+", " ", value).strip()

    reply = plain(query)
    position = next((index for index, forms in enumerate(_ORDINALS)
                     if re.fullmatch(_CHOICE_WRAP.format(forms), reply)), None)
    if position is None and re.fullmatch(_CHOICE_WRAP.format(r"(?:ال)?اخير[هة]?|اخر|last"), reply):
        position = len(labels) - 1
    if position is None and re.fullmatch(r"(?:اي|any)(?:\s+(?:واحد[هة]?|ملف|one))?(?:\s+(?:فيهم|منهم))?", reply):
        position = 0
    if position is None and len(reply) >= 3:
        named = [index for index, label in enumerate(labels) if reply in plain(label)]
        position = named[0] if len(named) == 1 else None
    if position is None or position >= len(labels):
        return None
    return request, position, labels[position]


def _choice_labels(items: list[dict], language: str) -> list[str]:
    """Titles as shown to the user, with the filename and upload date when they tell files apart."""
    titles = [" ".join(str(item.get("document_title") or item.get("document_name") or "").split())[:140] for item in items]
    labels = []
    for title, item in zip(titles, items, strict=True):
        name = " ".join(str(item.get("document_name") or "").split())[:80]
        extra = [name] if titles.count(title) > 1 and name and name != title else []
        if titles.count(title) > 1 and item.get("uploaded"):
            extra.append(("رُفع في " if language == "ar" else "uploaded ") + item["uploaded"])
        labels.append(f"{title} ({'، '.join(extra) if language == 'ar' else ', '.join(extra)})" if extra else title)
    return labels


def _pick(items: list[dict], choice: tuple[int, str] | None, language: str) -> dict | None:
    """The chosen file, only if the list still reads as it did when it was shown."""
    if not choice:
        return None
    labels = _choice_labels(items, language)
    position, label = choice
    if position < len(labels) and labels[position] == label:
        return items[position]
    return items[labels.index(label)] if labels.count(label) == 1 else None


async def _drop_identical_uploads(items: list[dict], private: set[str], user_id: str | None) -> list[dict]:
    """Keep the newest of several private uploads that hold exactly the same text."""
    kept, seen = [], set()
    for item in items:
        if item["document_id"] in private:
            chunks = await get_document_chunks(item["document_id"], user_id=user_id)
            text = " ".join(" ".join(chunk["text"] for chunk in chunks).split())
            if text and text in seen:
                continue
            seen.add(text)
        kept.append(item)
    return kept


def _contextual_search_query(query: str, history: list[dict[str, str]] | None) -> str:
    """Carry the subject into short follow-up searches without extra LLM calls."""
    if not history or not FOLLOW_UP_RE.search(query.strip()):
        return query
    previous_user = next((m.get("content", "") for m in reversed(history) if m.get("role") == "user"), "")
    previous_answer = next((m.get("content", "") for m in reversed(history) if m.get("role") == "assistant"), "")
    if research_flow.analytical(query):
        previous_answer = ""
    if re.search(r"20\d{2}|٢٠[٠-٩]{2}", query):
        previous_user = re.sub(r"\d{4}", "", previous_user)
        previous_answer = ""
    parts = [part.strip() for part in (previous_user, previous_answer[:350], query) if part and part.strip()]
    return " ".join(parts)[-900:] or query


async def _previous_passages(history: list[dict] | None, user_id: str | None) -> list[dict]:
    """Reload the passages cited earlier in the conversation, under the caller's current access."""
    rows = []
    for source in conversation.previous_sources(history):
        ident, part = source.get("document_id"), source.get("chunk_index")
        try:
            if library.is_report(ident):
                document = await asyncio.to_thread(library.full_report, ident)
            else:
                document = await get_document_chunks(ident, user_id=user_id)
        except Exception as exc:
            logger.warning("Earlier source could not be reloaded: %s", type(exc).__name__)
            continue
        rows.extend(row for row in document if row["chunk_index"] == part)
    return rows


def is_source_followup(query: str) -> bool:
    return bool(SOURCE_FOLLOW_UP_RE.fullmatch(query.strip(" ؟?!.،\n\t")))


def _source_followup(sources: list[dict], language: str) -> dict:
    by_document = {}
    for source in sources:
        title = source.get("document_title") or source.get("document_name")
        if title:
            by_document.setdefault(source["document_id"], (title, []))
            if source.get("page"):
                by_document[source["document_id"]][1].append(source["page"])
    if not by_document:
        answer = (
            "لا توجد إحالة موثّقة للرد السابق. أعد طرح السؤال لأبحث عن مصدر يدعم الإجابة."
            if language == "ar" else
            "There is no verified citation for the previous answer. Ask the question again to look for supporting evidence."
        )
    else:
        heading, note = (
            (f"عدد التقارير التي استند إليها الرد السابق: {len(by_document)}.",
             "هذه مصادر الرد السابق، وقد توجد تقارير أخرى تتناول الموضوع.")
            if language == "ar" else
            (f"Reports cited in the previous answer: {len(by_document)}.",
             "Other reports may cover the same topic.")
        )
        page_label = "ص." if language == "ar" else "p."
        lines = [f"• {title}" + (f" — {page_label} " + ", ".join(map(str, sorted(set(pages)))) if pages else "")
                 for title, pages in by_document.values()]
        answer = heading + "\n" + "\n".join(lines) + "\n\n" + note
    return {"answer": answer, "sources": sources, "all_contexts": sources, "language": language, "usage": {}}


def _is_report_catalog_request(query: str) -> bool:
    q = query.strip(" ؟?!.،\n\t")
    return bool(REPORT_CATALOG_RE.fullmatch(q) or (
        re.match(r"^(?:ايه|إيه|ما هي|ما|عايز|أريد|اعرض|وريني|list|show|what)\s+", q, re.I)
        and not re.search(r"\b(?:عن|حول|بشأن|about|on)\b", q, re.I)
        and REPORT_CATALOG_RE.search(q)
        and re.match(r"^(?:(?:ايه|إيه|ما هي|ما|عايز|أريد|اعرض|وريني|list|show|what)\s+)(?:كل\s+|جميع\s+|all\s+)?(?:التقارير|المستندات|الملفات|reports|documents)", q, re.I)
    ))


def _is_acknowledgment(query: str) -> bool:
    normalized = re.sub(r"[\s.!؟?،,؛;]+", "", query.casefold())
    return bool(ACKNOWLEDGMENT_RE.fullmatch(normalized))


def _social_reply(query: str, language: str) -> str | None:
    """Match a complete social turn so a greeting followed by a question still searches."""
    normalized = query.casefold().translate(str.maketrans("أإآٱ", "اااا"))
    normalized = re.sub(r"[\u0640\u064b-\u065f\u0670]", "", normalized)
    normalized = re.sub(r"[\W_]+", " ", normalized).strip()
    for pattern, arabic, english in SOCIAL_TURNS:
        if pattern.fullmatch(normalized):
            return arabic if language == "ar" else english
    return None


def _is_report_catalog_continuation(query: str) -> bool:
    return bool(CATALOG_NEXT_RE.search(query.strip()))


def _title_match_score(requested_title: str, document_title: str) -> float:
    """Token overlap score used to avoid choosing an unrelated report."""
    def tokens(value: str) -> set[str]:
        found = set(re.findall(r"[\w\u0600-\u06ff]+", normalize_report_text(value).replace("ة", "ه")))
        return {
            token for token in found
            if token not in {"the", "and", "of", "for", "التقرير", "تقرير", "السنوي", "سنوي", "الهيئه", "هيئه"}
        }

    requested, available = tokens(requested_title), tokens(document_title)
    if not requested or not available:
        return 0.0
    matched = sum(any(token == candidate or token in candidate or candidate in token for candidate in available) for token in requested)
    return matched / len(requested)


async def _summarize_chunk_batches(
    chunks: list[dict[str, Any]], model: str | None, language: str | None = None,
) -> str:
    """Map-reduce all chunks in order so long reports get a whole-document summary."""
    import asyncio

    if not chunks:
        return ""

    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_tokens = 0
    for chunk in chunks:
        size = chunk.get("token_count") or count_tokens(chunk.get("text", ""))
        if current and current_tokens + size > MAX_SUMMARY_BATCH_TOKENS:
            batches.append(current)
            current, current_tokens = [], 0
        current.append(chunk)
        current_tokens += size
    if current:
        batches.append(current)

    llm = create_llm(model=model)

    output_language = {
        "ar": "اكتب الملخص بالعربية الفصحى.",
        "en": "Write the summary in English.",
    }.get(language, "اكتب الملخص بلغة التقرير.")

    async def summarize_group(group: list[dict[str, Any]], final: bool = False) -> str:
        if group and all(part.get("_summary") for part in group):
            text = "\n\n".join(part["_summary"] for part in group)
        else:
            text = "\n\n".join(
                f"[مقطع {part['chunk_index']}]\n{strip_ocr_page_markers(part['text'])}" for part in group
            )
        if final:
            instruction = (
                "اجمع الملخصات التالية في ملخص واضح وشامل للتقرير. نظّم الأفكار في فقرات قصيرة "
                "ونقاط عند الحاجة، واحتفظ بالأسماء والتواريخ والأرقام المهمة. لا تضف معلومات غير موجودة. "
            )
        elif group and all(part.get("_summary") for part in group):
            instruction = "اختصر هذه الملخصات مع الحفاظ على الحقائق والأرقام المهمة ودون إضافة معلومات."
        else:
            instruction = (
                "لخّص هذه المقاطع من تقرير واحد في نقاط مركزة، مع الحفاظ على المعلومات والأرقام والأسماء المهمة. "
                "لا تخترع معلومات."
            )
        response = await asyncio.to_thread(
            llm.chat,
            [
                {"role": "system", "content": "أنت مساعد بحثي يلخّص المستندات بدقة وبأسلوب واضح."},
                {
                    "role": "user",
                    "content": (
                        f"{instruction}\n{output_language}\n\n{text}\n\n"
                        "ملاحظة: قد يحتوي OCR على كلمات أو أسطر مكررة؛ تعامل معها كضوضاء ولا تكررها في الملخص."
                    ),
                },
            ],
            max_tokens=1400 if final else 900,
        )
        return (response.get("content") or "").strip()

    semaphore = asyncio.Semaphore(3)

    async def bounded(group):
        async with semaphore:
            return await summarize_group(group)

    summaries = await asyncio.gather(*(bounded(group) for group in batches))
    summaries = [summary for summary in summaries if summary]
    while len(summaries) > 4:
        next_groups = [summaries[index : index + 6] for index in range(0, len(summaries), 6)]
        summarized = await asyncio.gather(*(summarize_group([{"chunk_index": i, "text": "", "_summary": "\n\n".join(group)}]) for i, group in enumerate(next_groups)))
        summaries = [summary for summary in summarized if summary]

    if not summaries:
        return ""
    return await summarize_group(
        [{"chunk_index": index, "text": "", "_summary": summary} for index, summary in enumerate(summaries)],
        final=True,
    )


_DISCOVER_REPORT = re.compile(
    r"^(?:ابحث عن|اريد رابط|اعطني رابط|هل يوجد|هل عندكم|find|locate|give me the link to)"
    r"\s+(?:(?:the|a)\s+)?(?:تقرير|التقرير|نشرة|النشرة|report|publication|bulletin)\s+(.+)$",
    re.IGNORECASE,
)


async def _discover_reports(subject, user_id, language):
    """Resolve explicit report searches using title matches within the caller's scope."""
    native, local = await asyncio.gather(
        find_documents_by_title(subject, user_id), asyncio.to_thread(library.report_ids, subject),
        return_exceptions=True,
    )
    for lane, candidates in (("native_title", native), ("txt_title", local)):
        if isinstance(candidates, Exception):
            research_flow.event("retrieval_degraded", lane=lane, reason="catalog_unavailable")
    rows = [row for group in (native, local) if isinstance(group, list) for row in group]
    years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", subject.translate(_NUMBER_TRANSLATION)))
    ranked = sorted(
        (row for row in rows if years.issubset(set(re.findall(
            r"(?<!\d)(?:19|20)\d{2}(?!\d)", row["document_title"].translate(_NUMBER_TRANSLATION)
        )))),
        key=lambda row: _title_match_score(subject, row["document_title"]),
        reverse=True,
    )
    sources = []
    titles = set()
    for row in ranked:
        title = row["document_title"]
        if _title_match_score(subject, title) < 0.60 or title in titles:
            continue
        titles.add(title)
        sources.append(dict(document_id=row["document_id"], document_title=title,
                            document_name=row["document_name"], chunk_index=0, page=None,
                            snippet="", language=language, scope="report", score=1.0))
        if len(sources) == 3:
            break
    if sources:
        answer = "\n".join(f"• {source['document_title']}" for source in sources)
    elif any(isinstance(group, Exception) for group in (native, local)):
        answer = ("لم أتمكن من التحقق من كل الفهارس الآن." if language == "ar"
                  else "I could not check every catalog right now.")
    else:
        answer = ("لم أجد عنوانًا مطابقًا في الفهارس المتاحة." if language == "ar"
                  else "I found no matching title in the available catalogs.")
    return dict(answer=answer, sources=sources, all_contexts=sources, language=language, model=None, usage={})


async def _summarize_named_document(
    query: str,
    title_query: str,
    model: str | None,
    user_id: str | None,
    language: str,
    choice: tuple[int, str] | None = None,
) -> dict[str, Any]:
    """Resolve a named report and summarize its complete ordered chunk set."""
    own_only = bool(OWN_FILES_RE.search(query))
    terms = [term for term in dict.fromkeys(re.findall(r"[\w\u0600-\u06ff]+", normalize_report_text(title_query)))
             if len(term) > 1]
    try:
        own = await find_own_documents(user_id, terms) if user_id else []
    except Exception as exc:
        logger.warning("Private document lookup failed: %s", type(exc).__name__)
        own = []
    ready = [item for item in own if item["status"] == "indexed"]
    if own_only and not title_query and len(ready) == 1:
        title_query = ready[0]["document_title"]
        ready[0]["hits"], terms = 1, ["selected"]
    chosen = _pick(ready[:_MAX_CHOICES], choice, language)
    if own_only and not title_query and own and not chosen:
        return _own_files_reply(own, language, model)
    if not title_query and not chosen:
        return {
            "answer": (
                "يمكنني تلخيصه. ما اسم التقرير الذي تقصده؟" if language == "ar"
                else "I can summarize it. Which report do you mean?"
            ),
            "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
        }

    candidates = await find_documents_by_title(title_query, user_id=user_id)
    if own_only:
        private = {item["document_id"] for item in own}
        candidates = [item for item in candidates if item["document_id"] in private]
    else:
        candidates = [*candidates, *await asyncio.to_thread(library.report_ids, title_query)]
    # Newest private upload first among equals, then a fixed order, so a numbered list stays stable.
    recent = {item["document_id"]: (index, item) for index, item in enumerate(
        sorted(own, key=lambda item: item.get("uploaded_at", ""), reverse=True))}
    candidates = [{**item, "uploaded": recent[item["document_id"]][1].get("uploaded", "")}
                  if item["document_id"] in recent else item for item in candidates]
    candidates.sort(key=lambda item: (recent.get(item["document_id"], (len(recent),))[0], str(item["document_id"])))
    ranked = sorted(
        (
            (
                max(
                    _title_match_score(title_query, item.get("document_title", "")),
                    _title_match_score(title_query, item.get("document_name", "")),
                ),
                item,
            )
            for item in candidates
        ),
        key=lambda pair: pair[0],
        reverse=True,
    )
    ranked = [pair for pair in ranked if pair[0] >= 0.45]
    if not ranked and terms:
        # No title match: a private upload may still be about the subject.
        # Without "my files", every word must appear, and one word is not enough to assume it.
        need = max(1, round(0.6 * len(terms[:8]))) if own_only else max(2, len(terms[:8]))
        about = [item for item in ready if item["hits"] >= need]
        ranked = [(item["hits"] / len(terms[:8]), item) for item in about if item["hits"] == about[0]["hits"]]
    if not ranked and own_only and not chosen:
        return _own_files_reply(own, language, model)
    if not ranked and not chosen:
        return {
            "answer": (
                f"لم أجد «{title_query}» في مكتبة التقارير ولا في ملفاتك. أنا متخصص في التقارير والإحصاءات، "
                "ويمكنني تلخيص تقرير من المكتبة أو ملف ترفعه. إن كنت تقصد تقريرًا محددًا، فاكتب عنوانه كما يظهر في القائمة."
                if language == "ar" else
                f"I found nothing titled “{title_query}” in the report library or your files. I work with reports and "
                "statistics, and can summarize a library report or a file you upload. If you mean a specific report, "
                "share its title as listed."
            ),
            "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
        }

    if ranked:
        best_score = ranked[0][0]
        tied = [item for score, item in ranked if score >= best_score - 0.05][:_MAX_CHOICES]
        if len(tied) > 1:
            tied = await _drop_identical_uploads(tied, set(recent), user_id)
        chosen = _pick(tied, choice, language) or (tied[0] if len(tied) == 1 else chosen)
        if not chosen:
            heading = "وجدت أكثر من ملف مطابق:" if language == "ar" else "I found several matching files:"
            listed = [f"{index}. {label}" for index, label in enumerate(_choice_labels(tied, language), 1)]
            return {
                "answer": "\n".join([heading, *listed, _CHOICE_PROMPT["ar" if language == "ar" else "en"]]),
                "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
            }
    else:
        best_score = 1.0
    document = chosen

    if library.is_report(document["document_id"]):
        chunks = await asyncio.to_thread(library.full_report, document["document_id"])
    else:
        chunks = await get_document_chunks(document["document_id"], user_id=user_id)
    if not chunks:
        return {
            "answer": (
                "وجدت التقرير، لكن محتواه غير متاح حاليًا." if language == "ar"
                else "I found the report, but its contents are currently unavailable."
            ),
            "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
        }

    return await _summary_result(query, chunks, document, best_score, model, language)


def _own_files_reply(own: list[dict], language: str, model: str | None) -> dict[str, Any]:
    """Say what is available among the caller's uploads, including files not ready yet."""
    ar = language == "ar"
    ready = [item for item in own if item["status"] == "indexed"][:_MAX_CHOICES]
    waiting = [item["document_name"] for item in own if item["status"] in {"pending", "processing"}]
    failed = [item["document_name"] for item in own if item["status"] == "failed"]
    lines = []
    if ready:
        lines.append(("لم أحدّد الملف المطلوب. ملفاتك الجاهزة:" if ar
                      else "I could not tell which file you mean. Your ready files:"))
        lines.extend(f"{index}. {label}" for index, label in enumerate(_choice_labels(ready, language), 1))
        lines.append(_CHOICE_PROMPT["ar" if ar else "en"])
    if waiting:
        lines.append(("ملفات ما زالت قيد المعالجة: " if ar else "Still being processed: ") + "، ".join(waiting[:5]))
    if failed:
        lines.append(("ملفات تعذّرت معالجتها، أعد رفعها: " if ar
                      else "Could not be processed, please upload again: ") + "، ".join(failed[:5]))
    if not lines:
        lines.append("لا توجد ملفات مرفوعة في حسابك. ارفع الملف أولًا ثم اطلب تلخيصه." if ar
                     else "Your account has no uploaded files. Upload the file first, then ask for its summary.")
    return {"answer": "\n".join(lines), "sources": [], "all_contexts": [], "model": model,
            "language": language, "usage": {}}


async def _summary_result(query, chunks, document, best_score, model, language):
    answer = strip_ocr_page_markers(await _summarize_chunk_batches(chunks, model=model, language=language))
    if not answer:
        raise RuntimeError("Document summarization returned an empty answer")

    # Cite representative passages across the full report while keeping the
    # chat response small even when the report contains thousands of chunks.
    sample_count = min(5, len(chunks))
    positions = sorted({round(index * (len(chunks) - 1) / max(1, sample_count - 1)) for index in range(sample_count)})
    sampled = [chunks[position] for position in positions]
    source_contexts = [
        Context(
            text=chunk["text"],
            document_id=chunk["document_id"],
            chunk_index=chunk["chunk_index"],
            score=best_score,
            document_name=chunk["document_name"],
            document_title=document.get("document_title") or chunk["document_title"],
            language=chunk["language"],
            token_count=chunk.get("token_count", 0),
            source_page=chunk.get("source_page"),
        )
        for chunk in sampled
    ]
    all_sources = [
        {
            "document_id": source.document_id,
            "document_name": source.document_name,
            "document_title": source.document_title,
            "chunk_index": source.chunk_index,
            "snippet": generate_snippet(source.text, query),
            "page": source.source_page,
            "score": source.score,
            "language": source.language,
        }
        for source in source_contexts
    ]
    return {
        "answer": answer,
        "sources": [{**all_sources[0], "scope": "report", "snippet": "", "page": None}],
        "all_contexts": all_sources,
        "model": model,
        "language": language,
        "usage": {},
    }


async def summarize_document(text: str, model: str | None = None, max_chars: int = 6000) -> str:
    """Generate a short abstractive summary of a document.

    One LLM call over the first max_chars of the document. A progressive summary
    would be needed if documents routinely exceed about 1.5k tokens.
    """
    import asyncio

    llm = create_llm(model=model)
    snippet = text[:max_chars]
    try:
        response = await asyncio.to_thread(
            llm.chat,
            [
                {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
                {"role": "user", "content": SUMMARIZE_PROMPT.format(text=snippet)},
            ],
        )
        summary = (response.get("content") or "").strip()
        return summary[:1000] if summary else ""
    except LLMBusyError:
        raise  # let the indexing caller log which document was skipped
    except Exception as exc:
        logger.error("Summarization failed: %s", exc)
        return ""


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------


def compute_confidence(all_contexts: list[dict[str, Any]]) -> float | None:
    """Compute a retrieval relevance signal, not a probability of correctness.

    Args:
        all_contexts: list of {"retrieval_score"|"score": float, ...} dicts.

    Returns:
        Confidence in [0, 1], or None when there is no retrievable evidence.
    """
    if not all_contexts:
        return None
    scores = [max(0.0, min(1.0, c.get("retrieval_score", c.get("score", 0.0)))) for c in all_contexts]
    return round(sum(scores) / len(scores), 3)


# ---------------------------------------------------------------------------
# Full RAG query pipeline (Task 12)
# ---------------------------------------------------------------------------

HYDE_PROMPT = (
    "Write a short hypothetical document (2-4 sentences) that would contain "
    "the answer to this question. Write it in the same language as the question.\n\n"
    "Question: {query}"
)


async def hyde_generate(query: str, model: str | None = None) -> str:
    """Generate a hypothetical document for HyDE query expansion."""
    import asyncio

    llm = create_llm(model=model)
    try:
        response = await asyncio.to_thread(
            llm.chat,
            [
                {"role": "system", "content": "You expand search queries for document retrieval."},
                {"role": "user", "content": HYDE_PROMPT.format(query=query)},
            ],
        )
        return (response.get("content") or "").strip()[:800]
    except Exception as exc:
        logger.warning("HyDE generation failed: %s", exc)
        return ""


@research_flow.audited
async def rag_query(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    lang: str = "auto",
    history: list[dict[str, str]] | None = None,
    use_hybrid: bool = True,
    use_hyde: bool = False,
    model: str | None = None,
    user_id: str | None = None,
    catalog_offset: int | None = None,
    report_id: str | None = None,
    previous_sources: list[dict] | None = None,
) -> dict[str, Any]:
    """Execute the full RAG pipeline end-to-end.

    Steps:
      1. Detect query language
      2. Search vector store (hybrid or simple)
      3. Assemble context from results
      4. Build LLM prompt with grounding instructions
      5. Generate answer via Ollama
      6. Extract citations from answer
      7. Return structured response

    Args:
        query: User query string.
        top_k: Number of documents to retrieve.
        lang: Language filter ("ar", "en", "auto").
        history: Optional conversation history.
        use_hybrid: If True, use hybrid_search() (RRF multi-variant).
        model: Ollama model name.

    Returns:
        Dict with "answer", "sources", "model", "language" keys.
        Raises if search or generation fails (no error dicts).
    """
    if not query:
        return {
            "answer": "Please provide a query.",
            "sources": [],
            "model": model,
            "language": "en",
        }

    # A reply such as "الأولى" or "2" to our numbered list continues the original summary request.
    choice = None if report_id else _summary_choice(query, history)
    if choice:
        query = choice[0]

    # An elliptical turn is searched together with the question that opened its topic.
    asked = query
    continued = None
    if not (choice or report_id or is_source_followup(query) or SUMMARY_INTENT_RE.search(query)):
        continued = conversation.resolve(query, history)
        if continued:
            query = continued.text

    # Step 1: Detect language
    if lang == "auto":
        try:
            from app.core.arabic_nlp import has_arabic_text

            language = "ar" if has_arabic_text(query) else "en"
        except Exception:
            language = detect_language(query)
    else:
        language = lang

    if is_source_followup(query):
        research_flow.event("route", intent="source_followup")
        return {**_source_followup(previous_sources or [], language), "model": model}

    social_reply = _social_reply(query, language)
    if social_reply:
        research_flow.event("route", intent="social")
        return {
            "answer": social_reply,
            "response_kind": "social",
            "sources": [],
            "all_contexts": [],
            "model": None,
            "language": language,
            "usage": {},
            "confidence": 1.0,
            "needs_human": False,
        }

    # Step 1.5: Model routing — resolve None to a concrete model first
    from app.core.llm import route_model

    model = route_model(query, explicit=model)

    if _is_acknowledgment(query):
        answer = (
            "حسنًا، اسألني عن التقرير أو المعلومة التي تحتاج إليها، وسأبحث عنها."
            if language == "ar"
            else "Sure, I’m here. Ask me about a report or a detail you need, and I’ll look it up."
        )
        return {
            "answer": answer,
            "sources": [],
            "all_contexts": [],
            "model": model,
            "language": language,
            "usage": {},
            "confidence": 1.0,
            "needs_human": False,
        }

    if CAPABILITY_INTENT_RE.search(query):
        answer = (
            "يمكنني البحث في التقارير والملفات المتاحة والإجابة مع ذكر المصادر. يمكنني أيضًا أن ألخّص تقريرًا كاملًا "
            "أو أوضّح معلومة فيه. اكتب سؤالك أو اسم التقرير الذي تريد البدء به."
            if language == "ar"
            else "I can search the available reports and files, answer with sources, summarize a full report, "
            "or explain a detail from it. Tell me what you need or name the report to start."
        )
        research_flow.event("route", intent="capabilities")
        return {"answer": answer, "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {}}

    publisher_request = PUBLISHER_COUNT_RE.fullmatch(query.strip(" ؟?!.،\n\t"))
    if publisher_request and not report_id:
        publisher = publisher_request["ar"] or publisher_request["en"]
        issuers = await asyncio.to_thread(library.publisher_counts, publisher)
        if issuers:
            total = sum(count for _, count in issuers)
            heading = (f"يوجد {total} تقريرًا منشورًا في مكتبة التقارير النصية للجهات المطابقة:"
                       if language == "ar" else f"The published text library has {total} reports from matching publishers:")
            answer = heading + "\n" + "\n".join(f"• {name} — {count}" for name, count in issuers[:8])
            if len(issuers) > 8:
                answer += ("\nحدّد اسم الجهة لعرض عدد تقاريرها."
                           if language == "ar" else "\nUse the full publisher name to see its count.")
        else:
            answer = ("لم أجد جهة بهذا الاسم في بيانات الناشرين لمكتبة التقارير النصية."
                      if language == "ar" else "I found no matching publisher in the text library’s metadata.")
        return {"answer": answer, "sources": [], "all_contexts": [], "model": model,
                "language": language, "usage": {}, "needs_human": False}

    # Catalog requests must use the authoritative document table, not top-k
    # semantic chunks. Page results to keep the answer and request lightweight.
    requested_catalog = _is_report_catalog_request(query)
    continue_catalog = _is_report_catalog_continuation(query)
    page_offset = 0 if requested_catalog else (catalog_offset or 0) if continue_catalog else None
    if page_offset is not None and not report_id:
        research_flow.event("route", intent="catalog")
        reports, total = await list_shared_reports(offset=page_offset, limit=REPORTS_PER_PAGE)
        extra, count = await asyncio.to_thread(
            library.titles, max(0, page_offset - total), REPORTS_PER_PAGE - len(reports))
        reports = [*reports, *extra]
        total += count
        if not reports:
            if total == 0:
                answer = (
                    "لا تتوفر حاليًا تقارير مشتركة ومفهرسة."
                    if language == "ar"
                    else "There are no indexed shared reports available right now."
                )
            else:
                answer = (
                    "عرضت لك كل التقارير المتاحة."
                    if language == "ar"
                    else "That is the full list of available reports."
                )
        else:
            first = page_offset + 1
            last = min(page_offset + len(reports), total)
            if language == "ar":
                heading = f"قائمة التقارير المتاحة: (عرض {first}–{last} من {total})"
                answer = heading + "\n" + "\n".join(f"• {report['document_title']}" for report in reports)
                if last < total:
                    answer += "\n\nاكتب «المزيد» لعرض بقية التقارير."
            else:
                heading = f"Available reports (showing {first}–{last} of {total}):"
                answer = heading + "\n" + "\n".join(f"• {report['document_title']}" for report in reports)
                if last < total:
                    answer += "\n\nType “more” to see the next reports."
        return {
            "answer": answer,
            "sources": [],
            "all_contexts": [],
            "model": model,
            "language": language,
            "usage": {},
            "confidence": 1.0,
            "needs_human": False,
            "_catalog_next_offset": min(page_offset + len(reports), total),
        }

    discovery = _DISCOVER_REPORT.match(query.strip(" ؟?!.،"))
    if discovery and user_id and not report_id:
        research_flow.event("route", intent="document_discovery")
        return await _discover_reports(discovery[1], user_id, language)

    if user_id and not report_id and library.DEFAULT.is_file() and not SUMMARY_INTENT_RE.search(query):
        try:
            listing = await asyncio.to_thread(report_listing.answer, query, language)
        except sqlite3.DatabaseError:
            listing = None
        if listing:
            research_flow.event("route", intent="latest_reports")
            return listing

    if user_id and not report_id and library.DEFAULT.is_file():
        try:
            ranked = await asyncio.to_thread(ranking.answer, query, language)
        except sqlite3.DatabaseError:
            ranked = None
        if ranked:
            research_flow.event("route", intent="computed_ranking")
            return ranked

    # Full-document requests need an explicit title lookup and every ordered
    # chunk; semantic top-k search is designed for factual questions instead.
    study_request = research_flow.is_study(query)
    if report_id and SUMMARY_INTENT_RE.search(query) and not study_request:
        research_flow.event("route", intent="selected_report_summary")
        chunks = await asyncio.to_thread(library.full_report, report_id)
        if not chunks:
            raise ValueError("Report unavailable")
        return await _summary_result(query, chunks, chunks[0], 1.0, model, language)
    if SUMMARY_INTENT_RE.search(query) and not study_request:
        research_flow.event("route", intent="named_report_summary")
        title_query = _summary_title_from_request(query, history=history)
        result = await _summarize_named_document(
            query=query,
            title_query=title_query,
            model=model,
            user_id=user_id,
            language=language,
            choice=choice[1:] if choice else None,
        )
        # A completed summary always cites its file. Without one, the reply only asks which
        # file is meant or says it was not found: no model ran, so the user is not charged.
        return result if result["sources"] else {**result, "_free": True}

    # A specialized extractor can contribute a verified answer or defer to search.
    deferred = None
    demographic = None
    on_previous_result = bool(continued and continued.uses_previous_result)
    if continued:
        research_flow.event("followup", search=query, previous_result=on_previous_result)

    def accept(candidate, lane):
        nonlocal deferred
        if candidate is None:
            return False
        if candidate.get("sources"):
            # The demographic extractor already matches sex, nationality, territory and year exactly.
            gap = (page_index.scope_gap(query, candidate)
                   if lane != "demographics" and page_index.enabled() else [])
            if not gap:
                return True
            # The figure is about another entity: never show it, and never fall back to it.
            research_flow.event("retrieval_deferred", lane=lane, reason="scope_mismatch", missing=gap)
            candidate = {"answer": ("لم أجد في المكتبة دليلًا موثقًا يطابق السؤال بكامل نطاقه."
                                    if language == "ar" else
                                    "I could not verify evidence that matches the full scope of the question."),
                         "sources": [], "all_contexts": [], "model": None, "language": language, "usage": {}}
        deferred = deferred or candidate
        research_flow.event("retrieval_deferred", lane=lane, reason="no_verified_evidence")
        return False

    search_query = _contextual_search_query(query, history)
    if user_id and library.DEFAULT.is_file() and not on_previous_result:
        try:
            demographic = await asyncio.to_thread(demographic_evidence.answer, query, language, report_id)
            if accept(demographic, "demographics"):
                return demographic
            if demographic is not None and demographic_evidence.intent(query) == "discovery":
                # A catalog miss can only be recovered from a verified report title,
                # never from the occurrence of the words in a prose passage.
                subject = "التقديرات السكانية" if language == "ar" else "population estimates"
                if not report_id:
                    found = await _discover_reports(subject, user_id, language)
                    verified_sources = [
                        source for source in found["sources"]
                        if re.search(r"الهيئة العامة للإحصاء|general authority for statistics",
                                     source["document_title"], re.IGNORECASE)
                    ]
                    if verified_sources:
                        return {**found, "sources": verified_sources, "all_contexts": verified_sources,
                                "answer": "\n".join(source["document_title"] for source in verified_sources)}
                return demographic
            # A demographic miss must never be substituted with an aggregate count.
            # The general lane below retains the original question and scope.
            if demographic is None:
                if language == "ar" and history:
                    followup = await asyncio.to_thread(economic_evidence.housing_followup, asked, history, report_id)
                    if accept(followup, "housing_followup"):
                        research_flow.event("route", intent="grounded_housing_followup")
                        return followup
                verified_economic = await asyncio.to_thread(economic_evidence.answer, query, language, report_id)
                if accept(verified_economic, "economic"):
                    return verified_economic
        except (sqlite3.DatabaseError, FileNotFoundError):
            research_flow.event("retrieval_degraded", lane="structured_txt", reason="index_unavailable")

    matched_comparison = bool(user_id and not report_id and not on_previous_result and library.DEFAULT.exists() and comparison_request(query))
    if matched_comparison:
        research_flow.event("route", intent="matched_period_comparison")
        try:
            comparison = await asyncio.to_thread(compare, query, language)
            if accept(comparison, "comparison"):
                return comparison
        except (sqlite3.DatabaseError, FileNotFoundError):
            research_flow.event("retrieval_degraded", lane="comparison", reason="index_unavailable")
    if user_id and library.DEFAULT.is_file() and not on_previous_result and table_research.table_request(query) and not table_research.population_query(query):
        try:
            answer_from_table = await asyncio.to_thread(table_research.columns, query, language, report_id)
            if accept(answer_from_table, "table"):
                research_flow.event("route", intent="structured_table")
                return answer_from_table
        except (sqlite3.DatabaseError, FileNotFoundError):
            research_flow.event("retrieval_degraded", lane="table", reason="index_unavailable")
    if user_id and deferred is None and not on_previous_result and not research_flow.needs_synthesis(query) and (study := indicators.plan(query)):
        research_flow.event("route", intent="structured_indicator")
        try:
            verified = await indicators.investigate(study, language, user_id, report_id)
            if accept(verified, "indicator"):
                return verified
        except (sqlite3.DatabaseError, FileNotFoundError):
            research_flow.event("retrieval_degraded", lane="indicator", reason="index_unavailable")
    analysis_request = research_flow.analytical(query) or research_flow.needs_synthesis(query)
    research_flow.event("route", intent="study" if study_request else "analysis" if analysis_request else "general")
    facets = [] if study_request else plan_research(search_query)
    page_index_ready = bool(user_id) and await asyncio.to_thread(page_index.ready)
    native_scope = {"shared_lexical": False} if page_index_ready else {}
    if use_hyde:
        hyde_doc = await hyde_generate(search_query, model=model)
        if hyde_doc:
            search_query = hyde_doc

    # Step 2: Search (failures propagate; the API layer maps them to an error status)
    if report_id:
        results = await asyncio.to_thread(library.passages, search_query, report_id, top_k)
        if not results and report_id not in await asyncio.to_thread(library.published_ids, {report_id}):
            raise ValueError("Report unavailable")
    elif use_hybrid:
        try:
            results = await hybrid_search(query=search_query, top_k=top_k,
                                          lang="auto" if analysis_request or page_index_ready else language,
                                          user_id=user_id, **native_scope)
        except Exception:
            if not (user_id and library.DEFAULT.is_file()):
                raise
            research_flow.event("retrieval_degraded", lane="hybrid", reason="native_search_unavailable")
            results = []
    else:
        results = await search_documents(query=search_query, top_k=top_k, lang=language, user_id=user_id)

    research_flow.event("retrieved", search=search_query, lane="initial",
                        passages=[research_flow.identify(row) for row in results])
    refined = []
    async def search_txt(function, *args, **kwargs):
        try:
            return await asyncio.to_thread(function, *args, **kwargs)
        except (sqlite3.DatabaseError, FileNotFoundError):
            research_flow.event("retrieval_degraded", lane="txt", reason="index_unavailable")
            return []

    if not report_id and user_id and library.DEFAULT.exists():
        extra, refined = await asyncio.gather(
            search_txt(library.passages, search_query, None, top_k),
            search_txt(library.statistical_passages, search_query),
        )
        research_flow.event("retrieved", search=search_query, lane="txt",
                            passages=[research_flow.identify(row) for row in [*extra, *refined]])
        for row in extra:
            if row["retrieval_score"] < 0.53:
                research_flow.event("excluded", **research_flow.identify(row), reason="txt_relevance_threshold")
        # Preserve native ranking and blend only text matches with enough coverage.
        extra = [r for r in extra if r["retrieval_score"] >= 0.53]
        if extra or refined:
            ordered = list(refined[:2])
            for i in range(max(len(results), len(extra))):
                if i < len(results):
                    ordered.append(results[i])
                if i < len(extra):
                    ordered.append(extra[i])
            unique = {}
            seen_text = set()
            for row in ordered:
                body = " ".join(row.get("text", "").split())
                if body not in seen_text:
                    seen_text.add(body)
                    unique.setdefault((row["document_id"], row["chunk_index"]), row)
            results = list(unique.values())[:top_k]
    research_checks = ""
    if analysis_request:
        use_local = bool((report_id or user_id) and library.DEFAULT.exists())
        results, subquestions = await research_flow.retrieve(
            search_query, results, report_id, max(top_k, 14), use_local, user_id=user_id,
        )
        research_checks = (
            "Answer each requested dimension from the cited evidence. Explain findings and limitations. "
            "Distinguish actuals, estimates, forecasts and targets. For unsupported dimensions, state what was missing. "
            "Cite the source of each claim. Do not infer causality or treat a secondary citation as the original source. "
            "Before calculating an average or change, confirm a complete series of comparable observations. "
            "Do not substitute an adjacent indicator or a quarter for a requested annual figure."
        )
        if subquestions:
            research_checks += " Search dimensions: " + " | ".join(subquestions)

    reserved = []
    if user_id and (deferred is not None or not results):
        extra_retry = (await search_txt(library.recovery_passages, search_query, report_id, 8)
                       if library.DEFAULT.is_file() else [])
        research_flow.event("retrieved", lane="alternative_txt", search=search_query,
                            passages=[research_flow.identify(row) for row in extra_retry])
        results = [*extra_retry, *results]
        alternative = " ".join(library.keywords(search_query))
        # The page index already covers this second, near-identical search of the shared library.
        if (alternative and alternative != search_query and use_hybrid and not report_id
                and not (results and page_index_ready)):
            # One additional native retrieval, using the same visibility rules.
            try:
                retry = await hybrid_search(query=alternative, top_k=min(top_k, 8), lang="auto", user_id=user_id)
            except Exception:
                research_flow.event("retrieval_degraded", lane="retry", reason="native_search_unavailable")
            else:
                research_flow.event("retrieved", lane="alternative", search=alternative,
                                    passages=[research_flow.identify(row) for row in retry])
                by_key = {(row["document_id"], row["chunk_index"]): row for row in [*retry, *results]}
                results = list(by_key.values())[:max(top_k, 14)]
        if matched_comparison:
            verified_retry = compare(query, language, recovered=results)
            return verified_retry if verified_retry.get("sources") else deferred or verified_retry
    page_rows = []
    indexed_pages = False
    if page_index_ready:
        try:
            page_rows = await asyncio.to_thread(page_index.search, search_query, report_id, max(top_k, 10))
        except (sqlite3.DatabaseError, FileNotFoundError):
            research_flow.event("retrieval_degraded", lane="page_index", reason="index_unavailable")
        research_flow.event("retrieved", lane="page_index", search=search_query,
                            passages=[research_flow.identify(row) for row in page_rows])
        if page_rows:
            indexed_pages = True
            # Older copies of the published reports carry no page number. Point them at the page itself.
            results = await search_txt(library.with_pages, results) or results
            native = [row for row in results if not library.is_report(row["document_id"]) or row.get("copy_of")]
            legacy = [row for row in results if library.is_report(row["document_id"]) and not row.get("copy_of")]
            # Ten pages, each cut to its relevant part: with fourteen, the parts were too short for a comparison.
            slots = top_k if top_k > 14 else 14 if analysis_request else 10
            spare = await search_txt(library.recovery_passages, search_query, report_id, 4)
            results = page_index.merge(page_rows, [*native, *legacy[:2]], slots, spare)
    if not indexed_pages and user_id and use_hybrid and page_evidence.enabled() and library.DEFAULT.is_file():
        try:
            detail = {}
            page_rows = await asyncio.to_thread(page_evidence.search, search_query, report_id,
                                                limit=min(top_k, 8), trace=detail)
        except (sqlite3.DatabaseError, FileNotFoundError):
            research_flow.event("retrieval_degraded", lane="page_evidence", reason="index_unavailable")
        else:
            research_flow.event("retrieved", lane="page_evidence", search=search_query,
                                dimensions=detail.get("dimensions"), nominated=detail.get("catalog"),
                                fts_deadline=detail.get("fts_deadline", False),
                                passages=[research_flow.identify(row) for row in page_rows])
            qualified = [row for row in page_rows if row.get("source_page") and row["evidence_candidate"]]
            if qualified:
                results = page_evidence.pack(qualified, results, max(top_k,14) if analysis_request else top_k)
            research_flow.event("evidence_selection", lane="page_evidence", qualified=len(qualified),
                                reason="topic_period_value_overlap" if qualified else "no_aligned_candidate")
    if facets:
        if report_id or (user_id and library.DEFAULT.exists()):
            candidates = await asyncio.gather(*(
                search_txt(library.research_passages, facet.search_query, facet.year, report_id,
                                  subject=facet.subject_term)
                for facet in facets
            ))
        else:
            candidates = [[] for _ in facets]
        for facet, rows in zip(facets, candidates):
            research_flow.event("retrieved", search=facet.search_query, lane="statistical_facet",
                                passages=[research_flow.identify(row) for row in rows])
        reserved, facet_checks = select_evidence(facets, candidates, results)
        research_checks = f"{research_checks}\n{facet_checks}".strip()
        kept = {(row["document_id"], row["chunk_index"]) for row in reserved}
        for row in [item for group in candidates for item in group]:
            if (row["document_id"], row["chunk_index"]) not in kept:
                research_flow.event("excluded", **research_flow.identify(row), reason="facet_alignment_or_rank")
        if not reserved and not indexed_pages and all(facet.year for facet in facets) and not analysis_request:
            research_flow.event("abstained", reason="no_aligned_period_and_indicator")
            answer = (
                "لم أجد في المقاطع المفهرسة دليلًا كافيًا يطابق المؤشر والفترة المطلوبين."
                if language == "ar" else
                "I couldn’t verify the requested measure and period in the indexed passages."
            )
            return deferred or {"answer": answer, "sources": [], "all_contexts": [], "model": None,
                                "language": language, "usage": {}}
        unique = {}
        seen_text = set()
        # For a comparison, unrelated general hits compete for context and
        # tempt the model to fill gaps. General hits have already been scored.
        ranked = ([*results[:3], *reserved, *results[3:]] if indexed_pages
                  else reserved if len(facets) > 1 else [*reserved, *results])
        for row in ranked:
            body = " ".join(row.get("text", "").split())
            if body and body not in seen_text:
                seen_text.add(body)
                unique.setdefault((row["document_id"], row["chunk_index"]), row)
        # A dated question keeps the ten pages every other question gets.
        results = page_index.shorten(list(unique.values()), max(top_k, 10) if indexed_pages else top_k)

    if page_rows:
        research_checks += (
            " A page retrieval match is only a candidate. Check the table's row, column, period, basis,"
            " unit, footnotes and statistical entity before using a number. The edition year is not"
            " the observation period. For a ratio or change, cite both inputs and state the calculation."
            " If a required data point is absent, give the supported part and name the gap."
        )

    if deferred is not None and not facets:
        # On an extractor miss, prevent a source's edition year from filling in
        # a requested observation period. Take the year only from passage text.
        years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", query.translate(_NUMBER_TRANSLATION)))
        if years:
            results = [row for row in results if years.intersection(re.findall(
                r"(?<!\d)(?:19|20)\d{2}(?!\d)", row["text"].translate(_NUMBER_TRANSLATION)
            ))]
    if demographic is not None:
        research_checks += (
            " Preserve the requested sex, citizenship, geographical scope and observation year."
            " Never substitute the aggregate population, a different statistical period or a projection."
        )

    if on_previous_result:
        earlier = await _previous_passages(history, user_id)
        research_flow.event("retrieved", lane="previous_answer", passages=[research_flow.identify(row) for row in earlier])
        known = {(row["document_id"], row["chunk_index"]) for row in earlier}
        results = page_index.shorten(
            [*earlier, *(row for row in results if (row["document_id"], row["chunk_index"]) not in known)], max(top_k, 8))
        research_checks += (
            " The question continues the conversation: apply it to the figures already given, using the passages below."
            " When a calculation is requested, state both inputs with their markers, then the result."
            " When a table is requested, give one line per figure: item, value, period, marker."
            ' "The results" are all the figures of the earlier answers, not only the last ones.'
        )

    # Preserve multiple relevant pages without raising the overall context budget.
    budget = 6000 if top_k >= 12 or len(facets) > 1 else DEFAULT_MAX_CONTEXT_TOKENS
    if indexed_pages:
        budget = max(budget, PAGE_CONTEXT_TOKENS)
        copies = (COPY_TOKENS * any(row.get("copy_of") for row in results)
                  + SPARE_TOKENS * any(row.get("spare") for row in results))
        results = page_index.contexts(search_query, results, budget=budget, count_tokens=count_tokens, copies=copies)
        budget += copies
    elif page_rows:
        results = page_evidence.contexts(search_query, results, budget=budget,
                                         count_tokens=count_tokens, truncate=_truncate_to_tokens)
    context_string, contexts = assemble_context(results, max_tokens=budget)
    if research_flow.forward_risk(query):
        dates = sorted({str(row.get("edition_year")) for row in results if row.get("edition_year")})
        if contexts and dates:
            research_checks += " State the source edition years and the periods covered. Recent risk discussion is not a five-year forecast unless the source explicitly covers that horizon."
        elif not contexts:
            research_flow.event("abstained", reason="no_recent_forward_risk_evidence")
            answer = (
                "لم أجد في المكتبة دليلًا حديثًا ومرتبطًا يغطّي المخاطر الاقتصادية للأفق المطلوب. تحتاج الإجابة إلى تقرير حديث يحدد الفترة التي ينطبق عليها تحليل المخاطر."
                if language == "ar" else "I could not verify recent risk evidence for the requested horizon in the indexed library."
            )
            return {"answer": answer, "sources": [], "all_contexts": [], "model": None,
                    "language": language, "usage": {}}
    if not contexts and (analysis_request or deferred is not None or user_id):
        research_flow.event("abstained", reason="no_relevant_research_context")
        answer = ("لم أجد أدلة مرتبطة بما يكفي لإعداد الإجابة من التقارير المفهرسة."
                  if language == "ar" else "I could not find sufficient relevant evidence in the indexed reports.")
        return deferred or {"answer": answer, "sources": [], "all_contexts": [], "model": None,
                            "language": language, "usage": {}}

    if research_checks and contexts:
        context_string = f"{research_checks}\n\n{context_string}"
    research_flow.event("context", included=[{"document": str(ctx.document_id), "chunk": ctx.chunk_index,
                        "page": ctx.source_page} for ctx in contexts])
    # Step 4-5: Generate answer
    model_question = f"{asked}\n\n(The conversation topic: {query})" if continued else query
    response = await generate_answer(
        query=model_question,
        context=context_string,
        model=model,
        history=history,
    )

    raw_answer = response.get("answer", "")
    if not raw_answer.strip() or raw_answer.startswith("I'm sorry, I couldn't process your request right now. (Reason:"):
        raise LLMProviderError("No usable answer from language model")
    research_flow.event("generated", answer=raw_answer[:600], usage=response.get("usage", {}))
    review = _review(raw_answer, query, contexts)
    if (review.issues and answer_repair_enabled() and not (not review.unordered and _answered_first(_check_claims(review.answer, query, contexts), query))
            and not (deferred is not None and not extract_citations(review.answer, contexts))):
        # One attempt only, judged by the same checks. The draft stays when it is not clearly better.
        research_flow.event("claims", draft=True, rejected=[claim.text[:160] for claim in review.rejected][:6])
        try:
            second = await generate_answer(query=_repair_request(model_question, review), context=context_string,
                                           model=model, history=history)
            repaired = _review(second.get("answer", ""), query, contexts)
        except Exception as exc:
            logger.warning("Answer repair failed: %s", type(exc).__name__)
            research_flow.event("repair", accepted=False, error=type(exc).__name__)
        else:
            first, extra = response.get("usage") or {}, second.get("usage") or {}
            usage = {key: (first.get(key) or 0) + (extra.get(key) or 0) for key in {*first, *extra}}
            accepted = _better(repaired, review)
            research_flow.event("repair", accepted=accepted, issues_before=review.issues, issues_after=repaired.issues,
                                answer=repaired.answer[:600], usage=extra)
            response = {**response, "usage": usage}
            review = repaired if accepted else review
    raw_answer = review.answer
    # Keep the verified sentences instead of rejecting a whole answer for one of them.
    if _has_unsupported_numeric_claim(raw_answer, query, contexts):
        partial = _keep_supported_claims(raw_answer, query, contexts, language)
        research_flow.event("claims", rejected=[claim.text[:160] for claim in _check_claims(raw_answer, query, contexts)
                                                if not claim.supported][:6])
        if partial:
            raw_answer = partial
            research_flow.event("validation", decision="partial", reason="unsupported_numeric_claim")
    # Two sources that disagree are both shown; the reader sees that the figure is contested.
    disagreements = [line for line in [*source_conflicts.find(raw_answer, contexts), *source_conflicts.part_above_whole(raw_answer)]
                     if not _has_unsupported_numeric_claim(line, query, contexts)] if extract_citations(raw_answer, contexts) else []
    if disagreements:
        research_flow.event("source_conflict", found=disagreements)
        raw_answer = "\n\n".join([raw_answer.rstrip(), *disagreements])
    # Step 6: Extract citations
    citations = extract_citations(raw_answer, contexts)
    answer = format_answer_for_display(raw_answer)
    verified = not _has_unsupported_numeric_claim(raw_answer, query, contexts)
    use_excerpt = not verified
    if deferred is not None and not citations:
        research_flow.event("abstained", reason="retry_has_no_citations")
        return {**deferred, "usage": response.get("usage", {})}

    incomparable = different_period_lengths(facets)
    if incomparable and re.search(
        r"^(?:نعم[،,]?\s*)?(?:يوجد|هناك)\s+تعارض|^(?:yes[,.]?\s*)?(?:the figures conflict|there is a conflict)",
        answer, re.IGNORECASE,
    ):
        use_excerpt = True
    if (not citations or use_excerpt) and len(facets) > 1 and reserved:
        markers = " ".join(f"[Doc {index}]" for index in range(1, 1 + min(len(facets), len(contexts))))
        citations = extract_citations(markers, contexts)
        use_excerpt = True
    if not citations and refined and refined[0]["retrieval_score"] >= 0.73:
        best = refined[0]
        for index, ctx in enumerate(contexts, start=1):
            if (ctx.document_id, ctx.chunk_index) == (best["document_id"], best["chunk_index"]) and _figures(ctx.text):
                # This passage is shown as a direct quotation, never attributed to the model's uncited prose.
                citations = extract_citations(f"[Doc {index}]", contexts)
                use_excerpt = True
                break

    # Select an excerpt from the original context before truncation.
    context_by_id = {(ctx.document_id, ctx.chunk_index): ctx for ctx in contexts}
    sources_list = []
    for c in citations:
        ctx = context_by_id[(c.document_id, c.chunk_index)]
        evidence_text = ctx.text
        sources_list.append(
            {
                "document_id": c.document_id,
                "document_name": c.document_name,
                "document_title": c.document_title,
                "chunk_index": c.chunk_index,
                "snippet": evidence_snippet(evidence_text, query, answer),
                "evidence_text": evidence_text,
                "page": c.source_page,
                "score": c.score,
                "language": c.language,
                **({"publisher": ctx.publisher} if ctx.publisher else {}),
                **({"edition_year": ctx.edition_year} if ctx.edition_year else {}),
            }
        )
    if analysis_request and not citations:
        use_excerpt = True
        research_flow.event("abstained", reason="no_verified_inline_citations")
    if use_excerpt and research_flow.arithmetic_request(asked):
        research_flow.event("abstained", reason="calculation_not_verified")
        return {
            "answer": ("لم أتمكن من توثيق سلسلة متجانسة للفترة المطلوبة وإثبات الحساب من المصادر المتاحة."
                       if language == "ar" else "I could not verify a comparable series for the requested period and support the calculation."),
            "sources": [], "all_contexts": [], "model": None, "language": language, "usage": {},
        }
    if use_excerpt or not citations:
        research_flow.event("validation", decision="excerpt_or_abstain",
                            reason="unsupported_or_unaligned_claim" if use_excerpt else "no_citations",
                            citations=len(citations))
    answer = _guard_figures(answer, query, sources_list, language, use_excerpt=use_excerpt,
                            verified=verified and bool(citations))
    if not use_excerpt and sources_list and _figures(answer) and answer == format_answer_for_display(raw_answer):
        # Number visible source cards in citation order, never by raw retrieval rank.
        indices = {(source["document_id"], source["chunk_index"]): n
                   for n, source in enumerate(sources_list, 1)}

        def card_refs(marker):
            return " ".join(f"[{indices[(c.document_id, c.chunk_index)]}]"
                            for c in extract_citations(marker[0], contexts)
                            if (c.document_id, c.chunk_index) in indices)

        answer = format_answer_for_display(_CITATION_GROUP.sub(card_refs, raw_answer))
    if incomparable:
        note = (
            "تختلف مدة الفترتين؛ لذلك لا يكفي اختلاف الرقمين وحده للحكم بوجود تعارض."
            if language == "ar" else
            "The periods are of different lengths, so a difference between the figures does not establish a contradiction."
        )
        answer = f"{note}\n\n{answer}"
    for source in sources_list:
        source.pop("evidence_text")

    # Also include all context sources with snippets
    all_sources = []
    for ctx in contexts:
        snippet = generate_snippet(ctx.text, query)
        all_sources.append(
            {
                "document_id": ctx.document_id,
                "document_name": ctx.document_name,
                "document_title": ctx.document_title,
                "chunk_index": ctx.chunk_index,
                "snippet": snippet,
                "page": ctx.source_page,
                "score": ctx.score,
                "language": ctx.language,
            }
        )

    return {
        "answer": answer,
        "sources": sources_list,
        "all_contexts": all_sources,
        "model": response.get("model", model),
        "language": language,
        "usage": response.get("usage", {}),
    }
