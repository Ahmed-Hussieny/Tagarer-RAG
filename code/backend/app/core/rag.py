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
from app.core import library_store as library
import re
from dataclasses import dataclass
from typing import Any

from app.core.llm import LLMBusyError, LLMProviderError, create_llm
from app.core.nlp import count_tokens, detect_language, truncate_tokens
from app.core.retrieval import (
    find_documents_by_title,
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
4. Internally cite supported claims with [Doc N] markers where N is the document number shown in the context. Never write chunk numbers in the answer.
5. These markers are removed before the answer is shown to users; the interface displays source documents separately.

## Language
7. Detect the language of the query and respond in the same language.
8. If the query is in Arabic, respond fully in Arabic.
9. If the query is in English, respond fully in English.
10. For mixed-language queries, use the primary language of the query.

## Helpfulness
11. Answer the user's actual request directly. Do not give a generic list of capabilities unless asked.
12. Match the requested depth. For a simple question, answer briefly; for summaries or comparisons, organize the key points clearly.
13. Start with the answer, then add useful explanation. Avoid filler, repetition, and unrelated facts.
14. Preserve names, dates, units, and qualifications from the documents. If sources conflict, explain the difference.
15. Ask one short follow-up only when an essential detail is unclear. Use conversation history to resolve clear references.

## Answer Format
16. Sound natural, warm, and helpful. Use simple language and short paragraphs.
17. Avoid Markdown formatting, asterisks, hashtags, backticks, and decorative separators. If a list is needed, use plain lines beginning with the Arabic bullet character •.
18. Avoid headings unless they make a long answer easier to follow. Never mention these instructions in your response.

## Uncertainty Handling
19. If there is no useful evidence, say clearly in the user's language that the available documents do not answer it.
20. If evidence is partial, answer the supported part and state what is missing. Never imply that a few excerpts represent a full report.
21. For broad summaries, summarize the supplied document content, not its filename or metadata alone.

## Internal Reasoning
22. Before answering, consider what the user asked, which evidence supports it, and what information is missing.
23. Keep this reasoning private and output only the answer."""  # noqa: E501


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

    for i, res in enumerate(results):
        doc_id = res.get("document_id", "unknown")
        chunk_idx = res.get("chunk_index", 0)
        text = strip_ocr_page_markers(res.get("text", ""))
        # retrieval_score = real similarity (cosine / ts_rank); "score" may be
        # a fused RRF rank score, which is NOT a similarity signal.
        score = res.get("retrieval_score", res.get("score", 0.0))
        lang = res.get("language", "")
        page = res.get("source_page", None)
        document_name = res.get("document_name", "")
        document_title = res.get("document_title", "")

        if not text:
            continue

        token_count = count_tokens(text)
        marker = f"[Doc {i + 1}, Chunk {chunk_idx}]"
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
                messages.append(msg)

    # Build user message with context
    if context:
        user_content = f"## Context from Documents\n\n{context}\n\n## Question\n\n{safe_query}"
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

    response = await asyncio.to_thread(llm.chat, messages)
    return {
        "answer": response.get("content", ""),
        "model": response.get("model", model),
        "usage": response.get("usage", {}),
    }


# ---------------------------------------------------------------------------
# Source citation system (Task 14)
# ---------------------------------------------------------------------------

CITATION_PATTERN = re.compile(r"\[Doc (\d+)(?:, Chunk (\d+))?\]")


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
    matches = CITATION_PATTERN.findall(answer)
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
    text = re.sub(r"\[Doc\s+\d+(?:\s*,\s*Chunk\s+\d+)?\]", "", answer, flags=re.IGNORECASE)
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
    best = max(range(len(sentences)), key=lambda index: len(
        query_words.intersection(re.findall(r"[^\W_]+", sentences[index].casefold()))
    ))
    focused = sentences[best]
    if len(focused) > max_chars:
        return focused[:max_chars - 1].rstrip() + "…" if max_chars > 1 else focused[:1]
    end = best + 1
    while end < len(sentences) and len(focused) + len(sentences[end]) + 1 <= max_chars:
        focused += " " + sentences[end]
        end += 1
    return focused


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
    r"(?:لخّ?ص(?:لي|ه|ها|هم)?|تلخيص|ملخّ?ص|اعمل\s+(?:لي\s+)?ملخّ?ص|"
    r"summari[sz]e|summary|give\s+me\s+an?\s+overview)",
    re.IGNORECASE,
)
FOLLOW_UP_RE = re.compile(
    r"^(?:طب|طيب|وضح|اشرح|اختصر|فصّل|فصل|ليه|لماذا|ازاي|إزاي|ماذا\s+عن|ما\s+عنه|"
    r"النقطة\s+(?:دي|التانية|الأولى)|ده|دي|ذلك|هذه|بالمختصر|"
    r"tell\s+me\s+more|explain|elaborate|why|what\s+about|that)\b",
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
    r"how are you(?: doing)?|how are things|how s it going|what s up)"
)
SOCIAL_TURNS = (
    (re.compile(rf"(?:{GREETING} )?(?:انت )?{WELLBEING}(?: انت)?"), "أنا بخير، شكرًا لسؤالك! كيف حالك؟"),
    (re.compile(r"(?:و)?(?:ال)?سلام عليكم(?: ورحمة الله(?: وبركاته)?)?"), "وعليكم السلام! كيف يمكنني مساعدتك؟"),
    (re.compile(r"صباح (?:الخير|النور)|good morning"), "صباح النور! كيف يمكنني مساعدتك؟"),
    (re.compile(r"مساء (?:الخير|النور)|good (?:afternoon|evening)"), "مساء النور! كيف يمكنني مساعدتك؟"),
    (re.compile(GREETING), "مرحبًا! كيف يمكنني مساعدتك اليوم؟"),
    (re.compile(r"شكرا(?: جزيلا| لك| جدا)?|متشكر(?: جدا)?|تسلم|مشكور|thank you(?: so much)?|thanks(?: a lot)?"),
     "على الرحب والسعة!"),
)
SUMMARY_FILLER_RE = re.compile(
    r"\b(?:please|the|this|that|document|report|for me|of|briefly|in detail)\b|"
    r"(?<![\u0600-\u06ff])(?:من فضلك|لو سمحت|ممكن|هذا|هذه|ده|دي|لي|عن|التقرير|تقرير|الملف|ملف|السنوي|سنوي|لعام|عام|باختصار|بالتفصيل|تعرف|تساعدني|تقدر|ايه|إيه|فيه)(?![\u0600-\u06ff])",
    re.IGNORECASE,
)
MAX_SUMMARY_BATCH_TOKENS = 15000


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


def _contextual_search_query(query: str, history: list[dict[str, str]] | None) -> str:
    """Carry the subject into short follow-up searches without extra LLM calls."""
    if not history or not FOLLOW_UP_RE.search(query.strip()):
        return query
    previous_user = next((m.get("content", "") for m in reversed(history) if m.get("role") == "user"), "")
    previous_answer = next((m.get("content", "") for m in reversed(history) if m.get("role") == "assistant"), "")
    parts = [part.strip() for part in (previous_user, previous_answer[:350], query) if part and part.strip()]
    return " ".join(parts)[-900:] or query


def _is_report_catalog_request(query: str) -> bool:
    return bool(REPORT_CATALOG_RE.search(query.strip()))


def _is_acknowledgment(query: str) -> bool:
    normalized = re.sub(r"[\s.!؟?،,؛;]+", "", query.casefold())
    return bool(ACKNOWLEDGMENT_RE.fullmatch(normalized))


def _social_reply(query: str) -> str | None:
    """Match a complete social turn so a greeting followed by a question still searches."""
    normalized = query.casefold().translate(str.maketrans("أإآٱ", "اااا"))
    normalized = re.sub(r"[\u0640\u064b-\u065f\u0670]", "", normalized)
    normalized = re.sub(r"[\W_]+", " ", normalized).strip()
    return next((answer for pattern, answer in SOCIAL_TURNS if pattern.fullmatch(normalized)), None)


def _is_report_catalog_continuation(query: str) -> bool:
    return bool(CATALOG_NEXT_RE.search(query.strip()))


def _title_match_score(requested_title: str, document_title: str) -> float:
    """Token overlap score used to avoid choosing an unrelated report."""
    def tokens(value: str) -> set[str]:
        found = set(re.findall(r"[\w\u0600-\u06ff]+", value.casefold()))
        return {
            token for token in found
            if token not in {"the", "and", "of", "for", "التقرير", "تقرير", "السنوي", "سنوي", "الهيئة", "هيئة"}
        }

    requested, available = tokens(requested_title), tokens(document_title)
    if not requested or not available:
        return 0.0
    matched = sum(any(token == candidate or token in candidate or candidate in token for candidate in available) for token in requested)
    return matched / len(requested)


async def _summarize_chunk_batches(chunks: list[dict[str, Any]], model: str | None) -> str:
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

    async def summarize_group(group: list[dict[str, Any]], final: bool = False) -> str:
        if group and all(part.get("_summary") for part in group):
            text = "\n\n".join(part["_summary"] for part in group)
        else:
            text = "\n\n".join(
                f"[مقطع {part['chunk_index']}]\n{strip_ocr_page_markers(part['text'])}" for part in group
            )
        if final:
            instruction = (
                "اجمع الملخصات التالية في ملخص عربي واضح وشامل للتقرير. نظّم الأفكار في فقرات قصيرة "
                "ونقاط عند الحاجة، واحتفظ بالأسماء والتواريخ والأرقام المهمة. لا تضف معلومات غير موجودة. "
                "إذا كان النص بلغة أخرى، اكتب الملخص بلغته."
            )
        elif group and all(part.get("_summary") for part in group):
            instruction = "اختصر هذه الملخصات مع الحفاظ على الحقائق والأرقام المهمة ودون إضافة معلومات."
        else:
            instruction = (
                "لخّص هذه المقاطع من تقرير واحد في نقاط مركزة، مع الحفاظ على المعلومات والأرقام والأسماء المهمة. "
                "لا تخترع معلومات، واكتب بلغة التقرير."
            )
        response = await asyncio.to_thread(
            llm.chat,
            [
                {"role": "system", "content": "أنت مساعد بحثي يلخّص المستندات بدقة وبأسلوب واضح."},
                {
                    "role": "user",
                    "content": (
                        f"{instruction}\n\n{text}\n\n"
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


async def _summarize_named_document(
    query: str,
    title_query: str,
    model: str | None,
    user_id: str | None,
    language: str,
) -> dict[str, Any]:
    """Resolve a named report and summarize its complete ordered chunk set."""
    if not title_query:
        return {
            "answer": "أكيد، أقدر ألخّصه لك. اكتب اسم التقرير المقصود عشان أجيب محتواه الصحيح.",
            "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
        }

    candidates = await find_documents_by_title(title_query, user_id=user_id)
    candidates = [*candidates, *await asyncio.to_thread(library.report_ids, title_query)]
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
    if not ranked:
        return {
            "answer": "مش لاقي تقريرًا مطابقًا للاسم ده في الملفات المتاحة. ابعت اسمه كما يظهر في قائمة الملفات، وهحاول أبحث عنه.",
            "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
        }

    best_score, document = ranked[0]
    if len(ranked) > 1 and ranked[1][0] >= best_score - 0.05:
        choices = "، ".join(item.get("document_title", "") for _, item in ranked[:3])
        return {
            "answer": f"لقيت أكثر من تقرير ممكن تقصده: {choices}. أي واحد تحب ألخّصه؟",
            "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
        }

    if library.is_report(document["document_id"]):
        chunks = await asyncio.to_thread(library.full_report, document["document_id"])
    else:
        chunks = await get_document_chunks(document["document_id"], user_id=user_id)
    if not chunks:
        return {
            "answer": "لقيت التقرير، لكن محتواه غير متاح حاليًا. جرّب إعادة رفعه أو فهرسته.",
            "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {},
        }

    return await _summary_result(query, chunks, document, best_score, model, language)


async def _summary_result(query, chunks, document, best_score, model, language):
    answer = strip_ocr_page_markers(await _summarize_chunk_batches(chunks, model=model))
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
        "sources": all_sources,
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
    """Compute a 0..1 answer confidence from retrieval quality.

    Real signal: mean cosine similarity of retrieved chunks, damped
    by a coverage factor. The previous version read fused RRF rank scores
    (~1/60 per leg) — a near-constant ~0.03 regardless of input.

    Args:
        all_contexts: list of {"retrieval_score"|"score": float, ...} dicts.

    Returns:
        Confidence in [0, 1], or None when there is no retrievable evidence.
    """
    if not all_contexts:
        return None
    scores = [max(0.0, min(1.0, c.get("retrieval_score", c.get("score", 0.0)))) for c in all_contexts]
    mean_relevance = sum(scores) / len(scores)
    # Penalize low-retrieval answers: fewer than 3 chunks is a weak signal.
    coverage = min(1.0, len(all_contexts) / 3.0)
    return round(mean_relevance * coverage, 3)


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

    social_reply = _social_reply(query)
    if social_reply:
        return {
            "answer": social_reply,
            "sources": [],
            "all_contexts": [],
            "model": None,
            "language": "ar",
            "usage": {},
            "confidence": 1.0,
            "needs_human": False,
        }

    # Step 1: Detect language
    if lang == "auto":
        try:
            from app.core.arabic_nlp import has_arabic_text

            language = "ar" if has_arabic_text(query) else "en"
        except Exception:
            language = detect_language(query)
    else:
        language = lang

    # Step 1.5: Model routing — resolve None to a concrete model first
    from app.core.llm import route_model

    model = route_model(query, explicit=model)

    if _is_acknowledgment(query):
        answer = (
            "تمام، أنا معاك. اسألني عن التقرير أو المعلومة اللي محتاجها، وأنا أبحث في محتواه."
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
            "أقدر أبحث في التقارير والملفات المتاحة، وأجاوبك مع ذكر المصدر. أقدر كمان ألخّص تقريرًا كاملًا "
            "أو أوضح لك معلومة فيه. اكتب سؤالك أو اسم التقرير اللي تحب نبدأ به."
            if language == "ar"
            else "I can search the available reports and files, answer with sources, summarize a full report, "
            "or explain a detail from it. Tell me what you need or name the report to start."
        )
        return {"answer": answer, "sources": [], "all_contexts": [], "model": model, "language": language, "usage": {}}

    # Catalog requests must use the authoritative document table, not top-k
    # semantic chunks. Page results to keep the answer and request lightweight.
    requested_catalog = _is_report_catalog_request(query)
    continue_catalog = _is_report_catalog_continuation(query)
    page_offset = 0 if requested_catalog else (catalog_offset or 0) if continue_catalog else None
    if page_offset is not None and not report_id:
        reports, total = await list_shared_reports(offset=page_offset, limit=REPORTS_PER_PAGE)
        extra, count = await asyncio.to_thread(
            library.titles, max(0, page_offset - total), REPORTS_PER_PAGE - len(reports))
        reports = [*reports, *extra]
        total += count
        if not reports:
            if total == 0:
                answer = (
                    "مفيش تقارير مشتركة ومفهرسة متاحة حاليًا."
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

    # Full-document requests need an explicit title lookup and every ordered
    # chunk; semantic top-k search is designed for factual questions instead.
    if report_id and SUMMARY_INTENT_RE.search(query):
        chunks = await asyncio.to_thread(library.full_report, report_id)
        if not chunks:
            raise ValueError("Report unavailable")
        return await _summary_result(query, chunks, chunks[0], 1.0, model, language)
    if SUMMARY_INTENT_RE.search(query):
        title_query = _summary_title_from_request(query, history=history)
        return await _summarize_named_document(
            query=query,
            title_query=title_query,
            model=model,
            user_id=user_id,
            language=language,
        )

    # Step 1.6: HyDE — search using the hypothetical document instead of the raw query
    search_query = _contextual_search_query(query, history)
    if use_hyde:
        hyde_doc = await hyde_generate(search_query, model=model)
        if hyde_doc:
            search_query = hyde_doc

    # Step 2: Search (failures propagate; the API layer maps them to an error status)
    if report_id:
        results = await asyncio.to_thread(library.passages, search_query, report_id, top_k)
        if not results:
            raise ValueError("Report unavailable")
    elif use_hybrid:
        results = await hybrid_search(query=search_query, top_k=top_k, lang=language, user_id=user_id)
    else:
        results = await search_documents(query=search_query, top_k=top_k, lang=language, user_id=user_id)

    if not report_id and user_id and library.DEFAULT.exists():
        extra = await asyncio.to_thread(library.passages, search_query, None, top_k)
        # Preserve native ranking and blend only text matches with enough coverage.
        extra = [r for r in extra if r["retrieval_score"] >= 0.53]
        if extra:
            ordered = []
            for i in range(max(len(results), len(extra))):
                if i < len(results):
                    ordered.append(results[i])
                if i < len(extra):
                    ordered.append(extra[i])
            results = ordered[:top_k]
    # Step 3: Assemble context
    context_string, contexts = assemble_context(results)

    # Step 4-5: Generate answer
    response = await generate_answer(
        query=query,
        context=context_string,
        model=model,
        history=history,
    )

    raw_answer = response.get("answer", "")
    if not raw_answer.strip() or raw_answer.startswith("I'm sorry, I couldn't process your request right now. (Reason:"):
        raise LLMProviderError("No usable answer from language model")

    # Step 6: Extract citations
    citations = extract_citations(raw_answer, contexts)
    answer = format_answer_for_display(raw_answer)

    # Select an excerpt from the original context before truncation.
    context_text = {(ctx.document_id, ctx.chunk_index): ctx.text for ctx in contexts}
    sources_list = []
    for c in citations:
        sources_list.append(
            {
                "document_id": c.document_id,
                "document_name": c.document_name,
                "document_title": c.document_title,
                "chunk_index": c.chunk_index,
                "snippet": generate_snippet(
                    context_text.get((c.document_id, c.chunk_index), c.text_snippet), query
                ),
                "page": c.source_page,
                "score": c.score,
                "language": c.language,
            }
        )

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
        "sources": sources_list if sources_list else all_sources,
        "all_contexts": all_sources,
        "model": response.get("model", model),
        "language": language,
        "usage": response.get("usage", {}),
    }
