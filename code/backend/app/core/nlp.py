"""NLP utilities: language detection, token counting, text chunking.

tiktoken for accurate token counting (cl100k_base, model-agnostic);
sentence segmentation is regex-based (spaCy removed — regex covers AR+EN
sentence boundaries adequately for chunking).
"""

from __future__ import annotations

import logging
import re
import threading

import tiktoken

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token counting (cl100k_base = GPT-4 / compatible models)
# ---------------------------------------------------------------------------

_encoding: tiktoken.Encoding | None = None


def _get_encoding() -> tiktoken.Encoding:
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding("cl100k_base")
    return _encoding


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base encoding."""
    return len(_get_encoding().encode(text))


def truncate_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to fit within max_tokens, appending ellipsis if cut."""
    if max_tokens <= 0:
        return ""
    tokens = _get_encoding().encode(text)
    if len(tokens) <= max_tokens:
        return text
    return _get_encoding().decode(tokens[:max_tokens]) + "..."


# ---------------------------------------------------------------------------
# Sentence splitting (regex — replaces spaCy segmentation)
# ---------------------------------------------------------------------------

_SENTENCE_RE = re.compile(r"(?<=[.!?؟])\s+")


def _split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation (. ! ? and Arabic ؟)."""
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------


_LANGDETECT_LOCK = threading.Lock()


def detect_language(text: str) -> str:
    try:
        from langdetect import DetectorFactory, detect

        # langdetect is not thread-safe on first use ("Need to load profiles") and samples
        # n-grams with an unseeded RNG by default, so concurrent indexing threads got 'en'
        # for Arabic text (live run: 199/200). Serialise the call and seed it.
        with _LANGDETECT_LOCK:
            DetectorFactory.seed = 0
            lang = detect(text)
        return lang if lang in ("en", "ar") else "en"
    except Exception:
        return "en"


# ---------------------------------------------------------------------------
# Chunking: recursive split at semantic boundaries, token-aware
# ---------------------------------------------------------------------------


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    respect_paragraphs: bool = True,
) -> list[str]:
    """Split text into overlapping chunks of approximately chunk_size tokens.

    Strategy:
    1. Split into paragraphs (double newline).
    2. Merge small paragraphs up to chunk_size.
    3. Split oversized paragraphs into sentence groups.
    4. Apply token overlap between consecutive chunks.

    Args:
        text: Input text to chunk.
        chunk_size: Target tokens per chunk (default 512).
        overlap: Overlap tokens between chunks (default 64).
        respect_paragraphs: Prefer splitting at paragraph boundaries.

    Returns:
        List of chunk strings.
    """
    if not text:
        return []

    # Step 1: split into paragraphs
    paragraphs = text.split("\n\n")
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    if not paragraphs:
        return []

    # Step 2: build semantic groups (merge small paras, split large ones)
    groups: list[str] = []
    if respect_paragraphs:
        current_para = []
        current_tokens = 0
        for para in paragraphs:
            para_tokens = count_tokens(para)
            if current_tokens + para_tokens <= chunk_size:
                current_para.append(para)
                current_tokens += para_tokens
            else:
                if current_para:
                    groups.append("\n\n".join(current_para))
                if para_tokens > chunk_size:
                    groups.extend(_split_paragraph(para, chunk_size))
                    current_para = []
                    current_tokens = 0
                else:
                    current_para = [para]
                    current_tokens = para_tokens
        if current_para:
            groups.append("\n\n".join(current_para))
    else:
        groups = paragraphs

    # Step 3: apply token overlap between consecutive groups
    if len(groups) <= 1 or overlap <= 0:
        return groups

    result: list[str] = []
    for i, group in enumerate(groups):
        if i == 0:
            result.append(group)
        else:
            prev_text = groups[i - 1]
            prev_tokens = _get_encoding().encode(prev_text)
            if len(prev_tokens) > overlap:
                overlap_text = _get_encoding().decode(prev_tokens[-overlap:])
            else:
                overlap_text = prev_text
            result.append(overlap_text + "\n\n" + group)

    return result


def _split_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Split a paragraph exceeding chunk_size into sentence-bounded chunks."""
    sentences = _split_sentences(paragraph)
    if not sentences:
        return [paragraph]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sent in sentences:
        sent_tokens = count_tokens(sent)
        if current_tokens + sent_tokens <= chunk_size:
            current.append(sent)
            current_tokens += sent_tokens
        else:
            if current:
                chunks.append(" ".join(current))
            if sent_tokens > chunk_size:
                sub_chunks = _split_by_tokens(sent, chunk_size)
                chunks.extend(sub_chunks)
                current = []
                current_tokens = 0
            else:
                current = [sent]
                current_tokens = sent_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_by_tokens(text: str, chunk_size: int) -> list[str]:
    """Split text into even token-sized chunks (last resort)."""
    enc = _get_encoding()
    tokens = enc.encode(text)
    chunks: list[str] = []
    for i in range(0, len(tokens), chunk_size):
        chunk_tokens = tokens[i : i + chunk_size]
        chunks.append(enc.decode(chunk_tokens))
    return chunks


# ---------------------------------------------------------------------------
# Constants (provider-driven — see settings.AI_PROVIDER)
# ---------------------------------------------------------------------------

from app.core.config import settings

EMBEDDING_MODEL = settings.EMBEDDING_MODEL
EMBEDDING_DIMENSIONS = settings.EMBEDDING_DIMENSIONS
