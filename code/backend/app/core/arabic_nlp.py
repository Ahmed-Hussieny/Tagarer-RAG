"""Arabic NLP utilities: normalization, tokenization, transliteration, keyword preprocessing.

Uses PyArabic (0.6.15) for Arabic-specific processing. No spaCy Arabic model required.
"""

from __future__ import annotations

import logging
import re

from pyarabic import araby

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Arabic Unicode block range
ARABIC_UNICODE_RANGE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

# Arabic common stopwords (core set)
ARABIC_STOPWORDS: set = {
    "أنا",
    "نحن",
    "أنت",
    "أنتم",
    "أنتن",
    "هو",
    "هي",
    "هما",
    "هم",
    "هن",
    "هذا",
    "هذه",
    "هذان",
    "هاتان",
    "هؤلاء",
    "ذلك",
    "تلك",
    "أولئك",
    "الذي",
    "التي",
    "اللذان",
    "اللتان",
    "الذين",
    "اللاتي",
    "اللائي",
    "في",
    "من",
    "إلى",
    "على",
    "عن",
    "مع",
    "بين",
    "تحت",
    "فوق",
    "قبل",
    "بعد",
    "عند",
    "خلال",
    "دون",
    "حول",
    "ضد",
    "مثل",
    "بدون",
    "لدى",
    "حتى",
    "و",
    "ف",
    "ثم",
    "أو",
    "أما",
    "إما",
    "بل",
    "لا",
    "لكن",
    "لأن",
    "إذا",
    "إن",
    "أن",
    "كي",
    "هل",
    "أ",
    "لم",
    "ماذا",
    "متى",
    "أين",
    "كيف",
    "كم",
    "أي",
    "ما",
    "لن",
    "ليس",
    "غير",
    "كان",
    "كانت",
    "كانوا",
    "يكن",
    "يكون",
    "تكون",
    "أصبح",
    "أصبحت",
    "صار",
    "ظل",
    "قد",
    "سوف",
    "فقط",
    "جدا",
    "نعم",
    "كلا",
    "إي",
    "بلى",
}

ENGLISH_STOPWORDS: set = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "as",
    "is",
    "was",
    "are",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "can",
    "could",
    "shall",
    "should",
    "may",
    "might",
    "must",
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "my",
    "your",
    "his",
    "its",
    "our",
    "their",
    "this",
    "that",
    "these",
    "those",
    "not",
    "no",
    "nor",
    "so",
    "very",
    "just",
    "than",
    "too",
    "also",
    "if",
    "then",
    "else",
    "when",
    "where",
    "why",
    "how",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "about",
    "above",
    "after",
    "again",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "only",
    "own",
    "same",
    "into",
    "over",
    "under",
    "up",
    "out",
    "off",
    "down",
    "here",
    "there",
}

# Buckwalter transliteration mapping (Arabic to Latin)
BUCKWALTER_MAP: dict = {
    "\u0621": "'",
    "\u0622": "|",
    "\u0623": ">",
    "\u0624": "&",
    "\u0625": "<",
    "\u0626": "}",
    "\u0627": "A",
    "\u0628": "b",
    "\u0629": "p",
    "\u062a": "t",
    "\u062b": "v",
    "\u062c": "j",
    "\u062d": "H",
    "\u062e": "x",
    "\u062f": "d",
    "\u0630": "*",
    "\u0631": "r",
    "\u0632": "z",
    "\u0633": "s",
    "\u0634": "$",
    "\u0635": "S",
    "\u0636": "D",
    "\u0637": "T",
    "\u0638": "Z",
    "\u0639": "E",
    "\u063a": "g",
    "\u0640": "_",
    "\u0641": "f",
    "\u0642": "q",
    "\u0643": "k",
    "\u0644": "l",
    "\u0645": "m",
    "\u0646": "n",
    "\u0647": "h",
    "\u0648": "w",
    "\u0649": "Y",
    "\u064a": "y",
    "\u064b": "F",
    "\u064c": "N",
    "\u064d": "K",
    "\u064e": "a",
    "\u064f": "u",
    "\u0650": "i",
    "\u0651": "~",
    "\u0652": "o",
    "\u0670": "",
    "\u0671": "{",
}


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------


def normalize_arabic(text: str, remove_non_arabic: bool = False) -> str:
    """Normalize Arabic text: diacritics, alef, teh, yeh, tatweel.

    Args:
        text: Input Arabic text.
        remove_non_arabic: If True, strip non-Arabic characters.

    Returns:
        Normalized text string.
    """
    if not text:
        return ""

    # 1. Strip tashkeel (diacritics: fatha, kasra, damma, sukoon, shadda, etc.)
    text = araby.strip_tashkeel(text)

    # 2. Strip tatweel (kashida)
    text = araby.strip_tatweel(text)

    # 3. Normalize alef variants
    text = araby.normalize_alef(text)

    # 4. Normalize hamza
    text = araby.normalize_hamza(text)

    # 5. Normalize teh marbuta
    text = araby.normalize_teh(text)

    # 6. Normalize ligatures
    text = araby.normalize_ligature(text)

    # 7. Optionally remove non-Arabic characters
    if remove_non_arabic:
        text = "".join(c for c in text if ARABIC_UNICODE_RANGE.match(c) or c.isspace())

    # 8. Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ---------------------------------------------------------------------------
# Arabic character ratio detection
# ---------------------------------------------------------------------------


def arabic_char_ratio(text: str) -> float:
    """Calculate ratio of Arabic characters in text."""
    if not text:
        return 0.0
    arabic_chars = len(ARABIC_UNICODE_RANGE.findall(text))
    total_chars = len(text.strip())
    return arabic_chars / total_chars if total_chars > 0 else 0.0


def has_arabic_text(text: str, threshold: float = 0.4) -> bool:
    """Check if text contains significant Arabic content."""
    return arabic_char_ratio(text) >= threshold


# ---------------------------------------------------------------------------
# Keyword preprocessing
# ---------------------------------------------------------------------------


def _light_stem_arabic(word: str) -> str:
    """Simple Arabic light stemmer: remove common prefixes and suffixes."""
    # Remove definite article (al-)
    if word.startswith("\u0627\u0644") and len(word) > 4 or word.startswith("\u0644\u0644") and len(word) > 4:
        word = word[2:]
    # Remove common prefixes: waw (w), fa (f), bi (b), li (l), ka (k)
    prefixes = ["\u0648", "\u0641", "\u0628", "\u0644", "\u0643"]
    for prefix in prefixes:
        if word.startswith(prefix) and len(word) > 3:
            word = word[len(prefix) :]
            break
    # Remove common suffixes: hum, ha, kum, na, etc.
    suffixes = [
        "\u0647\u0645",
        "\u0647\u0627",
        "\u0643\u0645",
        "\u0646\u0627",
        "\u0647",
        "\u0643",
        "\u0646",
        "\u062a\u0645",
        "\u062a",
    ]
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            word = word[: -len(suffix)]
            break
    return word


def _stem_english(word: str) -> str:
    """Simple English stemming: basic rules (Porter-lite)."""
    word = word.lower()
    # Basic suffix stripping
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
    elif word.endswith("tion") and len(word) > 6:
        word = word[:-4] + "t"
    elif word.endswith("ment") and len(word) > 6 or word.endswith("ness") and len(word) > 5:
        word = word[:-4]
    elif word.endswith("ed") and len(word) > 4 or word.endswith("ly") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        word = word[:-1]
    return word


def preprocess_keywords(
    text: str,
    lang: str = "auto",
    min_word_length: int = 2,
) -> list[str]:
    """Preprocess text into cleaned keyword tokens.

    Args:
        text: Input text.
        lang: Language ("ar", "en", or "auto" for auto-detect).
        min_word_length: Minimum word length to include.

    Returns:
        List of cleaned, normalized keyword tokens.
    """
    if not text:
        return []

    # Detect language if auto
    if lang == "auto":
        if has_arabic_text(text):
            lang = "ar"
        else:
            lang = "en"

    tokens: list[str] = []

    if lang == "ar":
        # Normalize Arabic text first
        normalized = normalize_arabic(text, remove_non_arabic=True)
        # Tokenize using PyArabic
        raw_tokens = araby.tokenize(normalized)
        for token in raw_tokens:
            token = token.strip()
            # Remove diacritics remnants
            token = araby.strip_tashkeel(token)
            if not token or len(token) < min_word_length:
                continue
            if token in ARABIC_STOPWORDS:
                continue
            # Light stemming
            stemmed = _light_stem_arabic(token)
            if stemmed and len(stemmed) >= min_word_length:
                tokens.append(stemmed)
    else:
        # English processing
        text_lower = text.lower()
        # Simple word tokenization
        raw_tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text_lower)
        for token in raw_tokens:
            token = token.strip("'")
            if not token or len(token) < min_word_length:
                continue
            if token in ENGLISH_STOPWORDS:
                continue
            # Basic stemming
            stemmed = _stem_english(token)
            if stemmed and len(stemmed) >= min_word_length:
                tokens.append(stemmed)

    return tokens


# ---------------------------------------------------------------------------
# Transliteration (Buckwalter)
# ---------------------------------------------------------------------------


def transliterate(text: str, target: str = "buckwalter") -> str:
    """Transliterate Arabic text to Latin script.

    Args:
        text: Arabic text.
        target: Target scheme (only "buckwalter" supported currently).

    Returns:
        Transliterated text string.
    """
    if not text:
        return ""

    if target == "buckwalter":
        result = []
        for char in text:
            result.append(BUCKWALTER_MAP.get(char, char))
        return "".join(result)

    logger.warning("Unknown transliteration target: %s", target)
    return text
