"""Tests for Arabic NLP module."""

from app.core.arabic_nlp import (
    arabic_char_ratio,
    has_arabic_text,
    normalize_arabic,
    preprocess_keywords,
    transliterate,
)

AR = "\u0645\u0631\u062d\u0628\u0627"
AR2 = "\u0628\u0627\u0644\u0639\u0627\u0644\u0645"
AR3 = "\u0645\u062f\u0631\u0633\u0629"
AR_DOC = "\u0627\u0644\u0643\u062a\u0627\u0628 \u0627\u0644\u0645\u062f\u0631\u0633\u064a \u0641\u064a \u0627\u0644\u0645\u062f\u0631\u0633\u0629"
MOHAMMED = "\u0645\u064f\u062d\u064e\u0645\u0651\u064e\u062f"


class TestNormalizeArabic:
    def test_empty_string(self):
        assert normalize_arabic("") == ""

    def test_strip_tashkeel(self):
        result = normalize_arabic(MOHAMMED)
        assert "\u064f" not in result
        assert "\u064e" not in result
        assert "\u0651" not in result

    def test_normalize_alef_hamza_above(self):
        result = normalize_arabic("\u0623")
        assert "\u0627" in result

    def test_normalize_alef_hamza_below(self):
        result = normalize_arabic("\u0625")
        assert "\u0627" in result

    def test_normalize_alef_madda(self):
        result = normalize_arabic("\u0622")
        assert "\u0627" in result

    def test_strip_tatweel(self):
        text = "\u0645" + "\u0640" * 5 + "\u062f\u064a\u0646\u0629"
        result = normalize_arabic(text)
        assert "\u0640" not in result

    def test_no_change_for_latin(self):
        result = normalize_arabic("Hello World")
        assert result == "Hello World"

    def test_teh_marbuta_normalization(self):
        result = normalize_arabic(AR3)
        assert result.endswith("\u0647") or result.endswith("\u0629")

    def test_remove_non_arabic(self):
        result = normalize_arabic("Hello " + AR + " World " + "\u0639\u0627\u0644\u0645", remove_non_arabic=True)
        assert "Hello" not in result
        assert AR in result


class TestArabicCharRatio:
    def test_pure_arabic(self):
        text = AR + " " + AR2
        assert arabic_char_ratio(text) > 0.8

    def test_pure_english(self):
        assert arabic_char_ratio("Hello World") == 0.0

    def test_mixed_short(self):
        ratio = arabic_char_ratio("Hello " + AR)
        assert 0.0 < ratio < 1.0

    def test_empty(self):
        assert arabic_char_ratio("") == 0.0

    def test_threshold_true(self):
        text = AR + " " + AR2
        assert has_arabic_text(text) is True

    def test_threshold_false(self):
        assert has_arabic_text("Hello World") is False

    def test_threshold_mixed(self):
        assert has_arabic_text("Hello " + AR) is True


class TestPreprocessKeywords:
    def test_arabic_keywords(self):
        tokens = preprocess_keywords(AR_DOC, lang="ar")
        assert len(tokens) > 0
        assert "\u0641\u064a" not in tokens

    def test_english_keywords(self):
        tokens = preprocess_keywords("The quick brown fox jumps over the lazy dog", lang="en")
        assert "the" not in tokens
        assert "quick" in tokens
        assert len(tokens) >= 3

    def test_auto_detect_arabic(self):
        tokens = preprocess_keywords(AR + " " + AR2, lang="auto")
        assert len(tokens) > 0

    def test_auto_detect_english(self):
        tokens = preprocess_keywords("Hello world", lang="auto")
        assert len(tokens) > 0

    def test_empty(self):
        assert preprocess_keywords("") == []
        assert preprocess_keywords("   ") == []

    def test_min_word_length(self):
        tokens = preprocess_keywords("a an the cat", lang="en", min_word_length=3)
        assert "cat" in tokens
        assert "a" not in tokens


class TestTransliterate:
    def test_buckwalter_basic(self):
        result = transliterate(AR)
        assert isinstance(result, str)
        assert len(result) > 0
        assert all(c.isascii() for c in result)

    def test_empty(self):
        assert transliterate("") == ""

    def test_mixed(self):
        result = transliterate("Hello " + AR)
        assert "H" in result


class TestDetectLanguageStable:
    def test_arabic_detection_is_stable_under_concurrency(self):
        """Live-run regression: unseeded langdetect returned 'en' for an Arabic incident
        summary in 199 of 200 concurrent indexing calls, so Arabic chunks were filtered out."""
        import concurrent.futures as cf

        from app.core.nlp import detect_language

        text = (
            "# ملخص حادثة الدمام - ١٤ مايو ٢٠٢٦\n\n"
            "## الوقائع\n"
            "- تم تسجيل الإنذار الحراري الساعة ٠٢:١٠ صباحاً في منطقة التبريد DM-2.\n"
            "- لم يُقرأ الإنذار إلا بعد ١٥٥ دقيقة، أي في الساعة ٠٤:٤٥ صباحاً.\n"
            "- بلغت أعلى درجة حرارة مسجلة في المستودع البارد أربع درجات مئوية فوق الحد المسموح.\n"
        )
        with cf.ThreadPoolExecutor(8) as ex:
            results = list(ex.map(lambda _: detect_language(text), range(120)))
        assert set(results) == {"ar"}
