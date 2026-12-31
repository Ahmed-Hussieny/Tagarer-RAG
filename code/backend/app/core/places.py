"""Closed lists of places, used to check the type of an entity. They hold names only, never figures."""
import re

from app.core.report_library import norm


def _names(text: str) -> tuple[str, ...]:
    return tuple(norm(name).replace("ة", "ه").strip() for name in text.replace("\n", "|").split("|") if name.strip())


# The thirteen administrative regions; each tuple lists the forms used in reports.
REGIONS = {forms[0]: forms for forms in map(_names, (
    "الرياض", "مكة المكرمة|مكة", "المنطقة الشرقية|الشرقية", "المدينة المنورة", "عسير", "جازان|جيزان", "القصيم", "تبوك", "حائل",
    "نجران", "الجوف|جوف", "الباحة", "الحدود الشمالية"))}
_COUNTRY_NAMES = (
    "السعودية|المملكة العربية السعودية|saudi arabia|ksa", "الإمارات|الإمارات العربية المتحدة|united arab emirates|uae", "الكويت|kuwait", "قطر|qatar",
    "البحرين|bahrain", "عمان|سلطنة عمان|oman", "مصر|egypt", "الأردن|jordan",
    "العراق", "اليمن", "سوريا", "لبنان", "فلسطين", "السودان", "ليبيا", "تونس", "الجزائر", "المغرب", "تركيا", "إيران", "باكستان", "الهند",
    "بنجلاديش|بنغلاديش", "إندونيسيا|اندونيسيا", "ماليزيا", "الفلبين", "سريلانكا", "الصين", "اليابان", "كوريا الجنوبية|كوريا", "سنغافورة",
    "تايلاند", "نيجيريا", "إثيوبيا", "كينيا", "جنوب أفريقيا", "المملكة المتحدة|بريطانيا", "ألمانيا", "فرنسا", "إيطاليا", "إسبانيا", "روسيا",
    "الولايات المتحدة|الولايات المتحدة الأمريكية|أمريكا", "كندا", "المكسيك", "البرازيل", "أستراليا", "أفغانستان", "هولندا", "سويسرا")
COUNTRIES = {forms[0]: forms for forms in map(_names, _COUNTRY_NAMES)}
SPELLED = {_names(names)[0]: names.split("|")[0] for names in _COUNTRY_NAMES}  # as written for a reader: "الإمارات"
SAUDI = "السعوديه"


def plain(text: str) -> str:
    return norm(text).replace("ة", "ه")


def _pattern(table):
    forms = sorted(((form, key) for key, names in table.items() for form in names), key=lambda item: -len(item[0]))
    # "وفي الهند", "بالكويت", "للأردن"
    return (re.compile(r"(?<!\w)(?:و|ف)?(?:ب|ل|ك)?(" + "|".join(re.escape(form) for form, _ in forms) + r")(?!\w)"), dict(forms))


_REGION, _REGION_KEY = _pattern(REGIONS)
_COUNTRY, _COUNTRY_KEY = _pattern(COUNTRIES)


def regions(text: str) -> list[tuple[int, int, str]]:
    return [(match.start(), match.end(), _REGION_KEY[match[1]]) for match in _REGION.finditer(plain(text))]


def countries(text: str) -> list[tuple[int, int, str]]:
    return [(match.start(), match.end(), _COUNTRY_KEY[match[1]]) for match in _COUNTRY.finditer(plain(text))]


def left_out(before: str) -> tuple[str, ...]:
    """The countries named as missing just before a figure: "(excluding the UAE and Qatar) it rose to 46%"."""
    note = re.search(r"(?:لا (?:تشمل|يشمل)|باستثناء|ما عدا|excluding|except for)([^.\d]{0,60})\)[^.\d]*$", plain(before))
    return tuple(dict.fromkeys(key for *_span, key in countries(note[1]))) if note else ()


def foreign(near_before: str, setting: str) -> bool:
    """The figure directly follows a country that the question and the answer never mention."""
    named = countries(near_before)
    if not named or re.search(r"\d", plain(near_before)[named[-1][1]:]):
        return False  # another figure stands between them, so the country labels that one
    return named[-1][2] != SAUDI and named[-1][2] not in {key for *_span, key in countries(setting)}
