"""Plan bounded statistical searches and balance evidence across requested periods and measures."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.report_library import norm

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NUMBER = re.compile(r"\d")
_FORECAST = re.compile(r"متوقع|يتوقع|توقعات|تنبؤ|اسقاطات|\b(?:projected|forecast|expected|projection)\b")
_SAUDI = re.compile(r"السعودي[هة]|السعوديه|المملكه العربيه السعوديه|\b(?:saudi arabia|ksa)\b")
_KINGDOM = re.compile(r"(?:المملكه|للمملكه)(?!\s+(?:الاردنيه|المتحده|المغربيه))\b")
_POPULATION_SIZE = re.compile(r"\d[\d.,٫٬]*\s*(?:مليون|الف|مليار|نسمه|million|thousand|people)|"
                              r"\d{1,3}(?:[,٬ ]\d{3}){2,}|\d{6,}")
_AUTHORITY = re.compile(r"الهيئه العامه للاحصاء|البنك المركزي السعودي|وزاره الاقتصاد والتخطيط|"
                        r"general authority for statistics|saudi central bank|المركز الاحصائي لدول مجلس التعاون")
_PERIODS = (
    ("النصف الأول", re.compile(r"النصف الاول|\bh1\b|\bfirst half\b")),
    ("النصف الثاني", re.compile(r"النصف الثاني|\bh2\b|\bsecond half\b")),
    ("الربع الأول", re.compile(r"الربع الاول|\bq1\b|\bfirst quarter\b")),
    ("الربع الثاني", re.compile(r"الربع الثاني|\bq2\b|\bsecond quarter\b")),
    ("الربع الثالث", re.compile(r"الربع الثالث|\bq3\b|\bthird quarter\b")),
    ("الربع الرابع", re.compile(r"الربع الرابع|\bq4\b|\bfourth quarter\b")),
)
_ANNUAL = re.compile(r"العام الكامل|(?:خلال |في )?عام|سنه|\b(?:full year|calendar year|annual|year)\b")

# Canonical statistical wording for discovery. The original question is still
# searched through the normal retrieval path, including any private documents.
_MEASURES = (
    ("population", "إجمالي عدد السكان", re.compile(r"عدد السكان|عدد سكان|اجمالي السكان|حجم السكان|population (?:total|count|size|of)|how many people .*live")),
    ("population_growth", "معدل النمو السكاني", re.compile(r"النمو السكاني|نمو السكان|population growth|معدل (?:الزياده|النمو) السكاني")),
    ("gdp", "الناتج المحلي الإجمالي", re.compile(r"الناتج المحلي الاجمالي|gross domestic product|\bgdp\b")),
    ("gdp_growth", "معدل نمو الناتج المحلي الإجمالي", re.compile(r"النمو الاقتصادي|نمو الناتج المحلي|economic growth|gdp growth|انكماش الناتج المحلي")),
    ("home_ownership", "نسبة تملك الأسر للمساكن", re.compile(r"تملك.{0,30}(?:المساكن|مسكنا)|ملكيه المساكن|home ownership|homeownership")),
    ("unemployment", "معدل البطالة", re.compile(r"معدل البطاله|نسبه البطاله|\bunemployment\b")),
    ("inflation", "معدل التضخم", re.compile(r"معدل التضخم|نسبه التضخم|inflation|الرقم القياسي لاسعار المستهلك")),
)

_EVIDENCE_MEASURES = {
    name: (re.compile(r"معدل (?:النمو|الزياده)|نمو سكان|population growth|growth rate")
           if name == "population_growth" else
           re.compile(r"(?:نمو|انكماش|ارتفع|انخفض|تراجع|growth|contract).{0,45}(?:الناتج|gdp)|"
                      r"(?:الناتج|gdp).{0,60}(?:نمو|انكماش|ارتفع|انخفض|انخفاض|تراجع|growth|contract)|"
                      r"نمو اقتصادي|النمو الاقتصادي|اقتصادات.{0,60}معدلات نمو")
           if name == "gdp_growth" else
           pattern)
    for name, _, pattern in _MEASURES
}


def _normalize(text: str) -> str:
    return norm(text).replace("ة", "ه")


@dataclass(frozen=True)
class ResearchFacet:
    measure: str
    label: str
    year: str = ""
    period: str = ""
    country: str = ""

    @property
    def search_query(self) -> str:
        period = "" if self.period == "العام الكامل" else self.period
        return " ".join(value for value in (self.label, self.country, period, self.year) if value)

    @property
    def subject_term(self) -> str:
        return {
            "population": "سكان", "population_growth": "سكان", "gdp": "اقتصاد",
            "gdp_growth": "اقتصاد", "home_ownership": "مساكن",
            "unemployment": "بطالة", "inflation": "تضخم",
        }[self.measure]

    @property
    def description(self) -> str:
        return " — ".join(value for value in (self.label, self.country, self.period, self.year) if value)


def plan_research(question: str) -> list[ResearchFacet]:
    normalized = _normalize(question)
    measures = [(name, label) for name, label, pattern in _MEASURES if pattern.search(normalized)]
    # GDP growth implies GDP; an explicit question about its value preserves both.
    if any(name == "gdp_growth" for name, _ in measures) and not re.search(r"قيمه|حجم|level|value|size|كم بلغ", normalized):
        measures = [(name, label) for name, label in measures if name != "gdp"]
    if any(name == "population" for name, _ in measures) and re.search(r"نسبه النمو|معدل النمو|growth rate", normalized):
        if not any(name == "population_growth" for name, _ in measures):
            measures.append(("population_growth", "معدل النمو السكاني"))
    if _FORECAST.search(normalized):
        return []  # projections use the original wording and remain separate from observed figures
    if not measures:
        return []
    years: list[tuple[str, str]] = []
    boundary = 0
    for match in _YEAR.finditer(normalized):
        lead = normalized[max(boundary, match.start() - 30):match.start()]
        period = next((label for label, pattern in _PERIODS if pattern.search(lead)), "")
        if not period and _ANNUAL.search(lead):
            period = "العام الكامل"
        item = (match[0], period)
        if item not in years:
            years.append(item)
        boundary = match.end()
    if not years:
        years = [("", "")]
    if len(years) > 4 or len(years) * len(measures) > 4:
        return []  # do not silently drop periods or metrics from larger questions
    saudi = "السعودية" if _SAUDI.search(normalized) or _KINGDOM.search(normalized) else ""
    return [
        ResearchFacet(name, label, year, "" if period == "العام الكامل" and name == "population" else period, saudi)
        for year, period in years for name, label in measures
    ]


def _evidence_score(facet: ResearchFacet, row: dict) -> float | None:
    body = _normalize(row.get("text") or "")
    edition = str(row.get("edition_year") or "")
    if facet.year and _YEAR.fullmatch(edition) and int(facet.year) > int(edition):
        return None  # a later observation cannot be established by an earlier edition
    # Title and publication year are metadata, not proof of a statistic's reference period.
    positions = [m.start() for m in _YEAR.finditer(body) if m[0] == facet.year] if facet.year else [m.start() for m in _EVIDENCE_MEASURES[facet.measure].finditer(body)]
    strongest = None
    for offset in positions:
        window = body[max(0, offset - 155):offset + 215]
        if not _EVIDENCE_MEASURES[facet.measure].search(window) or _FORECAST.search(window):
            continue
        if facet.country and not (_SAUDI.search(window) or _KINGDOM.search(window)):
            continue
        if facet.period:
            period_window = body[max(0, offset - 45):offset + 25]
            if facet.period == "العام الكامل":
                if not _ANNUAL.search(period_window) or any(pattern.search(period_window) for _, pattern in _PERIODS):
                    continue
            elif not next(pattern for label, pattern in _PERIODS if label == facet.period).search(period_window):
                continue
        # A period label alone (a title, chart caption or table of contents) is insufficient.
        numbers = _YEAR.sub("", window)
        if not _NUMBER.search(numbers):
            continue
        if facet.measure == "population" and not _POPULATION_SIZE.search(numbers):
            continue
        score = 2.0 * bool(re.search(r"\d\s*(?:%|٪|مليون|الف|مليار|نسمه|percent|million|billion)", numbers))
        if facet.country:
            direct = any(
                (_SAUDI.search(sentence) or _KINGDOM.search(sentence))
                and _EVIDENCE_MEASURES[facet.measure].search(sentence)
                and (not facet.year or facet.year in sentence)
                and (facet.measure != "population" or _POPULATION_SIZE.search(_YEAR.sub("", sentence)))
                and (facet.period != "العام الكامل" or (
                    _ANNUAL.search(sentence) and not any(pattern.search(sentence) for _, pattern in _PERIODS)
                ))
                for sentence in re.split(r"(?<=[.!؟؛])\s+|\n+", window)
            )
            # A mention elsewhere in the same OCR chunk does not make a
            # regional aggregate a Saudi GDP figure.
            if facet.measure in {"gdp", "gdp_growth"} and not direct:
                continue
            if facet.measure == "population" and not direct and not re.search(
                r"السعوديه\s+\d+(?:[.,]\d+)?\s+\d+(?:[.,]\d+)?\b", window,
            ):
                continue
            score += 3.0 * direct
        score += 0.8 * bool(_AUTHORITY.search(_normalize(row.get("publisher") or "")))
        score += min(1.0, max(0.0, row.get("retrieval_score") or 0.0))
        strongest = max(strongest if strongest is not None else 0.0, score)
    return strongest


def select_evidence(
    facets: list[ResearchFacet],
    candidate_groups: list[list[dict]],
    general: list[dict],
) -> tuple[list[dict], str]:
    """Reserve first-pass evidence for each facet before filling with general hits."""
    ranked = []
    coverage = []
    for facet, candidates in zip(facets, candidate_groups, strict=True):
        scored = [(score, row) for row in [*candidates, *general] if (score := _evidence_score(facet, row)) is not None]
        by_text = {}
        for _, row in sorted(scored, key=lambda item: item[0], reverse=True):
            by_text.setdefault(" ".join(row["text"].split()), row)
        ranked.append(list(by_text.values())[:2])
        status = "candidate passages available" if scored else "no matching passage confirmed"
        coverage.append(f"- {facet.description}: {status}")
    reserved = [group[index] for index in range(2) for group in ranked if len(group) > index]
    instructions = (
        "Research checks (retrieval coverage only; inspect the passages):\n" + "\n".join(coverage)
        + "\nAddress each item. If evidence is missing, name the missing item. "
          "Before comparing, align geography, unit, statistical definition, period length and basis "
          "(for GDP, real versus nominal; for population, estimates versus census and persons versus households). "
          "Label published observations, revisions and forecasts separately. "
          "Identify the time each figure refers to, even when the document was published in another year."
    )
    return reserved, instructions


def different_period_lengths(facets: list[ResearchFacet]) -> bool:
    return len({facet.period.split()[0] for facet in facets if facet.period}) > 1
