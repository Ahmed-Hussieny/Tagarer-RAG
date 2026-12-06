"""Tests for regex-based entity extraction (S2.5)."""

from __future__ import annotations

from app.core.entities import extract_entities, extract_entity_set


class TestExtractEntities:
    def test_empty(self):
        assert extract_entities("") == []
        assert extract_entities(None) == []

    def test_email(self):
        result = extract_entities("Contact support@tagarer.ai for help")
        types = [e["type"] for e in result]
        assert "email" in types
        email = next(e for e in result if e["type"] == "email")
        assert email["value"] == "support@tagarer.ai"

    def test_url(self):
        result = extract_entities("See https://docs.example.com/guide now")
        assert any(e["type"] == "url" and "docs.example.com" in e["value"] for e in result)

    def test_date_us_format(self):
        result = extract_entities("Deadline is 12/31/2026")
        assert any(e["type"] == "date" and e["value"] == "12/31/2026" for e in result)

    def test_date_iso_format(self):
        result = extract_entities("Released 2026-08-01 in stores")
        assert any(e["type"] == "date" and e["value"] == "2026-08-01" for e in result)

    def test_money_usd(self):
        result = extract_entities("Costs $1,250.50 per unit")
        assert any(e["type"] == "money" and "1,250.50" in e["value"] for e in result)

    def test_percent(self):
        result = extract_entities("Growth hit 23.5% this quarter")
        assert any(e["type"] == "percent" and "23.5%" in e["value"] for e in result)

    def test_number(self):
        result = extract_entities("Population is 1,400,000 people")
        assert any(e["type"] == "number" and "1,400,000" in e["value"] for e in result)

    def test_dedup(self):
        text = "email me at a@b.com or a@b.com — really, a@b.com"
        values = [e["value"] for e in extract_entities(text) if e["type"] == "email"]
        assert len(values) == 1

    def test_cap_at_20(self):
        text = " ".join(f"{i}@x.com value{i}" for i in range(50))
        assert len(extract_entities(text)) <= 20

    def test_mixed_types(self):
        result = extract_entities("Contact john@x.com, visit https://x.com, pay $99 by 01/15/2026")
        types = {e["type"] for e in result}
        assert {"email", "url", "money", "date"} <= types


class TestExtractEntitySet:
    def test_values_only(self):
        result = extract_entity_set("Email a@b.com and $5 and 25%")
        assert "a@b.com" in result
        assert any("25" in v for v in result)

    def test_empty(self):
        assert extract_entity_set("") == []
