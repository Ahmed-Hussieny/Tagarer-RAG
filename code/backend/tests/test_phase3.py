"""Tests for Phase 3 modules — all pure logic, no live services required."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.anomaly import detect_anomalies, detect_conflicts, iqr_outliers, zscore_outliers
from app.core.chat_session import append_message, get_history, needs_human, new_session_id
from app.core.insights import (
    build_chart_spec,
    export_csv,
    export_xlsx,
    extract_numeric_stats,
)
from app.core.interactions import log_interaction, rerank_for_user

# ---------------------------------------------------------------------------
# S3.4 Anomaly detection
# ---------------------------------------------------------------------------


class TestAnomaly:
    def test_insufficient_data(self):
        assert detect_anomalies([])["method"] == "insufficient_data"
        assert detect_anomalies([1, 2])["method"] == "insufficient_data"

    def test_no_outliers_clean_series(self):
        result = detect_anomalies([10, 11, 10.5, 11.2, 10.8])
        assert result["outliers"] == []

    def test_detects_extreme_outlier(self):
        result = detect_anomalies([10, 11, 10.5, 11.2, 10.8, 500])
        assert 500.0 in result["outliers"]

    def test_iqr_outliers(self):
        outliers = iqr_outliers([1, 2, 3, 4, 5, 100])
        assert 100.0 in outliers

    def test_zscore_outliers(self):
        outliers = zscore_outliers([1, 2, 3, 4, 5, 50])
        assert 50.0 in outliers

    def test_conflict_detection(self):
        docs = [
            {"document_id": "a", "metrics": {"revenue": 100}},
            {"document_id": "b", "metrics": {"revenue": 400}},  # 300% spread
        ]
        conflicts = detect_conflicts(docs)
        assert len(conflicts) == 1
        assert conflicts[0]["conflict"] is True
        assert conflicts[0]["metric"] == "revenue"

    def test_no_conflict_when_aligned(self):
        docs = [
            {"document_id": "a", "metrics": {"revenue": 100}},
            {"document_id": "b", "metrics": {"revenue": 110}},  # 10% spread
        ]
        conflicts = detect_conflicts(docs)
        assert conflicts[0]["conflict"] is False

    def test_empty_docs(self):
        assert detect_conflicts([]) == []


# ---------------------------------------------------------------------------
# S3.5 Insights
# ---------------------------------------------------------------------------


class TestInsights:
    def test_extract_numeric_stats(self):
        stats = extract_numeric_stats("Revenue grew 23.5% to $1,250.50. Users: 1,400,000")
        assert stats["percent"] == ["23.5%"]
        assert any("1,250.50" in v for v in stats["money"])
        assert stats["count"] >= 2

    def test_empty_text(self):
        stats = extract_numeric_stats("")
        assert stats["count"] == 0

    def test_chart_spec_bar(self):
        spec = build_chart_spec("Growth 10% then 20% then 30%")
        assert spec["data"][0]["type"] == "bar"
        assert len(spec["data"][0]["y"]) == 3

    def test_chart_spec_pie_fallback(self):
        spec = build_chart_spec("No numbers here at all")
        assert spec["data"][0]["type"] == "pie"

    def test_export_csv(self):
        csv_text = export_csv([{"a": 1, "b": "x"}], ["a", "b"])
        assert "a,b" in csv_text
        assert "1,x" in csv_text

    def test_export_xlsx(self):
        content = export_xlsx([{"a": 1, "b": "x"}])
        assert content[:2] == b"PK"  # zip magic for xlsx
        assert len(content) > 100


# ---------------------------------------------------------------------------
# S3.7 Chat session
# ---------------------------------------------------------------------------


class TestChatSession:
    def test_needs_human_low_confidence(self):
        assert needs_human(None) is True
        assert needs_human(0.1) is True

    def test_needs_human_ok_confidence(self):
        assert needs_human(0.7) is False

    def test_new_session_id_unique(self):
        assert new_session_id() != new_session_id()

    @patch("app.core.chat_session._get_redis")
    def test_append_and_get_history(self, mock_redis):
        fake = MagicMock()
        store = []

        def rpush(key, item):
            store.append(item)
            return 1

        def lrange(key, start, end):
            return store[max(0, len(store) + start) :] if end < 0 else store[start : end + 1]

        fake.rpush.side_effect = rpush
        fake.lrange.side_effect = lrange
        fake.ltrim.return_value = True
        fake.expire.return_value = True
        mock_redis.return_value = fake

        append_message("s1", "user", "hello")
        append_message("s1", "assistant", "hi there")
        history = get_history("s1")
        assert len(history) == 2
        assert history[0] == {"role": "user", "content": "hello"}

    @patch("app.core.chat_session._get_redis")
    def test_history_failure_is_graceful(self, mock_redis):
        mock_redis.side_effect = RuntimeError("redis down")
        assert get_history("s1") == []
        append_message("s1", "user", "hello")  # must not raise


# ---------------------------------------------------------------------------
# S3.3 Adaptive ranking
# ---------------------------------------------------------------------------


class TestAdaptiveRanking:
    @pytest.mark.asyncio
    async def test_no_results(self):
        assert await rerank_for_user(AsyncMock(), "u1", []) == []

    @pytest.mark.asyncio
    async def test_no_boosts_returns_unchanged(self):
        db = AsyncMock()
        db.execute.return_value = MagicMock(all=MagicMock(return_value=[]))  # no interactions
        results = [{"document_id": "d1", "score": 0.5}]
        assert await rerank_for_user(db, "u1", results) == results

    @pytest.mark.asyncio
    async def test_boosts_interacted_docs(self):
        db = AsyncMock()
        rows = [("d1", 2.0)]  # document_id, weight
        db.execute.return_value = MagicMock(all=MagicMock(return_value=rows))
        results = [
            {"document_id": "d1", "score": 0.5},
            {"document_id": "d2", "score": 0.8},
        ]
        reranked = await rerank_for_user(db, "u1", results)
        d1 = next(r for r in reranked if r["document_id"] == "d1")
        assert d1["score"] > 0.5
        assert d1.get("personalized") is True

    @pytest.mark.asyncio
    async def test_log_interaction_never_raises(self):
        db = AsyncMock()
        db.commit.side_effect = RuntimeError("db down")
        assert await log_interaction(db, "u1", "d1", "save") is False
