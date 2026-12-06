"""Tests for the semantic cache (S2.1) — no live Redis required."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from app.core import semantic_cache as sc

# ---------------------------------------------------------------------------
# _cosine
# ---------------------------------------------------------------------------


class TestCosine:
    def test_identical_vectors(self):
        v = [0.1, 0.2, 0.3, 0.4]
        assert sc._cosine(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        assert sc._cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_zero_vector(self):
        assert sc._cosine([0.0, 0.0], [1.0, 1.0]) == 0.0

    def test_parallel_scale_invariant(self):
        assert sc._cosine([1.0, 2.0], [2.0, 4.0]) == pytest.approx(1.0)

    def test_opposite_vectors(self):
        assert sc._cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# _key
# ---------------------------------------------------------------------------


class TestKey:
    def test_deterministic(self):
        emb = [0.5] * 10
        assert sc._key(emb) == sc._key(emb)

    def test_different_embeddings_differ(self):
        assert sc._key([0.5] * 10) != sc._key([0.6] * 10)

    def test_prefix(self):
        assert sc._key([0.5] * 10).startswith("tagarer:qcache:")


# ---------------------------------------------------------------------------
# get_cached / set_cached — mocked Redis
# ---------------------------------------------------------------------------


def _fake_redis(entries=None):
    """A minimal dict-backed fake Redis with the API the cache uses."""
    store = {}

    class FakeRedis:
        def ping(self):
            return True

        def keys(self, pattern):
            return [k for k in store if k.startswith("tagarer:qcache:")]

        def get(self, key):
            return store.get(key)

        def set(self, key, value, ex=None):
            store[key] = value

        def expire(self, key, ttl):
            return True

        def delete(self, key):
            store.pop(key, None)

    if entries:
        for key, entry in entries.items():
            store[key] = json.dumps(entry)
    return FakeRedis(), store


@patch.object(sc, "_get_redis")
class TestCacheHitMiss:
    def test_miss_on_empty(self, mock_redis):
        fake, _ = _fake_redis()
        mock_redis.return_value = fake
        assert sc.get_cached([0.1] * 5) is None

    def test_hit_above_threshold(self, mock_redis):
        emb = [1.0, 0.0]
        fake, _ = _fake_redis(
            {
                sc._key(emb): {
                    "query": "what is ai",
                    "embedding": emb,
                    "response": {"answer": "cached answer"},
                    "ts": 1000.0,
                }
            }
        )
        mock_redis.return_value = fake
        result = sc.get_cached(emb)
        assert result == {"answer": "cached answer"}

    def test_paraphrase_hits(self, mock_redis):
        # Same direction but scaled → cosine 1.0, still a semantic hit
        cached = [1.0, 0.0]
        incoming = [2.0, 0.0]
        fake, _ = _fake_redis(
            {
                sc._key(cached): {
                    "query": "what is ai",
                    "embedding": cached,
                    "response": {"answer": "cached answer"},
                    "ts": 1000.0,
                }
            }
        )
        mock_redis.return_value = fake
        assert sc.get_cached(incoming) == {"answer": "cached answer"}

    def test_other_numbers_never_hit(self, mock_redis):
        """Live-run regression: 'Q1 2026' replayed the cached answer for 'Q3 2026'
        (embeddings nearly identical), so the query's digit tokens must match exactly."""
        emb = [1.0, 0.0]
        params_a = {"numbers": ["2026", "1"]}
        fake, _ = _fake_redis(
            {
                sc._key(emb, params_a): {
                    "query": "q",
                    "embedding": emb,
                    "params": params_a,
                    "response": {"answer": "A"},
                    "ts": 1000.0,
                }
            }
        )
        mock_redis.return_value = fake
        assert sc.get_cached(emb, {"numbers": ["2026", "3"]}) is None
        assert sc.get_cached(emb, params_a) == {"answer": "A"}

    def test_miss_below_threshold(self, mock_redis):
        cached = [1.0, 0.0]
        incoming = [0.0, 1.0]  # orthogonal → cosine 0
        fake, _ = _fake_redis(
            {
                sc._key(cached): {
                    "query": "what is ai",
                    "embedding": cached,
                    "response": {"answer": "cached answer"},
                    "ts": 1000.0,
                }
            }
        )
        mock_redis.return_value = fake
        assert sc.get_cached(incoming) is None

    def test_set_then_get_roundtrip(self, mock_redis):
        fake, _ = _fake_redis()
        mock_redis.return_value = fake
        emb = [0.25, 0.75, 0.5]
        sc.set_cached(emb, "my query", {"answer": "my answer"})
        result = sc.get_cached(emb)
        assert result == {"answer": "my answer"}

    def test_prune_keeps_max_entries(self, mock_redis):
        fake, _ = _fake_redis()
        mock_redis.return_value = fake
        old_max = sc.CACHE_MAX_ENTRIES
        sc.CACHE_MAX_ENTRIES = 3
        try:
            for i in range(6):
                sc.set_cached([float(i)], f"q{i}", {"answer": str(i)})
            remaining = fake.keys("tagarer:qcache:*")
            assert len(remaining) <= 3
        finally:
            sc.CACHE_MAX_ENTRIES = old_max

    def test_redis_failure_is_graceful(self, mock_redis):
        def boom():
            raise ConnectionError("redis down")

        mock_redis.side_effect = boom
        assert sc.get_cached([0.1] * 5) is None  # must not raise

    def test_set_redis_failure_is_graceful(self, mock_redis):
        def boom():
            raise ConnectionError("redis down")

        mock_redis.side_effect = boom
        sc.set_cached([0.1] * 5, "q", {"answer": "a"})  # must not raise
