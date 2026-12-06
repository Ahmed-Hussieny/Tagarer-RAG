"""Semantic cache: answers only replay for identical request params."""

from __future__ import annotations

import json
from unittest.mock import patch

from app.core import semantic_cache as sc
from app.core.config import settings
from tests.test_semantic_cache import _fake_redis


def _entry(emb, params):
    return {
        "query": "q",
        "embedding": emb,
        "params": params,
        "response": {"answer": "from-en"},
        "ts": 1000.0,
    }


@patch.object(sc, "_get_redis")
class TestParamScoping:
    def test_param_mismatch_is_miss(self, mock_redis):
        emb = [1.0, 0.0]
        fake, _ = _fake_redis({sc._key(emb, {"lang": "en"}): _entry(emb, {"lang": "en"})})
        mock_redis.return_value = fake
        assert sc.get_cached(emb, {"lang": "ar"}) is None
        assert sc.get_cached(emb) is None

    def test_param_match_hits(self, mock_redis):
        emb = [1.0, 0.0]
        fake, _ = _fake_redis({sc._key(emb, {"lang": "en"}): _entry(emb, {"lang": "en"})})
        mock_redis.return_value = fake
        assert sc.get_cached(emb, {"lang": "en"}) == {"answer": "from-en"}

    def test_set_stores_params_and_keys_separately(self, mock_redis):
        emb = [1.0, 0.0]
        fake, store = _fake_redis()
        mock_redis.return_value = fake
        sc.set_cached(emb, "q", {"answer": "en"}, params={"lang": "en"})
        sc.set_cached(emb, "q", {"answer": "ar"}, params={"lang": "ar"})
        assert len(store) == 2
        assert sc.get_cached(emb, {"lang": "ar"}) == {"answer": "ar"}
        assert sc.get_cached(emb, {"lang": "en"}) == {"answer": "en"}
        stored = json.loads(store[sc._key(emb, {"lang": "en"})])
        assert stored["params"] == {"lang": "en"}

    def test_threshold_is_strict(self, mock_redis):
        assert settings.SEMANTIC_CACHE_THRESHOLD >= 0.97
        assert sc.CACHE_VERSION == "v3"
