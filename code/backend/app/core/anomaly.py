"""Anomaly detection.

IQR and Z-score outlier detection over numeric values extracted from documents,
plus cross-document conflict highlighting (same metric, divergent values).
Standard-library statistics are used; a learned model is not needed at the
current volume of numeric values.
"""

from __future__ import annotations

import logging
import statistics

logger = logging.getLogger(__name__)


def iqr_outliers(values: list[float]) -> list[float]:
    """Flag values outside 1.5*IQR of the middle 50%."""
    if len(values) < 4:
        return []
    q1 = statistics.quantiles(sorted(values), n=4)[0]
    q3 = statistics.quantiles(sorted(values), n=4)[2]
    iqr = q3 - q1
    if iqr == 0:
        return []
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return [v for v in values if v < lo or v > hi]


def zscore_outliers(values: list[float], threshold: float = 2.0) -> list[float]:
    """Flag values with |z| > threshold (population std)."""
    if len(values) < 3:
        return []
    mean = statistics.mean(values)
    stdev = statistics.stdev(values)
    if stdev == 0:
        return []
    return [v for v in values if abs((v - mean) / stdev) > threshold]


def detect_anomalies(values: list[float]) -> dict:
    """Combined IQR + Z-score outlier detection over a numeric series."""
    clean = [float(v) for v in values if v is not None]
    if len(clean) < 3:
        return {"count": len(clean), "outliers": [], "method": "insufficient_data"}
    iqr = iqr_outliers(clean)
    z = zscore_outliers(clean)
    # Union of both methods, deduped
    outliers = sorted(set(iqr) | set(z))
    return {
        "count": len(clean),
        "mean": round(statistics.mean(clean), 3) if clean else None,
        "stdev": round(statistics.stdev(clean), 3) if len(clean) > 1 else None,
        "outliers": outliers,
        "iqr_outliers": sorted(set(iqr)),
        "zscore_outliers": sorted(set(z)),
        "method": "iqr+zscore",
    }


def detect_conflicts(documents: list[dict]) -> list[dict]:
    """Flag conflicting numeric claims across documents.

    Args:
        documents: [{"document_id", "metrics": {"revenue": 100, "market_share": 12.5}}]

    Returns:
        [{"metric", "values": [{"document_id", "value"}], "conflict": bool,
          "spread_pct": relative gap between min and max}]
    """
    if not documents:
        return []
    # Collect metric -> [(doc_id, value)]
    series: dict[str, list[dict]] = {}
    for doc in documents:
        doc_id = doc.get("document_id", "?")
        for metric, value in (doc.get("metrics") or {}).items():
            if value is None:
                continue
            series.setdefault(metric, []).append({"document_id": doc_id, "value": float(value)})

    conflicts = []
    for metric, entries in series.items():
        if len(entries) < 2:
            continue
        values = [e["value"] for e in entries]
        mn, mx = min(values), max(values)
        base = max(abs(mx), abs(mn), 1e-9)
        spread = round(abs(mx - mn) / base, 3)
        conflicts.append(
            {
                "metric": metric,
                "values": entries,
                "spread_pct": spread,
                "conflict": spread > 0.25,  # >25% divergence = conflicting claim
            }
        )
    return conflicts
