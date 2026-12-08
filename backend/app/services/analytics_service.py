"""
Time-range analytics engine computing summary statistics and trend slopes over
persisted SQLite sensor observations. Strictly separates raw measurements from
derived metrics and never fabricates unvalidated disease risk scores.
"""

from __future__ import annotations

import statistics
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from backend.app.db.repositories import TelemetryRepository

WINDOW_DELTAS: Dict[str, timedelta] = {
    "5m": timedelta(minutes=5),
    "1h": timedelta(hours=1),
    "6h": timedelta(hours=6),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
}


def _linear_slope(values: List[float]) -> Optional[float]:
    n = len(values)
    if n < 3:
        return None
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return round(num / den, 4)


class AnalyticsService:
    def __init__(self, repo: TelemetryRepository | None = None) -> None:
        self.repo = repo or TelemetryRepository()

    def compute_window_analytics(
        self,
        window: str = "1h",
        limit: int = 500,
    ) -> Dict[str, Any]:
        delta = WINDOW_DELTAS.get(window, WINDOW_DELTAS["1h"])
        since_iso = (datetime.now(timezone.utc) - delta).isoformat()
        rows = self.repo.get_recent_observations(limit=limit, since_iso=since_iso)

        keys = (
            "filtered_hr_bpm",
            "filtered_spo2_pct",
            "filtered_skin_temp_c",
            "ambient_temp_c",
            "ambient_humidity_pct",
        )
        metrics: Dict[str, Dict[str, Optional[float]]] = {}
        valid_counts = 0

        for k in keys:
            vals = [float(r[k]) for r in rows if r.get(k) is not None]
            if vals:
                valid_counts += len(vals)
                metrics[k] = {
                    "count": float(len(vals)),
                    "min": round(min(vals), 2),
                    "max": round(max(vals), 2),
                    "mean": round(statistics.mean(vals), 2),
                    "stdev": round(statistics.stdev(vals), 2) if len(vals) >= 2 else 0.0,
                    "latest": round(vals[-1], 2),
                    "slope_per_sample": _linear_slope(vals),
                }
            else:
                metrics[k] = {
                    "count": 0.0,
                    "min": None,
                    "max": None,
                    "mean": None,
                    "stdev": None,
                    "latest": None,
                    "slope_per_sample": None,
                }

        total_slots = max(1, len(rows) * len(keys))
        completeness = round((valid_counts / total_slots) * 100.0, 1) if rows else 0.0

        notes: List[str] = []
        if not rows:
            notes.append(f"No observations recorded within the last {window}.")
        else:
            hr_stats = metrics["filtered_hr_bpm"]
            if hr_stats["slope_per_sample"] is not None and abs(hr_stats["slope_per_sample"]) > 0.5:
                trend_dir = "upward" if hr_stats["slope_per_sample"] > 0 else "downward"
                notes.append(f"Filtered heart rate shows a {trend_dir} sample slope ({hr_stats['slope_per_sample']:+.2f} BPM/sample).")

        return {
            "window": window if window in WINDOW_DELTAS else "1h",
            "sample_count": len(rows),
            "completeness_pct": completeness,
            "metrics": metrics,
            "notes": notes,
        }


analytics_service = AnalyticsService()
