"""Unit and integration tests for src/04_movement_anomaly."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# Make src/04_movement_anomaly importable
REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = REPO_ROOT / "src" / "04_movement_anomaly"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from movement_anomaly.config import AnomalyConfig  # noqa: E402
from movement_anomaly.data_loader import clean_and_validate  # noqa: E402
from movement_anomaly.detectors import HybridMovementAnomalyDetector  # noqa: E402
from movement_anomaly.features import build_transition_features, haversine_km  # noqa: E402
from movement_anomaly.pipeline import run_pipeline  # noqa: E402


def test_haversine_known_distance() -> None:
    # Shanghai People's Square (31.2304, 121.4737) -> Pudong Airport (31.1443, 121.8083) ~ 33.3 km
    d = haversine_km(
        np.array([31.2304]),
        np.array([121.4737]),
        np.array([31.1443]),
        np.array([121.8083]),
    )[0]
    assert 32.0 <= d <= 35.0, f"Unexpected Haversine distance: {d}"


def test_teleportation_overlap_and_ping_pong_detection() -> None:
    cfg = AnomalyConfig(random_seed=42)
    rows = [
        # Normal baseline sessions for user 1
        {"user_id": 1, "start time": "2014-06-01 08:00:00", "end time": "2014-06-01 08:20:00", "latitude": 31.2300, "longitude": 121.4700},
        {"user_id": 1, "start time": "2014-06-01 09:00:00", "end time": "2014-06-01 09:30:00", "latitude": 31.2350, "longitude": 121.4750},
        # Teleportation: ~34 km in 2 minutes (~1020 km/h)
        {"user_id": 1, "start time": "2014-06-01 09:32:00", "end time": "2014-06-01 09:40:00", "latitude": 31.1443, "longitude": 121.8083},
        # Spatial overlap (SIM cloning): overlaps by 5 min at ~34 km distance
        {"user_id": 1, "start time": "2014-06-01 09:35:00", "end time": "2014-06-01 09:45:00", "latitude": 31.2300, "longitude": 121.4700},
        # Ping-pong handover: A -> B -> A -> B -> A within 4 minutes
        {"user_id": 1, "start time": "2014-06-01 11:00:00", "end time": "2014-06-01 11:00:30", "latitude": 31.2300, "longitude": 121.4700},
        {"user_id": 1, "start time": "2014-06-01 11:00:45", "end time": "2014-06-01 11:01:15", "latitude": 31.2380, "longitude": 121.4780},
        {"user_id": 1, "start time": "2014-06-01 11:01:30", "end time": "2014-06-01 11:02:00", "latitude": 31.2300, "longitude": 121.4700},
        {"user_id": 1, "start time": "2014-06-01 11:02:15", "end time": "2014-06-01 11:02:45", "latitude": 31.2380, "longitude": 121.4780},
        {"user_id": 1, "start time": "2014-06-01 11:03:00", "end time": "2014-06-01 11:03:30", "latitude": 31.2300, "longitude": 121.4700},
        # Geo-outlier (Beijing ~1060 km away)
        {"user_id": 1, "start time": "2014-06-01 14:00:00", "end time": "2014-06-01 14:10:00", "latitude": 39.9042, "longitude": 116.4074},
    ]
    df_clean, _, _ = clean_and_validate(pd.DataFrame(rows))
    feat_df, _ = build_transition_features(df_clean, cfg)
    scored = HybridMovementAnomalyDetector(cfg).fit_predict(feat_df)

    detected_types = set(scored.loc[scored["is_anomaly"], "anomaly_type"])
    assert "teleportation" in detected_types
    assert "spatial_overlap" in detected_types
    assert "ping_pong_handover" in detected_types
    assert "geo_outlier" in detected_types


def test_determinism_and_end_to_end_demo() -> None:
    cfg = AnomalyConfig(random_seed=42)
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        s1 = run_pipeline(output_dir=d1, cfg=cfg, demo=True, run_benchmark=True)
        s2 = run_pipeline(output_dir=d2, cfg=cfg, demo=True, run_benchmark=False)
        assert s1["total_anomalies"] == s2["total_anomalies"]
        assert s1["anomaly_counts_by_type"] == s2["anomaly_counts_by_type"]
        assert (Path(d1) / "demo_report.html").exists()
        assert (Path(d1) / "anomalous_events.parquet").exists()
        assert (Path(d1) / "tower_degradation_signals.csv").exists()
        assert (Path(d1) / "benchmark_ablation.csv").exists()


if __name__ == "__main__":
    test_haversine_known_distance()
    test_teleportation_overlap_and_ping_pong_detection()
    test_determinism_and_end_to_end_demo()
    print("ALL TESTS PASSED!")
