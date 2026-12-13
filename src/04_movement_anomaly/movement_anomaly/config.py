"""Configuration and reproducible hyperparameters for movement anomaly detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AnomalyConfig:
    """All thresholds, model hyperparameters, and reproducibility settings."""

    # Reproducibility
    random_seed: int = 42

    # --- Layer 1: Physics & Telecom Rule Thresholds ---
    max_plausible_speed_kmh: float = 250.0
    min_teleport_dist_km: float = 3.0
    min_dt_sec_for_speed: float = 30.0

    # Simultaneous session overlap on distant base stations (SIM cloning / signaling glitch).
    min_overlap_sec: float = 60.0
    min_overlap_dist_km: float = 5.0

    # Ping-pong handover oscillation (A -> B -> A -> B within short window).
    ping_pong_window_sec: float = 600.0
    ping_pong_min_dist_km: float = 0.05
    ping_pong_max_dist_km: float = 15.0
    ping_pong_min_returns: int = 2

    # Regional geo-outlier radius from robust city median (km).
    geo_outlier_radius_km: float = 150.0

    # --- Layer 2: Personalized Statistical Deviation (Robust MAD Z-Score) ---
    min_user_transitions_for_profile: int = 10
    robust_z_threshold: float = 4.5
    home_dist_ratio_threshold: float = 4.5

    # --- Layer 3: Unsupervised ML Ensemble ---
    ml_contamination: float = 0.015
    n_estimators: int = 128
    max_samples: int = 256
    pca_variance_ratio: float = 0.85
    max_ml_fit_rows: int = 200_000

    # --- Hybrid Ensemble Threshold ---
    final_score_threshold: float = 0.75

    # --- Root-Cause Tower Aggregation ---
    tower_coord_precision: int = 4
    min_tower_events_for_alert: int = 20
    tower_anomaly_rate_alert: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_project_root(start: Path | None = None, marker: str = ".project_root") -> Path:
    """Locate repository root by walking upward for `.project_root` marker."""
    cwd = (start or Path.cwd()).resolve()
    for path in (cwd, *cwd.parents):
        if (path / marker).exists():
            return path
    here = Path(__file__).resolve()
    for path in here.parents:
        if (path / marker).exists():
            return path
    return cwd
