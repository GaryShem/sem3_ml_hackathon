"""End-to-end reproducible pipeline for Movement Anomaly Detection & Root Cause."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .benchmark import run_ablation_benchmark
from .config import AnomalyConfig, find_project_root
from .data_loader import clean_and_validate, generate_realistic_demo_dataset, load_dataset
from .detectors import HybridMovementAnomalyDetector
from .features import build_transition_features
from .root_cause import (
    attach_root_cause,
    build_tower_degradation_signals,
    build_user_anomaly_summary,
)
from .visualize import (
    build_html_demo_report,
    plot_ablation_benchmark,
    plot_anomaly_breakdown,
    plot_spatial_tower_degradation,
    plot_temporal_and_speed_profile,
)

logger = logging.getLogger(__name__)


def run_pipeline(
    input_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    cfg: AnomalyConfig | None = None,
    demo: bool = False,
    max_rows: int | None = None,
    run_benchmark: bool = True,
) -> dict[str, Any]:
    """Execute the full movement anomaly detection pipeline and materialize artifacts."""
    t0 = time.perf_counter()
    cfg = cfg or AnomalyConfig()

    if output_dir is None:
        out_dir = find_project_root() / "output" / "04_movement_anomaly"
    else:
        out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate
    if demo:
        logger.info("Running in --demo mode (realistic Shanghai Telecom synthetic dataset)...")
        df_raw, gt = generate_realistic_demo_dataset(random_seed=cfg.random_seed)
        df_raw["ground_truth_anomaly"] = gt.values
        source_label = "demo_synthetic_shanghai_telecom"
    else:
        df_raw, source_label = load_dataset(
            input_path=input_path, max_rows=max_rows, random_seed=cfg.random_seed
        )

    clean_df, missing_coords_df, quality_report = clean_and_validate(df_raw, source_label=source_label)
    if clean_df.empty:
        raise RuntimeError("No valid geolocation rows remain after cleaning.")

    # 2. Spatio-temporal feature engineering & user profiles
    logger.info("Building spatio-temporal features for %d events...", len(clean_df))
    feat_df, user_profiles = build_transition_features(clean_df, cfg)

    # 3. Three-layer Hybrid Anomaly Detection
    detector = HybridMovementAnomalyDetector(cfg)
    logger.info("Running HybridMovementAnomalyDetector (backend=%s)...", detector.backend_name)
    scored_df = detector.fit_predict(feat_df)

    # 4. Root-Cause attribution & Base Station degradation signals
    scored_df = attach_root_cause(scored_df)
    user_summary = build_user_anomaly_summary(scored_df, user_profiles)
    tower_signals = build_tower_degradation_signals(scored_df, cfg)

    # 5. Save structured artifacts
    anom_cols = [
        "user_id",
        "start_time",
        "end_time",
        "latitude",
        "longitude",
        "prev_latitude",
        "prev_longitude",
        "tower_id",
        "dist_km",
        "time_gap_sec",
        "overlap_sec",
        "implied_speed_kmh",
        "ping_pong_streak",
        "user_dist_zscore",
        "home_dist_ratio",
        "rule_score",
        "user_stat_score",
        "ml_score",
        "anomaly_score",
        "anomaly_type",
        "explanation",
        "root_cause_hypothesis",
        "recommended_action",
    ]
    anomalous_events = (
        scored_df.loc[scored_df["is_anomaly"], [c for c in anom_cols if c in scored_df.columns]]
        .sort_values("anomaly_score", ascending=False)
        .reset_index(drop=True)
    )

    anomalous_events.to_parquet(out_dir / "anomalous_events.parquet", index=False)
    anomalous_events.head(5000).to_csv(out_dir / "anomalous_events_top5000.csv", index=False)
    user_summary.to_csv(out_dir / "user_anomaly_summary.csv", index=False)
    tower_signals.to_csv(out_dir / "tower_degradation_signals.csv", index=False)

    # 6. Controlled benchmark & ablation study
    ablation_df: pd.DataFrame | None = None
    per_type_df: pd.DataFrame | None = None
    if run_benchmark:
        logger.info("Running Synthetic Anomaly Injection Benchmark & Ablation Study...")
        ablation_df, per_type_df, _ = run_ablation_benchmark(cfg=cfg)
        ablation_df.to_csv(out_dir / "benchmark_ablation.csv", index=False)
        per_type_df.to_csv(out_dir / "benchmark_per_type_recall.csv", index=False)

    # 7. Diagnostic plots & standalone HTML demo report
    chart_paths = [
        plot_anomaly_breakdown(scored_df, charts_dir / "01_anomaly_breakdown.png"),
        plot_spatial_tower_degradation(scored_df, tower_signals, charts_dir / "02_spatial_tower_degradation.png"),
        plot_temporal_and_speed_profile(scored_df, charts_dir / "03_temporal_and_speed_profile.png"),
    ]
    if ablation_df is not None and per_type_df is not None:
        chart_paths.append(
            plot_ablation_benchmark(ablation_df, per_type_df, charts_dir / "04_ablation_benchmark.png")
        )

    report_path = build_html_demo_report(
        output_path=out_dir / "demo_report.html",
        quality_report=quality_report.to_dict(),
        scored_df=scored_df,
        user_summary=user_summary,
        tower_signals=tower_signals,
        chart_paths=chart_paths,
        ablation_df=ablation_df,
    )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    anomaly_counts = scored_df.loc[scored_df["is_anomaly"], "anomaly_type"].value_counts().to_dict()

    summary = {
        "status": "success",
        "elapsed_sec": elapsed_sec,
        "ml_backend": detector.backend_name,
        "config": cfg.to_dict(),
        "data_quality": quality_report.to_dict(),
        "total_anomalies": int(len(anomalous_events)),
        "anomaly_rate_pct": round(100.0 * len(anomalous_events) / max(len(scored_df), 1), 3),
        "anomaly_counts_by_type": {str(k): int(v) for k, v in anomaly_counts.items()},
        "high_risk_users": int((user_summary["risk_tier"] == "HIGH").sum()),
        "degrading_towers_critical": int((tower_signals["degradation_severity"] == "CRITICAL").sum()),
        "degrading_towers_warning": int((tower_signals["degradation_severity"] == "WARNING").sum()),
        "output_dir": str(out_dir.resolve()),
        "html_report": str(report_path.resolve()),
        "ablation_metrics": ablation_df.to_dict(orient="records") if ablation_df is not None else [],
        "per_type_recall": per_type_df.to_dict(orient="records") if per_type_df is not None else [],
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Pipeline completed in %.2fs. Output saved to %s", elapsed_sec, out_dir)
    return summary
