#!/usr/bin/env python3
"""CLI entrypoint for Subtask 04: User Movement Anomaly Detection & Root Cause.

Usage:
    # Fast self-contained demo (works without downloading XLSX files)
    uv run python src/04_movement_anomaly/run.py --demo

    # Full run on preprocessed parquet/processed.parquet (from src/00_basic_eda/eda.ipynb)
    uv run python src/04_movement_anomaly/run.py

    # Custom input file and output folder
    uv run python src/04_movement_anomaly/run.py --input parquet/processed.parquet --output output/04_movement_anomaly
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure local package `movement_anomaly` is importable regardless of working directory
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from movement_anomaly.config import AnomalyConfig  # noqa: E402
from movement_anomaly.pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MTS Hackathon — User Movement Anomaly Detection & Base Station Root Cause"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input dataset (.parquet, .csv, or .xlsx). Defaults to parquet/processed.parquet.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for artifacts and HTML report. Defaults to output/04_movement_anomaly.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run on a realistic synthetic Shanghai Telecom dataset (no external files required).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional user-stratified row cap for quick iteration on multi-million-row datasets.",
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip the synthetic anomaly injection ablation benchmark.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for full reproducibility (default: 42).",
    )
    parser.add_argument(
        "--max-speed-kmh",
        type=float,
        default=250.0,
        help="Physical speed threshold (km/h) for teleportation detection (default: 250.0).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = AnomalyConfig(
        random_seed=args.seed,
        max_plausible_speed_kmh=args.max_speed_kmh,
    )
    try:
        summary = run_pipeline(
            input_path=args.input,
            output_dir=args.output,
            cfg=cfg,
            demo=args.demo,
            max_rows=args.max_rows,
            run_benchmark=not args.skip_benchmark,
        )
    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        return 1

    print("\n=== MOVEMENT ANOMALY DETECTION SUMMARY ===")
    print(
        json.dumps(
            {
                "elapsed_sec": summary["elapsed_sec"],
                "ml_backend": summary["ml_backend"],
                "clean_geo_rows": summary["data_quality"]["clean_geo_rows"],
                "total_anomalies": summary["total_anomalies"],
                "anomaly_rate_pct": summary["anomaly_rate_pct"],
                "anomaly_counts_by_type": summary["anomaly_counts_by_type"],
                "degrading_towers_critical": summary["degrading_towers_critical"],
                "degrading_towers_warning": summary["degrading_towers_warning"],
                "html_report": summary["html_report"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
