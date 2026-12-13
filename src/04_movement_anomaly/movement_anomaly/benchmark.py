"""Synthetic Anomaly Injection Benchmark & Ablation Study (exact metrics without sklearn dependency)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AnomalyConfig
from .data_loader import clean_and_validate, generate_realistic_demo_dataset
from .detectors import HybridMovementAnomalyDetector
from .features import build_transition_features


def average_precision_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Area Under Precision-Recall Curve (Average Precision)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    precisions = tp / ranks
    return float(np.sum(precisions * y_sorted) / n_pos)


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistics (Mann-Whitney U with tie averaging)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = pd.Series(y_score).rank(method="average").to_numpy(dtype=np.float64)
    sum_pos_ranks = float(ranks[y_true == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def best_f1_metrics(y_true: np.ndarray, y_score: np.ndarray, fixed_threshold: float | None = None) -> dict[str, float]:
    """Compute Precision, Recall, F1 at fixed_threshold (or optimal F1 threshold)."""
    y_true = np.asarray(y_true, dtype=np.int8)
    y_score = np.asarray(y_score, dtype=np.float64)

    if fixed_threshold is not None:
        pred = (y_score >= fixed_threshold).astype(np.int8)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        return {"threshold": fixed_threshold, "precision": prec, "recall": rec, "f1": f1}

    best = {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    for thr in np.linspace(0.15, 0.95, 81):
        m = best_f1_metrics(y_true, y_score, fixed_threshold=float(thr))
        if m["f1"] > best["f1"]:
            best = m
    return best


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 100) -> float:
    order = np.argsort(-y_score, kind="mergesort")[: min(k, len(y_true))]
    return float(np.mean(y_true[order]))


def run_ablation_benchmark(
    cfg: AnomalyConfig | None = None,
    n_users: int = 120,
    n_days: int = 14,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all detector layers and full Hybrid Ensemble on controlled synthetic injection benchmark.

    Returns:
        (ablation_df, per_type_recall_df, scored_benchmark_df)
    """
    cfg = cfg or AnomalyConfig()
    df_raw, gt_raw = generate_realistic_demo_dataset(
        n_users=n_users, n_days=n_days, random_seed=cfg.random_seed
    )
    df_raw = df_raw.copy()
    df_raw["ground_truth_anomaly"] = gt_raw.values

    clean_df, _, _ = clean_and_validate(df_raw, source_label="synthetic_benchmark")
    feat_df, _ = build_transition_features(clean_df, cfg)

    detector = HybridMovementAnomalyDetector(cfg)
    scored = detector.fit_predict(feat_df)

    y_true = (scored["ground_truth_anomaly"] != "normal").astype(np.int8).to_numpy()

    candidates = [
        ("Layer 1: Physics & Telecom Rules", scored["rule_score"].to_numpy(), 0.90),
        ("Layer 2: Per-User Robust MAD Stats", scored["user_stat_score"].to_numpy(), None),
        ("Layer 3a: Isolation Forest", scored["iso_forest_score"].to_numpy(), None),
        ("Layer 3b: PCA + Mahalanobis", scored["pca_maha_score"].to_numpy(), None),
        ("Layer 3: ML Ensemble (IF + PCA)", scored["ml_score"].to_numpy(), None),
        ("Full Hybrid Ensemble (L1+L2+L3)", scored["anomaly_score"].to_numpy(), cfg.final_score_threshold),
    ]

    ablation_rows = []
    for name, scores, fixed_thr in candidates:
        pr_auc = average_precision_score_np(y_true, scores)
        roc_auc = roc_auc_score_np(y_true, scores)
        p_at_100 = precision_at_k(y_true, scores, k=100)
        f1_info = best_f1_metrics(y_true, scores, fixed_threshold=fixed_thr)
        ablation_rows.append(
            {
                "model": name,
                "pr_auc": round(pr_auc, 4),
                "roc_auc": round(roc_auc, 4),
                "f1": round(f1_info["f1"], 4),
                "precision": round(f1_info["precision"], 4),
                "recall": round(f1_info["recall"], 4),
                "precision_at_100": round(p_at_100, 4),
                "threshold": round(f1_info["threshold"], 3),
            }
        )
    ablation_df = pd.DataFrame(ablation_rows)

    # Per-anomaly-type Recall for Hybrid Ensemble vs Rules-only vs ML-only
    ml_thr = best_f1_metrics(y_true, scored["ml_score"].to_numpy())["threshold"]
    per_type_rows = []
    for atype in [
        "teleportation",
        "spatial_overlap",
        "ping_pong_handover",
        "geo_outlier",
        "behavioral_deviation",
    ]:
        mask = (scored["ground_truth_anomaly"] == atype).to_numpy()
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        per_type_rows.append(
            {
                "anomaly_type": atype,
                "injected_count": cnt,
                "recall_rules_only": round(float(scored.loc[mask, "rule_any_hard"].mean()), 4),
                "recall_ml_only": round(float((scored.loc[mask, "ml_score"] >= ml_thr).mean()), 4),
                "recall_hybrid": round(float(scored.loc[mask, "is_anomaly"].mean()), 4),
            }
        )
    per_type_df = pd.DataFrame(per_type_rows)

    return ablation_df, per_type_df, scored
