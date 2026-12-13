"""Root-cause attribution and Base Station degradation aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AnomalyConfig

ROOT_CAUSE_MAP = {
    "geo_outlier": (
        "Ошибка реестра координат БС / роуминг",
        "Проверить координаты Cell ID в базе геоданных БС и валидировать шлюз роуминга",
    ),
    "spatial_overlap": (
        "Клонирование SIM / дублирование CDR / сбой биллинга",
        "Передать инцидент в антифрод (SIM-cloning) и проверить рассинхронизацию CDR-коллектора",
    ),
    "teleportation": (
        "Рассинхронизация времени БС / сбой handover / SIM-фрод",
        "Проверить NTP/PTP синхронизацию базовых станций перехода и трассу хэндовера",
    ),
    "ping_pong_handover": (
        "Деградация радиопокрытия / интерференция на границе сот",
        "Оптимизировать пороги гистерезиса handover (A3 offset / TTT) и проверить азимут/наклон антенн",
    ),
    "behavioral_deviation": (
        "Нетипичная мобильность абонента / смена устройства",
        "Мониторинг профиля абонента; при повторении — проверка на компрометацию устройства",
    ),
    "normal": ("Норма", "Действий не требуется"),
}


def attach_root_cause(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Attach root-cause hypothesis and recommended NOC action to each scored event."""
    out = scored_df.copy()
    out["root_cause_hypothesis"] = out["anomaly_type"].map(
        lambda t: ROOT_CAUSE_MAP.get(t, ROOT_CAUSE_MAP["normal"])[0]
    )
    out["recommended_action"] = out["anomaly_type"].map(
        lambda t: ROOT_CAUSE_MAP.get(t, ROOT_CAUSE_MAP["normal"])[1]
    )
    return out


def build_user_anomaly_summary(
    scored_df: pd.DataFrame, user_profiles: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate anomaly metrics per user and assign risk tiers."""
    user_anom = scored_df.groupby("user_id").agg(
        anomaly_count=("is_anomaly", "sum"),
        max_anomaly_score=("anomaly_score", "max"),
        mean_anomaly_score=("anomaly_score", "mean"),
        teleportation_cnt=("anomaly_type", lambda s: int((s == "teleportation").sum())),
        overlap_cnt=("anomaly_type", lambda s: int((s == "spatial_overlap").sum())),
        ping_pong_cnt=("anomaly_type", lambda s: int((s == "ping_pong_handover").sum())),
        geo_outlier_cnt=("anomaly_type", lambda s: int((s == "geo_outlier").sum())),
        behavioral_cnt=("anomaly_type", lambda s: int((s == "behavioral_deviation").sum())),
    ).reset_index()

    summary = user_profiles.merge(user_anom, on="user_id", how="left")
    summary["anomaly_rate_pct"] = (
        100.0 * summary["anomaly_count"] / summary["total_sessions"].clip(lower=1)
    ).round(2)

    # Dominant anomaly type per user
    type_cols = [
        "teleportation_cnt",
        "overlap_cnt",
        "ping_pong_cnt",
        "geo_outlier_cnt",
        "behavioral_cnt",
    ]
    type_names = [
        "teleportation",
        "spatial_overlap",
        "ping_pong_handover",
        "geo_outlier",
        "behavioral_deviation",
    ]
    mat = summary[type_cols].to_numpy()
    best_idx = np.argmax(mat, axis=1)
    has_any = mat.sum(axis=1) > 0
    summary["dominant_anomaly_type"] = np.where(
        has_any, [type_names[i] for i in best_idx], "none"
    )

    summary["risk_tier"] = np.select(
        [
            (summary["anomaly_count"] >= 5) | (summary["anomaly_rate_pct"] >= 10.0),
            (summary["anomaly_count"] >= 2) | (summary["anomaly_rate_pct"] >= 3.0),
            summary["anomaly_count"] >= 1,
        ],
        ["HIGH", "MEDIUM", "LOW"],
        default="NORMAL",
    )

    return summary.sort_values(
        by=["anomaly_count", "max_anomaly_score"], ascending=[False, False]
    ).reset_index(drop=True)


def build_tower_degradation_signals(
    scored_df: pd.DataFrame, cfg: AnomalyConfig
) -> pd.DataFrame:
    """Aggregate movement anomalies at Base Station level to surface degrading towers."""
    tower_agg = scored_df.groupby("tower_id").agg(
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
        total_events=("user_id", "size"),
        unique_users=("user_id", "nunique"),
        anomaly_events=("is_anomaly", "sum"),
        ping_pong_events=("anomaly_type", lambda s: int((s == "ping_pong_handover").sum())),
        teleport_events=("anomaly_type", lambda s: int((s == "teleportation").sum())),
        overlap_events=("anomaly_type", lambda s: int((s == "spatial_overlap").sum())),
        geo_outlier_events=("anomaly_type", lambda s: int((s == "geo_outlier").sum())),
        mean_anomaly_score=("anomaly_score", "mean"),
    ).reset_index()

    tower_agg["anomaly_rate"] = tower_agg["anomaly_events"] / tower_agg["total_events"].clip(lower=1)
    tower_agg["anomaly_rate_pct"] = (100.0 * tower_agg["anomaly_rate"]).round(2)

    # Identify dominant network degradation signal per tower
    sig_cols = ["ping_pong_events", "teleport_events", "overlap_events", "geo_outlier_events"]
    sig_labels = [
        "Деградация радиопокрытия (Ping-Pong Handover)",
        "Рассинхронизация времени / сбой Handover",
        "Дублирование CDR / аномалия биллинга",
        "Повреждённые координаты БС в реестре",
    ]
    mat = tower_agg[sig_cols].to_numpy()
    best_i = np.argmax(mat, axis=1)
    has_sig = mat.sum(axis=1) > 0
    tower_agg["primary_degradation_cause"] = np.where(
        has_sig, [sig_labels[i] for i in best_i], "Нет признаков деградации"
    )

    tower_agg["degradation_severity"] = np.select(
        [
            (tower_agg["total_events"] >= cfg.min_tower_events_for_alert)
            & (tower_agg["anomaly_rate"] >= cfg.tower_anomaly_rate_alert * 2.0),
            (tower_agg["total_events"] >= cfg.min_tower_events_for_alert)
            & (tower_agg["anomaly_rate"] >= cfg.tower_anomaly_rate_alert),
            tower_agg["geo_outlier_events"] > 0,
        ],
        ["CRITICAL", "WARNING", "WARNING"],
        default="NORMAL",
    )

    return tower_agg.sort_values(
        by=["anomaly_events", "anomaly_rate"], ascending=[False, False]
    ).reset_index(drop=True)
