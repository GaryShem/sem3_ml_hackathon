"""Diagnostic visualizations and self-contained HTML demo report."""

from __future__ import annotations

import base64
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Clean visual palette (MTS Crimson + Deep Slate + Teal + Amber)
PALETTE = {
    "crimson": "#E30611",
    "slate": "#1F2937",
    "teal": "#0D9488",
    "amber": "#D97706",
    "indigo": "#4F46E5",
    "purple": "#7C3AED",
    "muted": "#9CA3AF",
    "bg": "#F9FAFB",
}

TYPE_COLORS = {
    "teleportation": PALETTE["crimson"],
    "spatial_overlap": PALETTE["purple"],
    "ping_pong_handover": PALETTE["amber"],
    "geo_outlier": PALETTE["indigo"],
    "behavioral_deviation": PALETTE["teal"],
    "normal": "#CBD5E1",
}

TYPE_LABELS_RU = {
    "teleportation": "Телепортация (скорость)",
    "spatial_overlap": "Одновременные сессии (SIM)",
    "ping_pong_handover": "Пинг-понг хэндовер (A↔B)",
    "geo_outlier": "Гео-выброс БС",
    "behavioral_deviation": "Поведенческое отклонение",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D1D5DB",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def plot_anomaly_breakdown(scored_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot 1: Anomaly type distribution & hybrid score separation."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: counts by anomaly type
    anom = scored_df[scored_df["is_anomaly"]]
    counts = anom["anomaly_type"].value_counts()
    if counts.empty:
        axes[0].text(0.5, 0.5, "Аномалии не обнаружены", ha="center", va="center")
    else:
        labels = [TYPE_LABELS_RU.get(k, k) for k in counts.index]
        colors = [TYPE_COLORS.get(k, PALETTE["slate"]) for k in counts.index]
        y_pos = np.arange(len(counts))
        bars = axes[0].barh(y_pos, counts.values, color=colors, edgecolor="none", height=0.6)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(labels)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Количество событий")
        axes[0].set_title("Распределение обнаруженных аномалий по типам")
        for bar, val in zip(bars, counts.values):
            axes[0].text(
                val + max(counts.values) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{int(val):,}",
                va="center",
                fontsize=9,
                fontweight="bold",
                color=PALETTE["slate"],
            )
        axes[0].set_xlim(0, max(counts.values) * 1.18)

    # Right: score histogram (log y-scale)
    normal_scores = scored_df.loc[~scored_df["is_anomaly"], "anomaly_score"].to_numpy()
    anom_scores = scored_df.loc[scored_df["is_anomaly"], "anomaly_score"].to_numpy()
    bins = np.linspace(0, 1, 41)
    axes[1].hist(normal_scores, bins=bins, color="#94A3B8", alpha=0.75, label="Норма")
    if len(anom_scores):
        axes[1].hist(anom_scores, bins=bins, color=PALETTE["crimson"], alpha=0.85, label="Аномалии")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Итоговый скор аномальности (Hybrid Ensemble)")
    axes[1].set_ylabel("Число переходов (лог. шкала)")
    axes[1].set_title("Распределение скора: норма vs аномалии")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spatial_tower_degradation(
    scored_df: pd.DataFrame, tower_df: pd.DataFrame, out_path: Path
) -> Path:
    """Plot 2: Regional map of Base Stations & degrading tower hotspots."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    # Filter to regional bounding box (exclude extreme geo-outliers so the city map stays readable)
    med_lat = float(tower_df["latitude"].median())
    med_lon = float(tower_df["longitude"].median())
    regional = tower_df[
        (tower_df["latitude"].sub(med_lat).abs() < 1.2)
        & (tower_df["longitude"].sub(med_lon).abs() < 1.2)
    ]

    normal_t = regional[regional["degradation_severity"] == "NORMAL"]
    warn_t = regional[regional["degradation_severity"] == "WARNING"]
    crit_t = regional[regional["degradation_severity"] == "CRITICAL"]

    ax.scatter(
        normal_t["longitude"],
        normal_t["latitude"],
        s=np.clip(np.sqrt(normal_t["total_events"]) * 4, 18, 120),
        c="#94A3B8",
        alpha=0.55,
        label=f"БС в норме ({len(normal_t)})",
    )
    if not warn_t.empty:
        ax.scatter(
            warn_t["longitude"],
            warn_t["latitude"],
            s=np.clip(np.sqrt(warn_t["total_events"]) * 6, 45, 220),
            c=PALETTE["amber"],
            edgecolors="#78350F",
            linewidths=0.9,
            alpha=0.9,
            label=f"БС WARNING ({len(warn_t)})",
        )
    if not crit_t.empty:
        ax.scatter(
            crit_t["longitude"],
            crit_t["latitude"],
            s=np.clip(np.sqrt(crit_t["total_events"]) * 8, 70, 280),
            c=PALETTE["crimson"],
            edgecolors="#7F1D1D",
            linewidths=1.2,
            alpha=0.95,
            label=f"БС CRITICAL ({len(crit_t)})",
        )

    # Overlay sample anomalous teleportation/overlap jump vectors inside region
    jumps = scored_df[
        scored_df["anomaly_type"].isin(["teleportation", "spatial_overlap"])
        & scored_df["prev_latitude"].notna()
        & (scored_df["latitude"].sub(med_lat).abs() < 1.2)
        & (scored_df["prev_latitude"].sub(med_lat).abs() < 1.2)
    ].head(25)
    for row in jumps.itertuples(index=False):
        ax.plot(
            [row.prev_longitude, row.longitude],
            [row.prev_latitude, row.latitude],
            color=PALETTE["crimson"],
            alpha=0.35,
            linewidth=1.0,
            linestyle="--",
        )

    ax.set_xlabel("Долгота (Longitude)")
    ax.set_ylabel("Широта (Latitude)")
    ax.set_title("Карта базовых станций: очаги деградации и аномальные скачки")
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_temporal_and_speed_profile(scored_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot 3: Distance vs Time-Gap kinematic frontier & hourly anomaly profile."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Distance vs Time Gap (kinematic plane)
    valid = scored_df[scored_df["has_prev"] & (scored_df["time_gap_sec"] >= 0) & (scored_df["dist_km"] > 0.05)]
    norm_sample = valid[~valid["is_anomaly"]]
    if len(norm_sample) > 5000:
        norm_sample = norm_sample.sample(5000, random_state=42)
    anom_sample = valid[valid["is_anomaly"]]

    axes[0].scatter(
        norm_sample["time_gap_sec"] / 60.0 + 0.1,
        norm_sample["dist_km"],
        s=8,
        c="#94A3B8",
        alpha=0.35,
        label="Нормальные переходы",
    )
    for atype in ["teleportation", "ping_pong_handover", "behavioral_deviation", "geo_outlier"]:
        sub = anom_sample[anom_sample["anomaly_type"] == atype]
        if not sub.empty:
            axes[0].scatter(
                sub["time_gap_sec"] / 60.0 + 0.1,
                sub["dist_km"],
                s=22,
                c=TYPE_COLORS[atype],
                alpha=0.85,
                label=TYPE_LABELS_RU[atype],
            )
    # 250 km/h physical frontier line
    t_min = np.logspace(-0.5, 3.2, 200)
    d_frontier = 250.0 * (t_min / 60.0)
    axes[0].plot(t_min, d_frontier, color=PALETTE["crimson"], linestyle="--", linewidth=1.4, label="Порог 250 км/ч")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Интервал между сессиями, мин (лог. шкала)")
    axes[0].set_ylabel("Дистанция перехода, км (лог. шкала)")
    axes[0].set_title("Кинематическая плоскость: дистанция vs время")
    axes[0].legend(fontsize=8, loc="lower right", frameon=True)

    # Right: Hourly anomaly rate (%)
    hourly = scored_df.groupby("hour").agg(
        total=("is_anomaly", "size"),
        anoms=("is_anomaly", "sum"),
    )
    hourly["rate_pct"] = 100.0 * hourly["anoms"] / hourly["total"].clip(lower=1)
    bar_colors = [
        PALETTE["indigo"] if h in {0, 1, 2, 3, 4, 5} else PALETTE["teal"]
        for h in hourly.index
    ]
    axes[1].bar(hourly.index, hourly["rate_pct"], color=bar_colors, alpha=0.85)
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].set_xlabel("Час суток (0–23)")
    axes[1].set_ylabel("Доля аномалий, %")
    axes[1].set_title("Суточный профиль доли аномалий (ночь выделена)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_benchmark(
    ablation_df: pd.DataFrame, per_type_df: pd.DataFrame, out_path: Path
) -> Path:
    """Plot 4: Ablation Study (PR-AUC & F1) + Per-Type Recall comparison."""
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: PR-AUC and F1 grouped bars
    y = np.arange(len(ablation_df))
    h = 0.35
    axes[0].barh(y - h / 2, ablation_df["pr_auc"], height=h, color=PALETTE["crimson"], label="PR-AUC")
    axes[0].barh(y + h / 2, ablation_df["f1"], height=h, color=PALETTE["slate"], label="F1-score")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(ablation_df["model"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("Значение метрики (0–1)")
    axes[0].set_title("Ablation Study: сравнение слоёв детектора")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)
    for i, (pr, f1) in enumerate(zip(ablation_df["pr_auc"], ablation_df["f1"])):
        axes[0].text(pr + 0.015, i - h / 2, f"{pr:.3f}", va="center", fontsize=8, fontweight="bold")
        axes[0].text(f1 + 0.015, i + h / 2, f"{f1:.3f}", va="center", fontsize=8)

    # Right: Per-type recall comparison (Rules vs ML vs Hybrid)
    if not per_type_df.empty:
        x = np.arange(len(per_type_df))
        w = 0.25
        axes[1].bar(x - w, per_type_df["recall_rules_only"], width=w, color="#94A3B8", label="Только правила (L1)")
        axes[1].bar(x, per_type_df["recall_ml_only"], width=w, color=PALETTE["teal"], label="Только ML (L3)")
        axes[1].bar(x + w, per_type_df["recall_hybrid"], width=w, color=PALETTE["crimson"], label="Гибрид (L1+L2+L3)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(
            [TYPE_LABELS_RU.get(t, t).split(" (")[0] for t in per_type_df["anomaly_type"]],
            rotation=18,
            ha="right",
            fontsize=8.5,
        )
        axes[1].set_ylim(0, 1.12)
        axes[1].set_ylabel("Recall")
        axes[1].set_title("Полнота (Recall) по типам аномалий")
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _img_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_html_demo_report(
    output_path: Path,
    quality_report: dict[str, object],
    scored_df: pd.DataFrame,
    user_summary: pd.DataFrame,
    tower_signals: pd.DataFrame,
    chart_paths: list[Path],
    ablation_df: pd.DataFrame | None = None,
) -> Path:
    """Generate a self-contained HTML presentation/demo report with embedded charts."""
    total_events = len(scored_df)
    total_anoms = int(scored_df["is_anomaly"].sum())
    anom_pct = 100.0 * total_anoms / max(total_events, 1)
    high_risk_users = int((user_summary["risk_tier"] == "HIGH").sum())
    degrading_towers = int(tower_signals["degradation_severity"].isin(["CRITICAL", "WARNING"]).sum())

    top_towers_html = tower_signals.head(8)[
        [
            "tower_id",
            "total_events",
            "anomaly_events",
            "anomaly_rate_pct",
            "degradation_severity",
            "primary_degradation_cause",
        ]
    ].to_html(index=False, classes="data-table")

    top_anoms_html = (
        scored_df[scored_df["is_anomaly"]]
        .sort_values("anomaly_score", ascending=False)
        .head(10)[
            [
                "user_id",
                "start_time",
                "anomaly_type",
                "anomaly_score",
                "explanation",
                "root_cause_hypothesis",
            ]
        ]
        .to_html(index=False, classes="data-table")
    )

    ablation_html = ""
    if ablation_df is not None and not ablation_df.empty:
        ablation_html = f"""
        <section class="card">
          <h2>Валидация и Ablation Study (Synthetic Anomaly Injection Benchmark)</h2>
          {ablation_df.to_html(index=False, classes="data-table")}
        </section>
        """

    charts_html = "\n".join(
        f'<div class="chart-box"><img src="data:image/png;base64,{_img_to_b64(p)}" alt="{p.stem}" /></div>'
        for p in chart_paths
        if p.exists()
    )

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <title>МТС Хакатон — Детекция аномалий в передвижениях пользователей</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #F3F4F6; color: #111827; margin: 0; padding: 24px; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    header {{ background: linear-gradient(135deg, #111827 0%, #991B1B 100%); color: white; padding: 28px 32px; border-radius: 14px; margin-bottom: 22px; }}
    header h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
    header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 22px; }}
    .kpi {{ background: white; padding: 18px 20px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); border-left: 4px solid #E30611; }}
    .kpi-val {{ font-size: 26px; font-weight: 700; color: #111827; }}
    .kpi-label {{ font-size: 12px; color: #6B7280; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.4px; }}
    .card {{ background: white; padding: 22px 24px; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 20px; }}
    h2 {{ margin: 0 0 14px 0; font-size: 17px; color: #1F2937; }}
    .chart-box {{ margin-bottom: 18px; text-align: center; }}
    .chart-box img {{ max-width: 100%; border-radius: 8px; border: 1px solid #E5E7EB; }}
    .data-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    .data-table th {{ background: #F9FAFB; text-align: left; padding: 9px 10px; border-bottom: 2px solid #E5E7EB; color: #374151; }}
    .data-table td {{ padding: 8px 10px; border-bottom: 1px solid #F3F4F6; vertical-align: top; }}
    .data-table tr:hover {{ background: #FEF2F2; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>ML Engineer — Predictive Network Degradation &amp; Root Cause</h1>
      <p>Модуль 04: Гибридная детекция аномалий в передвижениях абонентов и выявление деградирующих базовых станций</p>
    </header>

    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-val">{total_events:,}</div><div class="kpi-label">Обработано гео-сессий</div></div>
      <div class="kpi"><div class="kpi-val">{total_anoms:,} ({anom_pct:.2f}%)</div><div class="kpi-label">Выявлено аномалий</div></div>
      <div class="kpi"><div class="kpi-val">{high_risk_users:,}</div><div class="kpi-label">Абонентов HIGH-риска</div></div>
      <div class="kpi"><div class="kpi-val">{degrading_towers:,}</div><div class="kpi-label">Проблемных БС (ALERT)</div></div>
    </div>

    <section class="card">
      <h2>Диагностические графики</h2>
      {charts_html}
    </section>

    {ablation_html}

    <section class="card">
      <h2>Топ-8 базовых станций с признаками деградации (Root Cause)</h2>
      {top_towers_html}
    </section>

    <section class="card">
      <h2>Топ-10 наиболее критичных аномалий передвижений</h2>
      {top_anoms_html}
    </section>
  </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
