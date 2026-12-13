"""Vectorized spatio-temporal feature engineering for cellular movement trajectories."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AnomalyConfig

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon * 0.5) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def build_transition_features(
    df: pd.DataFrame, cfg: AnomalyConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute vectorized movement transition features and per-user mobility profiles."""
    if df.empty:
        raise ValueError("Cannot build features from an empty DataFrame.")

    feat = df.copy()
    feat["tower_id"] = (
        feat["latitude"].round(cfg.tower_coord_precision).astype(str)
        + "_"
        + feat["longitude"].round(cfg.tower_coord_precision).astype(str)
    )

    # --- 1. Session-level temporal features ---
    feat["session_duration_sec"] = (
        (feat["end_time"] - feat["start_time"]).dt.total_seconds().astype(np.float32)
    )
    feat["hour"] = feat["start_time"].dt.hour.astype(np.int8)
    feat["dayofweek"] = feat["start_time"].dt.dayofweek.astype(np.int8)
    feat["is_night"] = feat["hour"].isin([0, 1, 2, 3, 4, 5]).astype(np.int8)
    feat["is_weekend"] = (feat["dayofweek"] >= 5).astype(np.int8)

    # --- 2. Regional geo-center & distance from center ---
    center_lat = float(feat["latitude"].median())
    center_lon = float(feat["longitude"].median())
    feat["dist_from_city_center_km"] = haversine_km(
        feat["latitude"].to_numpy(dtype=np.float64),
        feat["longitude"].to_numpy(dtype=np.float64),
        np.full(len(feat), center_lat, dtype=np.float64),
        np.full(len(feat), center_lon, dtype=np.float64),
    ).astype(np.float32)

    # --- 3. Consecutive transition features per user (fully vectorized) ---
    uid = feat["user_id"].to_numpy()
    same_user = np.zeros(len(feat), dtype=bool)
    same_user[1:] = uid[1:] == uid[:-1]

    lat = feat["latitude"].to_numpy(dtype=np.float64)
    lon = feat["longitude"].to_numpy(dtype=np.float64)
    start_ns = feat["start_time"].astype("int64").to_numpy()
    end_ns = feat["end_time"].astype("int64").to_numpy()

    prev_lat = np.empty_like(lat)
    prev_lon = np.empty_like(lon)
    prev_lat[0], prev_lon[0] = np.nan, np.nan
    prev_lat[1:], prev_lon[1:] = lat[:-1], lon[:-1]

    dist_km = np.zeros(len(feat), dtype=np.float64)
    dist_km[same_user] = haversine_km(
        prev_lat[same_user], prev_lon[same_user], lat[same_user], lon[same_user]
    )
    feat["has_prev"] = same_user
    feat["prev_latitude"] = np.where(same_user, prev_lat, np.nan).astype(np.float32)
    feat["prev_longitude"] = np.where(same_user, prev_lon, np.nan).astype(np.float32)
    feat["dist_km"] = dist_km.astype(np.float32)

    time_gap_sec = np.full(len(feat), np.nan, dtype=np.float64)
    start_diff_sec = np.full(len(feat), np.nan, dtype=np.float64)
    time_gap_sec[1:] = (start_ns[1:] - end_ns[:-1]) / 1e9
    start_diff_sec[1:] = (start_ns[1:] - start_ns[:-1]) / 1e9
    time_gap_sec[~same_user] = np.nan
    start_diff_sec[~same_user] = np.nan

    overlap_sec = np.where(same_user & (time_gap_sec < 0), -time_gap_sec, 0.0)
    feat["time_gap_sec"] = time_gap_sec.astype(np.float32)
    feat["start_diff_sec"] = start_diff_sec.astype(np.float32)
    feat["overlap_sec"] = overlap_sec.astype(np.float32)

    eff_dt = np.maximum(
        np.where(np.isnan(time_gap_sec), np.inf, time_gap_sec),
        cfg.min_dt_sec_for_speed,
    )
    implied_speed = np.where(
        same_user & (time_gap_sec >= 0.0),
        dist_km / (eff_dt / 3600.0),
        0.0,
    )
    feat["implied_speed_kmh"] = implied_speed.astype(np.float32)

    # --- 4. Ping-Pong Handover oscillation features (A -> B -> A within window) ---
    towers = feat["tower_id"].to_numpy()
    same_user_2 = np.zeros(len(feat), dtype=bool)
    same_user_2[2:] = (uid[2:] == uid[:-2]) & (uid[2:] == uid[1:-1])

    dt_2step = np.full(len(feat), np.inf, dtype=np.float64)
    dt_2step[2:] = (start_ns[2:] - start_ns[:-2]) / 1e9

    is_aba = np.zeros(len(feat), dtype=bool)
    is_aba[2:] = (
        same_user_2[2:]
        & (towers[2:] == towers[:-2])
        & (towers[2:] != towers[1:-1])
        & (dt_2step[2:] <= cfg.ping_pong_window_sec)
        & (dist_km[2:] >= cfg.ping_pong_min_dist_km)
        & (dist_km[2:] <= cfg.ping_pong_max_dist_km)
    )
    feat["is_aba_return"] = is_aba.astype(np.int8)

    aba_group = (feat["is_aba_return"] == 0).cumsum()
    feat["ping_pong_streak"] = (
        feat.groupby([feat["user_id"], aba_group])["is_aba_return"].cumsum().astype(np.int16)
    )

    # --- 5. Per-user mobility profiles (Radius of Gyration, Entropy, Home Tower, Robust MAD) ---
    night_df = feat[feat["is_night"] == 1]
    if not night_df.empty:
        night_counts = (
            night_df.groupby(["user_id", "tower_id"], sort=False)
            .size()
            .reset_index(name="cnt")
            .sort_values(["user_id", "cnt"], ascending=[True, False])
            .drop_duplicates("user_id")
            .set_index("user_id")["tower_id"]
        )
    else:
        night_counts = pd.Series(dtype=object)

    all_counts = (
        feat.groupby(["user_id", "tower_id"], sort=False)
        .size()
        .reset_index(name="cnt")
    )
    overall_mode = (
        all_counts.sort_values(["user_id", "cnt"], ascending=[True, False])
        .drop_duplicates("user_id")
        .set_index("user_id")["tower_id"]
    )
    home_tower = overall_mode.copy()
    home_tower.update(night_counts)

    tower_coords = feat.groupby("tower_id", sort=False)[["latitude", "longitude"]].median()
    home_coords = home_tower.map(tower_coords["latitude"]).to_frame("home_lat")
    home_coords["home_lon"] = home_tower.map(tower_coords["longitude"])

    user_totals = all_counts.groupby("user_id")["cnt"].transform("sum")
    all_counts["tower_prob"] = all_counts["cnt"] / user_totals
    all_counts["neg_p_log2_p"] = -all_counts["tower_prob"] * np.log2(
        all_counts["tower_prob"] + 1e-12
    )
    user_entropy = all_counts.groupby("user_id")["neg_p_log2_p"].sum().rename("tower_entropy")

    feat = feat.merge(
        all_counts[["user_id", "tower_id", "tower_prob"]],
        on=["user_id", "tower_id"],
        how="left",
    )

    user_centroid = (
        feat.groupby("user_id")[["latitude", "longitude"]]
        .mean()
        .rename(columns={"latitude": "centroid_lat", "longitude": "centroid_lon"})
    )
    feat = feat.merge(user_centroid, on="user_id", how="left")
    dist_centroid = haversine_km(
        feat["latitude"].to_numpy(dtype=np.float64),
        feat["longitude"].to_numpy(dtype=np.float64),
        feat["centroid_lat"].to_numpy(dtype=np.float64),
        feat["centroid_lon"].to_numpy(dtype=np.float64),
    )
    feat["_dist_centroid_sq"] = dist_centroid ** 2

    feat = feat.merge(home_coords, on="user_id", how="left")
    feat["dist_from_home_km"] = haversine_km(
        feat["latitude"].to_numpy(dtype=np.float64),
        feat["longitude"].to_numpy(dtype=np.float64),
        feat["home_lat"].to_numpy(dtype=np.float64),
        feat["home_lon"].to_numpy(dtype=np.float64),
    ).astype(np.float32)

    user_profiles = feat.groupby("user_id").agg(
        total_sessions=("start_time", "size"),
        unique_towers=("tower_id", "nunique"),
        median_dist_km=("dist_km", "median"),
        p95_dist_km=("dist_km", lambda s: float(np.percentile(s, 95))),
        median_speed_kmh=("implied_speed_kmh", "median"),
        night_ratio=("is_night", "mean"),
        mean_dist_centroid_sq=("_dist_centroid_sq", "mean"),
    )
    user_profiles["radius_of_gyration_km"] = np.sqrt(
        user_profiles["mean_dist_centroid_sq"]
    ).astype(np.float32)
    user_profiles = user_profiles.drop(columns=["mean_dist_centroid_sq"])
    user_profiles = user_profiles.join(user_entropy)
    user_profiles = user_profiles.join(home_coords)

    feat = feat.merge(
        user_profiles[
            [
                "total_sessions",
                "median_dist_km",
                "median_speed_kmh",
                "radius_of_gyration_km",
                "night_ratio",
            ]
        ],
        on="user_id",
        how="left",
    )
    feat["_abs_dev_dist"] = (feat["dist_km"] - feat["median_dist_km"]).abs()
    feat["_abs_dev_speed"] = (feat["implied_speed_kmh"] - feat["median_speed_kmh"]).abs()
    mad_stats = feat.groupby("user_id").agg(
        mad_dist_km=("_abs_dev_dist", "median"),
        mad_speed_kmh=("_abs_dev_speed", "median"),
    )
    user_profiles = user_profiles.join(mad_stats)
    feat = feat.merge(mad_stats, on="user_id", how="left")

    feat["user_dist_zscore"] = (
        (feat["dist_km"] - feat["median_dist_km"]) / (1.4826 * feat["mad_dist_km"] + 1.0)
    ).clip(lower=0.0).astype(np.float32)

    feat["user_speed_zscore"] = (
        (feat["implied_speed_kmh"] - feat["median_speed_kmh"])
        / (1.4826 * feat["mad_speed_kmh"] + 10.0)
    ).clip(lower=0.0).astype(np.float32)

    feat["home_dist_ratio"] = (
        feat["dist_from_home_km"] / (feat["radius_of_gyration_km"] + 1.5)
    ).astype(np.float32)

    feat["night_surprise"] = (
        feat["is_night"] * np.clip(1.0 - feat["night_ratio"] * 4.0, 0.0, 1.0)
    ).astype(np.float32)

    feat["rare_tower_surprise"] = np.where(
        feat["total_sessions"] >= cfg.min_user_transitions_for_profile,
        np.clip(1.0 - feat["tower_prob"] * 10.0, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    feat = feat.drop(
        columns=["_dist_centroid_sq", "_abs_dev_dist", "_abs_dev_speed", "centroid_lat", "centroid_lon"]
    )

    return feat, user_profiles.reset_index()
