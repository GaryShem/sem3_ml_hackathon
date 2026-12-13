"""Data loading, schema normalization, validation, and realistic demo dataset generator."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import find_project_root

logger = logging.getLogger(__name__)

REQUIRED_CANONICAL_COLUMNS = [
    "user_id",
    "start_time",
    "end_time",
    "latitude",
    "longitude",
]


@dataclass
class DataQualityReport:
    """Summary of raw dataset quality and cleaning actions."""

    source: str
    raw_rows: int
    unique_users_raw: int
    missing_coords_rows: int
    missing_coords_pct: float
    invalid_time_rows: int
    duplicate_rows_removed: int
    clean_geo_rows: int
    unique_users_clean: int
    date_min: str
    date_max: str

    def to_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names from processed.parquet, combined.parquet, or raw XLSX."""
    rename_map = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    aliases = {
        "user_id": ["user_id", "user id", "userid", "uid"],
        "start_time": ["start_time", "start time", "starttime", "start"],
        "end_time": ["end_time", "end time", "endtime", "end"],
        "latitude": ["latitude", "lat"],
        "longitude": ["longitude", "lon", "lng"],
        "date": ["date"],
    }
    for canonical, candidates in aliases.items():
        for cand in candidates:
            if cand in lower_cols:
                rename_map[lower_cols[cand]] = canonical
                break

    out = df.rename(columns=rename_map).copy()
    missing = [c for c in REQUIRED_CANONICAL_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns {missing}. Available columns: {list(df.columns)}"
        )

    out["start_time"] = pd.to_datetime(out["start_time"], errors="coerce")
    out["end_time"] = pd.to_datetime(out["end_time"], errors="coerce")
    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")

    if not pd.api.types.is_integer_dtype(out["user_id"]):
        codes, _ = pd.factorize(out["user_id"].astype(str), sort=True)
        out["user_id"] = codes.astype(np.int32)
    else:
        out["user_id"] = out["user_id"].astype(np.int32)

    return out


def clean_and_validate(
    df_raw: pd.DataFrame, source_label: str = "dataframe"
) -> tuple[pd.DataFrame, pd.DataFrame, DataQualityReport]:
    """Validate schema, separate missing-coordinate rows, drop invalid times & exact duplicates."""
    df = _normalize_columns(df_raw)
    raw_rows = len(df)
    unique_users_raw = int(df["user_id"].nunique())

    valid_time_mask = (
        df["start_time"].notna()
        & df["end_time"].notna()
        & (df["end_time"] >= df["start_time"])
    )
    invalid_time_rows = int((~valid_time_mask).sum())
    df = df.loc[valid_time_mask].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(
        subset=["user_id", "start_time", "end_time", "latitude", "longitude"],
        keep="first",
    )
    duplicate_rows_removed = before_dedup - len(df)

    coord_valid_mask = (
        df["latitude"].notna()
        & df["longitude"].notna()
        & df["latitude"].between(-90.0, 90.0)
        & df["longitude"].between(-180.0, 180.0)
    )
    missing_coords_df = df.loc[~coord_valid_mask].copy()
    clean_geo_df = df.loc[coord_valid_mask].copy()

    clean_geo_df = clean_geo_df.sort_values(
        by=["user_id", "start_time", "end_time"],
        kind="mergesort",
    ).reset_index(drop=True)

    date_min = str(clean_geo_df["start_time"].min()) if len(clean_geo_df) else "N/A"
    date_max = str(clean_geo_df["end_time"].max()) if len(clean_geo_df) else "N/A"

    report = DataQualityReport(
        source=source_label,
        raw_rows=raw_rows,
        unique_users_raw=unique_users_raw,
        missing_coords_rows=len(missing_coords_df),
        missing_coords_pct=round(100.0 * len(missing_coords_df) / max(raw_rows, 1), 2),
        invalid_time_rows=invalid_time_rows,
        duplicate_rows_removed=duplicate_rows_removed,
        clean_geo_rows=len(clean_geo_df),
        unique_users_clean=int(clean_geo_df["user_id"].nunique()),
        date_min=date_min,
        date_max=date_max,
    )
    logger.info("Data quality report: %s", report.to_dict())
    return clean_geo_df, missing_coords_df, report


def load_dataset(
    input_path: Path | str | None = None,
    max_rows: int | None = None,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Load telecom dataset from explicit path or auto-discovered repo parquet/xlsx folders."""
    if input_path is not None:
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Input dataset not found: {path}")
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        elif path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        source_label = str(path)
    else:
        root = find_project_root()
        processed = root / "parquet" / "processed.parquet"
        combined = root / "parquet" / "combined.parquet"
        xlsx_dir = root / "xslx_data"

        if processed.exists():
            logger.info("Loading preprocessed dataset: %s", processed)
            df = pd.read_parquet(processed)
            source_label = str(processed)
        elif combined.exists():
            logger.info("Loading combined parquet dataset: %s", combined)
            df = pd.read_parquet(combined)
            source_label = str(combined)
        else:
            xlsx_files = sorted(xlsx_dir.rglob("*.xlsx")) if xlsx_dir.exists() else []
            if not xlsx_files:
                raise FileNotFoundError(
                    "No dataset found in parquet/ or xslx_data/. "
                    "Run src/00_basic_eda/eda.ipynb first, pass --input <file>, or run with --demo."
                )
            logger.info("Loading %d Excel files from %s", len(xlsx_files), xlsx_dir)
            df = pd.concat([pd.read_excel(f) for f in xlsx_files], ignore_index=True)
            source_label = f"{xlsx_dir} ({len(xlsx_files)} xlsx files)"

    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_seed)
        user_col = "user_id" if "user_id" in df.columns else "user id"
        users = df[user_col].unique()
        rng.shuffle(users)
        counts = df[user_col].value_counts()
        selected_users = []
        total = 0
        for u in users:
            selected_users.append(u)
            total += int(counts[u])
            if total >= max_rows:
                break
        df = df[df[user_col].isin(selected_users)].copy()
        logger.info("Sampled %d users (%d rows) for fast run.", len(selected_users), len(df))

    return df, source_label


def generate_realistic_demo_dataset(
    n_users: int = 120,
    n_days: int = 14,
    n_towers: int = 80,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a realistic Shanghai Telecom-like dataset with ground-truth anomaly labels.

    Matches the exact schema and statistical properties observed in `src/00_basic_eda/eda.ipynb`:
    - Shanghai coordinates (~31.20°N, 121.44°E)
    - Home/work commuting patterns + realistic transit speeds (10-65 km/h)
    - ~3% missing coordinates (simulating tower metadata drops)
    - Controlled injection of 5 anomaly types:
      1. teleportation (impossible speed)
      2. spatial_overlap (simultaneous sessions on distant towers / SIM cloning)
      3. ping_pong_handover (rapid A <-> B oscillation on degrading towers)
      4. geo_outlier (corrupted tower coordinates / out-of-region jump)
      5. behavioral_deviation (off-routine nocturnal long-range burst)
    """
    rng = np.random.default_rng(random_seed)

    center_lat, center_lon = 31.22, 121.46
    tower_lats = center_lat + rng.normal(0.0, 0.08, size=n_towers)
    tower_lons = center_lon + rng.normal(0.0, 0.09, size=n_towers)

    # Designate 3 tower pairs as "degrading" (prone to ping-pong handovers)
    degrading_pairs = [(0, 1), (2, 3), (4, 5)]
    for a, b in degrading_pairs:
        tower_lats[b] = tower_lats[a] + 0.008
        tower_lons[b] = tower_lons[a] + 0.008

    base_date = pd.Timestamp("2014-06-01 00:00:00")
    records: list[dict[str, object]] = []
    labels: list[str] = []

    for uid in range(n_users):
        home_t = int(rng.integers(6, n_towers))
        work_t = int(rng.integers(6, n_towers))
        while work_t == home_t:
            work_t = int(rng.integers(6, n_towers))
        dists_home = np.hypot(tower_lats - tower_lats[home_t], tower_lons - tower_lons[home_t])
        local_towers = np.argsort(dists_home)[:8]

        for day in range(n_days):
            day_start = base_date + pd.Timedelta(days=day)
            schedule_hours = sorted(
                rng.choice(np.arange(7, 23), size=int(rng.integers(4, 8)), replace=False)
            )
            prev_end = day_start + pd.Timedelta(hours=6)

            for hr in schedule_hours:
                start_ts = day_start + pd.Timedelta(hours=int(hr), minutes=int(rng.integers(0, 50)))
                if start_ts <= prev_end:
                    start_ts = prev_end + pd.Timedelta(minutes=int(rng.integers(15, 40)))
                dur_min = int(rng.integers(2, 45))
                end_ts = start_ts + pd.Timedelta(minutes=dur_min)
                prev_end = end_ts

                if hr < 9 or hr >= 20:
                    t_idx = home_t
                elif 10 <= hr <= 17:
                    t_idx = work_t if rng.random() < 0.75 else int(rng.choice(local_towers))
                else:
                    t_idx = int(rng.choice(local_towers))

                records.append(
                    {
                        "date": day_start,
                        "start time": start_ts,
                        "end time": end_ts,
                        "longitude": float(tower_lons[t_idx]),
                        "latitude": float(tower_lats[t_idx]),
                        "user_id": uid,
                    }
                )
                labels.append("normal")

            roll = rng.random()
            if roll < 0.015:
                far_t = int(np.argmax(dists_home))
                t_start = prev_end + pd.Timedelta(seconds=int(rng.integers(60, 150)))
                t_end = t_start + pd.Timedelta(minutes=5)
                records.append(
                    {
                        "date": day_start,
                        "start time": t_start,
                        "end time": t_end,
                        "longitude": float(tower_lons[far_t]) + 0.25,
                        "latitude": float(tower_lats[far_t]) + 0.22,
                        "user_id": uid,
                    }
                )
                labels.append("teleportation")
                prev_end = t_end

            elif roll < 0.028:
                far_t = int(np.argmax(dists_home))
                ov_start = prev_end - pd.Timedelta(minutes=10)
                ov_end = prev_end + pd.Timedelta(minutes=5)
                records.append(
                    {
                        "date": day_start,
                        "start time": ov_start,
                        "end time": ov_end,
                        "longitude": float(tower_lons[far_t]) + 0.12,
                        "latitude": float(tower_lats[far_t]) + 0.10,
                        "user_id": uid,
                    }
                )
                labels.append("spatial_overlap")

            elif roll < 0.043:
                a, b = degrading_pairs[int(rng.integers(0, len(degrading_pairs)))]
                cur = prev_end + pd.Timedelta(minutes=25)
                seq = [a, b, a, b, a]
                for step_i, t_id in enumerate(seq):
                    s_ts = cur + pd.Timedelta(seconds=step_i * 55)
                    e_ts = s_ts + pd.Timedelta(seconds=40)
                    records.append(
                        {
                            "date": day_start,
                            "start time": s_ts,
                            "end time": e_ts,
                            "longitude": float(tower_lons[t_id]),
                            "latitude": float(tower_lats[t_id]),
                            "user_id": uid,
                        }
                    )
                    labels.append("ping_pong_handover" if step_i >= 3 else "normal")
                prev_end = cur + pd.Timedelta(minutes=6)

            elif roll < 0.050:
                o_start = prev_end + pd.Timedelta(minutes=20)
                o_end = o_start + pd.Timedelta(minutes=4)
                records.append(
                    {
                        "date": day_start,
                        "start time": o_start,
                        "end time": o_end,
                        "longitude": 116.4074 + float(rng.normal(0, 0.1)),
                        "latitude": 39.9042 + float(rng.normal(0, 0.1)),
                        "user_id": uid,
                    }
                )
                labels.append("geo_outlier")

            elif roll < 0.062:
                night_start = day_start + pd.Timedelta(hours=3, minutes=int(rng.integers(0, 40)))
                night_end = night_start + pd.Timedelta(minutes=12)
                far_t = int(np.argmax(dists_home))
                records.append(
                    {
                        "date": day_start,
                        "start time": night_start,
                        "end time": night_end,
                        "longitude": float(tower_lons[far_t]) + 0.18,
                        "latitude": float(tower_lats[far_t]) + 0.16,
                        "user_id": uid,
                    }
                )
                labels.append("behavioral_deviation")

    df = pd.DataFrame(records)
    gt = pd.Series(labels, name="ground_truth_anomaly")

    normal_idx = np.where(gt.values == "normal")[0]
    miss_idx = rng.choice(normal_idx, size=int(0.03 * len(normal_idx)), replace=False)
    df.loc[miss_idx, ["latitude", "longitude"]] = np.nan

    return df, gt
