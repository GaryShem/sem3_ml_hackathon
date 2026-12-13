"""Three-layer Hybrid Anomaly Detection Engine for cellular movement trajectories.

Layers:
1. Physics & Telecom Rules Engine (deterministic, zero-black-box interpretability).
2. Personalized Robust Statistical Deviation (Per-User MAD Z-Score & Night/Rare Surprise).
3. Unsupervised ML Ensemble:
   - Isolation Forest (uses scikit-learn if available, otherwise exact vectorized NumPy Liu et al. 2008).
   - PCA Reconstruction Error + Robust Mahalanobis Distance (SVD-based).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AnomalyConfig

logger = logging.getLogger(__name__)

try:
    from sklearn.ensemble import IsolationForest as SklearnIsolationForest

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


ML_FEATURE_COLS = [
    "log_dist_km",
    "log_speed_kmh",
    "log_overlap_sec",
    "ping_pong_streak",
    "log_dist_home_km",
    "user_dist_zscore",
    "user_speed_zscore",
    "home_dist_ratio",
    "night_surprise",
    "rare_tower_surprise",
    "log_session_dur_sec",
]


def _euler_c(n: float) -> float:
    """Average path length of unsuccessful search in a BST (Liu et al., 2008)."""
    if n <= 1.0:
        return 0.0
    if n == 2.0:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + 0.5772156649) - (2.0 * (n - 1.0) / n)


@dataclass
class _IsoNode:
    feature: int = -1
    split: float = 0.0
    size: int = 0
    left: _IsoNode | None = None
    right: _IsoNode | None = None


class NumpyIsolationForest:
    """Exact, deterministic, vectorized Isolation Forest implemented in pure NumPy."""

    def __init__(
        self,
        n_estimators: int = 128,
        max_samples: int = 256,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.trees_: list[_IsoNode] = []
        self.sample_size_: int = 0
        self.max_depth_: int = 0

    def _build_tree(
        self, X: np.ndarray, depth: int, rng: np.random.Generator
    ) -> _IsoNode:
        n_samples, n_features = X.shape
        if depth >= self.max_depth_ or n_samples <= 1:
            return _IsoNode(size=n_samples)

        feat_order = rng.permutation(n_features)
        for f in feat_order:
            col = X[:, f]
            lo = float(col.min())
            hi = float(col.max())
            if hi > lo + 1e-12:
                split = float(rng.uniform(lo, hi))
                left_mask = col < split
                return _IsoNode(
                    feature=int(f),
                    split=split,
                    size=n_samples,
                    left=self._build_tree(X[left_mask], depth + 1, rng),
                    right=self._build_tree(X[~left_mask], depth + 1, rng),
                )
        return _IsoNode(size=n_samples)

    def fit(self, X: np.ndarray) -> "NumpyIsolationForest":
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        self.sample_size_ = min(self.max_samples, n)
        self.max_depth_ = int(np.ceil(np.log2(max(self.sample_size_, 2))))
        self.trees_ = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=self.sample_size_, replace=False)
            self.trees_.append(self._build_tree(X[idx], 0, rng))
        return self

    def _path_lengths(
        self,
        node: _IsoNode,
        X: np.ndarray,
        idx: np.ndarray,
        depth: int,
        out: np.ndarray,
    ) -> None:
        if len(idx) == 0:
            return
        if node.feature == -1 or node.left is None or node.right is None:
            out[idx] = depth + _euler_c(float(node.size))
            return
        left_mask = X[idx, node.feature] < node.split
        self._path_lengths(node.left, X, idx[left_mask], depth + 1, out)
        self._path_lengths(node.right, X, idx[~left_mask], depth + 1, out)

    def score_anomalies(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores in [0, 1] where higher means more anomalous."""
        n = X.shape[0]
        total_paths = np.zeros(n, dtype=np.float64)
        all_idx = np.arange(n)
        buf = np.empty(n, dtype=np.float64)
        for tree in self.trees_:
            self._path_lengths(tree, X, all_idx, 0, buf)
            total_paths += buf
        avg_paths = total_paths / max(len(self.trees_), 1)
        c_n = max(_euler_c(float(self.sample_size_)), 1e-6)
        return np.power(2.0, -avg_paths / c_n)


class HybridMovementAnomalyDetector:
    """Three-layer hybrid detector combining Telecom Physics Rules, Per-User Stats, and ML Ensemble."""

    def __init__(self, cfg: AnomalyConfig | None = None) -> None:
        self.cfg = cfg or AnomalyConfig()
        self.backend_name: str = "sklearn-IsolationForest" if HAS_SKLEARN else "numpy-IsolationForest"

    def _prepare_ml_matrix(self, feat: pd.DataFrame) -> np.ndarray:
        """Construct log-compressed, robustly scaled ML feature matrix."""
        raw = pd.DataFrame(
            {
                "log_dist_km": np.log1p(np.clip(feat["dist_km"].to_numpy(dtype=np.float64), 0.0, None)),
                "log_speed_kmh": np.log1p(np.clip(feat["implied_speed_kmh"].to_numpy(dtype=np.float64), 0.0, None)),
                "log_overlap_sec": np.log1p(np.clip(feat["overlap_sec"].to_numpy(dtype=np.float64), 0.0, None)),
                "ping_pong_streak": feat["ping_pong_streak"].to_numpy(dtype=np.float64),
                "log_dist_home_km": np.log1p(np.clip(feat["dist_from_home_km"].to_numpy(dtype=np.float64), 0.0, None)),
                "user_dist_zscore": np.clip(feat["user_dist_zscore"].to_numpy(dtype=np.float64), 0.0, 50.0),
                "user_speed_zscore": np.clip(feat["user_speed_zscore"].to_numpy(dtype=np.float64), 0.0, 50.0),
                "home_dist_ratio": np.clip(feat["home_dist_ratio"].to_numpy(dtype=np.float64), 0.0, 50.0),
                "night_surprise": feat["night_surprise"].to_numpy(dtype=np.float64),
                "rare_tower_surprise": feat["rare_tower_surprise"].to_numpy(dtype=np.float64),
                "log_session_dur_sec": np.log1p(np.clip(feat["session_duration_sec"].to_numpy(dtype=np.float64), 0.0, None)),
            }
        )
        X = np.nan_to_num(raw[ML_FEATURE_COLS].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        med = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        scale = np.where((q75 - q25) > 1e-6, q75 - q25, np.std(X, axis=0) + 1e-6)
        X_scaled = np.clip((X - med) / scale, -15.0, 15.0)
        return X_scaled

    def _compute_rule_layer(self, feat: pd.DataFrame) -> pd.DataFrame:
        """Layer 1: Deterministic Physics & Telecom rules."""
        cfg = self.cfg
        out = pd.DataFrame(index=feat.index)

        out["rule_geo_outlier"] = feat["dist_from_city_center_km"] > cfg.geo_outlier_radius_km
        out["rule_spatial_overlap"] = (
            (feat["overlap_sec"] >= cfg.min_overlap_sec)
            & (feat["dist_km"] >= cfg.min_overlap_dist_km)
        )
        out["rule_teleportation"] = (
            feat["has_prev"]
            & (feat["overlap_sec"] == 0.0)
            & (feat["dist_km"] >= cfg.min_teleport_dist_km)
            & (feat["implied_speed_kmh"] > cfg.max_plausible_speed_kmh)
            & (~out["rule_geo_outlier"])
        )
        out["rule_ping_pong"] = feat["ping_pong_streak"] >= cfg.ping_pong_min_returns

        out["rule_any_hard"] = (
            out["rule_geo_outlier"]
            | out["rule_spatial_overlap"]
            | out["rule_teleportation"]
            | out["rule_ping_pong"]
        )

        speed_soft = np.clip(feat["implied_speed_kmh"] / cfg.max_plausible_speed_kmh, 0.0, 1.0) * (
            feat["dist_km"] >= cfg.min_teleport_dist_km
        )
        overlap_soft = np.clip(feat["dist_km"] / cfg.min_overlap_dist_km, 0.0, 1.0) * (
            feat["overlap_sec"] >= cfg.min_overlap_sec
        )
        pp_soft = np.clip(feat["ping_pong_streak"] / max(cfg.ping_pong_min_returns, 1), 0.0, 1.0)
        geo_soft = np.clip(feat["dist_from_city_center_km"] / cfg.geo_outlier_radius_km, 0.0, 1.0)

        soft_max = np.maximum.reduce([speed_soft, overlap_soft, pp_soft, geo_soft])
        out["rule_score"] = np.where(out["rule_any_hard"], 1.0, 0.70 * soft_max).astype(np.float32)
        return out

    def _compute_user_stat_layer(self, feat: pd.DataFrame) -> np.ndarray:
        """Layer 2: Personalized per-user robust statistical deviation score in [0, 1]."""
        cfg = self.cfg
        active_mask = (feat["total_sessions"] >= cfg.min_user_transitions_for_profile).to_numpy(dtype=np.float64)

        z_dist = np.clip(feat["user_dist_zscore"].to_numpy(dtype=np.float64) / cfg.robust_z_threshold, 0.0, 2.0)
        z_speed = np.clip(feat["user_speed_zscore"].to_numpy(dtype=np.float64) / cfg.robust_z_threshold, 0.0, 2.0)
        home_r = np.clip(feat["home_dist_ratio"].to_numpy(dtype=np.float64) / cfg.home_dist_ratio_threshold, 0.0, 2.0)
        night_s = feat["night_surprise"].to_numpy(dtype=np.float64)
        rare_s = feat["rare_tower_surprise"].to_numpy(dtype=np.float64)

        raw_stat = (
            0.35 * np.tanh(z_dist)
            + 0.25 * np.tanh(z_speed)
            + 0.20 * np.tanh(home_r)
            + 0.12 * (night_s * np.minimum(home_r, 1.5))
            + 0.08 * (rare_s * np.minimum(z_dist, 1.5))
        )
        nocturnal_burst = (night_s > 0.5) & (rare_s > 0.5) & (home_r > 0.65)
        raw_stat = np.where(nocturnal_burst, np.maximum(raw_stat, 0.85), raw_stat)

        return np.clip(raw_stat * active_mask, 0.0, 1.0).astype(np.float32)

    def _compute_ml_layer(self, feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Layer 3: Unsupervised ML Ensemble (Isolation Forest + PCA Reconstruction Error)."""
        cfg = self.cfg
        X_scaled = self._prepare_ml_matrix(feat)
        n = X_scaled.shape[0]

        rng = np.random.default_rng(cfg.random_seed)
        if n > cfg.max_ml_fit_rows:
            fit_idx = rng.choice(n, size=cfg.max_ml_fit_rows, replace=False)
            X_fit = X_scaled[fit_idx]
        else:
            X_fit = X_scaled

        if HAS_SKLEARN:
            iso = SklearnIsolationForest(
                n_estimators=cfg.n_estimators,
                max_samples=min(cfg.max_samples, len(X_fit)),
                contamination=cfg.ml_contamination,
                random_state=cfg.random_seed,
                n_jobs=-1,
            )
            iso.fit(X_fit)
            raw_iso = -iso.score_samples(X_scaled)
        else:
            iso = NumpyIsolationForest(
                n_estimators=cfg.n_estimators,
                max_samples=min(cfg.max_samples, len(X_fit)),
                random_state=cfg.random_seed,
            )
            iso.fit(X_fit)
            raw_iso = iso.score_anomalies(X_scaled)

        p50_iso = float(np.percentile(raw_iso, 50))
        p99_iso = float(np.percentile(raw_iso, 99.5))
        iso_norm = np.clip((raw_iso - p50_iso) / max(p99_iso - p50_iso, 1e-6), 0.0, 1.0)

        mean_fit = X_fit.mean(axis=0)
        Xc_fit = X_fit - mean_fit
        _, s_vals, vt = np.linalg.svd(Xc_fit, full_matrices=False)
        var_explained = (s_vals ** 2) / max(float(np.sum(s_vals ** 2)), 1e-12)
        cum_var = np.cumsum(var_explained)
        k = int(np.searchsorted(cum_var, cfg.pca_variance_ratio) + 1)
        k = max(1, min(k, X_scaled.shape[1] - 1))

        components = vt[:k]
        Xc = X_scaled - mean_fit
        proj = Xc @ components.T
        recon = proj @ components
        recon_err = np.sqrt(np.mean((Xc - recon) ** 2, axis=1))

        std_proj = np.sqrt((s_vals[:k] ** 2) / max(len(X_fit) - 1, 1)) + 1e-3
        maha_dist = np.sqrt(np.mean((proj / std_proj) ** 2, axis=1))

        pca_raw = 0.5 * recon_err + 0.5 * maha_dist
        p50_pca = float(np.percentile(pca_raw, 50))
        p99_pca = float(np.percentile(pca_raw, 99.5))
        pca_norm = np.clip((pca_raw - p50_pca) / max(p99_pca - p50_pca, 1e-6), 0.0, 1.0)

        ml_score = (0.60 * iso_norm + 0.40 * pca_norm).astype(np.float32)
        return ml_score, iso_norm.astype(np.float32), pca_norm.astype(np.float32)

    def fit_predict(self, feat: pd.DataFrame) -> pd.DataFrame:
        """Run full 3-layer hybrid detection and attach scores, types, and explanations."""
        cfg = self.cfg
        res = feat.copy()

        rules = self._compute_rule_layer(feat)
        for col in rules.columns:
            res[col] = rules[col]

        res["user_stat_score"] = self._compute_user_stat_layer(feat)

        ml_score, iso_score, pca_score = self._compute_ml_layer(feat)
        res["ml_score"] = ml_score
        res["iso_forest_score"] = iso_score
        res["pca_maha_score"] = pca_score

        # Calibrated Hybrid Ensemble Fusion:
        # 1. Hard physical violations -> guaranteed high score [0.85, 1.0], ranked by ML severity.
        # 2. Non-rule events -> behavioral score combining ML ensemble (78%) + Per-User MAD Stats (22%).
        ml_arr = res["ml_score"].to_numpy(dtype=np.float64)
        stat_arr = res["user_stat_score"].to_numpy(dtype=np.float64)
        rule_arr = res["rule_score"].to_numpy(dtype=np.float64)
        hard_arr = res["rule_any_hard"].to_numpy(dtype=bool)

        behavioral_score = 0.78 * ml_arr + 0.22 * stat_arr
        hard_score = 0.85 + 0.15 * ml_arr
        soft_fused = np.maximum(behavioral_score, 0.35 * rule_arr + 0.65 * behavioral_score)

        res["anomaly_score"] = np.clip(
            np.where(hard_arr, hard_score, soft_fused), 0.0, 1.0
        ).astype(np.float32)

        res["is_anomaly"] = (res["anomaly_score"] >= cfg.final_score_threshold).astype(bool)

        conditions = [
            res["rule_geo_outlier"].to_numpy(),
            res["rule_spatial_overlap"].to_numpy(),
            res["rule_teleportation"].to_numpy(),
            res["rule_ping_pong"].to_numpy(),
            res["is_anomaly"].to_numpy(),
        ]
        choices = [
            "geo_outlier",
            "spatial_overlap",
            "teleportation",
            "ping_pong_handover",
            "behavioral_deviation",
        ]
        res["anomaly_type"] = np.select(conditions, choices, default="normal")
        res["explanation"] = self._build_explanations(res)
        return res

    @staticmethod
    def _build_explanations(df: pd.DataFrame) -> pd.Series:
        explanations = np.full(len(df), "", dtype=object)
        anom_mask = df["is_anomaly"].to_numpy()
        if not np.any(anom_mask):
            return pd.Series(explanations, index=df.index)

        sub = df.loc[anom_mask]
        texts = []
        for row in sub.itertuples(index=False):
            atype = row.anomaly_type
            if atype == "geo_outlier":
                texts.append(
                    f"Выброс координат БС: удаление {row.dist_from_city_center_km:.1f} км от центра региона"
                )
            elif atype == "spatial_overlap":
                texts.append(
                    f"Одновременные сессии ({row.overlap_sec:.0f} с перекрытия) на БС в {row.dist_km:.1f} км друг от друга"
                )
            elif atype == "teleportation":
                texts.append(
                    f"Невозможная скорость {row.implied_speed_kmh:.0f} км/ч (дистанция {row.dist_km:.1f} км за {row.time_gap_sec:.0f} с)"
                )
            elif atype == "ping_pong_handover":
                texts.append(
                    f"Пинг-понг хэндовер: серия из {row.ping_pong_streak} возвратов A↔B на дистанции {row.dist_km:.2f} км"
                )
            else:
                texts.append(
                    f"Поведенческое отклонение: dist_z={row.user_dist_zscore:.1f}, home_ratio={row.home_dist_ratio:.1f}, night={row.night_surprise:.2f}"
                )
        explanations[anom_mask] = texts
        return pd.Series(explanations, index=df.index)
