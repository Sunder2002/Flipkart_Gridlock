"""
Spatiotemporal Feature Engineering Pipeline
--------------------------------------------
Builds all spatial and temporal features required by the downstream forecaster.
Outputs train_features.csv and test_features.csv to the dataset directory.

Usage:
    python feature_engineering.py
"""

import logging
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pygeohash as pgh
from sklearn.decomposition import TruncatedSVD

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Bengaluru city centre used as the distance anchor point.
_BENGALURU_LAT: float = 12.9716
_BENGALURU_LON: float = 77.5946
_SVD_COMPONENTS: int = 5


class SpatiotemporalFeatureEngineer:
    """Builds spatiotemporal features from raw Gridlock training and test data."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> None:
        """Load raw data, engineer all features, and write processed CSVs."""
        logger.info("Loading raw datasets")
        train = pd.read_csv(self.data_dir / "train.csv")
        test = pd.read_csv(self.data_dir / "test.csv")
        logger.info("Train shape: %s  |  Test shape: %s", train.shape, test.shape)

        logger.info("Step 1/4: Spatial decoding and distance features")
        train = self._decode_geohashes(train)
        test = self._decode_geohashes(test)

        logger.info("Step 2/4: Temporal lag features (1-day, 7-day, rolling)")
        df_all = self._compute_lag_features(train, test)

        logger.info("Step 3/4: 3x3 geohash grid aggregations")
        df_all = self._compute_grid_aggregations(df_all)

        logger.info("Step 4/4: Hierarchical aggregations, interactions, and SVD embeddings")
        df_all = self._compute_hierarchical_features(df_all, train)

        train_feat = df_all[df_all["demand"].notna()].copy()
        test_feat = df_all[df_all["demand"].isna()].copy()

        logger.info(
            "Saving processed datasets — train: %d rows, test: %d rows",
            len(train_feat),
            len(test_feat),
        )
        train_feat.to_csv(self.data_dir / "train_features.csv", index=False)
        test_feat.to_csv(self.data_dir / "test_features.csv", index=False)
        logger.info("Feature engineering complete")

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    @staticmethod
    def _haversine_km(
        lat1: pd.Series,
        lon1: pd.Series,
        lat2: float,
        lon2: float,
    ) -> pd.Series:
        """Vectorised haversine distance in kilometres."""
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        return 6371.0 * 2.0 * np.arcsin(np.sqrt(a))

    def _decode_geohashes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Decode geohash strings to (lat, lon) and compute city-centre distance."""
        logger.info("  Decoding %d geohashes", len(df))
        df = df.copy()
        decoded = df["geohash"].apply(
            lambda gh: pgh.decode(gh) if pd.notna(gh) else (np.nan, np.nan)
        )
        df["lat"] = decoded.apply(lambda t: t[0])
        df["lon"] = decoded.apply(lambda t: t[1])
        df["dist_to_center_km"] = self._haversine_km(
            df["lat"], df["lon"], _BENGALURU_LAT, _BENGALURU_LON
        )
        return df

    def _compute_lag_features(
        self, train: pd.DataFrame, test: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute lag-1-day, lag-7-day, and 7-day rolling statistics.

        All lags are computed exclusively from training observations so there
        is no data leakage into the test period.
        """
        df_all = pd.concat([train, test], sort=False).reset_index(drop=True)
        df_all = df_all.sort_values(["geohash", "day", "timestamp"]).reset_index(drop=True)
        df_all["day_of_week"] = df_all["day"] % 7
        df_all["is_weekend"] = df_all["day_of_week"].isin([5, 6]).astype(int)

        freq_source = train.copy()
        freq_source["RoadType_filled"] = freq_source["RoadType"].fillna("__MISSING__").astype(str)
        freq_source["Weather_filled"] = freq_source["Weather"].fillna("__MISSING__").astype(str)
        freq_source["LargeVehicles_filled"] = freq_source["LargeVehicles"].fillna("__MISSING__").astype(str)
        freq_source["Landmarks_filled"] = freq_source["Landmarks"].fillna("__MISSING__").astype(str)
        for col in ["RoadType_filled", "Weather_filled", "LargeVehicles_filled", "Landmarks_filled"]:
            counts = freq_source[col].value_counts()
            df_all[f"{col}_freq"] = df_all[col.replace("_filled", "")].fillna("__MISSING__").astype(str).map(counts).fillna(0).astype(int)

        geo_median = train.groupby("geohash")["demand"].median()
        global_median = float(train["demand"].median())

        # Lag 1 day
        lag1 = (
            train[["geohash", "day", "timestamp", "demand"]]
            .copy()
            .assign(day=lambda d: d["day"] + 1)
            .rename(columns={"demand": "lag_1_day"})
        )
        df_all = df_all.merge(lag1, on=["geohash", "day", "timestamp"], how="left")
        df_all["lag_1_day"] = (
            df_all["lag_1_day"]
            .fillna(df_all["geohash"].map(geo_median))
            .fillna(global_median)
        )

        # Lag 7 days — weekly seasonality is a dominant signal in urban demand.
        lag7 = (
            train[["geohash", "day", "timestamp", "demand"]]
            .copy()
            .assign(day=lambda d: d["day"] + 7)
            .rename(columns={"demand": "lag_7_day"})
        )
        df_all = df_all.merge(lag7, on=["geohash", "day", "timestamp"], how="left")
        df_all["lag_7_day"] = (
            df_all["lag_7_day"]
            .fillna(df_all["geohash"].map(geo_median))
            .fillna(global_median)
        )

        # 7-day rolling mean and std per (geohash, timestamp) — medium-term volatility.
        logger.info("  Computing 7-day rolling statistics per geohash×timeslot")
        rolling_stats = (
            train.groupby(["geohash", "timestamp"])["demand"]
            .agg(rolling_7d_mean="mean", rolling_7d_std="std")
            .reset_index()
        )
        rolling_stats["rolling_7d_std"] = rolling_stats["rolling_7d_std"].fillna(0.0)
        df_all = df_all.merge(rolling_stats, on=["geohash", "timestamp"], how="left")
        df_all["rolling_7d_mean"] = (
            df_all["rolling_7d_mean"]
            .fillna(df_all["geohash"].map(geo_median))
            .fillna(global_median)
        )
        df_all["rolling_7d_std"] = df_all["rolling_7d_std"].fillna(0.0)

        return df_all

    @staticmethod
    def _get_geohash_neighbors(gh: str) -> list:
        """Return geohash and its 8 spatial neighbours."""
        if not isinstance(gh, str):
            return []
        try:
            nb = pgh.neighbors(gh)
            if isinstance(nb, dict):
                return list(nb.values()) + [gh]
            if isinstance(nb, (list, tuple)):
                return list(nb) + [gh]
            if isinstance(nb, set):
                return list(nb) + [gh]
            return [gh]
        except Exception:
            return [gh]

    def _compute_grid_aggregations(self, df_all: pd.DataFrame) -> pd.DataFrame:
        """Compute mean lag-1-day demand over each geohash's 3x3 neighbourhood."""
        parts = df_all["timestamp"].str.split(":", expand=True).astype(int)
        df_all = df_all.copy()
        df_all["abs_min"] = df_all["day"] * 1440 + parts[0] * 60 + parts[1]

        pivot = df_all.pivot_table(
            index="abs_min", columns="geohash", values="lag_1_day"
        )
        grid_means: dict = {}
        for gh in pivot.columns:
            neighbours = [n for n in self._get_geohash_neighbors(gh) if n in pivot.columns]
            grid_means[gh] = pivot[neighbours].mean(axis=1)

        grid_df = pd.DataFrame(grid_means, index=pivot.index)
        melted = grid_df.reset_index().melt(
            id_vars="abs_min",
            var_name="geohash",
            value_name="grid3x3_lag_1_day_mean",
        )
        df_all = df_all.merge(melted, on=["abs_min", "geohash"], how="left")
        df_all["grid3x3_lag_1_day_mean"] = df_all["grid3x3_lag_1_day_mean"].fillna(
            df_all["lag_1_day"]
        )
        df_all.drop(columns=["abs_min"], inplace=True)
        return df_all

    def _compute_hierarchical_features(
        self, df_all: pd.DataFrame, train: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute hierarchical geohash prefix aggregations, categorical interaction
        columns, and latent spatial embeddings via TruncatedSVD.
        """
        df_all = df_all.copy()
        df_all["gh3"] = df_all["geohash"].str[:3]
        df_all["gh4"] = df_all["geohash"].str[:4]
        df_all["gh5"] = df_all["geohash"].str[:5]

        parts = df_all["timestamp"].str.split(":", expand=True).astype(int)
        df_all["hour"] = parts[0]

        # Hierarchical demand statistics per prefix×hour.
        for prefix in ["gh3", "gh4", "gh5"]:
            grp = df_all.groupby([prefix, "hour"])["lag_1_day"]
            df_all[f"{prefix}_hour_mean"] = grp.transform("mean")
            df_all[f"{prefix}_hour_std"] = grp.transform("std").fillna(0.0)
            df_all[f"{prefix}_hour_median"] = grp.transform("median")

        # Categorical interaction columns for CatBoost.
        df_all["Weather_filled"] = df_all["Weather"].fillna("__MISSING__").astype(str)
        df_all["RoadType_filled"] = df_all["RoadType"].fillna("__MISSING__").astype(str)
        df_all["Lanes_filled"] = df_all["NumberofLanes"].fillna(-1).astype(str)

        df_all["RoadType_x_Weather"] = df_all["RoadType_filled"] + "_" + df_all["Weather_filled"]

        is_rush = (
            ((df_all["hour"] >= 7) & (df_all["hour"] <= 10))
            | ((df_all["hour"] >= 17) & (df_all["hour"] <= 20))
        )
        df_all["NumberofLanes_x_is_rush_hour"] = (
            df_all["Lanes_filled"] + "_" + is_rush.astype(str)
        )

        temp_median = df_all["Temperature"].median()
        df_all["Temp_round"] = (
            df_all["Temperature"].fillna(temp_median).round().astype(int).astype(str)
        )
        df_all["Temperature_x_Weather"] = df_all["Temp_round"] + "_" + df_all["Weather_filled"]

        # Latent spatial embeddings via TruncatedSVD on per-geohash hourly demand profiles.
        logger.info("  Fitting TruncatedSVD (%d components) on geohash demand profiles", _SVD_COMPONENTS)
        train_copy = train.copy()
        train_copy["hour"] = train_copy["timestamp"].str.split(":", expand=True)[0].astype(int)
        pivot = train_copy.pivot_table(
            index="geohash", columns="hour", values="demand", aggfunc="mean"
        ).fillna(train_copy["demand"].mean())

        svd = TruncatedSVD(n_components=_SVD_COMPONENTS, random_state=42)
        embeddings = svd.fit_transform(pivot)
        svd_df = pivot[[]].copy()
        for i in range(_SVD_COMPONENTS):
            svd_df[f"svd_geo_{i + 1}"] = embeddings[:, i]
        svd_df = svd_df.reset_index()

        df_all = df_all.merge(svd_df, on="geohash", how="left")
        for i in range(_SVD_COMPONENTS):
            df_all[f"svd_geo_{i + 1}"] = df_all[f"svd_geo_{i + 1}"].fillna(0.0)

        df_all.drop(columns=["hour", "Weather_filled", "RoadType_filled", "Lanes_filled", "Temp_round"], inplace=True)
        return df_all


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    engineer = SpatiotemporalFeatureEngineer(data_dir=base_dir / "dataset")
    engineer.build()


if __name__ == "__main__":
    main()
