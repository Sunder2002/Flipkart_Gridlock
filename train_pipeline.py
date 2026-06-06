"""
Traffic Demand Forecasting Pipeline
-------------------------------------
Two-stage pseudo-labelled ensemble: LightGBM + XGBoost + CatBoost.
Includes adversarial validation, test-time augmentation (TTA), and
Nelder-Mead ensemble weight optimisation.

Usage:
    python train_pipeline.py
"""

import logging
import sys
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, PowerTransformer

try:
    import lightgbm as lgb
except ImportError as exc:
    raise ImportError("lightgbm is required: pip install lightgbm") from exc

try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError("xgboost is required: pip install xgboost") from exc

try:
    from catboost import CatBoostRegressor, Pool
except ImportError as exc:
    raise ImportError("catboost is required: pip install catboost") from exc

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

_BASE_DIR = Path(__file__).resolve().parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(_BASE_DIR / "pipeline.log", mode="w", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
_SEED: int = 42
_N_FOLDS: int = 5
_PSEUDO_LABEL_PERCENTILE: int = 30  # bottom-N% by variance → more signal in Stage 2

np.random.seed(_SEED)


# ---------------------------------------------------------------------------
# Target encoder (leak-free: fitted on train fold only, applied to val/test)
# ---------------------------------------------------------------------------
class TargetEncoder:
    """Smoothed mean target encoder; fit on training fold, transform on all splits."""

    def __init__(self, group_specs: List, min_samples_leaf: int = 50, smoothing: float = 20.0) -> None:
        self._specs = group_specs
        self._maps: dict = {}
        self._global_mean: float = 0.0
        self._min_samples_leaf = min_samples_leaf
        self._smoothing = smoothing

    def fit_transform(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        self._global_mean = float(df[target].mean())
        df_out = df.copy()
        for spec in self._specs:
            key, feat = self._key_and_feat(spec)
            stats = df.groupby(spec)[target].agg(['mean', 'count']).reset_index()
            stats['smoothing'] = 1.0 / (1.0 + np.exp(-(stats['count'] - self._min_samples_leaf) / self._smoothing))
            stats['value'] = self._global_mean * (1.0 - stats['smoothing']) + stats['mean'] * stats['smoothing']
            if isinstance(spec, list):
                grp = pd.Series(stats['value'].values, index=pd.MultiIndex.from_frame(stats[spec]))
            else:
                grp = pd.Series(stats['value'].values, index=stats[spec])
            self._maps[key] = grp
            df_out[feat] = self._lookup(df, spec, grp)
        return df_out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out = df.copy()
        for spec in self._specs:
            key, feat = self._key_and_feat(spec)
            df_out[feat] = self._lookup(df, spec, self._maps[key])
        return df_out

    def _lookup(self, df: pd.DataFrame, spec, grp: pd.Series) -> pd.Series:
        if isinstance(spec, list):
            idx = pd.MultiIndex.from_arrays([df[c] for c in spec])
            return idx.map(grp).fillna(self._global_mean)
        return df[spec].map(grp).fillna(self._global_mean)

    @staticmethod
    def _key_and_feat(spec) -> Tuple[str, str]:
        key = "_".join(spec) if isinstance(spec, list) else spec
        return key, f"te_{key}_mean"


class TargetTransformer:
    """Corrects skew in the target distribution using PowerTransformer."""

    def __init__(self) -> None:
        self._transformer = PowerTransformer(method='yeo-johnson', standardize=True)

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y).reshape(-1, 1)
        return self._transformer.fit_transform(y).ravel()

    def transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y).reshape(-1, 1)
        return self._transformer.transform(y).ravel()

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y).reshape(-1, 1)
        return self._transformer.inverse_transform(y).ravel()


# ---------------------------------------------------------------------------
# Feature engine (per-fold: fits on training data, transforms train/val/test)
# ---------------------------------------------------------------------------
class FeatureEngine:
    """Derives time and categorical numeric features; must be fit on the training fold."""

    _CAT_COLS = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]

    def __init__(self) -> None:
        self._label_encoders: dict = {}
        self._temp_median: float = 25.0
        self._category_counts: dict = {}

    def fit(self, df: pd.DataFrame) -> "FeatureEngine":
        self._temp_median = float(df["Temperature"].median())
        for col in self._CAT_COLS:
            le = LabelEncoder()
            le.fit(df[col].fillna("__MISSING__").astype(str))
            self._label_encoders[col] = le
            counts = df[col].fillna("__MISSING__").astype(str).value_counts()
            self._category_counts[col] = counts.to_dict()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        parts = df["timestamp"].str.split(":", expand=True).astype(int)
        df["hour"] = parts[0]
        df["minute"] = parts[1]
        df["total_minutes"] = df["hour"] * 60 + df["minute"]
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60)
        df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60)
        df["quarter_hour"] = (df["hour"] * 4 + df["minute"] // 15).astype(int)
        df["quarter_sin"] = np.sin(2 * np.pi * df["quarter_hour"] / 96)
        df["quarter_cos"] = np.cos(2 * np.pi * df["quarter_hour"] / 96)
        df["is_rush_hour"] = (
            ((df["hour"] >= 7) & (df["hour"] <= 10))
            | ((df["hour"] >= 17) & (df["hour"] <= 20))
        ).astype(int)
        df["day_of_week"] = (df["day"] % 7).astype(int)
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

        df["Temperature"] = df["Temperature"].fillna(self._temp_median)
        df["NumberofLanes"] = df["NumberofLanes"].fillna(2)

        for col in self._CAT_COLS:
            filled = df[col].fillna("__MISSING__").astype(str)
            df[col + "_filled"] = filled
            le = self._label_encoders.get(col)
            if le is not None:
                known = set(le.classes_)
                df[col + "_le"] = filled.apply(
                    lambda x: int(le.transform([x])[0]) if x in known else -1
                )
            else:
                df[col + "_le"] = -1
            df[f"{col}_freq"] = filled.map(self._category_counts.get(col, {})).fillna(0).astype(int)

        df["is_highway"] = (df["RoadType_filled"] == "Highway").astype(int)
        df["lanes_x_rush"] = df["NumberofLanes"] * df["is_rush_hour"]
        df["RoadType_x_Weather"] = df["RoadType_filled"] + "_" + df["Weather_filled"]
        return df


# ---------------------------------------------------------------------------
# Main forecaster
# ---------------------------------------------------------------------------
class TrafficDemandForecaster:
    """
    Two-stage ensemble forecaster.

    Stage 1: Cross-validated LGB + XGB + CatBoost ensemble with TTA.
    Stage 2: Retrain on Stage-1 pseudo-labelled test rows (low-variance subset).
    Ensemble weights are optimised via Nelder-Mead on OOF predictions.
    """

    _TE_GROUPS = [
        ["hour"],
        "RoadType_filled",
        ["RoadType_filled", "NumberofLanes"],
        ["geohash", "hour"],   # geohash-level hourly demand — high-signal TE group
    ]
    _CB_CAT_FEATURES = [
        "RoadType_filled",
        "LargeVehicles_filled",
        "Landmarks_filled",
        "Weather_filled",
        "RoadType_x_Weather",
        "NumberofLanes_x_is_rush_hour",
        "Temperature_x_Weather",
        "gh3",
        "gh4",
        "gh5",
    ]
    _BASE_DROP = [
        "Index",
        "demand",
        "geohash",
        "timestamp",
        "absolute_minute",
        "RoadType",
        "LargeVehicles",
        "Landmarks",
        "Weather",
    ]

    def __init__(self, data_dir: Path, output_dir: Path) -> None:
        self._data_dir = data_dir
        self._output_dir = output_dir
        self._lgb_xgb_drop = self._BASE_DROP + self._CB_CAT_FEATURES

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Execute the full two-stage forecasting pipeline."""
        train, test = self._load_data()
        test_tta = self._build_tta_variants(test)
        adv_drop = self._run_adversarial_validation(train, test)
        selected_features = self._select_features(train, adv_drop)

        logger.info("Stage 1: initial ensemble")
        stage1_preds, test_variance = self._run_stage(
            train,
            test_tta,
            stage_name="Stage 1",
            adv_drop=adv_drop,
            selected_features=selected_features,
        )

        train_aug = self._extract_pseudo_labels(train, test, stage1_preds, test_variance)

        logger.info("Stage 2: retraining on pseudo-labelled data")
        stage2_preds, _ = self._run_stage(
            train_aug,
            test_tta,
            stage_name="Stage 2",
            adv_drop=adv_drop,
            selected_features=selected_features,
        )

        self._save_submission(test, stage2_preds)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train = pd.read_csv(self._data_dir / "train_features.csv")
        test = pd.read_csv(self._data_dir / "test_features.csv")
        parts = train["timestamp"].str.split(":", expand=True).astype(int)
        train["absolute_minute"] = train["day"] * 1440 + parts[0] * 60 + parts[1]
        train = train.sort_values("absolute_minute").reset_index(drop=True)
        logger.info("Loaded train: %d rows | test: %d rows", len(train), len(test))
        return train, test

    # ------------------------------------------------------------------
    # Test-time augmentation
    # ------------------------------------------------------------------

    @staticmethod
    def _build_tta_variants(test: pd.DataFrame) -> List[pd.DataFrame]:
        """Return base + ±1°C temperature perturbations for test-time augmentation."""
        base = test.copy()
        hot = test.copy()
        hot["Temperature"] = hot["Temperature"].fillna(25.0) + 1.0
        cold = test.copy()
        cold["Temperature"] = cold["Temperature"].fillna(25.0) - 1.0
        return [base, hot, cold]

    # ------------------------------------------------------------------
    # Adversarial validation
    # ------------------------------------------------------------------

    def _run_adversarial_validation(
        self, train: pd.DataFrame, test: pd.DataFrame
    ) -> List[str]:
        """
        Detect covariate shift between train and test distributions.
        Features with high drift are dropped from all models.
        """
        logger.info("Adversarial validation: detecting train/test covariate shift")

        fe = FeatureEngine().fit(train)
        adv_train = fe.transform(train).fillna(0)
        adv_test = fe.transform(test).fillna(0)

        numeric_cols = [
            c
            for c in adv_train.columns
            if c not in self._lgb_xgb_drop
            and adv_train[c].dtype in [np.float64, np.float32, np.int64, np.int32]
        ]

        adv_tr = adv_train[numeric_cols].copy()
        adv_tr["_target"] = 0
        adv_te = adv_test[numeric_cols].copy()
        adv_te["_target"] = 1
        adv_df = pd.concat([adv_tr, adv_te], ignore_index=True).fillna(0)

        X = adv_df[numeric_cols].values
        y = adv_df["_target"].values
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.33, random_state=_SEED, stratify=y
        )

        clf = lgb.LGBMClassifier(n_estimators=200, random_state=_SEED, n_jobs=-1, verbose=-1)
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(10, verbose=False)],
        )
        auc = roc_auc_score(y_val, clf.predict_proba(X_val)[:, 1])
        logger.info("Adversarial AUC: %.4f", auc)

        adv_drop: List[str] = []
        if auc > 0.70:
            imp_df = (
                pd.DataFrame({"feat": numeric_cols, "imp": clf.feature_importances_})
                .sort_values("imp", ascending=False)
            )
            drift_feats = imp_df.head(10)["feat"].tolist()
            preserve = {
                "hour",
                "hour_sin",
                "hour_cos",
                "minute_sin",
                "minute_cos",
                "quarter_sin",
                "quarter_cos",
                "total_minutes",
                "day",
                "day_of_week",
                "lag_1_day",
                "lag_7_day",
                "rolling_7d_mean",
                "rolling_7d_std",
                "grid3x3_lag_1_day_mean",
            }
            adv_drop = [f for f in drift_feats if f not in preserve]
            adv_drop = adv_drop[:5]
            logger.warning("High covariate drift detected — top drifted features: %s", drift_feats)
            logger.warning("Dropping %d drifted features: %s", len(adv_drop), adv_drop)
        else:
            logger.info("No significant drift detected")

        return adv_drop

    def _purged_time_series_split(self, df: pd.DataFrame, n_splits: int = _N_FOLDS, purge_minutes: int = 120) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate purged time-series splits to limit leakage at fold boundaries."""
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        tscv = TimeSeriesSplit(n_splits=n_splits)
        for train_idx, val_idx in tscv.split(df):
            if purge_minutes > 0:
                val_start = int(df.iloc[val_idx[0]]["absolute_minute"])
                keep_tr = df.iloc[train_idx]["absolute_minute"] <= (val_start - purge_minutes)
                train_idx = train_idx[keep_tr.values]

            if len(train_idx) == 0:
                raise ValueError("Purged split removed all training rows for a fold.")
            splits.append((train_idx, val_idx))
        return splits

    def _select_features(self, train: pd.DataFrame, adv_drop: List[str]) -> List[str]:
        """Use null importance to prune weak features while preserving essential predictors."""
        fe = FeatureEngine().fit(train)
        train_fe = fe.transform(train)
        te = TargetEncoder(group_specs=self._TE_GROUPS)
        train_fe = te.fit_transform(train_fe, target="demand")

        candidates = [
            c
            for c in train_fe.columns
            if c not in self._lgb_xgb_drop
            and c not in adv_drop
            and c != "demand"
        ]
        candidates = [c for c in candidates if train_fe[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
        X = np.nan_to_num(train_fe[candidates].values.astype(np.float32), nan=0.0)
        y = train_fe["demand"].values.astype(np.float32)

        logger.info("Selecting features using null importance")
        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=127,
            min_child_samples=80,
            colsample_bytree=0.7,
            subsample=0.7,
            random_state=_SEED,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X, y)
        real_imp = model.feature_importances_.astype(np.float32)
        null_imp = np.zeros((5, len(candidates)), dtype=np.float32)
        for run in range(5):
            shuffled = np.random.RandomState(_SEED + run).permutation(y)
            model.fit(X, shuffled)
            null_imp[run] = model.feature_importances_.astype(np.float32)

        null_mean = null_imp.mean(axis=0)
        null_std = null_imp.std(axis=0)
        keep_mask = real_imp > (null_mean + null_std * 1.0)
        selected = [c for c, keep in zip(candidates, keep_mask) if keep]

        essential = {
            "lag_1_day",
            "lag_7_day",
            "rolling_7d_mean",
            "grid3x3_lag_1_day_mean",
            "hour",
            "hour_sin",
            "hour_cos",
            "day_of_week",
            "is_rush_hour",
        }
        selected = list(dict.fromkeys(selected + [c for c in essential if c in candidates]))

        if len(selected) < 25:
            topk = np.argsort(-real_imp)[: min(25, len(candidates))]
            selected = [candidates[i] for i in topk]

        logger.info("Selected %d features after null importance", len(selected))
        return selected

    # ------------------------------------------------------------------
    # Cross-validated ensemble stage
    # ------------------------------------------------------------------

    def _run_stage(
        self,
        train: pd.DataFrame,
        test_tta: List[pd.DataFrame],
        stage_name: str,
        adv_drop: List[str],
        selected_features: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run a full purged time-series ensemble stage and return blended test predictions."""
        n_test = len(test_tta[0])
        test_preds_lgb = np.zeros(n_test)
        test_preds_xgb = np.zeros(n_test)
        test_preds_cb = np.zeros(n_test)

        oof_lgb = np.zeros(len(train))
        oof_xgb = np.zeros(len(train))
        oof_cb = np.zeros(len(train))
        oof_baseline = np.zeros(len(train))
        oof_y = np.zeros(len(train))

        splits = self._purged_time_series_split(train)
        test_baseline = None
        for fold, (tr_idx, val_idx) in enumerate(splits):
            logger.info("%s — fold %d/%d", stage_name, fold + 1, _N_FOLDS)
            df_tr = train.iloc[tr_idx].copy()
            df_val = train.iloc[val_idx].copy()

            val_days = df_val["day"].agg(["min", "max"])
            val_ts = df_val["timestamp"].agg(["min", "max"])
            logger.info(
                "  Val window: days %d–%d | timestamps %s–%s | %d rows",
                val_days["min"], val_days["max"],
                val_ts["min"], val_ts["max"],
                len(df_val),
            )

            fe = FeatureEngine().fit(df_tr)
            X_tr_fe = fe.transform(df_tr)
            X_val_fe = fe.transform(df_val)
            X_te_fe_list = [fe.transform(t) for t in test_tta]
            if test_baseline is None:
                test_baseline = X_te_fe_list[0]["lag_1_day"].values

            te = TargetEncoder(group_specs=self._TE_GROUPS)
            X_tr_fe = te.fit_transform(X_tr_fe, target="demand")
            X_val_fe = te.transform(X_val_fe)
            X_te_fe_list = [te.transform(x) for x in X_te_fe_list]

            cb_cats = [c for c in self._CB_CAT_FEATURES if c not in adv_drop]
            for c in cb_cats:
                for frame in [X_tr_fe, X_val_fe] + X_te_fe_list:
                    frame[c] = frame[c].fillna("MISSING").astype(str)

            transformer = TargetTransformer()
            y_tr = transformer.fit_transform(X_tr_fe["demand"].values.astype(np.float32))
            y_val_raw = X_val_fe["demand"].values.astype(np.float32)
            y_val_trans = transformer.transform(y_val_raw)

            feat_cols = [
                c
                for c in selected_features
                if c in X_tr_fe.columns and c not in self._lgb_xgb_drop and c not in adv_drop
            ]
            if not feat_cols:
                raise ValueError("No features selected for training after drift pruning")

            X_tr_num = np.nan_to_num(X_tr_fe[feat_cols].values.astype(np.float32), nan=0.0)
            X_val_num = np.nan_to_num(X_val_fe[feat_cols].values.astype(np.float32), nan=0.0)
            X_te_num_list = [
                np.nan_to_num(x[feat_cols].values.astype(np.float32), nan=0.0)
                for x in X_te_fe_list
            ]

            p_val_lgb, p_te_lgb = self._train_lgb(
                X_tr_num, y_tr, X_val_num, y_val_trans, X_te_num_list, feat_cols
            )
            p_val_xgb, p_te_xgb = self._train_xgb(
                X_tr_num, y_tr, X_val_num, y_val_trans, X_te_num_list, feat_cols
            )

            cb_feat_cols = [
                c
                for c in selected_features
                if c in X_tr_fe.columns and c not in self._BASE_DROP and c not in adv_drop
            ]
            cb_cat_features = [c for c in cb_cats if c in cb_feat_cols]
            p_val_cb, p_te_cb = self._train_catboost(
                X_tr_fe, y_tr, X_val_fe, y_val_trans, X_te_fe_list, cb_feat_cols, cb_cat_features
            )

            p_val_lgb = transformer.inverse_transform(p_val_lgb)
            p_te_lgb = transformer.inverse_transform(p_te_lgb)
            p_val_xgb = transformer.inverse_transform(p_val_xgb)
            p_te_xgb = transformer.inverse_transform(p_te_xgb)
            p_val_cb = transformer.inverse_transform(p_val_cb)
            p_te_cb = transformer.inverse_transform(p_te_cb)

            oof_lgb[val_idx] = p_val_lgb
            oof_xgb[val_idx] = p_val_xgb
            oof_cb[val_idx] = p_val_cb
            oof_baseline[val_idx] = X_val_fe["lag_1_day"].values
            oof_y[val_idx] = y_val_raw

            test_preds_lgb += p_te_lgb / _N_FOLDS
            test_preds_xgb += p_te_xgb / _N_FOLDS
            test_preds_cb += p_te_cb / _N_FOLDS

            baseline_val = X_val_fe["lag_1_day"].values
            naive = 0.35 * p_val_lgb + 0.25 * p_val_xgb + 0.25 * p_val_cb + 0.15 * baseline_val
            logger.info(
                "  Fold %d naive-blend R²: %.6f", fold + 1, r2_score(y_val_raw, naive)
            )

        mask = oof_y > 0
        nelder_w = self._optimize_weights(
            [oof_lgb[mask], oof_xgb[mask], oof_cb[mask], oof_baseline[mask]], oof_y[mask]
        )
        oof_nelder = (
            nelder_w[0] * oof_lgb
            + nelder_w[1] * oof_xgb
            + nelder_w[2] * oof_cb
            + nelder_w[3] * oof_baseline
        )
        r2_nelder = r2_score(oof_y[mask], oof_nelder[mask])
        logger.info(
            "Nelder weights — LGB: %.3f | XGB: %.3f | CB: %.3f | BASE: %.3f | OOF R²: %.6f",
            nelder_w[0], nelder_w[1], nelder_w[2], nelder_w[3], r2_nelder,
        )

        oof_blended = oof_nelder
        test_blended = (
            nelder_w[0] * test_preds_lgb
            + nelder_w[1] * test_preds_xgb
            + nelder_w[2] * test_preds_cb
            + nelder_w[3] * test_baseline
        )
        try:
            test_blended = self._calibrate_predictions(oof_blended[mask], oof_y[mask], test_blended)
        except Exception:
            logger.exception("Calibration failed — returning uncalibrated predictions")
        test_variance = np.var(
            np.vstack([test_preds_lgb, test_preds_xgb, test_preds_cb]), axis=0
        )
        return test_blended, test_variance

    # ------------------------------------------------------------------
    # Model training helpers
    # ------------------------------------------------------------------

    def _train_lgb(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_te_list: List[np.ndarray],
        feat_names: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        logger.info("  Training LightGBM")
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 127,
            "max_depth": 8,
            "path_smooth": 1.5,
            "min_data_in_leaf": 80,
            "colsample_bytree": 0.7,
            "subsample": 0.7,
            "subsample_freq": 1,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "verbose": -1,
            "n_jobs": -1,
            "seed": _SEED,
        }
        ds_tr = lgb.Dataset(X_tr, label=y_tr, feature_name=feat_names)
        ds_val = lgb.Dataset(X_val, label=y_val, feature_name=feat_names)
        model = lgb.train(
            params,
            ds_tr,
            num_boost_round=2000,
            valid_sets=[ds_val],
            callbacks=[lgb.early_stopping(75, verbose=False)],
        )
        p_val = model.predict(X_val)
        p_te = np.mean([model.predict(x) for x in X_te_list], axis=0)
        return p_val, p_te

    def _train_xgb(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_te_list: List[np.ndarray],
        feat_names: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        logger.info("  Training XGBoost")
        params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "learning_rate": 0.05,
            "max_depth": 8,
            "min_child_weight": 80,
            "colsample_bytree": 0.7,
            "subsample": 0.7,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "n_jobs": -1,
            "seed": _SEED,
        }
        d_tr = xgb.DMatrix(X_tr, label=y_tr, feature_names=feat_names)
        d_val = xgb.DMatrix(X_val, label=y_val, feature_names=feat_names)
        d_te_list = [xgb.DMatrix(x, feature_names=feat_names) for x in X_te_list]
        model = xgb.train(
            params,
            d_tr,
            num_boost_round=2000,
            evals=[(d_val, "val")],
            early_stopping_rounds=75,
            verbose_eval=False,
        )
        p_val = model.predict(d_val)
        p_te = np.mean([model.predict(d) for d in d_te_list], axis=0)
        return p_val, p_te

    def _train_catboost(
        self,
        X_tr_fe: pd.DataFrame,
        y_tr: np.ndarray,
        X_val_fe: pd.DataFrame,
        y_val: np.ndarray,
        X_te_fe_list: List[pd.DataFrame],
        feat_cols: List[str],
        cat_features: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        logger.info("  Training CatBoost")
        X_tr_cb = X_tr_fe[feat_cols].copy().fillna(0.0)
        X_val_cb = X_val_fe[feat_cols].copy().fillna(0.0)
        X_te_cb_list = [x[feat_cols].copy().fillna(0.0) for x in X_te_fe_list]
        pool_tr = Pool(X_tr_cb, label=y_tr, cat_features=cat_features)
        pool_val = Pool(X_val_cb, label=y_val, cat_features=cat_features)
        pool_te_list = [Pool(x, cat_features=cat_features) for x in X_te_cb_list]

        model = CatBoostRegressor(
            iterations=2000,
            learning_rate=0.05,
            depth=8,
            loss_function="RMSE",
            random_seed=_SEED,
            verbose=False,
            task_type="CPU",
            thread_count=-1,
            early_stopping_rounds=75,
        )
        model.fit(pool_tr, eval_set=pool_val)
        p_val = model.predict(pool_val)
        p_te = np.mean([model.predict(p) for p in pool_te_list], axis=0)
        return p_val, p_te

    def _calibrate_predictions(self, oof_pred: np.ndarray, oof_y: np.ndarray, test_pred: np.ndarray) -> np.ndarray:
        """Fit a linear mapper y = a + b * pred on OOF predictions and apply it to test predictions."""
        try:
            model = LinearRegression()
            model.fit(oof_pred.reshape(-1, 1), oof_y)
            a = float(model.intercept_)
            b = float(model.coef_[0])
            logger.info("Calibration: intercept=%.6f scale=%.6f", a, b)
            return a + b * test_pred
        except Exception:
            logger.exception("Calibration failed — returning original predictions")
            return test_pred

    # ------------------------------------------------------------------
    # Ensemble weight optimisation
    # ------------------------------------------------------------------

    @staticmethod
    def _optimize_weights(
        preds_list: List[np.ndarray], y_true: np.ndarray
    ) -> np.ndarray:
        """Find ensemble weights that maximise R² via Nelder-Mead."""

        def objective(w: np.ndarray) -> float:
            w = np.clip(w, 0.0, 1.0)
            w /= w.sum()
            blended = sum(wi * p for wi, p in zip(w, preds_list))
            return -r2_score(y_true, blended)

        init = np.full(len(preds_list), 1.0 / len(preds_list))
        result = minimize(objective, init, method="Nelder-Mead")
        w = np.clip(result.x, 0.0, 1.0)
        return w / w.sum()

    # ------------------------------------------------------------------
    # Pseudo-labelling
    # ------------------------------------------------------------------

    def _extract_pseudo_labels(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        stage1_preds: np.ndarray,
        test_variance: np.ndarray,
    ) -> pd.DataFrame:
        """
        Augment training data with the most confident Stage-1 test predictions.
        Confidence is measured by low cross-model prediction variance.
        """
        threshold = np.percentile(test_variance, _PSEUDO_LABEL_PERCENTILE)
        mask = test_variance <= threshold

        pseudo = test[mask].copy()
        pseudo["demand"] = stage1_preds[mask]

        logger.info(
            "Pseudo-labels selected: %d / %d test rows (bottom-%d%% variance)",
            mask.sum(),
            len(test),
            _PSEUDO_LABEL_PERCENTILE,
        )

        aug = pd.concat([train, pseudo], ignore_index=True)
        parts = aug["timestamp"].str.split(":", expand=True).astype(int)
        aug["absolute_minute"] = aug["day"] * 1440 + parts[0] * 60 + parts[1]
        return aug.sort_values("absolute_minute").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _save_submission(self, test: pd.DataFrame, preds: np.ndarray) -> None:
        output_path = self._output_dir / "FINAL_SUBMISSION.csv"
        pd.DataFrame({"Index": test["Index"], "demand": preds}).to_csv(
            output_path, index=False
        )
        logger.info("Submission saved to: %s", output_path)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    forecaster = TrafficDemandForecaster(
        data_dir=_BASE_DIR / "dataset",
        output_dir=_BASE_DIR,
    )
    forecaster.run()


if __name__ == "__main__":
    main()
