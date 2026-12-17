from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCORER_RESULTS = ROOT / "scorer_results"

HOLDOUT_CUTOFF = pd.Timestamp("2025-10-01")
MIN_CLEAN_RPM = 1.2
MAX_CLEAN_RPM = 4.0
ROUTE_SMOOTHING = 15.0


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate pairs."""
    earth_radius_miles = 3958.8
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(a))


def build_city_coords(frames: list[pd.DataFrame]) -> dict[str, tuple[float, float]]:
    """Build deterministic city -> (lat, lon) lookup from available coordinate columns."""
    coords: dict[str, tuple[float, float]] = {}
    for frame in frames:
        for city_col, lat_col, lon_col in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            if {city_col, lat_col, lon_col}.issubset(frame.columns):
                pairs = frame[[city_col, lat_col, lon_col]].dropna().drop_duplicates(subset=[city_col])
                for row in pairs.itertuples(index=False):
                    coords.setdefault(str(row[0]), (float(row[1]), float(row[2])))
    return coords


def build_daily_market_index(
    train_df: pd.DataFrame,
    other_frames: list[pd.DataFrame],
) -> tuple[dict[str, float], Ridge]:
    """Denoise daily market_index via per-date means, with a harmonic fallback model."""
    daily_series = []
    for frame in [train_df, *other_frames]:
        if {"date", "market_index"}.issubset(frame.columns):
            daily_series.append(frame.groupby("date")["market_index"].mean().dropna())
    combined = pd.concat(daily_series).groupby(level=0).mean()
    daily_map = {str(k): float(v) for k, v in combined.items()}

    # Harmonic fallback in case any future/inference date has zero market_index rows.
    tr_daily = train_df.groupby("date")["market_index"].mean().dropna().reset_index()
    dt = pd.to_datetime(tr_daily["date"])
    doy = dt.dt.dayofyear.to_numpy()
    dow = dt.dt.dayofweek.to_numpy()
    X_mi = np.column_stack([
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        np.sin(4 * np.pi * doy / 365.25),
        np.cos(4 * np.pi * doy / 365.25),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
    ])
    mi_fallback = Ridge(alpha=0.1).fit(X_mi, tr_daily["market_index"].to_numpy())
    return daily_map, mi_fallback


def clean_and_engineer(
    frame: pd.DataFrame,
    city_coords: dict[str, tuple[float, float]],
    daily_mi: dict[str, float],
    mi_fallback: Ridge,
    weight_median: float,
) -> pd.DataFrame:
    """Fix sign-flipped weights, missing coordinates/market_index, and engineer temporal/spatial features."""
    out = frame.copy()
    out["date_str"] = out["date"].astype(str)
    out["dt"] = pd.to_datetime(out["date_str"], errors="coerce")
    out["doy"] = out["dt"].dt.dayofyear.astype(float)
    out["dow"] = out["dt"].dt.dayofweek.astype(int)
    out["month"] = out["dt"].dt.month.astype(int)
    out["dom"] = out["dt"].dt.day.astype(int)

    # Fix negative-weight sign corruptions (~0.6% of rows) and impute missing weights.
    out["weight_clean"] = pd.to_numeric(out["weight"], errors="coerce").abs().fillna(weight_median)

    # Populate missing lat/lon from deterministic city lookup (fixes December chart inputs).
    for prefix in ("pickup", "delivery"):
        lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
        if lat_col not in out:
            out[lat_col] = np.nan
        if lon_col not in out:
            out[lon_col] = np.nan
        mapped_lat = out[prefix].map(lambda c: city_coords.get(str(c), (np.nan, np.nan))[0])
        mapped_lon = out[prefix].map(lambda c: city_coords.get(str(c), (np.nan, np.nan))[1])
        out[lat_col] = out[lat_col].fillna(mapped_lat)
        out[lon_col] = out[lon_col].fillna(mapped_lon)

    # Denoised daily market_index with harmonic fallback.
    mapped_mi = out["date_str"].map(daily_mi)
    missing_mi = mapped_mi.isna()
    if missing_mi.any():
        doy = out.loc[missing_mi, "doy"].to_numpy()
        dow = out.loc[missing_mi, "dow"].to_numpy()
        X_fb = np.column_stack([
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
            np.sin(4 * np.pi * doy / 365.25),
            np.cos(4 * np.pi * doy / 365.25),
            np.sin(2 * np.pi * dow / 7.0),
            np.cos(2 * np.pi * dow / 7.0),
        ])
        mapped_mi.loc[missing_mi] = mi_fallback.predict(X_fb)
    out["mi_daily"] = mapped_mi.astype(float)

    out["haversine_miles"] = haversine_miles(
        out["pickup_lat"].to_numpy(),
        out["pickup_lon"].to_numpy(),
        out["delivery_lat"].to_numpy(),
        out["delivery_lon"].to_numpy(),
    )
    out["detour_ratio"] = out["distance"] / np.clip(out["haversine_miles"], 1.0, None)
    out["route"] = out["pickup"].astype(str) + " -> " + out["delivery"].astype(str)

    # Quarter-end shipping ramp in March, June, September, and December.
    out["q_end_ramp"] = np.where(out["month"].isin([3, 6, 9, 12]), out["dom"] / 31.0, 0.0)
    out["sin1"] = np.sin(2.0 * np.pi * out["doy"] / 365.25)
    out["cos1"] = np.cos(2.0 * np.pi * out["doy"] / 365.25)
    return out


def filter_clean_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude ~1.4% corrupted target outlier rows so model fits reflect true rate mechanics."""
    rpm = df["posted_rate"] / df["distance"]
    mask = (rpm >= MIN_CLEAN_RPM) & (rpm <= MAX_CLEAN_RPM)
    return df.loc[mask].copy()


def _linear_design_matrix(df: pd.DataFrame, columns_template: list[str] | None = None) -> pd.DataFrame:
    X = pd.get_dummies(df[["equipment", "pickup", "delivery"]], drop_first=True).astype(float)
    dist = df["distance"].to_numpy(dtype=float)
    for eq in ("Flatbed", "Reefer"):
        col = f"equipment_{eq}"
        if col in X:
            X[f"{col}_dist"] = X[col] * dist
            X[f"{col}_invd"] = X[col] / dist
    X["distance"] = dist
    X["inv_dist"] = 1.0 / dist
    X["log_dist"] = np.log(dist)
    X["weight_clean"] = df["weight_clean"].to_numpy(dtype=float)
    X["weight_invd"] = X["weight_clean"] / dist
    X["mi_daily"] = df["mi_daily"].to_numpy(dtype=float)
    X["doy"] = df["doy"].to_numpy(dtype=float)
    X["sin1"] = df["sin1"].to_numpy(dtype=float)
    X["cos1"] = df["cos1"].to_numpy(dtype=float)
    X["q_end_ramp"] = df["q_end_ramp"].to_numpy(dtype=float)
    dow = df["dow"].to_numpy()
    for d in range(1, 7):
        X[f"dow_{d}"] = (dow == d).astype(float)
    if columns_template is not None:
        X = X.reindex(columns=columns_template, fill_value=0.0)
    return X


class HybridFreightModel:
    """Two-stage RPM model: temporal/interaction Ridge + residual HGB with OOF route encoding."""

    HGB_COLS = [
        "distance",
        "haversine_miles",
        "detour_ratio",
        "weight_clean",
        "mi_daily",
        "dow",
        "equipment_id",
        "pickup_id",
        "delivery_id",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "route_te",
    ]

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.linear_cols_: list[str] = []
        self.linear_model_ = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
        self.cat_encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.route_te_map_: dict[str, float] = {}
        self.hgb_model_ = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=1.0,
            categorical_features=[6, 7, 8],
            random_state=random_state,
        )

    def fit(self, df: pd.DataFrame) -> HybridFreightModel:
        rpm = (df["posted_rate"] / df["distance"]).to_numpy(dtype=float)
        X_lin = _linear_design_matrix(df)
        self.linear_cols_ = list(X_lin.columns)
        self.linear_model_.fit(X_lin, rpm)
        res = rpm - self.linear_model_.predict(X_lin)

        # Out-of-fold smoothed route residual encoding avoids target leakage on training rows.
        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        route_te_oof = np.zeros(len(df), dtype=float)
        tmp = pd.DataFrame({"route": df["route"].to_numpy(), "res": res})
        for tr_idx, va_idx in kf.split(df):
            grp = tmp.iloc[tr_idx].groupby("route")["res"].agg(["sum", "count"])
            te = grp["sum"] / (grp["count"] + ROUTE_SMOOTHING)
            route_te_oof[va_idx] = tmp.iloc[va_idx]["route"].map(te).fillna(0.0).to_numpy()

        grp_all = tmp.groupby("route")["res"].agg(["sum", "count"])
        te_all = grp_all["sum"] / (grp_all["count"] + ROUTE_SMOOTHING)
        self.route_te_map_ = {str(k): float(v) for k, v in te_all.items()}

        cat_encoded = self.cat_encoder_.fit_transform(df[["equipment", "pickup", "delivery"]])
        hgb_frame = self._build_hgb_frame(df, cat_encoded, route_te_oof)
        self.hgb_model_.fit(hgb_frame, res)
        return self

    def _build_hgb_frame(
        self,
        df: pd.DataFrame,
        cat_encoded: np.ndarray,
        route_te: np.ndarray,
    ) -> pd.DataFrame:
        out = pd.DataFrame({
            "distance": df["distance"].to_numpy(dtype=float),
            "haversine_miles": df["haversine_miles"].to_numpy(dtype=float),
            "detour_ratio": df["detour_ratio"].to_numpy(dtype=float),
            "weight_clean": df["weight_clean"].to_numpy(dtype=float),
            "mi_daily": df["mi_daily"].to_numpy(dtype=float),
            "dow": df["dow"].to_numpy(dtype=float),
            "equipment_id": cat_encoded[:, 0],
            "pickup_id": cat_encoded[:, 1],
            "delivery_id": cat_encoded[:, 2],
            "pickup_lat": df["pickup_lat"].to_numpy(dtype=float),
            "pickup_lon": df["pickup_lon"].to_numpy(dtype=float),
            "delivery_lat": df["delivery_lat"].to_numpy(dtype=float),
            "delivery_lon": df["delivery_lon"].to_numpy(dtype=float),
            "route_te": route_te,
        })
        return out[self.HGB_COLS]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X_lin = _linear_design_matrix(df, self.linear_cols_)
        pred_lin_rpm = self.linear_model_.predict(X_lin)
        cat_encoded = self.cat_encoder_.transform(df[["equipment", "pickup", "delivery"]])
        route_te = df["route"].map(self.route_te_map_).fillna(0.0).to_numpy(dtype=float)
        hgb_frame = self._build_hgb_frame(df, cat_encoded, route_te)
        pred_rpm = pred_lin_rpm + self.hgb_model_.predict(hgb_frame)
        return np.clip(pred_rpm * df["distance"].to_numpy(dtype=float), 1.0, None)


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
    }


def load_prepared_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_train = pd.read_csv(DATA / "train_test.csv")
    raw_val = pd.read_csv(DATA / "validation.csv")
    raw_dec = pd.read_csv(DATA / "december_chart_inputs.csv")

    city_coords = build_city_coords([raw_train, raw_val])
    daily_mi, mi_fallback = build_daily_market_index(raw_train, [raw_val])
    weight_median = float(pd.to_numeric(raw_train["weight"], errors="coerce").abs().median())

    train = clean_and_engineer(raw_train, city_coords, daily_mi, mi_fallback, weight_median)
    validation = clean_and_engineer(raw_val, city_coords, daily_mi, mi_fallback, weight_median)
    december = clean_and_engineer(raw_dec, city_coords, daily_mi, mi_fallback, weight_median)
    return train, validation, december


def benchmark() -> pd.DataFrame:
    train, _, _ = load_prepared_datasets()
    train_part_raw = train.loc[train["dt"] < HOLDOUT_CUTOFF].copy()
    holdout_raw = train.loc[train["dt"] >= HOLDOUT_CUTOFF].copy()

    train_clean = filter_clean_training_rows(train_part_raw)
    holdout_clean = filter_clean_training_rows(holdout_raw)

    # Baseline clean models predicting RPM on the clean temporal split (no quote_signal trap).
    cat_cols = ["equipment", "pickup", "delivery"]
    num_cols = [
        "distance",
        "haversine_miles",
        "detour_ratio",
        "weight_clean",
        "mi_daily",
        "dow",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]
    base_cols = num_cols + cat_cols

    ridge_rpm = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])),
        ("model", Ridge(alpha=10.0)),
    ])
    ridge_rpm.fit(train_clean[base_cols], train_clean["posted_rate"] / train_clean["distance"])
    ridge_pred_clean = np.clip(ridge_rpm.predict(holdout_clean[base_cols]) * holdout_clean["distance"].to_numpy(), 1.0, None)
    ridge_pred_raw = np.clip(ridge_rpm.predict(holdout_raw[base_cols]) * holdout_raw["distance"].to_numpy(), 1.0, None)

    hgb_rpm = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ])),
        ("model", HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=350,
            max_leaf_nodes=63,
            l2_regularization=1.0,
            categorical_features=[len(num_cols), len(num_cols) + 1, len(num_cols) + 2],
            random_state=42,
        )),
    ])
    hgb_rpm.fit(train_clean[base_cols], train_clean["posted_rate"] / train_clean["distance"])
    hgb_pred_clean = np.clip(hgb_rpm.predict(holdout_clean[base_cols]) * holdout_clean["distance"].to_numpy(), 1.0, None)
    hgb_pred_raw = np.clip(hgb_rpm.predict(holdout_raw[base_cols]) * holdout_raw["distance"].to_numpy(), 1.0, None)

    et_rpm = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])),
        ("model", ExtraTreesRegressor(
            n_estimators=180,
            min_samples_leaf=3,
            max_features=0.8,
            n_jobs=-1,
            random_state=42,
        )),
    ])
    et_rpm.fit(train_clean[base_cols], train_clean["posted_rate"] / train_clean["distance"])
    et_pred_clean = np.clip(et_rpm.predict(holdout_clean[base_cols]) * holdout_clean["distance"].to_numpy(), 1.0, None)
    et_pred_raw = np.clip(et_rpm.predict(holdout_raw[base_cols]) * holdout_raw["distance"].to_numpy(), 1.0, None)

    hybrid = HybridFreightModel(random_state=42).fit(train_clean)
    hybrid_pred_clean = hybrid.predict(holdout_clean)
    hybrid_pred_raw = hybrid.predict(holdout_raw)

    rows = []
    for name, p_clean, p_raw in [
        ("Ridge (Clean RPM)", ridge_pred_clean, ridge_pred_raw),
        ("Extra Trees (Clean RPM)", et_pred_clean, et_pred_raw),
        ("HistGradientBoosting (Clean RPM)", hgb_pred_clean, hgb_pred_raw),
        ("Hybrid Temporal Ridge + Residual HGB", hybrid_pred_clean, hybrid_pred_raw),
    ]:
        m_clean = compute_metrics(holdout_clean["posted_rate"].to_numpy(), p_clean)
        m_raw = compute_metrics(holdout_raw["posted_rate"].to_numpy(), p_raw)
        rows.append({
            "model": name,
            "clean_mae": m_clean["mae"],
            "clean_rmse": m_clean["rmse"],
            "clean_r2": m_clean["r2"],
            "raw_mae": m_raw["mae"],
            "raw_rmse": m_raw["rmse"],
            "raw_r2": m_raw["r2"],
        })
        print(
            f"{name:38s} | Clean: MAE=${m_clean['mae']:.2f} RMSE=${m_clean['rmse']:.2f} R2={m_clean['r2']:.5f}"
            f" | Raw: MAE=${m_raw['mae']:.2f} RMSE=${m_raw['rmse']:.2f} R2={m_raw['r2']:.4f}"
        )

    SCORER_RESULTS.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(rows)
    (SCORER_RESULTS / "benchmark_metrics.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )
    return results_df


def fit_and_predict() -> None:
    train, validation, december = load_prepared_datasets()
    clean_train = filter_clean_training_rows(train)
    print(
        f"Training HybridFreightModel on {len(clean_train):,} clean rows "
        f"(filtered {len(train) - len(clean_train):,} corrupted rate outliers from {len(train):,} total)."
    )

    model = HybridFreightModel(random_state=42).fit(clean_train)

    val_preds = model.predict(validation)
    submitted = pd.DataFrame({
        "load_id": validation["load_id"].astype(str),
        "predicted_rate": val_preds,
    })
    submitted.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec_preds = model.predict(december)
    dec_output = pd.read_csv(DATA / "december_chart_inputs.csv")
    dec_output["predicted_rate"] = dec_preds
    dec_output.to_csv(DATA / "december_chart_inputs.csv", index=False)

    print(submitted.head().to_string(index=False))
    print(f"Wrote {len(submitted):,} validation predictions.")
    print(
        f"Wrote 31 December predictions "
        f"(range: ${dec_preds.min():.2f} to ${dec_preds.max():.2f}, mean: ${dec_preds.mean():.2f})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Freight rate prediction training and benchmarking.")
    parser.add_argument("--benchmark", action="store_true", help="Run October 2025 out-of-time benchmark.")
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    else:
        fit_and_predict()


if __name__ == "__main__":
    main()
