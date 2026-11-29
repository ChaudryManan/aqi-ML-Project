"""
train.py - Next-day PM2.5 forecasting for Pakistani cities.

Run from the project root (folder 'aqi-pakistan'):
    pip install scikit-learn lightgbm matplotlib
    python src\train.py                      # all four cities (per-city AND pooled models)
    python src\train.py --cities lahore      # only Lahore (pooled then = Lahore alone)

What it does
  1. Builds features per city from data/processed/<city>_daily.csv
       - PM2.5 today, lags (1,2,3,7 days), rolling mean/std, 1-day change
       - weather today and TOMORROW's weather (a forecast is available at prediction time)
       - calendar: day-of-year sin/cos, weekday, winter flag
     Target = observed PM2.5 tomorrow.
  2. Two training schemes
       per_city : one model per city
       pooled   : one model for all cities (city one-hot columns as features)
  3. Models: persistence baseline (tomorrow = today), Ridge, gradient boosting (LightGBM).
  4. Walk-forward evaluation: for each test year, train ONLY on earlier data
       2022 (train 2019-21), 2023 (train 2019-22), 2024 (train 2019-23), 2025+ (train 2019-24)
     No random shuffling anywhere.
  5. Prints MAE, RMSE, R2, skill vs persistence, PM2.5 category accuracy, winter vs other MAE.

Outputs (results/): predictions.csv, metrics_overall.csv, lahore_test_2025plus.png
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
    HAVE_LGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAVE_LGBM = False

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
PROC = Path("data/processed")
RES = Path("results")
ALL_CITIES = ["lahore", "islamabad", "karachi", "peshawar"]
TEST_YEARS = [2022, 2023, 2024, 2025]     # 2025 fold = 2025 and later
MIN_TRAIN, MIN_TEST = 200, 20
WINTER_MONTHS = [11, 12, 1, 2]

WEATHER_TODAY = ["temp_mean", "temp_min", "temp_max", "rh_mean", "dew_mean", "precip_sum",
                 "pressure_mean", "cloud_mean", "wind_mean", "gust_max", "radiation_mean",
                 "wd_sin", "wd_cos"]
WEATHER_NEXT = ["temp_mean", "rh_mean", "precip_sum", "wind_mean", "gust_max",
                "pressure_mean", "cloud_mean"]

# PM2.5 category upper bounds in ug/m3 (US EPA categories, 2024 revision as I remember it).
# VERIFY these against EPA's current table before publishing results.
CATEGORY_BOUNDS = [9.0, 35.4, 55.4, 125.4, 225.4]
CATEGORY_NAMES = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy", "Hazardous"]


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def build_features(df):
    """One city's daily table -> feature table. Rows are consecutive calendar days,
    so shift(k) means k days."""
    df = df.sort_values("date").reset_index(drop=True)
    p = df["pm25_interp"]           # used only for LAGS/ROLLING (days before or equal to today)
    f = pd.DataFrame({"city": df["city"], "date": df["date"]})

    # today's value is the OBSERVED one (never an interpolated one: an interpolated day
    # would be computed from tomorrow's value = leakage of the target)
    f["pm25_t0"] = df["pm25"]
    for k in (1, 2, 3, 7):
        f[f"pm25_lag{k}"] = p.shift(k)
    f["pm25_mean3"] = p.rolling(3, min_periods=2).mean()
    f["pm25_mean7"] = p.rolling(7, min_periods=4).mean()
    f["pm25_std7"] = p.rolling(7, min_periods=4).std()
    f["pm25_diff1"] = df["pm25"] - p.shift(1)

    for c in WEATHER_TODAY:
        f[c] = df[c]
    for c in WEATHER_NEXT:
        f[f"next_{c}"] = df[c].shift(-1)
    f["pressure_change"] = df["pressure_mean"].shift(-1) - df["pressure_mean"]

    doy = df["date"].dt.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    f["dow"] = df["date"].dt.dayofweek
    f["is_winter"] = df["date"].dt.month.isin(WINTER_MONTHS).astype(int)

    f["target"] = df["pm25"].shift(-1)      # observed PM2.5 tomorrow
    return f


FEATURES = (["pm25_t0", "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7",
             "pm25_mean3", "pm25_mean7", "pm25_std7", "pm25_diff1"]
            + WEATHER_TODAY + [f"next_{c}" for c in WEATHER_NEXT]
            + ["pressure_change", "doy_sin", "doy_cos", "dow", "is_winter"])


# --------------------------------------------------------------------------- #
# Models and metrics
# --------------------------------------------------------------------------- #
def make_model(name):
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    if HAVE_LGBM:
        return LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                             min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, random_state=42,
                             verbose=-1, importance_type="gain")
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=15, random_state=42)


def category(x):
    x = np.floor(np.asarray(x, dtype=float) * 10 + 1e-9) / 10     # EPA truncates to 0.1
    return np.searchsorted(CATEGORY_BOUNDS, x, side="left")


def summarize(g):
    y, p, base = g["y"].to_numpy(), g["pred"].to_numpy(), g["base"].to_numpy()
    winter = g["date"].dt.month.isin(WINTER_MONTHS).to_numpy()
    cy, cp = category(y), category(p)
    mae = np.mean(np.abs(y - p))
    return {
        "n": len(g),
        "MAE": mae,
        "RMSE": np.sqrt(np.mean((y - p) ** 2)),
        "R2": r2_score(y, p),
        "skill_vs_persist": 1 - mae / np.mean(np.abs(y - base)),
        "cat_acc": np.mean(cy == cp),
        "cat_within1": np.mean(np.abs(cy - cp) <= 1),
        "MAE_winter": np.mean(np.abs(y - p)[winter]) if winter.any() else np.nan,
        "MAE_other": np.mean(np.abs(y - p)[~winter]) if (~winter).any() else np.nan,
    }


# --------------------------------------------------------------------------- #
# Walk-forward evaluation
# --------------------------------------------------------------------------- #
def run_scheme(data, scheme, cities, city_cols):
    out = []
    for year in TEST_YEARS:
        start = pd.Timestamp(year, 1, 1)
        train_all = data[data["date"] < start]
        in_fold = (data["date"].dt.year == year) if year < max(TEST_YEARS) else (data["date"] >= start)
        test_all = data[in_fold]

        if scheme == "pooled":
            groups = [(train_all, test_all)]
            cols = FEATURES + city_cols
        else:
            groups = [(train_all[train_all["city"] == c], test_all[test_all["city"] == c]) for c in cities]
            cols = FEATURES

        for tr, te in groups:
            if len(tr) < MIN_TRAIN or len(te) < MIN_TEST:
                continue
            for name in ("ridge", "gbm"):
                model = make_model(name).fit(tr[cols], tr["target"])
                pred = np.clip(model.predict(te[cols]), 0, None)
                out.append(pd.DataFrame({
                    "city": te["city"].to_numpy(), "date": te["date"].to_numpy(),
                    "fold": year, "scheme": scheme, "model": name,
                    "y": te["target"].to_numpy(), "pred": pred, "base": te["pm25_t0"].to_numpy()}))
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", default=ALL_CITIES, choices=ALL_CITIES)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    cities = args.cities
    RES.mkdir(exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)

    print(f"Gradient boosting engine: {'LightGBM' if HAVE_LGBM else 'sklearn HistGradientBoosting (pip install lightgbm for LightGBM)'}")

    # ---- build the supervised table ----
    frames = [build_features(pd.read_csv(PROC / f"{c}_daily.csv", parse_dates=["date"])) for c in cities]
    data = pd.concat(frames, ignore_index=True)
    data = data[data["pm25_t0"].notna() & data["target"].notna()].reset_index(drop=True)
    city_cols = []
    for c in cities:
        data[f"city_{c}"] = (data["city"] == c).astype(float)
        city_cols.append(f"city_{c}")

    yr = data["date"].dt.year
    print("\nUsable rows (today observed AND tomorrow observed):")
    print(pd.DataFrame({"total": data.groupby("city").size(),
                        "train<=2023": data[yr <= 2023].groupby("city").size(),
                        "2024": data[yr == 2024].groupby("city").size(),
                        "2025+": data[yr >= 2025].groupby("city").size()}).fillna(0).astype(int).to_string())

    # ---- evaluate ----
    preds = pd.concat([run_scheme(data, "per_city", cities, city_cols),
                       run_scheme(data, "pooled", cities, city_cols)], ignore_index=True)
    base = preds[(preds["scheme"] == "per_city") & (preds["model"] == "ridge")].copy()
    base["model"], base["scheme"], base["pred"] = "persistence", "baseline", base["base"]
    preds = pd.concat([preds, base], ignore_index=True)
    preds.to_csv(RES / "predictions.csv", index=False)

    rows = []
    for (city, scheme, model), g in preds.groupby(["city", "scheme", "model"]):
        rows.append({"city": city, "scheme": scheme, "model": model, **summarize(g)})
    overall = pd.DataFrame(rows).sort_values(["city", "MAE"]).reset_index(drop=True)
    overall.to_csv(RES / "metrics_overall.csv", index=False)

    n_years = f"{TEST_YEARS[0]}-{TEST_YEARS[-1]}+"
    print(f"\n=== Results, all walk-forward test folds combined ({n_years}) ===")
    print("(skill_vs_persist > 0 means better than 'tomorrow = today'; cat_acc = correct PM2.5 category)\n")
    print(overall.round(3).to_string(index=False))

    print("\n=== Best model per city (lowest MAE, excluding persistence) ===")
    best = overall[overall["model"] != "persistence"].sort_values("MAE").groupby("city").head(1)
    print(best[["city", "scheme", "model", "MAE", "RMSE", "R2", "skill_vs_persist", "cat_acc"]]
          .round(3).to_string(index=False))

    print("\n=== MAE by test year (gbm vs persistence) ===")
    preds["abs_err"] = (preds["y"] - preds["pred"]).abs()
    pf = (preds[preds["model"].isin(["gbm", "persistence"])]
          .groupby(["city", "scheme", "model", "fold"])["abs_err"].mean().unstack("fold").round(1))
    print(pf.to_string())

    # ---- feature importance ----
    if HAVE_LGBM:
        print("\n=== Top features (LightGBM gain %, trained on each city's full data) ===")
        for c in cities:
            d = data[data["city"] == c]
            m = make_model("gbm").fit(d[FEATURES], d["target"])
            imp = pd.Series(m.feature_importances_, index=FEATURES)
            imp = (100 * imp / imp.sum()).sort_values(ascending=False).head(8).round(1)
            print(f"  {c}: " + ", ".join(f"{k} {v}" for k, v in imp.items()))

    # ---- plot: Lahore 2025+ ----
    if not args.no_plot and "lahore" in cities:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            lg = overall[(overall["city"] == "lahore") & (overall["model"] == "gbm")].sort_values("MAE")
            if len(lg):
                scheme = lg.iloc[0]["scheme"]
                sel = preds[(preds["city"] == "lahore") & (preds["fold"] == max(TEST_YEARS))]
                gb = sel[(sel["model"] == "gbm") & (sel["scheme"] == scheme)].sort_values("date")
                fig, ax = plt.subplots(figsize=(13, 4.5))
                ax.plot(gb["date"], gb["y"], ".-", label="actual", lw=1)
                ax.plot(gb["date"], gb["pred"], ".-", label=f"gbm ({scheme})", lw=1)
                ax.plot(gb["date"], gb["base"], label="persistence", lw=0.8, alpha=0.6)
                ax.set_ylabel("PM2.5 (ug/m3)")
                ax.set_title("Lahore: next-day PM2.5, 2025 onward (model trained on earlier data only)")
                ax.legend()
                fig.tight_layout()
                fig.savefig(RES / "lahore_test_2025plus.png", dpi=130)
                print(f"\nSaved plot: {RES / 'lahore_test_2025plus.png'}")
        except ImportError:
            print("\n(matplotlib not installed; skipped plot)")

    print(f"\nSaved: {RES / 'predictions.csv'}, {RES / 'metrics_overall.csv'}")


if __name__ == "__main__":
    main()