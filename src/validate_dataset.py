"""
validate_dataset.py - Check that the processed PM2.5 + weather tables are correct.

Run from the project root (folder 'aqi-pakistan'):
    python src\validate_dataset.py

It recomputes things independently from the raw files and compares them with
data/processed/<city>_daily.csv.  Every check prints PASS, WARN or FAIL.
Copy the whole output and send it back.
"""
import numpy as np
import pandas as pd
from pathlib import Path

PROC = Path("data/processed")
RAW_W = Path("data/raw/weather/pk_weather_hourly.parquet")
RAW_D = Path("data/raw/openaq/pk_daily.csv")
TZ = "Asia/Karachi"
CITIES = ["lahore", "islamabad", "karachi", "peshawar"]
PRIMARY = {"lahore": 8664, "islamabad": 8634, "karachi": 8156, "peshawar": 8088}
PAIRS = [("lahore", 8664, 1894641), ("lahore", 1894641, 4515157), ("islamabad", 8634, 233470)]
WEATHER_COLS = ["temp_mean", "temp_min", "temp_max", "rh_mean", "dew_mean", "precip_sum",
                "pressure_mean", "cloud_mean", "wind_mean", "gust_max", "radiation_mean",
                "wd_sin", "wd_cos"]

results = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    results.append(bool(ok))


def warn(name, detail=""):
    print(f"  [WARN] {name} {detail}")


def main():
    pd.set_option("display.width", 200)
    w = pd.read_parquet(RAW_W)
    w["local"] = w["time"].dt.tz_convert(TZ)
    w["date"] = w["local"].dt.tz_localize(None).dt.normalize()
    w["hour"] = w["local"].dt.hour
    raw = pd.read_csv(RAW_D, parse_dates=["date"])

    print("== Raw hourly weather ==")
    for city in CITIES:
        wc = w[w["city"] == city].sort_values("time")
        check(f"{city}: hourly timestamps unique and continuous",
              wc["time"].is_unique and (wc["time"].diff().dropna() == pd.Timedelta(hours=1)).all(),
              f"({len(wc)} rows, {wc['time'].min():%Y-%m-%d} to {wc['time'].max():%Y-%m-%d})")

    for city in CITIES:
        print(f"\n== {city.upper()} ==")
        df = pd.read_csv(PROC / f"{city}_daily.csv", parse_dates=["date"])
        wc = w[w["city"] == city]

        # 1. calendar
        check("dates unique and continuous (one row per day)",
              df["date"].is_unique and (df["date"].diff().dropna() == pd.Timedelta(days=1)).all(),
              f"({df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}, {len(df)} days)")

        # 2. value ranges
        pm = df["pm25"].dropna()
        check("pm25 within 0-800", pm.between(0, 800).all(), f"(min {pm.min():.1f}, max {pm.max():.1f})")
        check("temperature plausible (-15 to 50 C)", df["temp_mean"].dropna().between(-15, 50).all())
        check("humidity 0-100", df["rh_mean"].dropna().between(0, 100).all())
        check("pressure 850-1100 hPa", df["pressure_mean"].dropna().between(850, 1100).all())
        check("precipitation never negative", (df["precip_sum"].dropna() >= 0).all())
        check("wind direction components within [-1, 1]",
              df["wd_sin"].dropna().abs().le(1).all() and df["wd_cos"].dropna().abs().le(1).all())

        # 3. weather merge completeness
        miss = df[WEATHER_COLS].isna().any(axis=1)
        if miss.any():
            first_miss = df.loc[miss, "date"].min()
            tail_only = first_miss >= df["date"].max() - pd.Timedelta(days=10)
            check("weather missing only in the last ~10 days (archive lag)", tail_only,
                  f"({int(miss.sum())} days missing, from {first_miss:%Y-%m-%d})")
        else:
            check("no missing weather values", True)

        # 4. independent recomputation of daily weather
        hours = wc.groupby("date").size()
        has_wx = df.dropna(subset=["temp_mean"])
        partial = hours[hours < 24].index
        bad_partial = has_wx[has_wx["date"].isin(partial)]
        check("no daily weather built from a partial (<24 h) day", len(bad_partial) == 0,
              f"({len(bad_partial)} such days, e.g. {list(bad_partial['date'].dt.strftime('%Y-%m-%d').head(3))})")
        rng = np.random.default_rng(0)
        sample = has_wx[~has_wx["date"].isin(partial)].sample(min(8, len(has_wx)), random_state=0)
        ok = True
        for _, row in sample.iterrows():
            sub = wc[wc["date"] == row["date"]]
            ok &= np.isclose(sub["temperature_2m"].mean(), row["temp_mean"], atol=1e-6)
            ok &= np.isclose(sub["precipitation"].sum(), row["precip_sum"], atol=1e-6)
            ok &= np.isclose(sub["wind_speed_10m"].mean(), row["wind_mean"], atol=1e-6)
            ok &= np.isclose(sub["wind_gusts_10m"].max(), row["gust_max"], atol=1e-6)
        check("8 random days: weather values match recomputation from raw hourly data", ok)

        # 5. timezone alignment: the hottest hour of the day should be in the afternoon (local time)
        peak = wc.loc[wc.groupby("date")["temperature_2m"].idxmax()]["hour"]
        med = float(peak.median())
        check("hottest hour of the day is in the afternoon, local time (12-17)", 12 <= med <= 17,
              f"(median hottest hour = {med:.0f}:00; a UTC mix-up would show about 8-11)")

        # 6. PM2.5 against the raw daily file
        pid = PRIMARY[city]
        r = raw[raw["location_id"] == pid].drop_duplicates("date").set_index("date")["pm25"]
        src = pd.to_numeric(df["pm25_source"], errors="coerce")
        j = df[src == pid].set_index("date")["pm25"]
        diff = (j - r.reindex(j.index)).abs()
        check(f"main-station PM2.5 equals raw daily value (station {pid})",
              len(j) > 0 and diff.max() < 1e-6, f"({len(j)} days compared)")
        check("pm25_interp equals pm25 wherever pm25 exists",
              np.allclose(df.loc[df["pm25"].notna(), "pm25_interp"], df.loc[df["pm25"].notna(), "pm25"]))

        # 7. interpolation only inside short gaps
        isna = df["pm25"].isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("size").where(isna)
        bad = df["pm25_interpolated"] & (run_len > 2)
        check("interpolation only fills gaps of 2 days or less", int(bad.sum()) == 0,
              f"({int(bad.sum())} days were filled inside longer gaps)")

        # 8. seasonality sanity
        m = df.groupby(df["date"].dt.month)[["pm25", "temp_mean"]].mean().round(1)
        print("  Monthly means (PM2.5 should be highest in winter, temperature in May-July):")
        print("  " + m.T.to_string().replace("\n", "\n  "))
        if city != "karachi":
            check("PM2.5 peaks in Oct-Feb", int(m["pm25"].idxmax()) in (10, 11, 12, 1, 2))
        else:
            warn("Karachi PM2.5 peak month", f"(peak = month {int(m['pm25'].idxmax())}; Karachi is less seasonal)")
        check("temperature peaks in May-July", int(m["temp_mean"].idxmax()) in (5, 6, 7))
        corr = df[["pm25", "wind_mean", "precip_sum", "temp_mean", "rh_mean", "pressure_mean"]].corr()["pm25"].round(2)
        print("  Correlation with PM2.5:", corr.drop("pm25").to_dict())
        if corr["wind_mean"] >= 0:
            warn("wind and PM2.5 are not negatively correlated", "(unusual, look at the data)")

        # 9. mix of stations
        if df["pm25_source"].nunique() > 1:
            t = (df.dropna(subset=["pm25"]).assign(year=lambda x: x["date"].dt.year)
                 .groupby(["year", "pm25_source"])["pm25"].agg(["count", "mean"]).round(1))
            print("  PM2.5 by year and source station (look for jumps where the source changes):")
            print("  " + t.to_string().replace("\n", "\n  "))

        # 10. usable supervised rows (today known, tomorrow observed)
        usable = df["pm25_interp"].notna() & df["pm25"].shift(-1).notna()
        yr = df["date"].dt.year
        print(f"  Usable rows (features today, target tomorrow): total {int(usable.sum())} | "
              f"train 2019-2023: {int((usable & (yr <= 2023)).sum())} | "
              f"val 2024: {int((usable & (yr == 2024)).sum())} | "
              f"test 2025+: {int((usable & (yr >= 2025)).sum())}")

    # calibration by season (winter vs rest)
    print("\n== Calibration slopes by season (main = a + slope * extra) ==")
    for city, main_id, extra_id in PAIRS:
        a = raw[raw["location_id"] == main_id].drop_duplicates("date").set_index("date")["pm25"]
        b = raw[raw["location_id"] == extra_id].drop_duplicates("date").set_index("date")["pm25"]
        both = pd.concat([a, b], axis=1, keys=["main", "extra"]).dropna()
        winter = both.index.month.isin([11, 12, 1, 2])
        out = {}
        for label, sel in (("winter", winter), ("other", ~winter), ("all", np.ones(len(both), bool))):
            sub = both[sel]
            out[label] = (round(float(np.polyfit(sub["extra"], sub["main"], 1)[0]), 2), len(sub)) if len(sub) >= 15 else (None, len(sub))
        print(f"  {city} {main_id} vs {extra_id}: slope, days -> {out}")
        s_w, s_o = out["winter"][0], out["other"][0]
        if s_w and s_o and abs(s_w - s_o) / max(s_w, s_o) > 0.25:
            warn("slope differs a lot between winter and other months",
                 "(one linear correction may not fit all seasons)")

    n_fail = results.count(False)
    print(f"\n==== {len(results) - n_fail} checks passed, {n_fail} FAILED ====")


if __name__ == "__main__":
    main()