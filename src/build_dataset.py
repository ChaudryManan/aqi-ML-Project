"""
build_dataset.py - Merge OpenAQ PM2.5 + Open-Meteo weather into clean daily tables per city.

Run from the project root (folder 'aqi-pakistan'):
    python src\build_dataset.py

Needs (already created by your earlier scripts):
    data/raw/openaq/pk_daily.csv
    data/raw/weather/pk_weather_hourly.parquet

What it does, per city:
  1. Cleans each station's daily PM2.5 (impossible values, stuck-sensor runs).
  2. Merges stations: the first station is the main series; later stations fill its gaps
     ONLY after being calibrated to it on the days they overlap (linear fit), and only if
     the two stations agree well (correlation check).
  3. Builds a complete daily calendar so gaps are explicit.
  4. Interpolates very short gaps (<= 2 days) into a SEPARATE column (pm25_interp);
     the observed pm25 column is never altered, so targets stay honest.
  5. Aggregates hourly weather to local (Asia/Karachi) days and merges it.

Outputs (data/processed/):
    <city>_daily.csv            model-ready daily table for each city
    pk_model_daily.csv          all cities stacked
    calibration_report.csv      how each extra station compared with the main one
    winter_coverage.csv         valid PM2.5 days per winter season (Nov-Feb) per city
"""
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
# Stations per city, in priority order: first = main series, the rest only fill gaps.
STATIONS = {
    "lahore":    [8664, 1894641, 4515157],   # US Post, Lahore, Barki
    "islamabad": [8634, 233470, 4515644],    # US Post, Islamabad, F-7
    "karachi":   [8156],
    "peshawar":  [8088],
}
LOCAL_TZ = "Asia/Karachi"
MAX_DAILY_PM25 = 800        # daily mean above this is treated as a sensor error
STUCK_RUN_DAYS = 4          # this many identical daily values in a row = stuck sensor
MIN_OVERLAP_DAYS = 30       # need at least this many shared days to calibrate a station
MIN_CORR = 0.85             # extra station must correlate at least this well with the main one
MAX_INTERP_GAP = 2          # only gaps up to this many days are interpolated

DAILY_CSV = Path("data/raw/openaq/pk_daily.csv")
WEATHER = Path("data/raw/weather/pk_weather_hourly.parquet")
OUT = Path("data/processed")


# --------------------------------------------------------------------------- #
def clean_series(s):
    """Remove impossible values and stuck-sensor runs from a daily PM2.5 series."""
    s = s.copy()
    s[(s < 0) | (s > MAX_DAILY_PM25)] = np.nan
    grp = (s != s.shift()).cumsum()
    run = s.groupby(grp).transform("size")
    s[(run >= STUCK_RUN_DAYS) & s.notna()] = np.nan
    return s


def interpolate_short_gaps(s, max_gap):
    """Linearly interpolate ONLY gaps that are max_gap days or shorter, and only between
    two real values. (pandas' interpolate(limit=N) would also fill the first N days of a
    longer gap, which is wrong.)"""
    filled = s.interpolate(limit_area="inside")
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("size")
    return s.where(~(isna & (run_len <= max_gap)), filled)


def merge_stations(city, station_ids, daily, report):
    """Return (merged_series, source_series) for one city."""
    series = {}
    for sid in station_ids:
        d = daily[daily["location_id"] == sid].drop_duplicates("date").set_index("date")["pm25"]
        series[sid] = clean_series(d) if len(d) else d

    first = series[station_ids[0]]
    start = min(s.index.min() for s in series.values() if len(s))
    end = max(s.index.max() for s in series.values() if len(s))
    idx = pd.date_range(start, end, freq="D")

    merged = first.reindex(idx)
    source = pd.Series(np.where(merged.notna(), str(station_ids[0]), ""), index=idx)

    for sid in station_ids[1:]:
        s = series[sid].reindex(idx)
        both = merged.notna() & s.notna()
        n = int(both.sum())
        row = {"city": city, "station": sid, "overlap_days": n,
               "corr": np.nan, "slope": np.nan, "intercept": np.nan,
               "days_added": 0, "used": False}
        if n >= MIN_OVERLAP_DAYS:
            r = float(np.corrcoef(s[both], merged[both])[0, 1])
            slope, intercept = np.polyfit(s[both], merged[both], 1)
            row.update(corr=round(r, 3), slope=round(slope, 3), intercept=round(intercept, 2))
            if r >= MIN_CORR:
                calibrated = (intercept + slope * s).clip(lower=0)
                fill = merged.isna() & s.notna()
                merged[fill] = calibrated[fill]
                source[fill] = str(sid)
                row.update(days_added=int(fill.sum()), used=True)
        report.append(row)
    return merged, source


def daily_weather(w):
    """Aggregate hourly weather to local calendar days."""
    w = w.copy()
    w["date"] = w["time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.normalize()
    rad = np.deg2rad(w["wind_direction_10m"])
    w["wd_sin"], w["wd_cos"] = np.sin(rad), np.cos(rad)
    out = w.groupby(["city", "date"]).agg(
        temp_mean=("temperature_2m", "mean"),
        temp_min=("temperature_2m", "min"),
        temp_max=("temperature_2m", "max"),
        rh_mean=("relative_humidity_2m", "mean"),
        dew_mean=("dew_point_2m", "mean"),
        precip_sum=("precipitation", "sum"),
        pressure_mean=("surface_pressure", "mean"),
        cloud_mean=("cloud_cover", "mean"),
        wind_mean=("wind_speed_10m", "mean"),
        gust_max=("wind_gusts_10m", "max"),
        radiation_mean=("shortwave_radiation", "mean"),
        wd_sin=("wd_sin", "mean"),
        wd_cos=("wd_cos", "mean"),
        n_hours=("time", "count"),
    ).reset_index()
    # the first/last local day of the download is only partly covered (UTC vs local time):
    # a daily mean/sum built from those few hours would be wrong, so leave it missing
    cols = [c for c in out.columns if c not in ("city", "date", "n_hours")]
    out.loc[out["n_hours"] < 24, cols] = np.nan
    return out.drop(columns="n_hours")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(DAILY_CSV, parse_dates=["date"])
    weather = daily_weather(pd.read_parquet(WEATHER))

    report, frames = [], []
    for city, ids in STATIONS.items():
        merged, source = merge_stations(city, ids, daily, report)

        df = pd.DataFrame({"city": city, "date": merged.index,
                           "pm25": merged.values, "pm25_source": source.values})
        interp = interpolate_short_gaps(df["pm25"], MAX_INTERP_GAP)
        df["pm25_interp"] = interp
        df["pm25_interpolated"] = df["pm25"].isna() & interp.notna()

        df = df.merge(weather[weather["city"] == city].drop(columns="city"),
                      on="date", how="left")
        df.to_csv(OUT / f"{city}_daily.csv", index=False)
        frames.append(df)

        valid = int(df["pm25"].notna().sum())
        print(f"{city:10s} {df['date'].min().date()} -> {df['date'].max().date()} | "
              f"{len(df)} days | {valid} valid PM2.5 ({valid / len(df):.0%}) | "
              f"sources: {df.loc[df.pm25.notna(), 'pm25_source'].value_counts().to_dict()}")

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(OUT / "pk_model_daily.csv", index=False)

    rep = pd.DataFrame(report)
    rep.to_csv(OUT / "calibration_report.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nExtra-station calibration (corr should be high; 'used' False = not merged):\n")
    print(rep.to_string(index=False))

    # winter (Nov-Feb) coverage per season
    v = all_df.dropna(subset=["pm25"]).copy()
    v = v[v["date"].dt.month.isin([11, 12, 1, 2])]
    v["season"] = np.where(v["date"].dt.month >= 11, v["date"].dt.year, v["date"].dt.year - 1)
    win = v.pivot_table(index="city", columns="season", values="pm25", aggfunc="count", fill_value=0)
    win.to_csv(OUT / "winter_coverage.csv")
    print("\nValid PM2.5 days per winter season (season 2023 = Nov 2023 to Feb 2024, max ~120):\n")
    print(win.to_string())

    print(f"\nSaved tables in {OUT}\\")


if __name__ == "__main__":
    main()