r"""
export_csvs.py - Turn the project's working files into clean, readable CSV datasets.

Run from the project root (folder 'aqi-pakistan'), after build_dataset.py:
    python src\export_csvs.py

It only READS your existing files and writes a NEW folder called 'dataset\'.
Nothing in data\ is changed, so train.py keeps working as before.

Output structure:
    dataset/
      README.md                          what is in each folder, units, how to load
      01_metadata/
          stations.csv                   one row per monitoring station (id, name, city, lat/lon, role, calibration)
          cities.csv                     one row per city (date range, valid days, stations used)
          data_dictionary.csv            every column: meaning, unit, type
          pm25_coverage_by_month.csv     valid PM2.5 days per city / year / month
      02_pm25_daily_by_station/<city>/   daily PM2.5 of each station, before any merging
      03_pm25_hourly_by_station/<city>/  hourly PM2.5 of each station (raw readings)
      04_weather_hourly/                 hourly weather per city
      05_weather_daily/                  daily weather per city
      06_merged_daily/                   FINAL daily table per city = PM2.5 + weather (start here)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# CONFIG (same stations / coordinates as the earlier scripts)
# --------------------------------------------------------------------------- #
PROC = Path("data/processed")
RAW_OAQ = Path("data/raw/openaq")
RAW_W = Path("data/raw/weather")
OUT = Path("dataset")
TZ = "Asia/Karachi"

STATIONS = {                      # priority order: first = main series, rest = gap fillers
    "lahore":    [8664, 1894641, 4515157],
    "islamabad": [8634, 233470, 4515644],
    "karachi":   [8156],
    "peshawar":  [8088],
}
CITY_COORDS = {"lahore": (31.560, 74.336), "islamabad": (33.724, 73.118),
               "karachi": (24.842, 67.009), "peshawar": (34.006, 71.538)}

# PM2.5 category upper bounds (ug/m3), US EPA 2024 revision as remembered - VERIFY before publishing
CATEGORY_BOUNDS = [9.0, 35.4, 55.4, 125.4, 225.4]
CATEGORY_NAMES = ["Good", "Moderate", "Unhealthy for Sensitive Groups",
                  "Unhealthy", "Very Unhealthy", "Hazardous"]

WEATHER_RENAME = {
    "temp_mean": "temp_mean_c", "temp_min": "temp_min_c", "temp_max": "temp_max_c",
    "rh_mean": "humidity_mean_pct", "dew_mean": "dew_point_mean_c",
    "precip_sum": "precipitation_sum_mm", "pressure_mean": "pressure_mean_hpa",
    "cloud_mean": "cloud_cover_mean_pct", "wind_mean": "wind_speed_mean_ms",
    "gust_max": "wind_gust_max_ms", "radiation_mean": "solar_radiation_mean_wm2",
    "wd_sin": "wind_dir_sin", "wd_cos": "wind_dir_cos",
}
HOURLY_WEATHER_RENAME = {
    "temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct",
    "dew_point_2m": "dew_point_c", "precipitation": "precipitation_mm",
    "surface_pressure": "pressure_hpa", "cloud_cover": "cloud_cover_pct",
    "wind_speed_10m": "wind_speed_ms", "wind_direction_10m": "wind_direction_deg",
    "wind_gusts_10m": "wind_gust_ms", "shortwave_radiation": "solar_radiation_wm2",
}


# --------------------------------------------------------------------------- #
def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:40]


def category_name(x):
    x = np.floor(np.asarray(x, dtype=float) * 10 + 1e-9) / 10
    idx = np.searchsorted(CATEGORY_BOUNDS, x, side="left")
    return np.where(np.isnan(x), "", np.array(CATEGORY_NAMES, dtype=object)[idx.clip(0, 5)])


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def local_str(ts):
    return ts.dt.tz_convert(TZ).dt.tz_localize(None).dt.strftime("%Y-%m-%d %H:%M")


def utc_str(ts):
    return ts.dt.tz_convert("UTC").dt.strftime("%Y-%m-%d %H:%M")


# --------------------------------------------------------------------------- #
def build_merged(city, names):
    df = pd.read_csv(PROC / f"{city}_daily.csv", parse_dates=["date"])
    src = pd.to_numeric(df["pm25_source"], errors="coerce").astype("Int64")
    interp = df["pm25_interpolated"].astype(bool)
    status = np.where(df["pm25"].notna(), "observed", np.where(interp, "interpolated", "missing"))
    deg = (np.degrees(np.arctan2(df["wd_sin"], df["wd_cos"])) + 360) % 360

    out = pd.DataFrame({
        "date": df["date"].dt.strftime("%Y-%m-%d"),
        "city": city,
        "year": df["date"].dt.year,
        "month": df["date"].dt.month,
        "day_of_week": df["date"].dt.dayofweek,
        "is_smog_season": df["date"].dt.month.isin([11, 12, 1, 2]).astype(int),
        "pm25_ugm3": df["pm25"].round(1),
        "pm25_status": status,
        "pm25_filled_ugm3": df["pm25_interp"].round(1),
        "pm25_category": category_name(df["pm25"]),
        "pm25_source_station_id": src,
        "pm25_source_station_name": src.map(lambda s: names.get(int(s), "") if pd.notna(s) else ""),
    })
    for old, new in WEATHER_RENAME.items():
        out[new] = df[old].round(3 if old in ("wd_sin", "wd_cos") else 2)
    out["wind_dir_mean_deg"] = deg.round(0)
    # put wind_dir_mean_deg before the sin/cos columns
    cols = [c for c in out.columns if c not in ("wind_dir_sin", "wind_dir_cos")] + ["wind_dir_sin", "wind_dir_cos"]
    return out[cols], df


DICTIONARY = [
    # (column, description, unit, type, files)
    ("date", "Calendar day (local Pakistan time, Asia/Karachi)", "YYYY-MM-DD", "date", "06, 05, 02"),
    ("city", "City name (lowercase)", "-", "text", "06, 05, 02, 01"),
    ("year", "Year of the date", "-", "integer", "06"),
    ("month", "Month of the date (1-12)", "-", "integer", "06"),
    ("day_of_week", "Day of week, 0 = Monday ... 6 = Sunday", "-", "integer", "06"),
    ("is_smog_season", "1 if month is Nov, Dec, Jan or Feb (winter smog season), else 0", "0/1", "integer", "06"),
    ("pm25_ugm3", "Observed daily mean PM2.5 (fine particles). Empty when the day is missing. THIS IS THE TARGET SERIES", "ug/m3", "float", "06"),
    ("pm25_status", "observed = real measurement, interpolated = filled across a gap of 2 days or less, missing = no data", "-", "text", "06"),
    ("pm25_filled_ugm3", "PM2.5 with short gaps (<= 2 days) linearly interpolated. Use for lag features only, never as a target", "ug/m3", "float", "06"),
    ("pm25_category", "PM2.5 health category of the observed value (US EPA style; verify breakpoints before publishing)", "-", "text", "06"),
    ("pm25_source_station_id", "OpenAQ location id of the station that supplied pm25_ugm3 that day", "-", "integer", "06"),
    ("pm25_source_station_name", "Name of that station", "-", "text", "06"),
    ("temp_mean_c", "Daily mean air temperature at 2 m", "deg C", "float", "06, 05"),
    ("temp_min_c", "Daily minimum air temperature at 2 m", "deg C", "float", "06, 05"),
    ("temp_max_c", "Daily maximum air temperature at 2 m", "deg C", "float", "06, 05"),
    ("humidity_mean_pct", "Daily mean relative humidity at 2 m", "%", "float", "06, 05"),
    ("dew_point_mean_c", "Daily mean dew point at 2 m", "deg C", "float", "06, 05"),
    ("precipitation_sum_mm", "Total rain/snow water in the day", "mm", "float", "06, 05"),
    ("pressure_mean_hpa", "Daily mean surface pressure", "hPa", "float", "06, 05"),
    ("cloud_cover_mean_pct", "Daily mean cloud cover", "%", "float", "06, 05"),
    ("wind_speed_mean_ms", "Daily mean wind speed at 10 m", "m/s", "float", "06, 05"),
    ("wind_gust_max_ms", "Strongest wind gust of the day at 10 m", "m/s", "float", "06, 05"),
    ("solar_radiation_mean_wm2", "Daily mean shortwave (sunlight) radiation", "W/m2", "float", "06, 05"),
    ("wind_dir_mean_deg", "Average direction the wind blows FROM (0 = north, 90 = east)", "degrees", "float", "06"),
    ("wind_dir_sin", "Mean of sin(wind direction) over the day (direction as a number a model can use)", "-1..1", "float", "06, 05"),
    ("wind_dir_cos", "Mean of cos(wind direction) over the day", "-1..1", "float", "06, 05"),
    ("weather_lat", "Latitude used to request the weather", "degrees", "float", "05"),
    ("weather_lon", "Longitude used to request the weather", "degrees", "float", "05"),
    ("station_id", "OpenAQ location id of the monitoring station", "-", "integer", "03, 02, 01"),
    ("station_name", "Station name", "-", "text", "03, 02, 01"),
    ("pm25_daily_mean_ugm3", "Mean of the hourly PM2.5 readings of that day; empty if fewer than 18 hours reported", "ug/m3", "float", "02"),
    ("hours_reported", "Number of hourly PM2.5 readings that day (max 24)", "hours", "integer", "02"),
    ("pm10_daily_mean_ugm3", "Daily mean PM10 (coarse particles), only for stations that measure it", "ug/m3", "float", "02"),
    ("datetime_utc", "Start of the hour, UTC", "YYYY-MM-DD HH:MM", "text", "03, 04"),
    ("datetime_local_pkt", "Start of the hour, Pakistan time (UTC+5)", "YYYY-MM-DD HH:MM", "text", "03, 04"),
    ("pm25_ugm3 (hourly)", "Hourly mean PM2.5 reading", "ug/m3", "float", "03"),
    ("pm10_ugm3", "Hourly mean PM10 reading (only some stations)", "ug/m3", "float", "03"),
    ("temperature_c", "Hourly air temperature at 2 m", "deg C", "float", "04"),
    ("humidity_pct", "Hourly relative humidity at 2 m", "%", "float", "04"),
    ("dew_point_c", "Hourly dew point at 2 m", "deg C", "float", "04"),
    ("precipitation_mm", "Rain in the preceding hour", "mm", "float", "04"),
    ("pressure_hpa", "Hourly surface pressure", "hPa", "float", "04"),
    ("cloud_cover_pct", "Hourly cloud cover", "%", "float", "04"),
    ("wind_speed_ms", "Hourly wind speed at 10 m", "m/s", "float", "04"),
    ("wind_direction_deg", "Hourly wind direction at 10 m (FROM; 0 = north)", "degrees", "float", "04"),
    ("wind_gust_ms", "Hourly wind gust at 10 m", "m/s", "float", "04"),
    ("solar_radiation_wm2", "Hourly shortwave radiation", "W/m2", "float", "04"),
    ("latitude / longitude", "Station coordinates", "degrees", "float", "01"),
    ("role", "main = primary series of the city; gap filler = used only to fill missing days after calibration", "-", "text", "01"),
    ("calibration_corr / slope / intercept", "How a gap-filler station was matched to the main one on overlapping days: main = intercept + slope * station", "-", "float", "01"),
]


def main():
    OUT.mkdir(exist_ok=True)
    meta_dir = OUT / "01_metadata"

    # ---- station metadata ----
    sel = pd.read_csv(RAW_OAQ / "pk_sensors_selected.csv", parse_dates=["first_utc", "last_utc"])
    names = sel.drop_duplicates("location_id").set_index("location_id")["location_name"].to_dict()
    cal_path = PROC / "calibration_report.csv"
    cal = pd.read_csv(cal_path) if cal_path.exists() else pd.DataFrame(
        columns=["station", "corr", "slope", "intercept", "days_added", "used"])
    cal = cal.rename(columns={"station": "location_id"}).set_index("location_id")

    station_city, station_prio = {}, {}
    for city, ids in STATIONS.items():
        for i, sid in enumerate(ids):
            station_city[sid], station_prio[sid] = city, i

    rows = []
    for sid, g in sel.groupby("location_id"):
        pm = g[g["parameter"] == "pm25"]
        base = pm.iloc[0] if len(pm) else g.iloc[0]
        city = station_city.get(sid, "other (not merged)")
        if sid not in station_prio:
            role = "downloaded, not used in the merged data"
        elif station_prio[sid] == 0:
            role = "main"
        elif sid in cal.index and bool(cal.loc[sid, "used"]):
            role = "gap filler (calibrated to main)"
        else:
            role = "gap filler (rejected: low correlation with main)"
        row = {"station_id": sid, "station_name": base["location_name"], "city": city, "role": role,
               "latitude": round(base["lat"], 5), "longitude": round(base["lon"], 5),
               "pm25_sensor_id": int(pm.iloc[0]["sensor_id"]) if len(pm) else "",
               "also_measures_pm10": int((g["parameter"] == "pm10").any()),
               "first_reading_utc": base["first_utc"].strftime("%Y-%m-%d %H:%M") if pd.notna(base["first_utc"]) else "",
               "last_reading_utc": base["last_utc"].strftime("%Y-%m-%d %H:%M") if pd.notna(base["last_utc"]) else ""}
        if sid in cal.index:
            c = cal.loc[sid]
            row.update(calibration_overlap_days=c.get("overlap_days"), calibration_corr=c["corr"],
                       calibration_slope=c["slope"], calibration_intercept=c["intercept"],
                       days_added_to_city_series=c["days_added"])
        rows.append(row)
    stations = pd.DataFrame(rows).sort_values(["city", "role", "station_id"])
    save(stations, meta_dir / "stations.csv")

    # ---- raw by-station tables ----
    daily = pd.read_csv(RAW_OAQ / "pk_daily.csv", parse_dates=["date"])
    wide = pd.read_parquet(RAW_OAQ / "pk_hourly_wide.parquet")
    n_files = 0
    for sid in names:
        city = station_city.get(sid, "other")
        name = names[sid]
        fname = f"station_{sid}_{slug(name)}.csv"

        d = daily[daily["location_id"] == sid].sort_values("date")
        if len(d):
            out = pd.DataFrame({"date": d["date"].dt.strftime("%Y-%m-%d"), "station_id": sid,
                                "station_name": name, "city": city,
                                "pm25_daily_mean_ugm3": d["pm25"].round(1),
                                "hours_reported": d["pm25_hours"].astype("Int64")})
            if "pm10" in d and d["pm10"].notna().any():
                out["pm10_daily_mean_ugm3"] = d["pm10"].round(1)
            save(out, OUT / "02_pm25_daily_by_station" / city / fname)
            n_files += 1

        h = wide[wide["location_id"] == sid].sort_values("time")
        if len(h):
            t = pd.to_datetime(h["time"], utc=True)
            out = pd.DataFrame({"datetime_utc": utc_str(t), "datetime_local_pkt": local_str(t),
                                "station_id": sid, "station_name": name,
                                "pm25_ugm3": h["pm25"].round(1)})
            if "pm10" in h and h["pm10"].notna().any():
                out["pm10_ugm3"] = h["pm10"].round(1)
            save(out, OUT / "03_pm25_hourly_by_station" / city / fname)
            n_files += 1

    # ---- weather ----
    wh = pd.read_parquet(RAW_W / "pk_weather_hourly.parquet")
    for city, g in wh.groupby("city"):
        g = g.sort_values("time")
        t = pd.to_datetime(g["time"], utc=True)
        out = pd.DataFrame({"datetime_utc": utc_str(t), "datetime_local_pkt": local_str(t), "city": city})
        for old, new in HOURLY_WEATHER_RENAME.items():
            out[new] = g[old].round(2).values
        save(out, OUT / "04_weather_hourly" / f"{city}_weather_hourly.csv")
        n_files += 1

    # ---- merged daily tables + weather daily + city summary ----
    merged_all, city_rows, cov_rows = [], [], []
    weather_cols = list(WEATHER_RENAME.values())
    for city in STATIONS:
        if not (PROC / f"{city}_daily.csv").exists():
            continue
        merged, raw_df = build_merged(city, names)
        save(merged, OUT / "06_merged_daily" / f"{city}_merged_daily.csv")
        wcols = ["date", "city"] + weather_cols
        wd = merged[wcols].copy()
        wd.insert(2, "weather_lat", CITY_COORDS[city][0])
        wd.insert(3, "weather_lon", CITY_COORDS[city][1])
        wd["wind_dir_mean_deg"] = merged["wind_dir_mean_deg"]
        save(wd, OUT / "05_weather_daily" / f"{city}_weather_daily.csv")
        merged_all.append(merged)
        n_files += 2

        obs = merged["pm25_status"] == "observed"
        used = merged.loc[obs, "pm25_source_station_id"].dropna().astype(int).unique().tolist()
        main_id = STATIONS[city][0]
        city_rows.append({
            "city": city, "weather_lat": CITY_COORDS[city][0], "weather_lon": CITY_COORDS[city][1],
            "date_first": merged["date"].min(), "date_last": merged["date"].max(),
            "n_days": len(merged), "n_observed_pm25_days": int(obs.sum()),
            "pct_observed": round(100 * obs.mean(), 1),
            "n_interpolated_days": int((merged["pm25_status"] == "interpolated").sum()),
            "main_station_id": main_id, "main_station_name": names.get(main_id, ""),
            "stations_contributing": ", ".join(str(s) for s in used)})

        m = merged.assign(observed=obs.astype(int))
        c = m.groupby(["city", "year", "month"]).agg(days_in_data=("date", "count"),
                                                    valid_pm25_days=("observed", "sum")).reset_index()
        c["pct_valid"] = (100 * c["valid_pm25_days"] / c["days_in_data"]).round(1)
        cov_rows.append(c)

    save(pd.concat(merged_all, ignore_index=True), OUT / "06_merged_daily" / "all_cities_merged_daily.csv")
    save(pd.DataFrame(city_rows), meta_dir / "cities.csv")
    save(pd.concat(cov_rows, ignore_index=True), meta_dir / "pm25_coverage_by_month.csv")
    save(pd.DataFrame(DICTIONARY, columns=["column", "description", "unit", "type", "appears_in_folders"]),
         meta_dir / "data_dictionary.csv")

    (OUT / "README.md").write_text(README, encoding="utf-8")

    print(f"Done. Files written under {OUT}\\ :\n")
    for folder in sorted(p for p in OUT.iterdir() if p.is_dir()):
        files = [f for f in folder.rglob("*.csv")]
        size = sum(f.stat().st_size for f in files) / 1e6
        print(f"  {folder.name:32s} {len(files):3d} files  {size:6.1f} MB")
    print("\nStart with  dataset\\06_merged_daily\\lahore_merged_daily.csv  and  dataset\\01_metadata\\data_dictionary.csv")
    print("\nPreview of the Lahore merged table:")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(merged_all[0].tail(5).T.to_string())


README = """# Pakistan air quality dataset (PM2.5 + weather)

Built from OpenAQ (PM2.5 monitors) and Open-Meteo (ERA5 weather). Cities: Lahore, Islamabad, Karachi, Peshawar.

## Folders
| Folder | Content |
|---|---|
| `01_metadata` | stations, cities, data dictionary, monthly coverage |
| `02_pm25_daily_by_station` | daily PM2.5 of every station before any merging, one file per station, grouped by city |
| `03_pm25_hourly_by_station` | hourly PM2.5 readings per station |
| `04_weather_hourly` | hourly weather per city |
| `05_weather_daily` | daily weather per city |
| `06_merged_daily` | **final daily tables: PM2.5 + weather**, one file per city plus `all_cities_merged_daily.csv` |

## Conventions
- Days and `datetime_local_pkt` use Pakistan time (UTC+5). `datetime_utc` is UTC.
- Column names end with their unit (`_ugm3`, `_c`, `_pct`, `_hpa`, `_ms`, `_mm`, `_deg`). See `01_metadata/data_dictionary.csv`.
- Empty cell = missing value. A day counts as observed only if the station reported at least 18 hours.
- `pm25_status` in the merged tables: `observed`, `interpolated` (gap of 2 days or less) or `missing`.
  Use `pm25_ugm3` as the target; use `pm25_filled_ugm3` only to build lag features.
- Where one city has several stations, the main station is used first and the others fill missing days after being
  calibrated to it (see `01_metadata/stations.csv`). Lahore data after March 2025 comes from low-cost sensors.
- Weather for the last ~6 days before the export date is empty (the weather archive lags behind).

## Load example
```python
import pandas as pd
df = pd.read_csv("dataset/06_merged_daily/lahore_merged_daily.csv", parse_dates=["date"])
df = df.set_index("date")
print(df[["pm25_ugm3", "temp_mean_c", "wind_speed_mean_ms"]].describe())
```
"""

if __name__ == "__main__":
    main()