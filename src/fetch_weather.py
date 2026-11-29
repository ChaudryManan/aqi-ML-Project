"""
fetch_weather.py - Download historical hourly weather from Open-Meteo for Pakistani cities.

No API key needed.  Requires:  pip install requests pandas pyarrow

Usage (run from the project root, folder 'aqi-pakistan'):
    python src\fetch_weather.py

Outputs (data/raw/weather/):
    chunks/<city>_<year>.parquet   one file per city per year (resume-safe)
    <city>_hourly.parquet          full hourly history per city
    pk_weather_hourly.parquet      all cities together (column: city)
"""
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# CONFIG - edit these
# --------------------------------------------------------------------------- #
CITIES = {                      # coordinates of the OpenAQ stations we use
    "lahore":    (31.560, 74.336),
    "islamabad": (33.724, 73.118),
    "karachi":   (24.842, 67.009),
    "peshawar":  (34.006, 71.538),
}
START_DATE = date(2019, 5, 1)   # a bit before the first PM2.5 data (22 May 2019)
ARCHIVE_DELAY_DAYS = 6          # ERA5 archive lags a few days behind today
HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
]
PAUSE = 2.0                     # seconds between requests

URL = "https://archive-api.open-meteo.com/v1/archive"
OUT = Path("data/raw/weather")
CHUNKS = OUT / "chunks"


def get_json(params, retries=6):
    for attempt in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=120)
        except requests.RequestException as e:
            wait = 10 * (attempt + 1)
            print(f"  network error ({e}); retrying in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            wait = 65 * (attempt + 1)      # per-minute / per-hour limit hit
            print(f"  rate limited; sleeping {wait}s")
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            wait = 10 * (attempt + 1)
            print(f"  server error {r.status_code}; retrying in {wait}s")
            time.sleep(wait)
            continue
        print(f"  request failed: {r.status_code} {r.text[:300]}")
        r.raise_for_status()
    raise RuntimeError(f"Giving up on {params}")


def fetch_range(lat, lon, start, end):
    data = get_json({
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY_VARS),
        "wind_speed_unit": "ms",     # m/s, like the PM2.5 dataset
        "timezone": "UTC",
    })
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def main():
    CHUNKS.mkdir(parents=True, exist_ok=True)
    last_day = date.today() - timedelta(days=ARCHIVE_DELAY_DAYS)
    failed = []

    for city, (lat, lon) in CITIES.items():
        print(f"\n== {city} ({lat}, {lon}) ==")
        for year in range(START_DATE.year, last_day.year + 1):
            start = max(START_DATE, date(year, 1, 1))
            end = min(last_day, date(year, 12, 31))
            f = CHUNKS / f"{city}_{year}.parquet"
            if f.exists() and year < last_day.year:
                print(f"  {year}: already downloaded")
                continue
            try:
                df = fetch_range(lat, lon, start, end)
            except (RuntimeError, requests.RequestException) as e:
                print(f"  {year}: FAILED ({e})")
                failed.append((city, year))
                continue
            df.to_parquet(f, index=False)
            print(f"  {year}: {len(df)} hourly rows")
            time.sleep(PAUSE)

        files = sorted(CHUNKS.glob(f"{city}_*.parquet"))
        if files:
            city_df = pd.concat((pd.read_parquet(x) for x in files), ignore_index=True)
            city_df = city_df.drop_duplicates("time").sort_values("time")
            city_df.insert(0, "city", city)
            city_df.to_parquet(OUT / f"{city}_hourly.parquet", index=False)

    # combined file
    parts = [pd.read_parquet(p) for p in sorted(OUT.glob("*_hourly.parquet"))
             if p.name != "pk_weather_hourly.parquet"]
    if parts:
        allw = pd.concat(parts, ignore_index=True)
        allw.to_parquet(OUT / "pk_weather_hourly.parquet", index=False)
        print(f"\nCombined weather table: {len(allw):,} rows")
        print("Missing values per column (should be ~0):")
        print(allw.isna().sum().to_string())

    if failed:
        print("\nFailed city-years:", failed)
        print("Run the script again to retry only those.")
    else:
        print("\nWeather download complete.")


if __name__ == "__main__":
    sys.exit(main())