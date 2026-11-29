"""
fetch_openaq.py - Download Pakistan air-quality data from OpenAQ v3 for AQI model training.

Setup:
    pip install requests pandas pyarrow python-dotenv
    .env file next to this script:  OPENAQ_API_KEY=your_key_here

Usage (run in this order):
    python fetch_openaq.py discover   # find all PK stations/sensors, save metadata, pick usable ones
    python fetch_openaq.py download   # download hourly data per sensor per year (resumable)
    python fetch_openaq.py combine    # merge into long, wide-hourly and daily files + coverage report
    python fetch_openaq.py all        # run all three

Outputs (data/raw/openaq/):
    pk_sensors_all.csv        every PM/gas sensor found in Pakistan
    pk_sensors_selected.csv   sensors that pass the filters below (these get downloaded)
    chunks/                   one parquet file per sensor per year (resume-safe)
    pk_hourly_long.parquet    one row per sensor-hour
    pk_hourly_wide.parquet    one row per location-hour, one column per pollutant
    pk_daily.csv             daily means per location (Asia/Karachi days) - model-ready base table
    pk_coverage_report.csv    valid PM2.5 days per location per year
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- #
# CONFIG - edit these
# --------------------------------------------------------------------------- #
COUNTRY_CODE = "PK"
POLLUTANTS = {"pm25", "pm10", "no2", "so2", "co", "o3"}   # parameters to collect
START_YEAR = 2016            # ignore data before this year
MIN_HISTORY_DAYS = 180       # keep locations whose reported history spans at least this long
REQUIRE_PM25 = True          # keep only locations that have a PM2.5 sensor
INCLUDE_MOBILE = False       # skip mobile sensors (they have no fixed location)
MIN_HOURS_PER_DAY = 18       # a day is valid only if it has at least this many hourly values
LOCAL_TZ = "Asia/Karachi"
PAGE_LIMIT = 1000
REQUEST_PAUSE = 1.0          # seconds between requests (be polite to the rate limit)

BASE = "https://api.openaq.org/v3"
API_KEY = os.getenv("OPENAQ_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY}

RAW = Path("data/raw/openaq")
CHUNKS = RAW / "chunks"
ALL_SENSORS = RAW / "pk_sensors_all.csv"
SELECTED = RAW / "pk_sensors_selected.csv"


# --------------------------------------------------------------------------- #
# API helpers
# --------------------------------------------------------------------------- #
def api_get(path, params=None, retries=6):
    """GET with retry, rate-limit (429) handling and simple backoff."""
    for attempt in range(retries):
        try:
            r = requests.get(f"{BASE}{path}", headers=HEADERS, params=params, timeout=60)
        except requests.RequestException as e:
            wait = 5 * (attempt + 1)
            print(f"  network error ({e}); retrying in {wait}s")
            time.sleep(wait)
            continue

        if r.status_code == 200:
            try:
                if int(r.headers.get("x-ratelimit-remaining", 99)) <= 1:
                    time.sleep(float(r.headers.get("x-ratelimit-reset", 60)) + 1)
            except ValueError:
                pass
            return r.json()

        if r.status_code == 401:
            sys.exit("401 Unauthorized: check OPENAQ_API_KEY in your .env file.")
        if r.status_code == 429:
            try:
                wait = float(r.headers.get("x-ratelimit-reset", 60)) + 1
            except ValueError:
                wait = 61
            print(f"  rate limited; sleeping {wait:.0f}s")
            time.sleep(wait)
            continue
        if r.status_code in (408, 500, 502, 503, 504):
            wait = 10 * (attempt + 1)
            print(f"  server error {r.status_code}; retrying in {wait}s")
            time.sleep(wait)
            continue

        print(f"  request failed: {r.status_code} {r.text[:300]}")
        r.raise_for_status()
    raise RuntimeError(f"Giving up on {path} {params}")


def paginate(path, params=None):
    """Yield every result across pages."""
    page = 1
    params = dict(params or {})
    while True:
        data = api_get(path, {**params, "limit": PAGE_LIMIT, "page": page})
        results = data.get("results", [])
        yield from results
        if len(results) < PAGE_LIMIT:
            break
        page += 1
        time.sleep(REQUEST_PAUSE)


# --------------------------------------------------------------------------- #
# Step 1: discover stations
# --------------------------------------------------------------------------- #
def get_country_id():
    for c in paginate("/countries"):
        if c.get("code") == COUNTRY_CODE:
            return c["id"]
    sys.exit(f"Country {COUNTRY_CODE} not found in OpenAQ.")


def discover():
    RAW.mkdir(parents=True, exist_ok=True)
    country_id = get_country_id()
    print(f"Country id for {COUNTRY_CODE}: {country_id}")

    rows = []
    for loc in paginate("/locations", {"countries_id": country_id}):
        if loc.get("isMobile") and not INCLUDE_MOBILE:
            continue
        coords = loc.get("coordinates") or {}
        first = (loc.get("datetimeFirst") or {}).get("utc")
        last = (loc.get("datetimeLast") or {}).get("utc")
        for s in loc.get("sensors", []):
            p = s.get("parameter") or {}
            if p.get("name") not in POLLUTANTS:
                continue
            rows.append({
                "location_id": loc["id"],
                "location_name": loc.get("name"),
                "locality": loc.get("locality"),
                "provider": (loc.get("provider") or {}).get("name"),
                "lat": coords.get("latitude"),
                "lon": coords.get("longitude"),
                "sensor_id": s["id"],
                "parameter": p["name"],
                "units": p.get("units"),
                "first_utc": first,
                "last_utc": last,
            })

    sensors = pd.DataFrame(rows)
    if sensors.empty:
        sys.exit("No sensors found. Check the API key and country code.")

    sensors["first_utc"] = pd.to_datetime(sensors["first_utc"], utc=True, errors="coerce")
    sensors["last_utc"] = pd.to_datetime(sensors["last_utc"], utc=True, errors="coerce")
    sensors["history_days"] = (sensors["last_utc"] - sensors["first_utc"]).dt.days
    sensors.to_csv(ALL_SENSORS, index=False)

    # filter locations
    loc_info = sensors.groupby("location_id").agg(
        has_pm25=("parameter", lambda x: "pm25" in set(x)),
        history_days=("history_days", "max"),
    )
    keep = loc_info[loc_info["history_days"] >= MIN_HISTORY_DAYS]
    if REQUIRE_PM25:
        keep = keep[keep["has_pm25"]]
    selected = sensors[sensors["location_id"].isin(keep.index)].copy()
    selected.to_csv(SELECTED, index=False)

    # summary
    summary = (selected.groupby(["location_id", "location_name", "locality"], dropna=False)
               .agg(first=("first_utc", "min"), last=("last_utc", "max"),
                    days=("history_days", "max"),
                    parameters=("parameter", lambda x: ",".join(sorted(set(x)))))
               .reset_index().sort_values("days", ascending=False))
    pd.set_option("display.width", 200, "display.max_colwidth", 40)
    print(f"\n{len(sensors)} sensors in {sensors.location_id.nunique()} locations found.")
    print(f"{len(selected)} sensors in {selected.location_id.nunique()} locations selected:\n")
    print(summary.to_string(index=False))
    print(f"\nSaved: {ALL_SENSORS}\n       {SELECTED}")
    print("TIP: open pk_sensors_selected.csv and delete rows you do not want before running 'download'.")


# --------------------------------------------------------------------------- #
# Step 2: download hourly data
# --------------------------------------------------------------------------- #
def fetch_year(sensor_id, year):
    """Fetch one year month by month (a month is <= 744 hours = 1 page, which avoids
    the 408 timeouts OpenAQ gives on deep pages)."""
    rows = []
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for month in range(1, 13):
        start = datetime(year, month, 1)
        if start > now:
            break
        end = datetime(year + (month == 12), month % 12 + 1, 1)
        params = {
            "datetime_from": start.strftime("%Y-%m-%dT00:00:00Z"),
            "datetime_to": end.strftime("%Y-%m-%dT00:00:00Z"),
        }
        for x in paginate(f"/sensors/{sensor_id}/hours", params):
            value = x.get("value")
            if value is None:
                continue
            rows.append({
                "sensor_id": sensor_id,
                "time": x["period"]["datetimeFrom"]["utc"],
                "value": value,
                "pct_coverage": (x.get("coverage") or {}).get("percentComplete"),
            })
        time.sleep(REQUEST_PAUSE)
    cols = ["sensor_id", "time", "value", "pct_coverage"]
    return pd.DataFrame(rows, columns=cols)


def download():
    if not SELECTED.exists():
        sys.exit("Run 'discover' first.")
    CHUNKS.mkdir(parents=True, exist_ok=True)
    sensors = pd.read_csv(SELECTED, parse_dates=["first_utc", "last_utc"])
    current_year = datetime.now(timezone.utc).year
    total = len(sensors)
    failed = []

    for i, s in enumerate(sensors.itertuples(index=False), 1):
        first_year = max(START_YEAR, s.first_utc.year) if pd.notna(s.first_utc) else START_YEAR
        last_year = s.last_utc.year if pd.notna(s.last_utc) else current_year
        print(f"[{i}/{total}] {s.location_name} | {s.parameter} | sensor {s.sensor_id} "
              f"| {first_year}-{last_year}")

        for year in range(first_year, last_year + 1):
            f = CHUNKS / f"{s.sensor_id}_{year}.parquet"
            if f.exists() and year < current_year:
                continue                       # already downloaded (current year is refreshed)
            try:
                df = fetch_year(s.sensor_id, year)
            except (RuntimeError, requests.RequestException) as e:
                print(f"    {year}: FAILED ({e}); will retry on next run")
                failed.append((s.location_name, s.sensor_id, year))
                continue
            df.to_parquet(f, index=False)
            print(f"    {year}: {len(df)} hourly rows")
            time.sleep(REQUEST_PAUSE)

    if failed:
        print(f"\nDownload finished with {len(failed)} failed sensor-year(s):")
        for name, sid, year in failed:
            print(f"   {name} (sensor {sid}) {year}")
        print("Run 'python src\\fetch_openaq.py download' again to retry only those.")
    else:
        print("\nDownload complete.")


# --------------------------------------------------------------------------- #
# Step 3: combine into model-ready tables
# --------------------------------------------------------------------------- #
def combine():
    files = sorted(CHUNKS.glob("*.parquet"))
    if not files:
        sys.exit("No chunks found. Run 'download' first.")
    long = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    long = long[long["value"].notna()]
    long["time"] = pd.to_datetime(long["time"], utc=True)

    meta_cols = ["sensor_id", "location_id", "location_name", "locality",
                 "lat", "lon", "parameter", "units"]
    meta = pd.read_csv(SELECTED)[meta_cols].drop_duplicates("sensor_id")
    long = long.merge(meta, on="sensor_id", how="left")

    # basic cleaning: concentrations cannot be negative
    before = len(long)
    long = long[long["value"] >= 0]
    print(f"Dropped {before - len(long)} negative values.")
    long.to_parquet(RAW / "pk_hourly_long.parquet", index=False)
    print(f"Long table: {len(long):,} rows")

    # unit check - mixed units for one pollutant would silently corrupt the model
    units = long.groupby("parameter")["units"].unique()
    print("\nUnits per pollutant (each should show ONE unit):")
    for p, u in units.items():
        print(f"  {p}: {list(u)}")

    # wide hourly table: one row per location-hour
    wide = (long.groupby(["location_id", "time", "parameter"])["value"].mean()
            .unstack("parameter").reset_index())
    loc_meta = meta.drop_duplicates("location_id")[["location_id", "location_name", "locality", "lat", "lon"]]
    wide = wide.merge(loc_meta, on="location_id", how="left")
    wide.to_parquet(RAW / "pk_hourly_wide.parquet", index=False)
    print(f"Wide hourly table: {len(wide):,} rows")

    # daily table (local calendar days), a day is valid only with enough hourly values
    present = [p for p in sorted(POLLUTANTS) if p in wide.columns]
    wide["date"] = wide["time"].dt.tz_convert(LOCAL_TZ).dt.date
    g = wide.groupby(["location_id", "date"])
    daily = pd.DataFrame(index=g.size().index)
    for p in present:
        daily[p] = g[p].mean().where(g[p].count() >= MIN_HOURS_PER_DAY)
        daily[f"{p}_hours"] = g[p].count()
    daily = daily.reset_index().merge(loc_meta, on="location_id", how="left")
    daily["date"] = pd.to_datetime(daily["date"])
    daily.to_csv(RAW / "pk_daily.csv", index=False)
    print(f"Daily table: {len(daily):,} rows")

    # coverage report: valid PM2.5 days per location per year
    if "pm25" in daily.columns:
        valid = daily.dropna(subset=["pm25"]).copy()
        valid["year"] = valid["date"].dt.year
        report = (valid.pivot_table(index=["location_id", "location_name"], columns="year",
                                    values="pm25", aggfunc="count", fill_value=0)
                  .reset_index())
        report.to_csv(RAW / "pk_coverage_report.csv", index=False)
        pd.set_option("display.width", 220)
        print("\nValid PM2.5 days per location per year (aim for 300+ in several years):\n")
        print(report.to_string(index=False))


# --------------------------------------------------------------------------- #
def main():
    if not API_KEY and (len(sys.argv) < 2 or sys.argv[1] != "combine"):
        sys.exit("OPENAQ_API_KEY not found. Add it to your .env file.")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["discover", "download", "combine", "all"])
    step = ap.parse_args().step
    if step in ("discover", "all"):
        discover()
    if step in ("download", "all"):
        download()
    if step in ("combine", "all"):
        combine()


if __name__ == "__main__":
    main()