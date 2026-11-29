# Pakistan air quality dataset (PM2.5 + weather)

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
