import pandas as pd

keep = [8664, 8634, 8156, 8088, 233470, 1894641, 3292849, 4515157, 4515644]
s = pd.read_csv("data/raw/openaq/pk_sensors_all.csv")
s = s[s.location_id.isin(keep)]
s.to_csv("data/raw/openaq/pk_sensors_selected.csv", index=False)
print(s[["location_id", "location_name", "parameter", "sensor_id", "lat", "lon", "first_utc", "last_utc"]].to_string(index=False))