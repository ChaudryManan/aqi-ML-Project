# src/discover_stations.py
import os, requests, pandas as pd
from dotenv import load_dotenv
load_dotenv()
H = {"X-API-Key": os.getenv("OPENAQ_API_KEY")}
BASE = "https://api.openaq.org/v3"

# 1. Pakistan's country id
r = requests.get(f"{BASE}/countries", headers=H, params={"iso": "PK"}).json()
pk_id = r["results"][0]["id"]

# 2. All locations in Pakistan
locs = requests.get(f"{BASE}/locations", headers=H,
                    params={"countries_id": pk_id, "limit": 1000}).json()["results"]

rows = []
for l in locs:
    for s in l["sensors"]:
        if s["parameter"]["name"] == "pm25":
            rows.append({
                "location_id": l["id"], "name": l["name"],
                "lat": l["coordinates"]["latitude"], "lon": l["coordinates"]["longitude"],
                "sensor_id": s["id"],
                "first": (l.get("datetimeFirst") or {}).get("utc"),
                "last": (l.get("datetimeLast") or {}).get("utc"),
            })
stations = pd.DataFrame(rows)
stations.to_csv("data/raw/pk_pm25_stations.csv", index=False)
print(stations.sort_values("first"))