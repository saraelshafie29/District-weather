import os
import smtplib
from email.message import EmailMessage
from datetime import datetime, timezone
import yaml
import requests
import pandas as pd
import geopandas as gpd
from dotenv import load_dotenv

# 1. Load environment variables and YAML configuration
load_dotenv()
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

RAIN_LIMIT = config["thresholds"]["heavy_rain_mm"]
WIND_LIMIT = config["thresholds"]["strong_wind_kmh"]
DAYS_AHEAD = config["forecast"]["days_ahead"]
ALERT_WINDOW = config["forecast"]["alert_window_days"]

# 2. Map each Rwandan district to its corresponding province
DISTRICT_TO_PROVINCE = {
    "Nyarugenge": "Kigali City", "Gasabo": "Kigali City", "Kicukiro": "Kigali City",
    "Burera": "Northern", "Gakenke": "Northern", "Gicumbi": "Northern", "Musanze": "Northern", "Rulindo": "Northern",
    "Gisagara": "Southern", "Huye": "Southern", "Kamonyi": "Southern", "Muhanga": "Southern",
    "Nyamagabe": "Southern", "Nyanza": "Southern", "Nyaruguru": "Southern", "Ruhango": "Southern",
    "Bugesera": "Eastern", "Gatsibo": "Eastern", "Kayonza": "Eastern", "Kirehe": "Eastern",
    "Ngoma": "Eastern", "Nyagatare": "Eastern", "Rwamagana": "Eastern",
    "Karongi": "Western", "Ngororero": "Western", "Nyabihu": "Western", "Nyamasheke": "Western",
    "Rubavu": "Western", "Rusizi": "Western", "Rutsiro": "Western"
}


def get_district_centroids(geojson_path="data/rwanda_districts.geojson"):
    """Load Rwanda ADM2 boundaries and compute WGS84 centroids for all 30 districts."""
    gdf = gpd.read_file(geojson_path)
    # Project to UTM Zone 36S (EPSG:32736) for accurate centroid calculation, then back to WGS84
    centroids = gdf.to_crs(epsg=32736).geometry.centroid.to_crs(epsg=4326)
    gdf["latitude"] = centroids.y.round(4)
    gdf["longitude"] = centroids.x.round(4)
    gdf["district"] = gdf["shapeName"].str.strip()
    gdf["province"] = gdf["district"].map(DISTRICT_TO_PROVINCE).fillna("Unknown")
    return gdf[["district", "province", "latitude", "longitude"]]


def fetch_weather_forecasts(districts_df):
    """Fetch 7-day daily weather forecasts for all 30 districts in a single API call."""
    lats = ",".join(districts_df["latitude"].astype(str))
    lons = ",".join(districts_df["longitude"].astype(str))

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lats,
        "longitude": lons,
        "daily": [
            "precipitation_sum",
            "precipitation_probability_max",
            "temperature_2m_max",
            "temperature_2m_min",
            "wind_gusts_10m_max"
        ],
        "timezone": "Africa/Kigali",
        "forecast_days": DAYS_AHEAD
    }
    headers = {
        "User-Agent": "RwandaDistrictWeatherMonitor/1.0 (Data Engineering Pipeline)"
    }

    response = requests.get(url, params=params, headers=headers, timeout=30)
    response.raise_for_status()
    data = response.json()

    if isinstance(data, dict):
        data = [data]

    run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    records = []

    for idx, row in districts_df.iterrows():
        daily = data[idx]["daily"]
        for i in range(len(daily["time"])):
            rain_mm = daily["precipitation_sum"][i] or 0.0
            rain_prob = daily["precipitation_probability_max"][i] or 0
            t_max = daily["temperature_2m_max"][i]
            t_min = daily["temperature_2m_min"][i]
            wind_gust = daily["wind_gusts_10m_max"][i] or 0.0

            heavy_rain = rain_mm >= RAIN_LIMIT
            strong_wind = wind_gust >= WIND_LIMIT

            records.append({
                "district": row["district"],
                "province": row["province"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "forecast_date": daily["time"][i],
                "rain_mm": float(rain_mm),
                "rain_probability_pct": int(rain_prob),
                "temp_max_c": float(t_max),
                "temp_min_c": float(t_min),
                "wind_gust_max_kmh": float(wind_gust),
                "heavy_rain_alert": bool(heavy_rain),
                "strong_wind_alert": bool(strong_wind),
                "is_at_risk": bool(heavy_rain or strong_wind),
                "forecast_made_at": run_timestamp
            })

    return pd.DataFrame(records)


def save_to_parquet(df, parquet_path="outputs/forecasts.parquet"):
    """Append daily forecast records to Parquet storage and update latest CSV snapshot."""
    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    if os.path.exists(parquet_path):
        existing_df = pd.read_parquet(parquet_path)
        combined_df = pd.concat([existing_df, df], ignore_index=True)
    else:
        combined_df = df

    combined_df.to_parquet(parquet_path, index=False)
    df.to_csv("outputs/latest_forecast.csv", index=False)
    print(f"Saved {len(df)} new rows. Total rows in {parquet_path}: {len(combined_df)}")


def send_alert_email(df):
    """Filter at-risk districts for the next 3 days and dispatch an email report."""
    unique_dates = sorted(df["forecast_date"].unique())[:ALERT_WINDOW]
    upcoming_df = df[df["forecast_date"].isin(unique_dates)]
    at_risk_df = upcoming_df[upcoming_df["is_at_risk"]].sort_values(
        by=["forecast_date", "rain_mm"], ascending=[True, False]
    )

    if at_risk_df.empty:
        body = (
            f"Rwanda District Weather Monitor ({unique_dates[0]} to {unique_dates[-1]})\n\n"
            f"Status: ALL CLEAR\n"
            f"No districts exceed heavy rain (>={RAIN_LIMIT} mm) or strong wind (>={WIND_LIMIT} km/h) thresholds "
            f"over the next {ALERT_WINDOW} days."
        )
    else:
        lines = [
            f"WEATHER RISK ALERT: Districts at risk ({unique_dates[0]} to {unique_dates[-1]})",
            f"Thresholds: Rain >= {RAIN_LIMIT} mm | Wind Gust >= {WIND_LIMIT} km/h\n",
            f"{'Date':<12} | {'District':<13} | {'Province':<12} | {'Rain(mm)':<9} | {'Prob%':<6} | {'Wind(km/h)':<10}",
            "-" * 75
        ]
        for _, r in at_risk_df.iterrows():
            lines.append(
                f"{r['forecast_date']:<12} | {r['district']:<13} | {r['province']:<12} | "
                f"{r['rain_mm']:<9.1f} | {r['rain_probability_pct']:<6} | {r['wind_gust_max_kmh']:<10.1f}"
            )
        body = "\n".join(lines)

    print("\n" + "=" * 45 + "\nDAILY EMAIL REPORT:\n" + "=" * 45)
    print(body)
    print("=" * 45 + "\n")

    sender = os.getenv("EMAIL_SENDER")
    password = os.getenv("EMAIL_PASSWORD")
    recipient = os.getenv("EMAIL_RECIPIENT")

    if not all([sender, password, recipient]):
        print("Email credentials missing in environment variables. Skipping email dispatch.")
        return

    msg = EmailMessage()
    msg.set_content(body)
    msg["Subject"] = f"Rwanda District Weather Alert - {unique_dates[0]}"
    msg["From"] = sender
    msg["To"] = recipient

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)
    print(f"Alert email successfully sent to {recipient}!")


if __name__ == "__main__":
    districts = get_district_centroids()
    forecast_df = fetch_weather_forecasts(districts)
    save_to_parquet(forecast_df)
    send_alert_email(forecast_df)
