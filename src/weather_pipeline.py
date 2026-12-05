import os
import io
import smtplib
from email.message import EmailMessage
from email.utils import make_msgid
from datetime import datetime, timezone
import yaml
import requests
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    centroids = gdf.to_crs(epsg=32736).geometry.centroid.to_crs(epsg=4326)
    gdf["latitude"] = centroids.y.round(4)
    gdf["longitude"] = centroids.x.round(4)
    gdf["district"] = gdf["shapeName"].str.strip()
    gdf["province"] = gdf["district"].map(DISTRICT_TO_PROVINCE).fillna("Unknown")
    return gdf[["district", "province", "latitude", "longitude"]]


def fetch_weather_forecasts(districts_df):
    """Fetch daily weather forecasts for all 30 districts in a single API call."""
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


def generate_rwanda_rain_map(upcoming_df, date_range_str, geojson_path="data/rwanda_districts.geojson"):
    """Render a dark-themed choropleth map of 3-day total rainfall across Rwanda's 30 districts."""
    gdf = gpd.read_file(geojson_path)
    gdf["district"] = gdf["shapeName"].str.strip()

    district_summary = (
        upcoming_df.groupby("district", as_index=False)
        .agg(total_rain_mm=("rain_mm", "sum"), max_wind_kmh=("wind_gust_max_kmh", "max"))
    )
    merged = gdf.merge(district_summary, on="district", how="left")
    merged["total_rain_mm"] = merged["total_rain_mm"].fillna(0.0)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=180)
    fig.patch.set_facecolor("#131722")
    ax.set_facecolor("#131722")

    vmax = max(float(merged["total_rain_mm"].max()), float(RAIN_LIMIT))
    merged.plot(
        column="total_rain_mm",
        cmap="YlGnBu",
        linewidth=0.9,
        edgecolor="#2d3748",
        legend=True,
        vmin=0,
        vmax=vmax,
        ax=ax,
        legend_kwds={
            "label": "3-Day Cumulative Rainfall (mm)",
            "orientation": "horizontal",
            "shrink": 0.65,
            "pad": 0.03
        }
    )

    cbar = fig.axes[-1]
    cbar.xaxis.label.set_color("#e2e8f0")
    cbar.tick_params(colors="#cbd5e1", labelsize=9)

    for _, row in merged.iterrows():
        pt = row.geometry.representative_point()
        rain_val = row["total_rain_mm"]
        txt_color = "#ffffff" if rain_val > (vmax * 0.55) else "#0f172a"
        ax.annotate(
            f"{row['district']}\n{rain_val:.1f}mm",
            xy=(pt.x, pt.y),
            ha="center",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color=txt_color
        )

    ax.set_title(
        f"Rwanda 30-District Rainfall Forecast ({date_range_str})",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        pad=14
    )
    ax.axis("off")
    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)
    map_path = "outputs/rwanda_rainfall_map.png"
    plt.savefig(map_path, facecolor=fig.get_facecolor(), bbox_inches="tight")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def get_weather_icon(rain_mm, rain_prob):
    if rain_mm >= RAIN_LIMIT:
        return "⛈️", "Heavy Rain"
    elif rain_mm >= 5.0 or rain_prob >= 50:
        return "🌧️", "Rain Showers"
    elif rain_mm > 0.5 or rain_prob >= 25:
        return "⛅", "Partly Sunny"
    return "☀️", "Mostly Clear"


def build_google_weather_html(upcoming_df, at_risk_df, unique_dates, map_cid):
    """Build a Google-Weather-style dark HTML email card with embedded Rwanda map."""
    today_str = unique_dates[0]
    today_dt = datetime.strptime(today_str, "%Y-%m-%d")
    day_name = today_dt.strftime("%A")

    today_df = upcoming_df[upcoming_df["forecast_date"] == today_str]
    avg_high = round(today_df["temp_max_c"].mean())
    avg_low = round(today_df["temp_min_c"].mean())
    avg_prob = round(today_df["rain_probability_pct"].mean())
    max_rain_today = today_df["rain_mm"].max()
    main_icon, main_desc = get_weather_icon(max_rain_today, avg_prob)

    if at_risk_df.empty:
        status_bg = "#14532d"
        status_border = "#22c55e"
        status_title = "✅ ALL CLEAR"
        status_msg = f"No districts exceed heavy rain (≥{RAIN_LIMIT} mm) or strong wind (≥{WIND_LIMIT} km/h) thresholds."
    else:
        status_bg = "#7f1d1d"
        status_border = "#ef4444"
        status_title = f"⚠️ WEATHER ALERT ({at_risk_df['district'].nunique()} Districts at Risk)"
        status_msg = f"Extreme rainfall (≥{RAIN_LIMIT} mm) or wind gusts (≥{WIND_LIMIT} km/h) detected."

    # 3-day cards (like hourly/daily strip in Google Weather)
    day_cards_html = ""
    for d_str in unique_dates:
        d_sub = upcoming_df[upcoming_df["forecast_date"] == d_str]
        d_label = datetime.strptime(d_str, "%Y-%m-%d").strftime("%a %d")
        d_high = round(d_sub["temp_max_c"].mean())
        d_low = round(d_sub["temp_min_c"].mean())
        d_prob = round(d_sub["rain_probability_pct"].mean())
        d_icon, _ = get_weather_icon(d_sub["rain_mm"].max(), d_prob)
        day_cards_html += f"""
        <td style="background:#1e2433; border-radius:12px; padding:12px 8px; text-align:center; width:33%;">
          <div style="font-size:12px; color:#94a3b8; font-weight:600;">{d_label}</div>
          <div style="font-size:26px; margin:6px 0;">{d_icon}</div>
          <div style="font-size:12px; color:#60a5fa; font-weight:600;">💧 {d_prob}%</div>
          <div style="font-size:14px; color:#f8fafc; font-weight:700; margin-top:4px;">{d_high}° <span style="color:#94a3b8; font-weight:400;">/ {d_low}°</span></div>
        </td>
        """

    # Top 5 districts by 3-day rainfall
    top5 = (
        upcoming_df.groupby(["district", "province"], as_index=False)
        .agg(rain_3d=("rain_mm", "sum"), max_prob=("rain_probability_pct", "max"), max_wind=("wind_gust_max_kmh", "max"))
        .sort_values(by="rain_3d", ascending=False)
        .head(5)
    )
    rows_html = ""
    for _, r in top5.iterrows():
        rows_html += f"""
        <tr style="border-bottom:1px solid #262f42;">
          <td style="padding:8px 6px; color:#f8fafc; font-weight:600;">{r['district']}</td>
          <td style="padding:8px 6px; color:#94a3b8;">{r['province']}</td>
          <td style="padding:8px 6px; color:#38bdf8; font-weight:700; text-align:right;">{r['rain_3d']:.1f} mm</td>
          <td style="padding:8px 6px; color:#cbd5e1; text-align:right;">{r['max_wind']:.0f} km/h</td>
        </tr>
        """

    return f"""
    <html>
    <body style="margin:0; padding:16px; background-color:#0b0f19; font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; color:#f8fafc;">
      <div style="max-width:540px; margin:0 auto; background:#131722; border-radius:20px; padding:22px; border:1px solid #262f42;">
        
        <div style="font-size:13px; color:#94a3b8; margin-bottom:6px;">{day_name} • Rwanda (30 Districts)</div>
        
        <table style="width:100%; border-collapse:collapse; margin-bottom:10px;">
          <tr>
            <td style="width:76px; font-size:54px; line-height:1;">{main_icon}</td>
            <td style="padding-left:10px;">
              <div style="font-size:44px; font-weight:700; line-height:1; color:#ffffff;">{avg_high}°C</div>
              <div style="font-size:15px; color:#e2e8f0; margin-top:6px;">{main_desc}</div>
              <div style="font-size:13px; color:#94a3b8; margin-top:2px;">High: {avg_high}° &nbsp; Low: {avg_low}° &nbsp; Precip: {avg_prob}%</div>
            </td>
          </tr>
        </table>

        <div style="background:{status_bg}; border-left:4px solid {status_border}; border-radius:10px; padding:12px 14px; margin:16px 0;">
          <div style="font-size:13px; font-weight:700; color:#ffffff;">{status_title}</div>
          <div style="font-size:12px; color:#e2e8f0; margin-top:3px;">{status_msg}</div>
        </div>

        <table style="width:100%; border-spacing:8px; margin:12px -8px;">
          <tr>{day_cards_html}</tr>
        </table>

        <div style="margin:18px 0; text-align:center;">
          <img src="cid:{map_cid}" alt="Rwanda 30-District Rainfall Map" style="width:100%; border-radius:14px; border:1px solid #262f42;" />
        </div>

        <div style="font-size:13px; font-weight:700; color:#e2e8f0; margin:14px 0 6px;">Top 5 Districts by 3-Day Rainfall</div>
        <table style="width:100%; border-collapse:collapse; font-size:12px;">
          <thead>
            <tr style="border-bottom:1px solid #334155; color:#94a3b8; text-align:left;">
              <th style="padding:6px;">District</th>
              <th style="padding:6px;">Province</th>
              <th style="padding:6px; text-align:right;">3d Rain</th>
              <th style="padding:6px; text-align:right;">Max Wind</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>

        <div style="font-size:11px; color:#64748b; text-align:center; margin-top:18px;">
          Automated by Rwanda District Weather Pipeline • Open-Meteo & GitHub Actions
        </div>
      </div>
    </body>
    </html>
    """


def send_alert_email(df):
    """Filter at-risk districts for the next 3 days and dispatch a visual HTML email + map."""
    unique_dates = sorted(df["forecast_date"].unique())[:ALERT_WINDOW]
    upcoming_df = df[df["forecast_date"].isin(unique_dates)]
    at_risk_df = upcoming_df[upcoming_df["is_at_risk"]].sort_values(
        by=["forecast_date", "rain_mm"], ascending=[True, False]
    )

    date_range_str = f"{unique_dates[0]} to {unique_dates[-1]}"
    map_png_bytes = generate_rwanda_rain_map(upcoming_df, date_range_str)

    if at_risk_df.empty:
        plain_body = (
            f"Rwanda District Weather Monitor ({date_range_str})\n\n"
            f"Status: ALL CLEAR\n"
            f"No districts exceed heavy rain (>={RAIN_LIMIT} mm) or strong wind (>={WIND_LIMIT} km/h) thresholds."
        )
    else:
        lines = [f"WEATHER RISK ALERT ({date_range_str}): {at_risk_df['district'].nunique()} districts at risk."]
        for _, r in at_risk_df.iterrows():
            lines.append(f"- {r['forecast_date']} | {r['district']}: {r['rain_mm']:.1f} mm, {r['wind_gust_max_kmh']:.1f} km/h")
        plain_body = "\n".join(lines)

    print("\n" + "=" * 45 + "\nDAILY EMAIL REPORT:\n" + "=" * 45)
    print(plain_body)
    print("=" * 45 + "\n")

    sender = os.getenv("EMAIL_SENDER")
    password = os.getenv("EMAIL_PASSWORD")
    recipient = os.getenv("EMAIL_RECIPIENT")

    if not all([sender, password, recipient]):
        print("Email credentials missing in environment variables. Skipping email dispatch.")
        return

    msg = EmailMessage()
    msg["Subject"] = f"Rwanda Weather & District Map ({unique_dates[0]})"
    msg["From"] = sender
    msg["To"] = recipient

    map_cid = make_msgid(domain="rwanda-weather.local")
    html_body = build_google_weather_html(upcoming_df, at_risk_df, unique_dates, map_cid[1:-1])

    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")
    msg.get_payload()[1].add_related(
        map_png_bytes, maintype="image", subtype="png", cid=map_cid, filename="rwanda_rainfall_map.png"
    )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)
    print(f"Visual weather email & district map successfully sent to {recipient}!")


if __name__ == "__main__":
    districts = get_district_centroids()
    forecast_df = fetch_weather_forecasts(districts)
    save_to_parquet(forecast_df)
    send_alert_email(forecast_df)
