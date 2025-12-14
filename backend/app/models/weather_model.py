import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# =============================
# API URLS
# =============================
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/forecast"
OPENWEATHER_API_KEY = "7f8ded5d04b8343d4139b573495548ce"


# ======================================================
# Helper for ML features
# ======================================================
def build_features(times: pd.Series):
    feats = []
    for t in times:
        hour = t.hour
        weekday = t.weekday()
        doy = t.timetuple().tm_yday

        feats.append([
            hour,
            weekday,
            doy,
            np.sin(2*np.pi*hour/24),
            np.cos(2*np.pi*hour/24)
        ])

    return np.array(feats)


# ======================================================
# WEATHER MODEL
# ======================================================
class WeatherModel:
    def __init__(self):
        self.ml_model = None
        self.training_df = None
        self.last_city = None


    # =============================
    # GEO
    # =============================
    def _get_coordinates(self, city):

        r = requests.get(GEOCODING_URL, params={"name": city, "count": 1})
        data = r.json()

        if "results" not in data or not data["results"]:
            return None, None

        c = data["results"][0]
        return c["latitude"], c["longitude"]


    # =============================
    # FETCH HISTORY
    # =============================
    def _fetch_hourly_history(self, lat, lon, days):

        end = datetime.utcnow().date()
        start = end - timedelta(days=days)

        r = requests.get(HISTORICAL_URL, params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "hourly": "temperature_2m,relativehumidity_2m",
            "timezone": "UTC"
        })

        data = r.json()

        df = pd.DataFrame({
            "time": pd.to_datetime(data["hourly"]["time"]),
            "temp": data["hourly"]["temperature_2m"],
            "humidity": data["hourly"]["relativehumidity_2m"]
        })

        return df


    # =============================
    # ANALYSIS
    # =============================
    def get_analysis_data(self, city):

        lat, lon = self._get_coordinates(city)
        if lat is None:
            return None, "City not found"

        df = self._fetch_hourly_history(lat, lon, days=5)

        summary = {
            "city": city,
            "avg_temp": round(df["temp"].mean(), 2),
            "max_temp": round(df["temp"].max(), 2),
            "min_temp": round(df["temp"].min(), 2),
            "temp_std": round(df["temp"].std(), 2),
            "avg_humidity": round(df["humidity"].mean(), 2),
            "trend": round(np.polyfit(range(len(df)), df["temp"], 1)[0], 4)
        }

        return {
            "summary": summary,
            "time_series_data": [
                {
                    "time": t.isoformat(),
                    "temp": float(x),
                    "humidity": float(h)
                }
                for t, x, h in zip(df["time"], df["temp"], df["humidity"])
            ]
        }, None


    # =============================
    # CORRELATION
    # =============================
    def get_correlation_data(self, city):

        lat, lon = self._get_coordinates(city)
        df = self._fetch_hourly_history(lat, lon, days=5)

        corr = round(df["temp"].corr(df["humidity"]), 3)

        return {
            "city": city,
            "correlation": corr,
            "points": [
                {"temp": float(t), "humidity": float(h)}
                for t, h in zip(df["temp"], df["humidity"])
            ]
        }, None


    # =============================
    # DISTRIBUTION
    # =============================
    def get_distribution_data(self, city):

        lat, lon = self._get_coordinates(city)
        df = self._fetch_hourly_history(lat, lon, days=5)

        counts, bins = np.histogram(df["temp"], bins=8)

        return {
            "bins": bins.tolist(),
            "counts": counts.tolist(),
        }, None


    # =============================
    # OUTLIERS
    # =============================
    def get_outliers_data(self, city):

        lat, lon = self._get_coordinates(city)
        df = self._fetch_hourly_history(lat, lon, days=5)

        mean, std = df["temp"].mean(), df["temp"].std()
        low, high = mean-2*std, mean+2*std

        outs = df[(df["temp"] < low) | (df["temp"] > high)]

        return {
            "mean": round(mean, 2),
            "std": round(std, 2),
            "outliers": [
                {"time": t.isoformat(), "temp": float(x)}
                for t, x in zip(outs["time"], outs["temp"])
            ]
        }, None


    # =============================
    # REGRESSION
    # =============================
    def get_regression_data(self, city):

        lat, lon = self._get_coordinates(city)
        df = self._fetch_hourly_history(lat, lon, days=5)

        X = np.arange(len(df)).reshape(-1, 1)
        y = df["temp"]

        model = LinearRegression().fit(X, y)

        return {
            "trend_line": [
                {
                    "time": df.iloc[i]["time"].isoformat(),
                    "value": round(float(model.predict([[i]])[0]), 2)
                }
                for i in range(len(df))
            ]
        }, None


    # ======================================================
    #            ✅ REAL ML TRAINING
    # ======================================================
    def train_ml_model(self, city):

        lat, lon = self._get_coordinates(city)
        df = self._fetch_hourly_history(lat, lon, days=365)

        X = build_features(df["time"])
        y = df["temp"].values

        model = RandomForestRegressor(
            n_estimators=400,
            max_depth=18,
            random_state=42
        )

        model.fit(X, y)

        self.ml_model = model
        self.training_df = df
        self.last_city = city

        return {
            "status": "trained",
            "samples": len(df)
        }, None


    # ======================================================
    #         ✅ REAL ML FORECAST (72 HOURS)
    # ======================================================
    def ml_forecast(self, city):

        if self.ml_model is None or self.last_city != city:
            return None, "Train model first!"

        now = datetime.utcnow()
        hours = 72

        times = [now + timedelta(hours=i) for i in range(hours)]

        X_pred = build_features(pd.Series(times))
        preds = self.ml_model.predict(X_pred)

        return {
            "city": city,
            "forecast_3days": [
                {
                    "time": t.strftime("%Y-%m-%d %H:%M"),
                    "predicted_temp": round(float(p), 2)
                }
                for t, p in zip(times, preds)
            ]
        }, None
        
# =============================
# ML FORECAST = OpenWeather
# =============================
    def ml_forecast(self, city_name):

        try:
            r = requests.get(OPENWEATHER_URL, params={
                "q": city_name,
                "appid": OPENWEATHER_API_KEY,
                "units": "metric",
                "lang": "en"
            })

            r.raise_for_status()
            data = r.json()

            forecast = []

            for item in data["list"]:
                forecast.append({
                    "time": item["dt_txt"],
                    "predicted_temp": round(float(item["main"]["temp"]), 2)
                })

            return {
                "city": city_name,
                "forecast_source": "OpenWeather API",
                "forecast_3days": forecast
            }, None

        except Exception as e:
            return None, f"Forecast API error: {str(e)}"
            
