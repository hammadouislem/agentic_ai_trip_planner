"""Plain Python implementations of the travel tools (wrapped by the MCP server in mcp_server.py)."""
import json
import math
from functools import lru_cache

import requests

from config import ATTRACTIONS

WMO_RAIN_CODES = set(range(51, 68)) | set(range(80, 83)) | {95, 96, 99}


@lru_cache(maxsize=1)
def catalog():
    """Attraction catalog indexed by id (loaded once)."""
    with open(ATTRACTIONS, encoding="utf-8") as f:
        return {p["id"]: p for p in json.load(f)}


def city_coords(city):
    """Average coordinates of a city's attractions (used for weather and city-to-city distance)."""
    pts = [(p["lat"], p["lon"]) for p in catalog().values() if p["city"].lower() == str(city).lower()]
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else None


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres."""
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def get_weather(city: str, date: str) -> dict:
    """Daily forecast for a city on YYYY-MM-DD from the free Open-Meteo API (no key needed)."""
    coords = city_coords(city)
    if not coords:
        return {"error": f"unknown city {city}"}
    params = {"latitude": coords[0], "longitude": coords[1], "start_date": date, "end_date": date,
              "daily": "weather_code,temperature_2m_max,precipitation_sum", "timezone": "Africa/Algiers"}
    try:
        daily = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=8).json()["daily"]
    except Exception as e:  # network down or date outside the 16-day forecast window
        return {"city": city, "date": date, "error": f"forecast unavailable ({type(e).__name__})"}
    code, rain = daily["weather_code"][0], daily["precipitation_sum"][0] or 0.0
    return {"city": city, "date": date, "max_temp_c": daily["temperature_2m_max"][0], "precip_mm": rain,
            "weather_code": code, "rain": code in WMO_RAIN_CODES or rain >= 2.0}


def get_distance(place_a: str, place_b: str) -> dict:
    """Haversine distance (km) and estimated road travel time between two attraction ids or city names."""
    from config import AVG_SPEED_KMH, ROAD_FACTOR
    pts = []
    for p in (place_a, place_b):
        a = catalog().get(p)
        pts.append((a["lat"], a["lon"]) if a else city_coords(p))
    if None in pts:
        return {"error": f"unknown place in ({place_a}, {place_b})"}
    km = haversine_km(*pts[0], *pts[1])
    return {"from": place_a, "to": place_b, "km": round(km, 1),
            "travel_h": round(km * ROAD_FACTOR / AVG_SPEED_KMH, 2)}


def get_attraction(id: str) -> dict:
    """Full catalog record of an attraction (price, hours, duration, coordinates...)."""
    return catalog().get(id) or {"error": f"unknown attraction id '{id}'"}
