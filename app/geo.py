"""Nearby hospitals and doctors (Module 03 + mentor's 'Google Maps for nearby doctors').

Provider order:
  1. Google Places API (New) Text Search  - when GOOGLE_MAPS_API_KEY is set (needs a Google Cloud billing account)
  2. OpenStreetMap Overpass API            - free, no key, needs internet
  3. nothing found / offline               - the UI shows call 108/112 and a Google Maps search link
Results are cached for 10 minutes per rounded location to save API calls.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time

import app.config  # noqa: F401  (loads .env)

log = logging.getLogger("aihealth.geo")

GOOGLE_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
OVERPASS_URL = os.getenv("OVERPASS_URL", "https://overpass-api.de/api/interpreter")
TIMEOUT = float(os.getenv("MAPS_TIMEOUT_SECONDS", "12"))

# department -> (Google text query, OSM healthcare:speciality regex)
SPECIALITY = {
    "GENMED": ("general physician clinic", "general|internal"),
    "CARDIO": ("cardiologist", "cardiology"),
    "NEURO": ("neurologist", "neurology"),
    "DERM": ("dermatologist skin clinic", "dermatology"),
    "GASTRO": ("gastroenterologist", "gastroenterology|hepatology"),
    "PULMO": ("pulmonologist chest specialist", "pulmonology|pneumology"),
    "ENDO": ("endocrinologist diabetes clinic", "endocrinology|diabetology"),
    "ORTHO": ("orthopedic doctor", "orthopaedics|orthopedics"),
    "INFECT": ("infectious disease specialist", "infectious|internal"),
    "ENT": ("ENT specialist", "otolaryngology|ent"),
    "URO": ("urologist", "urology|nephrology"),
    "SURG": ("general surgeon", "surgery|general_surgery"),
    "PAED": ("pediatrician child specialist", "paediatrics|pediatrics"),
    "GYN": ("gynecologist", "gynaecology|gynecology|obstetrics"),
}

_cache: dict[tuple, tuple[float, dict]] = {}
_lock = threading.Lock()


def provider() -> str:
    return "google" if GOOGLE_KEY else "openstreetmap"


def distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.asin(math.sqrt(a)), 2)


def maps_links(lat: float, lng: float, name: str = "") -> dict:
    from urllib.parse import quote
    return {"directions": f"https://www.google.com/maps/dir/?api=1&destination={lat},{lng}",
            "view": f"https://www.google.com/maps/search/?api=1&query={quote(name) + '%20' if name else ''}{lat},{lng}"}


def _cached(key: tuple, fn):
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < 600:
            return hit[1]
    value = fn()
    if value.get("places"):
        with _lock:
            _cache[key] = (time.time(), value)
    return value


def _finish(places: list[dict], lat: float, lng: float, limit: int) -> list[dict]:
    seen, out = set(), []
    for p in places:
        key = (p["name"].lower(), round(p["lat"], 3), round(p["lng"], 3))
        if key in seen:
            continue
        seen.add(key)
        p["distance_km"] = distance_km(lat, lng, p["lat"], p["lng"])
        p.update(maps_links(p["lat"], p["lng"], p["name"]))
        out.append(p)
    return sorted(out, key=lambda p: p["distance_km"])[:limit]


# ------------------------------------------------------------------ Google Places (New)
def _google(query: str, lat: float, lng: float, radius_m: int) -> list[dict]:
    import httpx
    r = httpx.post(
        "https://places.googleapis.com/v1/places:searchText",
        headers={"X-Goog-Api-Key": GOOGLE_KEY,
                 "X-Goog-FieldMask": "places.id,places.displayName,places.formattedAddress,places.location,"
                                     "places.nationalPhoneNumber,places.googleMapsUri,places.rating"},
        json={"textQuery": query, "maxResultCount": 15,
              "locationBias": {"circle": {"center": {"latitude": lat, "longitude": lng}, "radius": float(radius_m)}}},
        timeout=TIMEOUT)
    r.raise_for_status()
    out = []
    for p in r.json().get("places", []):
        loc = p.get("location") or {}
        if "latitude" not in loc:
            continue
        out.append({"id": p.get("id"), "name": (p.get("displayName") or {}).get("text", "Unnamed"),
                    "address": p.get("formattedAddress", ""), "phone": p.get("nationalPhoneNumber", ""),
                    "lat": loc["latitude"], "lng": loc["longitude"], "rating": p.get("rating"),
                    "google_maps_uri": p.get("googleMapsUri"), "source": "google"})
    return out


# ------------------------------------------------------------------ OpenStreetMap Overpass
def _overpass(selectors: list[str], lat: float, lng: float, radius_m: int) -> list[dict]:
    import httpx
    around = f"(around:{radius_m},{lat},{lng})"
    body = "".join(f"nwr{sel}{around};" for sel in selectors)
    query = f"[out:json][timeout:20];({body});out center tags 60;"
    r = httpx.post(OVERPASS_URL, data={"data": query}, timeout=TIMEOUT,
                   headers={"User-Agent": "AI-Health-System/1.0 (student project)"})
    r.raise_for_status()
    out = []
    for el in r.json().get("elements", []):
        tags = el.get("tags", {})
        plat = el.get("lat", (el.get("center") or {}).get("lat"))
        plng = el.get("lon", (el.get("center") or {}).get("lon"))
        if plat is None or plng is None:
            continue
        name = tags.get("name") or tags.get("name:en") or tags.get("operator")
        if not name:
            continue
        addr = ", ".join(x for x in (tags.get("addr:housenumber"), tags.get("addr:street"), tags.get("addr:city"))
                         if x)
        out.append({"id": f"osm-{el.get('type')}-{el.get('id')}", "name": name, "address": addr,
                    "phone": tags.get("phone") or tags.get("contact:phone") or "", "lat": plat, "lng": plng,
                    "emergency": tags.get("emergency") == "yes",
                    "speciality": tags.get("healthcare:speciality", ""), "source": "openstreetmap"})
    return out


def _search(kind: str, lat: float, lng: float, radius_m: int, department: str | None, limit: int) -> dict:
    errors = []
    if GOOGLE_KEY:
        try:
            q = "hospital emergency" if kind == "hospitals" else SPECIALITY.get(department or "GENMED")[0]
            places = _google(q, lat, lng, radius_m)
            if places:
                return {"source": "google", "places": _finish(places, lat, lng, limit)}
        except Exception as exc:
            errors.append(f"google: {exc.__class__.__name__}")
            log.warning("Google Places failed: %s", exc)
    try:
        if kind == "hospitals":
            sels = ['["amenity"="hospital"]', '["healthcare"="hospital"]']
            places = _overpass(sels, lat, lng, radius_m)
        else:
            spec = SPECIALITY.get(department or "GENMED")[1]
            places = _overpass([f'["healthcare:speciality"~"{spec}",i]'], lat, lng, radius_m)
            if len(places) < 3:  # few clinics are tagged with a speciality in OSM: add general clinics/hospitals
                places += _overpass(['["amenity"="doctors"]', '["amenity"="clinic"]', '["amenity"="hospital"]'],
                                    lat, lng, radius_m)
        return {"source": "openstreetmap", "places": _finish(places, lat, lng, limit)}
    except Exception as exc:
        errors.append(f"openstreetmap: {exc.__class__.__name__}")
        log.warning("Overpass failed: %s", exc)
    return {"source": "unavailable", "places": [], "errors": errors}


def nearby_hospitals(lat: float, lng: float, radius_km: float = 8, limit: int = 12) -> dict:
    key = ("h", round(lat, 2), round(lng, 2), radius_km)
    return _cached(key, lambda: _search("hospitals", lat, lng, int(radius_km * 1000), None, limit))


def nearby_doctors(lat: float, lng: float, department: str, radius_km: float = 8, limit: int = 12) -> dict:
    key = ("d", department, round(lat, 2), round(lng, 2), radius_km)
    return _cached(key, lambda: _search("doctors", lat, lng, int(radius_km * 1000), department, limit))
