"""Ambulance workflow (Module 03).

India has no public API for booking 108 ambulances, so automatic dispatch is SIMULATED for the
demonstration and is clearly labelled as such in the UI. The real action offered to the patient is always
"Call 108 / 112". The simulation picks the chosen (or nearest) hospital as the ambulance base and moves the
vehicle towards the patient so the live-tracking screen can be demonstrated.
To connect a real provider later, replace `dispatch()` and `status()` with calls to that provider's API.
"""
from __future__ import annotations

import math
import os
import random
import time

from app.geo import distance_km

MODE = os.getenv("AMBULANCE_MODE", "simulated")            # simulated | call_only
SIM_SECONDS = int(os.getenv("AMBULANCE_SIM_SECONDS", "150"))  # demo: whole trip compressed into ~2.5 minutes
DISPATCH_DELAY = 15
CREW = ["Gurdeep Singh", "Ramesh Yadav", "Sukhjit Kaur", "Imran Ali", "Pooja Rani", "Harjinder Pal"]


def _offset_point(lat: float, lng: float, km: float = 3.0) -> tuple[float, float]:
    """A point ~km away, used as the base when no hospital location is known."""
    return lat + km / 111.0 * 0.7, lng + km / (111.0 * max(0.2, abs(math.cos(math.radians(lat))))) * 0.7


def dispatch(lat: float | None, lng: float | None, hospital: dict | None) -> dict:
    if MODE != "simulated" or lat is None or lng is None:
        return {"mode": "call_only", "call": "108",
                "note": "Automatic ambulance dispatch is not available. Call 108 or 112 now."}
    if hospital and hospital.get("lat") is not None and hospital.get("lng") is not None:
        base = {"name": hospital.get("name") or "Nearest hospital", "lat": float(hospital["lat"]),
                "lng": float(hospital["lng"])}
    else:
        blat, blng = _offset_point(lat, lng)
        base = {"name": "Nearest ambulance base (simulated)", "lat": blat, "lng": blng}
    rnd = random.Random(f"{lat:.3f}{lng:.3f}{time.time() // 60}")
    return {
        "mode": "simulated",
        "vehicle_number": f"PB {rnd.randint(10, 65):02d} {rnd.choice('ABCDEFGHJK')}{rnd.choice('ABCDEFGHJK')} "
                          f"{rnd.randint(1000, 9999)}",
        "crew": rnd.choice(CREW),
        "call": "108",
        "base": base,
        "patient": {"lat": lat, "lng": lng},
        "distance_km": distance_km(base["lat"], base["lng"], lat, lng),
        "dispatched_at": time.time(),
        "sim_seconds": SIM_SECONDS,
    }


def status(amb: dict, now: float | None = None) -> dict:
    if not amb or amb.get("mode") != "simulated":
        return {"status": "call_only", **(amb or {})}
    now = now or time.time()
    elapsed = now - amb["dispatched_at"]
    if elapsed < DISPATCH_DELAY:
        progress, state = 0.0, "assigned"
    else:
        progress = min(1.0, (elapsed - DISPATCH_DELAY) / max(1, amb["sim_seconds"]))
        state = "arrived" if progress >= 1 else "en_route"
    b, p = amb["base"], amb["patient"]
    lat = b["lat"] + (p["lat"] - b["lat"]) * progress
    lng = b["lng"] + (p["lng"] - b["lng"]) * progress
    remaining = 0 if state == "arrived" else max(1, round((1 - progress) * amb["sim_seconds"]
                                                          + max(0, DISPATCH_DELAY - elapsed)))
    return {**amb, "status": state, "progress": round(progress, 3),
            "location": {"lat": round(lat, 6), "lng": round(lng, 6)}, "eta_seconds": remaining,
            "remaining_km": round(amb["distance_km"] * (1 - progress), 2)}
