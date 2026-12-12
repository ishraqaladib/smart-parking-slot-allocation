"""Hourly arrival-rate profile.

By default the profile is a built-in curve with morning and evening peaks,
shaped like the occupancy curve of the Parking Birmingham dataset (UCI,
doi:10.24432/C51K5Z) and extended to the evening. If you download that
dataset and save it as ``data/parking_birmingham.csv`` (columns
SystemCodeNumber, Capacity, Occupancy, LastUpdated), ``load_birmingham_profile``
rebuilds the 8:00-16:30 part of the curve from the real data.
"""
from __future__ import annotations

import csv
import os
from datetime import datetime

# Relative demand by hour of day (0..1). 7:00-22:00.
BUILTIN_PROFILE = {
    7: 0.35, 8: 0.80, 9: 0.95, 10: 0.70, 11: 0.55, 12: 0.62, 13: 0.60,
    14: 0.50, 15: 0.55, 16: 0.75, 17: 0.92, 18: 0.85, 19: 0.60, 20: 0.40, 21: 0.20,
}
PEAK_ARRIVALS_PER_SLOT_HOUR = 0.85

_profile = dict(BUILTIN_PROFILE)

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "parking_birmingham.csv")


def hourly_rate(hour: float, n_slots: int) -> float:
    """Expected arrivals per hour at a (fractional) hour of day."""
    h = int(hour)
    return _profile.get(h, 0.0) * PEAK_ARRIVALS_PER_SLOT_HOUR * n_slots


def load_birmingham_profile(path: str = DATA_PATH) -> dict | None:
    """Average occupancy rate by hour from the Birmingham CSV, normalised to 0..1
    and merged into the built-in profile. Returns None if the file is absent."""
    if not os.path.exists(path):
        return None
    sums, counts = {}, {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                t = datetime.strptime(row["LastUpdated"], "%Y-%m-%d %H:%M:%S")
                rate = float(row["Occupancy"]) / float(row["Capacity"])
            except (KeyError, ValueError, ZeroDivisionError):
                continue
            sums[t.hour] = sums.get(t.hour, 0.0) + rate
            counts[t.hour] = counts.get(t.hour, 0) + 1
    if not sums:
        return None
    occ = {h: sums[h] / counts[h] for h in sums}
    # Arrivals drive occupancy *changes*; use the rise in occupancy (plus a floor
    # for turnover) as the relative arrival rate.
    hours = sorted(occ)
    rel = {}
    for a, b in zip(hours, hours[1:]):
        rel[a] = max(0.15, occ[b] - occ[a] + 0.4 * occ[a])
    top = max(rel.values())
    profile = dict(BUILTIN_PROFILE)
    for h, r in rel.items():
        profile[h] = r / top
    return profile


def use_profile(profile: dict | None):
    global _profile
    _profile = dict(profile or BUILTIN_PROFILE)


def current_profile() -> dict:
    return dict(_profile)
