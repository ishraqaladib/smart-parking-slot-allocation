"""Vehicle profiles as read at the entry gate."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

from . import config

_ids = itertools.count(1)


@dataclass
class Vehicle:
    vtype: str                       # motorbike | car | suv | ev
    gate: str = "A"                  # entry gate name
    destination: str = "lift"        # 'lift' or 'exit'
    disabled_permit: bool = False
    reservation: str | None = None   # slot id the driver booked, if any
    arrival: float = 0.0             # minutes since simulation start
    stay: float = 60.0               # minutes parked
    vid: int = 0

    def __post_init__(self):
        if not self.vid:
            self.vid = next(_ids)

    @property
    def size(self) -> int:
        return config.VEHICLE_SIZE[self.vtype]

    @property
    def is_ev(self) -> bool:
        return self.vtype == "ev"

    def label(self) -> str:
        tags = [self.vtype]
        if self.disabled_permit:
            tags.append("permit")
        if self.reservation:
            tags.append(f"booked {self.reservation}")
        return f"V{self.vid}({', '.join(tags)})"


def random_vehicle(rng, lot, arrival=0.0, free_reserved=(), vehicle_mix=None) -> Vehicle:
    """Draw a random vehicle profile.

    ``free_reserved``: ids of reserved slots that are currently free, from
    which a booking may be drawn.
    """
    mix = vehicle_mix or config.DEFAULT_VEHICLE_MIX
    vtype = rng.choices(list(mix), weights=list(mix.values()))[0]
    reservation = None
    if free_reserved and vtype != "motorbike" and rng.random() < config.P_RESERVATION:
        reservation = rng.choice(list(free_reserved))
    stay = max(10.0, rng.lognormvariate(4.3, 0.6))  # median ~74 min
    return Vehicle(
        vtype=vtype,
        gate=rng.choice(sorted(lot.gates)),
        destination="lift" if rng.random() < config.P_DEST_LIFT else "exit",
        disabled_permit=vtype != "motorbike" and rng.random() < config.P_DISABLED_PERMIT,
        reservation=reservation,
        arrival=arrival,
        stay=stay,
    )
