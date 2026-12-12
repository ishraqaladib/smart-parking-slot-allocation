"""Central configuration: slot mix, vehicle mix, cost weights and lot layouts.

Everything an experiment might want to vary lives here so runs are repeatable
and easy to describe in the report.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Slot and vehicle types
# --------------------------------------------------------------------------
# Vehicle size classes: 1 = motorbike, 2 = car / EV, 3 = SUV / microbus.
VEHICLE_SIZE = {"motorbike": 1, "car": 2, "ev": 2, "suv": 3}

# Largest vehicle size each slot type can physically hold.
SLOT_CAPACITY = {
    "compact": 1,   # bike / small slot
    "regular": 2,
    "large": 3,
    "ev": 2,        # EV charging bay (EV only)
    "disabled": 3,  # wide bay (permit holders only)
    "reserved": 3,  # pre-booked bay (booker only)
}

SLOT_TYPES = list(SLOT_CAPACITY)

# Share of each slot type in a generated lot (proposal: 60/15/10/10/5 + reserved).
DEFAULT_SLOT_MIX = {
    "regular": 0.55,
    "compact": 0.15,
    "large": 0.10,
    "ev": 0.10,
    "disabled": 0.05,
    "reserved": 0.05,
}

# Share of arriving vehicle types.
DEFAULT_VEHICLE_MIX = {"car": 0.58, "motorbike": 0.14, "suv": 0.14, "ev": 0.14}

# Probability an arriving vehicle has a disabled-access permit.
P_DISABLED_PERMIT = 0.05
# Probability that an arrival holds a booking for a (free) reserved slot.
P_RESERVATION = 0.04
# Probability the driver's destination is the lift (into the building) vs the exit.
P_DEST_LIFT = 0.7

# --------------------------------------------------------------------------
# Movement costs (grid cells ~ metres)
# --------------------------------------------------------------------------
RAMP_COST = 6      # driving up/down one floor on the ramp
LIFT_COST = 4      # walking-equivalent cost of taking the lift one floor


@dataclass
class Weights:
    """Weights w1..w4 of cost(v, s) = w1*D_drive + w2*D_walk + w3*C_lane + w4*P_type."""

    drive: float = 1.0
    walk: float = 1.0
    lane: float = 1.0
    type_penalty: float = 1.0

    def as_tuple(self):
        return (self.drive, self.walk, self.lane, self.type_penalty)


# Per-unit scale for the soft terms so that all four start on comparable scales
# (proposal: "start with equal weights").
LANE_UNIT = 4.0          # one extra car on the lane ~ 4 cells of extra driving
TYPE_WASTE_UNIT = 6.0    # one size class wasted ~ 6 cells
REJECT_COST = 1_000.0    # cost of leaving a batch vehicle without a slot
VIOLATION_PENALTY = 10_000.0  # GA penalty for each broken hard rule


# --------------------------------------------------------------------------
# Lot layouts
# --------------------------------------------------------------------------
@dataclass
class LayoutSpec:
    """Parametric two-or-more floor layout.

    Each floor is a grid with horizontal driving lanes; each lane has one row
    of slots above it and one below. Vertical lanes on the left and right edge
    connect the horizontal lanes. Gates, the exit, lifts and ramps sit on the
    edge lanes.
    """

    name: str
    floors: int = 2
    lane_rows: int = 3          # horizontal lanes per floor
    slot_cols: int = 9          # slots per row
    slot_mix: dict = field(default_factory=lambda: dict(DEFAULT_SLOT_MIX))


LAYOUTS = {
    "small": LayoutSpec("small", floors=2, lane_rows=2, slot_cols=8),      # 64 slots
    "medium": LayoutSpec("medium", floors=2, lane_rows=3, slot_cols=9),    # 108 slots
    "crowded": LayoutSpec("crowded", floors=2, lane_rows=4, slot_cols=12),  # 192 slots
}
