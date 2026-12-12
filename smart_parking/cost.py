"""Cost function and the batch-allocation problem the optimisers work on.

cost(v, s) = w1 * D_drive(g_v, s) + w2 * D_walk(s, e_v) + w3 * C_lane(s) + w4 * P_type(v, s)

* D_drive - A* path length from the vehicle's gate to the slot
* D_walk  - walking distance from the slot to the driver's exit or lift
* C_lane  - congestion on the slot's lane: cars currently manoeuvring there,
            plus other cars of the same batch sent to that lane
* P_type  - penalty for wasting a scarce, larger slot, scaled up when vehicles
            that need that slot size are queued

For a batch the agent minimises the sum of cost(v, s). Because C_lane depends
on how many batch cars share a lane, the batch cost is *not* separable, which
is what makes local search and the GA worthwhile.
"""
from __future__ import annotations

from collections import Counter

from . import config
from .csp import legal_domain

PLAIN_TYPES = {"regular", "compact", "large"}


class CostModel:
    def __init__(self, lot, routes, weights: config.Weights | None = None):
        self.lot = lot
        self.routes = routes
        self.w = weights or config.Weights()

    def terms(self, v, slot, lane_load=0, queued_sizes=None):
        """The four raw terms (before weighting)."""
        drive = self.routes.distance(v.gate, slot)
        walk = self.lot.walk_distance(slot, v.destination)
        lane = config.LANE_UNIT * lane_load
        waste = 0
        if slot.stype in PLAIN_TYPES:
            waste = max(0, slot.capacity - v.size)
        demand = (queued_sizes or {}).get(slot.capacity, 0)
        ptype = config.TYPE_WASTE_UNIT * waste * (1 + demand)
        return drive, walk, lane, ptype

    def cost(self, v, slot, lane_load=0, queued_sizes=None) -> float:
        d, wk, ln, pt = self.terms(v, slot, lane_load, queued_sizes)
        w = self.w
        return w.drive * d + w.walk * wk + w.lane * ln + w.type_penalty * pt


class BatchProblem:
    """A batch of vehicles to place at once, with precomputed legal domains
    and separable base costs. ``assign`` is a list: slot index or None
    (rejected) for each vehicle."""

    def __init__(self, vehicles, lot, model: CostModel, free: set, lane_load: dict | None = None):
        self.vehicles = list(vehicles)
        self.lot = lot
        self.model = model
        self.free = set(free)
        self.lane_load = lane_load or {}
        sizes = Counter(v.size for v in self.vehicles)
        self.domains = [legal_domain(v, lot, self.free) for v in self.vehicles]
        self.base = []
        for v, dom in zip(self.vehicles, self.domains):
            others = dict(sizes)
            others[v.size] -= 1
            self.base.append({s: model.cost(v, lot.slots[s], self.lane_load.get(lot.slots[s].lane, 0), others)
                              for s in dom})
        self.lane_of = [s.lane for s in lot.slots]
        self.pair_unit = model.w.lane * config.LANE_UNIT

    def __len__(self):
        return len(self.vehicles)

    # ---------------------------------------------------------------- totals
    def lane_counts(self, assign):
        return Counter(self.lane_of[s] for s in assign if s is not None)

    def total(self, assign) -> float:
        t = 0.0
        for i, s in enumerate(assign):
            t += config.REJECT_COST if s is None else self.base[i][s]
        for k in self.lane_counts(assign).values():
            t += self.pair_unit * k * (k - 1)
        return t

    def vehicle_cost(self, assign, i, counts=None) -> float:
        s = assign[i]
        if s is None:
            return config.REJECT_COST
        counts = counts or self.lane_counts(assign)
        return self.base[i][s] + self.pair_unit * (counts[self.lane_of[s]] - 1)

    # ---------------------------------------------------------------- deltas
    def delta_move(self, assign, counts, i, new):
        old = assign[i]
        d = (config.REJECT_COST if new is None else self.base[i][new]) - \
            (config.REJECT_COST if old is None else self.base[i][old])
        lo = None if old is None else self.lane_of[old]
        ln = None if new is None else self.lane_of[new]
        if lo != ln:
            if lo is not None:
                d -= self.pair_unit * 2 * (counts[lo] - 1)
            if ln is not None:
                d += self.pair_unit * 2 * counts[ln]
        return d

    def apply_move(self, assign, counts, i, new):
        old = assign[i]
        if old is not None:
            counts[self.lane_of[old]] -= 1
        if new is not None:
            counts[self.lane_of[new]] += 1
        assign[i] = new

    def delta_swap(self, assign, i, j):
        a, b = assign[i], assign[j]
        return self.base[i][b] + self.base[j][a] - self.base[i][a] - self.base[j][b]

    def can_swap(self, assign, i, j):
        a, b = assign[i], assign[j]
        return a is not None and b is not None and b in self.domains[i] and a in self.domains[j]

    def is_valid(self, assign) -> bool:
        used = [s for s in assign if s is not None]
        return len(used) == len(set(used)) and all(
            s is None or s in self.domains[i] for i, s in enumerate(assign))
