"""Discrete-time parking simulator plus batch-scenario helpers.

The simulator steps one minute at a time over an operating day. Arrivals
follow a Poisson process whose hourly rate has morning and evening peaks
(shaped on the Parking Birmingham occupancy curve, see ``demand.py``); each
vehicle gets a random type, permit, booking, destination and stay. Departures
free their slots. Every decision reads and updates one shared occupancy state.
"""
from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass, field

from . import config
from .cost import BatchProblem, CostModel
from .csp import rule_violations
from .demand import hourly_rate
from .search import RouteCache
from .vehicles import random_vehicle

MANOEUVRE_MINUTES = 3  # a car counts towards its lane's congestion this long


def poisson(rng, lam):
    """Knuth's method; fine for the small per-minute rates used here."""
    if lam <= 0:
        return 0
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


# ---------------------------------------------------------------------------
# Evaluating one assignment
# ---------------------------------------------------------------------------
def evaluate(prob: BatchProblem, assign: list) -> dict:
    """Score an assignment with the real cost model, so baselines that break
    rules (and therefore fall outside the legal domains) are scored too."""
    lot, model = prob.lot, prob.model
    drive, walk, viol, placed = [], [], 0, 0
    used = [s for s in assign if s is not None]
    viol += len(used) - len(set(used))           # two cars in one slot
    viol += sum(1 for s in used if s not in prob.free)  # slot was not free
    lane_count = {}
    for s in assign:
        if s is not None:
            lane = lot.slots[s].lane
            lane_count[lane] = lane_count.get(lane, 0) + 1
    total = 0.0
    sizes = {}
    for v in prob.vehicles:
        sizes[v.size] = sizes.get(v.size, 0) + 1
    for v, s in zip(prob.vehicles, assign):
        if s is None:
            total += config.REJECT_COST
            continue
        slot = lot.slots[s]
        placed += 1
        viol += len(rule_violations(v, slot))
        others = dict(sizes)
        others[v.size] -= 1
        load = prob.lane_load.get(slot.lane, 0) + lane_count[slot.lane] - 1
        total += model.cost(v, slot, load, others)
        d, w, _, _ = model.terms(v, slot)
        drive.append(d)
        walk.append(w)
    n = len(assign)
    return {
        "placed": placed,
        "rejected": n - placed,
        "rejected_pct": 100.0 * (n - placed) / n if n else 0.0,
        "avg_drive": statistics.fmean(drive) if drive else 0.0,
        "avg_walk": statistics.fmean(walk) if walk else 0.0,
        "violations": viol,
        "total_cost": total,
    }


def make_batch_scenario(lot, occupancy: float, n_cars: int, seed: int,
                        routes=None, weights=None, peak=True) -> BatchProblem:
    """A peak-hour snapshot: ``occupancy`` of the slots already taken, and
    ``n_cars`` vehicles waiting at the gates at once."""
    rng = random.Random(seed)
    n_taken = int(round(occupancy * len(lot.slots)))
    taken = set(rng.sample(range(len(lot.slots)), n_taken))
    free = set(range(len(lot.slots))) - taken
    free_reserved = [lot.slots[i].sid for i in free if lot.slots[i].stype == "reserved"]
    vehicles = []
    for _ in range(n_cars):
        v = random_vehicle(rng, lot, free_reserved=free_reserved)
        if v.reservation:
            free_reserved.remove(v.reservation)
        vehicles.append(v)
    lane_load = {}
    if peak:  # some cars are still manoeuvring
        for lane in lot.lanes:
            lane_load[lane] = rng.choice((0, 0, 0, 1, 1, 2))
    routes = routes or RouteCache(lot)
    model = CostModel(lot, routes, weights)
    return BatchProblem(vehicles, lot, model, free, lane_load)


def run_batch(prob, allocator) -> dict:
    t0 = time.perf_counter()
    assign = allocator.allocate(prob)
    ms = (time.perf_counter() - t0) * 1000
    res = evaluate(prob, assign)
    res["decision_ms"] = ms
    res["assign"] = assign
    return res


# ---------------------------------------------------------------------------
# Day-long simulation
# ---------------------------------------------------------------------------
@dataclass
class SimResult:
    allocator: str
    arrivals: int = 0
    placed: int = 0
    rejected: int = 0
    violations: int = 0
    stolen_bookings: int = 0
    drive: list = field(default_factory=list)
    walk: list = field(default_factory=list)
    decision_ms: list = field(default_factory=list)
    occupancy: list = field(default_factory=list)   # (minute, occupied count)
    slots_used: set = field(default_factory=set)
    n_slots: int = 0
    trace: list = field(default_factory=list)

    def metrics(self) -> dict:
        occ = [o for _, o in self.occupancy]
        return {
            "allocator": self.allocator,
            "arrivals": self.arrivals,
            "avg_drive": statistics.fmean(self.drive) if self.drive else 0.0,
            "avg_walk": statistics.fmean(self.walk) if self.walk else 0.0,
            "violations": self.violations,
            "rejected_pct": 100.0 * self.rejected / self.arrivals if self.arrivals else 0.0,
            "utilisation_pct": 100.0 * statistics.fmean(occ) / self.n_slots if occ else 0.0,
            "slots_touched_pct": 100.0 * len(self.slots_used) / self.n_slots,
            "decision_ms": statistics.fmean(self.decision_ms) if self.decision_ms else 0.0,
            "stolen_bookings": self.stolen_bookings,
        }


class Simulator:
    def __init__(self, lot, allocator, seed=0, weights=None, start_hour=7, end_hour=22,
                 demand_scale=1.0, batch_window=1, initial_occupancy=0.0, record_trace=False):
        self.lot = lot
        self.allocator = allocator
        self.rng = random.Random(seed)
        self.routes = RouteCache(lot)
        self.model = CostModel(lot, self.routes, weights)
        self.start_hour, self.end_hour = start_hour, end_hour
        self.demand_scale = demand_scale
        self.batch_window = max(1, batch_window)
        self.record_trace = record_trace
        self.free = set(range(len(lot.slots)))
        self.parked = {}       # slot idx -> (vehicle, leave_minute)
        self.recent = []       # (minute, lane) of recent assignments
        self.queue = []
        self.booked = set()    # reserved slot ids with an active booking
        self.result = SimResult(allocator.name, n_slots=len(lot.slots))
        if initial_occupancy:
            for s in self.rng.sample(sorted(self.free), int(initial_occupancy * len(lot.slots))):
                v = random_vehicle(self.rng, lot)
                self.free.discard(s)
                self.parked[s] = (v, self.rng.uniform(0, 90))

    def lane_load(self, now):
        self.recent = [(t, ln) for t, ln in self.recent if now - t < MANOEUVRE_MINUTES]
        load = {}
        for _, ln in self.recent:
            load[ln] = load.get(ln, 0) + 1
        return load

    def _depart(self, now):
        for s, (v, leave) in list(self.parked.items()):
            if leave <= now:
                del self.parked[s]
                self.free.add(s)
                if self.record_trace:
                    self.result.trace.append({"t": now, "ev": "depart", "slot": s})

    def _arrive(self, now):
        lam = hourly_rate(self.start_hour + now / 60.0, len(self.lot.slots)) * self.demand_scale / 60.0
        for _ in range(poisson(self.rng, lam)):
            free_res = [self.lot.slots[i].sid for i in self.free
                        if self.lot.slots[i].stype == "reserved" and self.lot.slots[i].sid not in self.booked]
            v = random_vehicle(self.rng, self.lot, arrival=now, free_reserved=free_res)
            if v.reservation:
                self.booked.add(v.reservation)
            self.queue.append(v)
            self.result.arrivals += 1

    def _allocate(self, now):
        if not self.queue:
            return
        batches = [[v] for v in self.queue] if self.batch_window == 1 else [self.queue]
        self.queue = []
        for batch in batches:
            prob = BatchProblem(batch, self.lot, self.model, self.free, self.lane_load(now))
            t0 = time.perf_counter()
            assign = self.allocator.allocate(prob)
            self.result.decision_ms.append((time.perf_counter() - t0) * 1000)
            for v, s in zip(batch, assign):
                if v.reservation:
                    self.booked.discard(v.reservation)
                    if self.lot.slot_by_id(v.reservation).idx not in self.free:
                        self.result.stolen_bookings += 1
                if s is None:
                    self.result.rejected += 1
                    if self.record_trace:
                        self.result.trace.append({"t": now, "ev": "reject", "v": v.label()})
                    continue
                slot = self.lot.slots[s]
                if s not in self.free:
                    raise RuntimeError(f"{self.allocator.name} assigned taken slot {slot.sid}")
                self.free.discard(s)
                self.parked[s] = (v, now + v.stay)
                self.recent.append((now, slot.lane))
                self.result.placed += 1
                self.result.violations += len(rule_violations(v, slot))
                self.result.slots_used.add(s)
                route = self.routes.route(v.gate, slot)
                self.result.drive.append(route.cost)
                self.result.walk.append(self.lot.walk_distance(slot, v.destination))
                if self.record_trace:
                    self.result.trace.append({
                        "t": now, "ev": "park", "slot": s, "v": v.label(), "vtype": v.vtype,
                        "gate": v.gate, "path": [list(p) for p in route.path],
                        "violations": rule_violations(v, slot),
                    })

    def run(self) -> SimResult:
        minutes = (self.end_hour - self.start_hour) * 60
        for now in range(minutes):
            self._depart(now)
            self._arrive(now)
            if (now + 1) % self.batch_window == 0:
                self._allocate(now)
            self.result.occupancy.append((now, len(self.parked)))
        return self.result
