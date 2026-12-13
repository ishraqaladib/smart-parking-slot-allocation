"""One car, step by step: the full decision the smart gate makes for a single
arriving vehicle, kept so it can be shown (``visualize.park_car_html``).

1. Rules (CSP node consistency): every free slot is checked against the hard
   rules; the ones the car may not use are crossed out, with the reason.
2. Scoring: every legal slot gets cost(v, s) = w1*drive + w2*walk + w3*lane + w4*type.
3. Choice: the legal slot with the lowest cost (for a single car this is the
   optimum, so every allocator agrees).
4. Route: the A* path from the gate to the chosen slot.
5. Walk: the shortest walking path from the slot to the lift or the exit.
"""
from __future__ import annotations

from .csp import legal_domain, rule_violations
from .lot import LIFT

REASONS = {
    "size": "too small for this vehicle",
    "ev_only": "EV charging bay",
    "disabled_only": "disabled bay (permit needed)",
    "reserved_only": "booked by someone else",
    "booked_elsewhere": "driver has a booking elsewhere",
}


def walk_path(lot, slot, destination: str) -> list:
    """Shortest walking path from a slot to the driver's destination, read
    back from the walking-distance table built by ``ParkingLot.build``."""
    dist = lot._walk_to_exit if destination == "exit" else lot._walk_to_lift
    pos = slot.pos
    path = [pos]
    while dist[pos] > 0:
        for n, w in lot.walk_neighbors(pos):
            if destination == "lift" and n[0] != pos[0]:
                continue
            if dist.get(n, 1 << 30) + w == dist[pos]:
                pos = n
                break
        else:  # pragma: no cover - the table is built from the same graph
            break
        path.append(pos)
    if destination == "lift" and lot.cell(pos) != LIFT:  # pragma: no cover
        raise ValueError("walk path did not reach a lift")
    return path


def plan_single_car(lot, routes, model, vehicle, free: set, lane_load: dict | None = None) -> dict:
    """Run every step of the decision for one vehicle and return what happened.

    ``model`` is a ``CostModel``; ``free`` the indices of free slots.
    """
    lane_load = lane_load or {}
    legal = legal_domain(vehicle, lot, free)
    illegal = {}
    for i in sorted(free - legal):
        broken = rule_violations(vehicle, lot.slots[i]) or ["booked_elsewhere"]
        illegal[i] = broken

    candidates = []
    for i in sorted(legal):
        slot = lot.slots[i]
        load = lane_load.get(slot.lane, 0)
        drive, walk, lane, ptype = model.terms(vehicle, slot, load)
        candidates.append({
            "idx": i, "sid": slot.sid, "type": slot.stype,
            "drive": drive, "walk": walk, "lane": lane, "type_penalty": ptype,
            "cars_on_lane": load, "cost": model.cost(vehicle, slot, load),
        })
    candidates.sort(key=lambda c: (c["cost"], c["idx"]))

    story = {
        "vehicle": {"vtype": vehicle.vtype, "gate": vehicle.gate, "destination": vehicle.destination,
                    "permit": vehicle.disabled_permit, "booking": vehicle.reservation,
                    "size": vehicle.size, "gate_pos": list(lot.gates[vehicle.gate])},
        "occupied": sorted(set(range(len(lot.slots))) - set(free)),
        "illegal": illegal,
        "candidates": candidates,
        "weights": model.w.as_tuple(),
        "chosen": None, "route": [], "route_cost": None, "expanded": 0, "walk": [],
    }
    if candidates:
        best = lot.slots[candidates[0]["idx"]]
        res = routes.route(vehicle.gate, best)
        story.update({
            "chosen": best.idx, "route": [list(p) for p in res.path], "route_cost": res.cost,
            "expanded": res.expanded,
            "walk": [list(p) for p in walk_path(lot, best, vehicle.destination)],
        })
    return story
