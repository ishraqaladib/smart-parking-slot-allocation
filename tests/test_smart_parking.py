import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smart_parking import config  # noqa: E402
from smart_parking.allocators import make_allocator  # noqa: E402
from smart_parking.csp import ParkingCSP, ac3, legal_domain, rule_violations  # noqa: E402
from smart_parking.lot import generate_lot  # noqa: E402
from smart_parking.search import astar, bfs, make_heuristic, ucs  # noqa: E402
from smart_parking.simulator import Simulator, evaluate, make_batch_scenario  # noqa: E402
from smart_parking.vehicles import Vehicle  # noqa: E402

AI = ["greedy", "hill_climbing", "simulated_annealing", "genetic", "nearest"]


@pytest.fixture(scope="module")
def lot():
    return generate_lot("medium", 0)


# ----------------------------------------------------------------- lot model
def test_layout_sizes():
    sizes = {name: len(generate_lot(name, 0).slots) for name in config.LAYOUTS}
    assert sizes["medium"] == 108  # "about 100 slots" on 2 floors
    assert sizes["small"] < sizes["medium"] < sizes["crowded"]


def test_slot_mix_and_disabled_near_lift(lot):
    by = lot.summary()["by_type"]
    assert set(by) == set(config.SLOT_TYPES)
    dis = [lot.walk_distance(s, "lift") for s in lot.slots if s.stype == "disabled"]
    reg = [lot.walk_distance(s, "lift") for s in lot.slots if s.stype == "regular"]
    assert max(dis) <= min(reg) + 2


# ------------------------------------------------------------------- search
def test_astar_matches_ucs_and_expands_less(lot):
    total_a = total_u = 0
    for gate, g in lot.gates.items():
        for s in lot.slots:
            a, u, b = astar(lot, g, s.pos), ucs(lot, g, s.pos), bfs(lot, g, s.pos)
            assert a.found and a.cost == u.cost == b.cost
            assert a.path[0] == g and a.path[-1] == s.pos
            total_a += a.expanded
            total_u += u.expanded
    assert total_a < total_u


def test_heuristic_is_admissible(lot):
    s = lot.slot_by_id("F2-17")
    h = make_heuristic(lot, s.pos)
    # true cost-to-go from every drivable cell, via UCS
    for f in range(lot.floors):
        for r in range(lot.height):
            for c in range(lot.width):
                p = (f, r, c)
                if lot.cell(p) in ".GR":
                    true = ucs(lot, p, s.pos).cost
                    assert h(p) <= true


def test_paths_never_drive_through_slots(lot):
    for s in lot.slots[::7]:
        path = astar(lot, lot.gates["A"], s.pos).path
        assert all(lot.cell(p) != "S" for p in path[:-1])


# ---------------------------------------------------------------------- CSP
def test_rules():
    lot = generate_lot("medium", 0)
    ev = next(s for s in lot.slots if s.stype == "ev")
    dis = next(s for s in lot.slots if s.stype == "disabled")
    res = next(s for s in lot.slots if s.stype == "reserved")
    comp = next(s for s in lot.slots if s.stype == "compact")
    assert "ev_only" in rule_violations(Vehicle("car"), ev)
    assert not rule_violations(Vehicle("ev"), ev)
    assert "disabled_only" in rule_violations(Vehicle("car"), dis)
    assert not rule_violations(Vehicle("car", disabled_permit=True), dis)
    assert "reserved_only" in rule_violations(Vehicle("car"), res)
    assert not rule_violations(Vehicle("car", reservation=res.sid), res)
    assert "size" in rule_violations(Vehicle("suv"), comp)
    # a booker whose slot is free is sent there
    free = set(range(len(lot.slots)))
    assert legal_domain(Vehicle("car", reservation=res.sid), lot, free) == {res.idx}


def test_ac3_prunes_singletons():
    d = {0: {1}, 1: {1, 2}, 2: {2, 3}}
    assert ac3(d)
    assert d == {0: {1}, 1: {2}, 2: {3}}
    assert not ac3({0: {1}, 1: {1}})


def test_csp_mrv_finds_solution():
    domains = {0: {1, 2, 3}, 1: {1}, 2: {1, 2}}
    sol, rej = ParkingCSP(domains).solve()
    assert rej == [] and sol == {1: 1, 2: 2, 0: 3}


def test_csp_rejects_only_when_oversubscribed():
    domains = {0: {1}, 1: {1}, 2: {1, 2}, 3: set()}
    sol, rej = ParkingCSP(domains).solve()
    assert len(sol) == 2 and len(set(sol.values())) == 2
    assert 3 in rej and len(rej) == 2


# --------------------------------------------------------------- allocators
@pytest.mark.parametrize("name", AI)
@pytest.mark.parametrize("occ,n", [(0.5, 10), (0.8, 25), (0.95, 15)])
def test_allocators_respect_hard_rules(name, occ, n):
    for seed in range(3):
        lot = generate_lot("medium", seed)
        prob = make_batch_scenario(lot, occ, n, seed)
        assign = make_allocator(name, seed).allocate(prob)
        assert prob.is_valid(assign)
        r = evaluate(prob, assign)
        assert r["violations"] == 0


@pytest.mark.parametrize("occ,n", [(0.5, 25), (0.95, 20)])
def test_batch_methods_place_as_many_as_possible(occ, n):
    for seed in range(3):
        lot = generate_lot("medium", seed)
        prob = make_batch_scenario(lot, occ, n, seed)
        sol, _ = ParkingCSP({i: d for i, d in enumerate(prob.domains)}).solve()
        best = len(sol)
        for name in ("hill_climbing", "simulated_annealing", "genetic"):
            assign = make_allocator(name, seed).allocate(prob)
            assert sum(s is not None for s in assign) == best


def test_local_search_not_worse_than_greedy():
    for seed in range(4):
        lot = generate_lot("crowded", seed)
        prob = make_batch_scenario(lot, 0.5, 25, seed)
        g = prob.total(make_allocator("greedy").allocate(prob))
        for name in ("hill_climbing", "simulated_annealing"):
            assert prob.total(make_allocator(name, seed).allocate(prob)) <= g + 1e-6


def test_delta_evaluation_matches_full_recompute():
    lot = generate_lot("medium", 1)
    prob = make_batch_scenario(lot, 0.5, 12, 1)
    rng = random.Random(0)
    assign = make_allocator("greedy").allocate(prob)
    counts = prob.lane_counts(assign)
    for _ in range(200):
        i = rng.randrange(len(prob))
        used = set(s for s in assign if s is not None)
        cand = [s for s in prob.domains[i] if s not in used] + [None]
        new = rng.choice(cand)
        before = prob.total(assign)
        d = prob.delta_move(assign, counts, i, new)
        prob.apply_move(assign, counts, i, new)
        assert abs(prob.total(assign) - before - d) < 1e-6


# ---------------------------------------------------------------- simulator
@pytest.mark.parametrize("name,window", [("greedy", 1), ("simulated_annealing", 3), ("random", 1)])
def test_day_simulation(name, window):
    lot = generate_lot("small", 0)
    res = Simulator(lot, make_allocator(name, 0), seed=0, start_hour=7, end_hour=11,
                    batch_window=window).run()
    m = res.metrics()
    assert m["arrivals"] > 0 and res.placed + res.rejected == res.arrivals
    if name != "random":
        assert m["violations"] == 0
    assert max(o for _, o in res.occupancy) <= len(lot.slots)


# ------------------------------------------------------------- one car, step by step
def test_single_car_picks_cheapest_legal_slot(lot):
    from smart_parking.search import RouteCache
    from smart_parking.single_car import plan_single_car
    from smart_parking.visualize import park_car_html

    routes = RouteCache(lot)
    snap = make_batch_scenario(lot, 0.6, 0, 1, routes=routes)
    for vtype in ("car", "suv", "ev", "motorbike"):
        for dest in ("lift", "exit"):
            v = Vehicle(vtype, gate="B", destination=dest)
            story = plan_single_car(lot, routes, snap.model, v, snap.free, snap.lane_load)
            legal = legal_domain(v, lot, snap.free)
            assert {c["idx"] for c in story["candidates"]} == legal
            assert set(story["illegal"]) == snap.free - legal
            assert set(story["occupied"]).isdisjoint(snap.free)
            best = story["candidates"][0]
            assert story["chosen"] == best["idx"]
            assert best["cost"] == min(c["cost"] for c in story["candidates"])
            assert not rule_violations(v, lot.slots[best["idx"]])
            route = [tuple(p) for p in story["route"]]
            assert route[0] == lot.gates["B"] and route[-1] == lot.slots[best["idx"]].pos
            walk = [tuple(p) for p in story["walk"]]
            assert len(walk) - 1 <= best["walk"]  # lift hops cost more than one step
            assert lot.cell(walk[-1]) == ("E" if dest == "exit" else "L")
            assert '"chosen": %d' % best["idx"] in park_car_html(lot, story)


def test_single_car_booking_and_full_lot(lot):
    from smart_parking.search import RouteCache
    from smart_parking.single_car import plan_single_car

    routes = RouteCache(lot)
    snap = make_batch_scenario(lot, 0.0, 0, 1, routes=routes)
    booked = next(s for s in lot.slots if s.stype == "reserved")
    story = plan_single_car(lot, routes, snap.model, Vehicle("car", reservation=booked.sid), snap.free)
    assert story["chosen"] == booked.idx and len(story["candidates"]) == 1
    full = plan_single_car(lot, routes, snap.model, Vehicle("suv"), set())
    assert full["chosen"] is None and full["route"] == [] and not full["candidates"]
