"""In-lot route planning: A*, BFS and uniform-cost search, written from scratch.

All three search the lot's driving graph (see ``ParkingLot.drive_neighbors``)
and return a ``SearchResult`` with the path, its cost and the number of nodes
expanded, so the experiments can compare them on equal terms.
"""
from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass

from . import config


@dataclass
class SearchResult:
    path: list            # list of positions from start to goal (empty if none)
    cost: float           # total path cost (inf if unreachable)
    expanded: int         # nodes removed from the frontier and expanded
    seconds: float

    @property
    def found(self):
        return bool(self.path)


def manhattan(a, b):
    return abs(a[1] - b[1]) + abs(a[2] - b[2])


def make_heuristic(lot, goal):
    """h(n): Manhattan distance on the same floor; when floors differ, the
    distance via the best ramp plus the ramp cost per floor. Ramps sit at the
    same (row, col) on every floor, so this never overestimates (admissible)."""
    ramps_by_floor = {}
    for r in lot.ramps:
        ramps_by_floor.setdefault(r[0], []).append(r)

    def h(n):
        if n[0] == goal[0]:
            return manhattan(n, goal)
        floors = abs(n[0] - goal[0])
        best = min(manhattan(n, r) + manhattan(r, goal) for r in ramps_by_floor[n[0]])
        return best + floors * config.RAMP_COST

    return h


def _reconstruct(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def astar(lot, start, goal, heuristic=None) -> SearchResult:
    t0 = time.perf_counter()
    h = heuristic or make_heuristic(lot, goal)
    tie = itertools.count()
    g = {start: 0}
    parent = {start: None}
    frontier = [(h(start), next(tie), start)]
    closed = set()
    expanded = 0
    while frontier:
        _, _, u = heapq.heappop(frontier)
        if u in closed:
            continue
        if u == goal:
            return SearchResult(_reconstruct(parent, u), g[u], expanded, time.perf_counter() - t0)
        closed.add(u)
        expanded += 1
        for v, w in lot.drive_neighbors(u, goal):
            ng = g[u] + w
            if ng < g.get(v, float("inf")):
                g[v] = ng
                parent[v] = u
                heapq.heappush(frontier, (ng + h(v), next(tie), v))
    return SearchResult([], float("inf"), expanded, time.perf_counter() - t0)


def greedy_best_first(lot, start, goal) -> SearchResult:
    """Greedy best-first search: expands by h(n) only, ignoring g(n). Usually
    expands very few nodes but is not guaranteed to return the shortest path.
    Included in the routing experiment to show why A* adds g(n)."""
    t0 = time.perf_counter()
    h = make_heuristic(lot, goal)
    tie = itertools.count()
    parent = {start: None}
    frontier = [(h(start), next(tie), start)]
    closed = set()
    expanded = 0
    while frontier:
        _, _, u = heapq.heappop(frontier)
        if u in closed:
            continue
        if u == goal:
            path = _reconstruct(parent, u)
            return SearchResult(path, path_cost(lot, path), expanded, time.perf_counter() - t0)
        closed.add(u)
        expanded += 1
        for v, _ in lot.drive_neighbors(u, goal):
            if v not in parent:
                parent[v] = u
                heapq.heappush(frontier, (h(v), next(tie), v))
    return SearchResult([], float("inf"), expanded, time.perf_counter() - t0)


def ucs(lot, start, goal) -> SearchResult:
    """Uniform-cost search = A* with h = 0."""
    return astar(lot, start, goal, heuristic=lambda n: 0)


def bfs(lot, start, goal) -> SearchResult:
    """Breadth-first search. Optimal in number of moves, not in cost: a ramp
    move counts as one step, so BFS may return a path that is costlier than
    A*'s when floors differ. The experiments report this."""
    t0 = time.perf_counter()
    parent = {start: None}
    q = deque([start])
    expanded = 0
    while q:
        u = q.popleft()
        if u == goal:
            path = _reconstruct(parent, u)
            return SearchResult(path, path_cost(lot, path), expanded, time.perf_counter() - t0)
        expanded += 1
        for v, _ in lot.drive_neighbors(u, goal):
            if v not in parent:
                parent[v] = u
                q.append(v)
    return SearchResult([], float("inf"), expanded, time.perf_counter() - t0)


def path_cost(lot, path):
    total = 0
    for a, b in zip(path, path[1:]):
        total += config.RAMP_COST if a[0] != b[0] else 1
    return total


ALGORITHMS = {"astar": astar, "ucs": ucs, "bfs": bfs, "greedy_bfs": greedy_best_first}


class RouteCache:
    """Caches A* routes gate -> slot. The lane network is static, so each
    route only needs to be planned once per lot."""

    def __init__(self, lot):
        self.lot = lot
        self._cache = {}
        self.expanded = 0

    def route(self, gate: str, slot) -> SearchResult:
        key = (gate, slot.idx)
        res = self._cache.get(key)
        if res is None:
            res = astar(self.lot, self.lot.gates[gate], slot.pos)
            self.expanded += res.expanded
            self._cache[key] = res
        return res

    def distance(self, gate: str, slot) -> float:
        return self.route(gate, slot).cost
