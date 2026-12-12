"""Hard parking rules and a constraint-satisfaction solver.

Variables: the vehicles waiting to park.
Domains:   slots on the map (pruned by the unary rules below = node consistency).
Constraints:
  * unary  - the slot is free, the vehicle fits, EV bays only for EVs,
             disabled bays only for permit holders, reserved bays only for
             the driver who booked them;
  * binary - no two vehicles share a slot (all-different).

Solver: backtracking search with MRV variable ordering, LCV value ordering,
forward checking and AC-3 (as a pre-processing step and, optionally, after
every assignment = MAC). A node limit plus a greedy fallback stops the search
from blowing up at very high occupancy.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Hard rules
# ---------------------------------------------------------------------------
def rule_violations(vehicle, slot) -> list:
    """Return the hard rules broken by putting ``vehicle`` in ``slot``
    (ignoring occupancy, which is checked separately)."""
    broken = []
    if vehicle.size > slot.capacity:
        broken.append("size")
    if slot.stype == "ev" and not vehicle.is_ev:
        broken.append("ev_only")
    if slot.stype == "disabled" and not vehicle.disabled_permit:
        broken.append("disabled_only")
    if slot.stype == "reserved" and vehicle.reservation != slot.sid:
        broken.append("reserved_only")
    return broken


def is_legal(vehicle, slot) -> bool:
    return not rule_violations(vehicle, slot)


def legal_domain(vehicle, lot, free: set) -> set:
    """Node-consistent domain: free slots that satisfy every unary rule.

    A driver with a booking is sent to the booked slot when it is free.
    """
    if vehicle.reservation:
        s = lot.slot_by_id(vehicle.reservation)
        if s.idx in free:
            return {s.idx}
    return {i for i in free if is_legal(vehicle, lot.slots[i])}


# ---------------------------------------------------------------------------
# CSP solver
# ---------------------------------------------------------------------------
@dataclass
class CSPStats:
    nodes: int = 0
    backtracks: int = 0
    ac3_revisions: int = 0
    used_fallback: bool = False
    seconds: float = 0.0
    log: list = field(default_factory=list)


def ac3(domains: dict, stats: CSPStats | None = None, queue=None) -> bool:
    """AC-3 for the all-different constraint. Returns False on a wipe-out.

    For all-different, value x of Xi has no support in Xj only when
    Dj == {x}; such x is removed from Di.
    """
    vars_ = list(domains)
    if queue is None:
        queue = deque((i, j) for i in vars_ for j in vars_ if i != j and domains[i] & domains[j])
    while queue:
        i, j = queue.popleft()
        dj = domains[j]
        if len(dj) == 1:
            (x,) = tuple(dj)
            if x in domains[i]:
                domains[i] = domains[i] - {x}
                if stats:
                    stats.ac3_revisions += 1
                if not domains[i]:
                    return False
                for k in vars_:
                    if k != i and k != j:
                        queue.append((k, i))
    return True


class ParkingCSP:
    def __init__(self, domains: dict, value_key=None, node_limit: int = 5000, mac: bool = False):
        """domains: var -> set of slot indices. value_key(var, slot) breaks
        LCV ties (e.g. the assignment cost, or a random number for restarts)."""
        self.domains = {v: set(d) for v, d in domains.items()}
        self.value_key = value_key or (lambda v, s: s)
        self.node_limit = node_limit
        self.mac = mac
        self.stats = CSPStats()

    # MRV with degree heuristic as tie-break
    def _select_var(self, assignment, domains):
        unassigned = [v for v in domains if v not in assignment]

        def degree(v):
            return sum(1 for u in unassigned if u != v and domains[u] & domains[v])

        return min(unassigned, key=lambda v: (len(domains[v]), -degree(v), v))

    # LCV: values that appear in the fewest other domains first
    def _order_values(self, var, assignment, domains):
        others = [domains[u] for u in domains if u not in assignment and u != var]

        def ruled_out(x):
            return sum(1 for d in others if x in d)

        return sorted(domains[var], key=lambda x: (ruled_out(x), self.value_key(var, x)))

    def _forward_check(self, var, value, assignment, domains):
        new = dict(domains)
        new[var] = {value}
        for u in domains:
            if u != var and u not in assignment and value in new[u]:
                new[u] = new[u] - {value}
                if not new[u]:
                    return None
        if self.mac:
            q = deque((u, var) for u in new if u != var and u not in assignment)
            if not ac3(new, self.stats, q):
                return None
        return new

    def _backtrack(self, assignment, domains):
        if len(assignment) == len(domains):
            return dict(assignment)
        if self.stats.nodes >= self.node_limit:
            raise TimeoutError
        var = self._select_var(assignment, domains)
        for value in self._order_values(var, assignment, domains):
            self.stats.nodes += 1
            new = self._forward_check(var, value, assignment, domains)
            if new is not None:
                assignment[var] = value
                result = self._backtrack(assignment, new)
                if result is not None:
                    return result
                del assignment[var]
            self.stats.backtracks += 1
        return None

    def solve(self):
        """Return (assignment var->slot, rejected vars). Vehicles are rejected
        only when no complete legal assignment can include them."""
        t0 = time.perf_counter()
        domains = self.domains
        rejected = [v for v, d in domains.items() if not d]
        domains = {v: d for v, d in domains.items() if d}
        solution = None
        if domains and len(set().union(*domains.values())) >= len(domains):
            work = {v: set(d) for v, d in domains.items()}
            if ac3(work, self.stats):
                try:
                    solution = self._backtrack({}, work)
                except (TimeoutError, RecursionError):
                    self.stats.log.append("node limit reached")
        elif not domains:
            solution = {}
        if solution is None:
            solution, extra = self._greedy_fallback(domains)
            rejected += extra
            self.stats.used_fallback = True
        self.stats.seconds = time.perf_counter() - t0
        return solution, rejected

    def _greedy_fallback(self, domains):
        """Assign in MRV order, best LCV value first; then repair with
        augmenting paths so a vehicle is rejected only when the batch is
        genuinely over-subscribed (maximum bipartite matching)."""
        assignment, taken = {}, {}
        for v in sorted(domains, key=lambda v: (len(domains[v]), v)):
            for x in sorted(domains[v], key=lambda x: self.value_key(v, x)):
                if x not in taken:
                    assignment[v] = x
                    taken[x] = v
                    break
        for v in domains:
            if v not in assignment:
                self._augment(v, domains, assignment, taken, set())
        rejected = [v for v in domains if v not in assignment]
        return assignment, rejected

    def _augment(self, v, domains, assignment, taken, seen):
        for x in domains[v]:
            if x in seen:
                continue
            seen.add(x)
            if x not in taken or self._augment(taken[x], domains, assignment, taken, seen):
                assignment[v] = x
                taken[x] = v
                return True
        return False
