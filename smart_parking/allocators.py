"""Slot allocators: two baselines and four AI methods.

Every allocator takes a ``BatchProblem`` and returns a list with one slot
index (or None = rejected) per vehicle.

Baselines
  * RandomAllocator  - any free slot the vehicle physically fits (like a driver
                       circling the lot; may break EV / disabled / reserved rules)
  * NearestAllocator - the free legal slot closest to the gate by driving distance

AI allocators
  * GreedyAllocator           - best-first: each car in turn gets its cheapest legal slot
  * HillClimbingAllocator     - move/swap local search with random restarts
  * SimulatedAnnealingAllocator
  * GeneticAllocator          - permutation chromosome, tournament selection,
                                order crossover, swap mutation
The batch methods start from a CSP solution (MRV + LCV + forward checking +
AC-3), so every vehicle that can be placed legally is placed.
"""
from __future__ import annotations

import math
from collections import Counter
import random
import time

from . import config
from .csp import ParkingCSP


class Allocator:
    name = "base"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.last_info = {}

    def allocate(self, prob) -> list:
        raise NotImplementedError

    def __repr__(self):
        return self.name


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class RandomAllocator(Allocator):
    name = "random"

    def allocate(self, prob):
        taken, out = set(), []
        for v in prob.vehicles:
            if v.reservation:
                s = prob.lot.slot_by_id(v.reservation).idx
                if s in prob.free and s not in taken:
                    out.append(s)
                    taken.add(s)
                    continue
            fits = [s for s in prob.free - taken if prob.lot.slots[s].capacity >= v.size]
            s = self.rng.choice(sorted(fits)) if fits else None
            out.append(s)
            if s is not None:
                taken.add(s)
        return out


class NearestAllocator(Allocator):
    name = "nearest"

    def allocate(self, prob):
        taken, out = set(), []
        routes = prob.model.routes
        for i, v in enumerate(prob.vehicles):
            cand = [s for s in prob.domains[i] if s not in taken]
            s = min(cand, key=lambda s: (routes.distance(v.gate, prob.lot.slots[s]), s)) if cand else None
            out.append(s)
            if s is not None:
                taken.add(s)
        return out


# ---------------------------------------------------------------------------
# Greedy best-first
# ---------------------------------------------------------------------------
class GreedyAllocator(Allocator):
    name = "greedy"

    def allocate(self, prob):
        assign = [None] * len(prob)
        counts = prob.lane_counts(assign)
        for i in range(len(prob)):  # arrival order: one car at a time
            used = set(s for s in assign if s is not None)
            best, best_d = None, None
            for s in prob.domains[i]:
                if s in used:
                    continue
                d = prob.delta_move(assign, counts, i, s)
                if best_d is None or d < best_d or (d == best_d and s < best):
                    best, best_d = s, d
            if best is not None:
                prob.apply_move(assign, counts, i, best)
        return assign


def csp_start(prob, rng=None, node_limit=3000):
    """A legal starting assignment from the CSP solver. With ``rng`` the value
    order is randomised (used for random restarts); without, it follows cost."""
    if rng is None:
        key = lambda v, s: prob.base[v][s]
    else:
        noise = {}

        def key(v, s):
            if (v, s) not in noise:
                noise[(v, s)] = rng.random()
            return noise[(v, s)]
    csp = ParkingCSP({i: d for i, d in enumerate(prob.domains)}, value_key=key, node_limit=node_limit)
    sol, _ = csp.solve()
    assign = [sol.get(i) for i in range(len(prob))]
    return assign, csp.stats


# ---------------------------------------------------------------------------
# Local search helpers
# ---------------------------------------------------------------------------
def _neighbours(prob, assign, rng, k, used):
    """Sample k random moves: ('move', i, slot) or ('swap', i, j).

    ``used`` is the live set of taken slots; the caller keeps it up to date
    (via ``_apply``) as moves are accepted, so no slot is ever handed out twice.
    """
    n = len(prob)
    for _ in range(k):
        i = rng.randrange(n)
        if rng.random() < 0.5 and n > 1:
            j = rng.randrange(n)
            if j != i and prob.can_swap(assign, i, j):
                yield ("swap", i, j)
                continue
        if prob.domains[i]:
            s = rng.choice(prob._dom_list[i])
            if s not in used:
                yield ("move", i, s)


def _prepare(prob):
    if not hasattr(prob, "_dom_list"):
        prob._dom_list = [sorted(d) for d in prob.domains]


def _delta(prob, assign, counts, mv):
    if mv[0] == "swap":
        return prob.delta_swap(assign, mv[1], mv[2])
    return prob.delta_move(assign, counts, mv[1], mv[2])


def _apply(prob, assign, counts, mv, used=None):
    if mv[0] == "swap":
        i, j = mv[1], mv[2]
        assign[i], assign[j] = assign[j], assign[i]
    else:
        old = assign[mv[1]]
        prob.apply_move(assign, counts, mv[1], mv[2])
        if used is not None:
            used.discard(old)
            used.add(mv[2])


def _best_improvement(prob, assign, counts):
    """Steepest-descent step over the full neighbourhood (all swaps and all
    moves to an unused legal slot). Returns the best improving move or None."""
    n = len(prob)
    used = set(s for s in assign if s is not None)
    best, best_d = None, -1e-9
    for i in range(n):
        for s in prob._dom_list[i]:
            if s not in used:
                d = prob.delta_move(assign, counts, i, s)
                if d < best_d:
                    best, best_d = ("move", i, s), d
        for j in range(i + 1, n):
            if prob.can_swap(assign, i, j):
                d = prob.delta_swap(assign, i, j)
                if d < best_d:
                    best, best_d = ("swap", i, j), d
    return best


class HillClimbingAllocator(Allocator):
    name = "hill_climbing"

    def __init__(self, seed=0, restarts=5, max_steps=200):
        super().__init__(seed)
        self.restarts = restarts
        self.max_steps = max_steps

    def allocate(self, prob):
        _prepare(prob)
        best, best_cost = None, math.inf
        for r in range(self.restarts):
            assign, _ = csp_start(prob, None if r == 0 else self.rng)
            counts = prob.lane_counts(assign)
            for _ in range(self.max_steps):
                mv = _best_improvement(prob, assign, counts)
                if mv is None:
                    break  # local minimum: restart
                _apply(prob, assign, counts, mv)
            c = prob.total(assign)
            if c < best_cost:
                best, best_cost = list(assign), c
        self.last_info = {"cost": best_cost}
        return best


class SimulatedAnnealingAllocator(Allocator):
    name = "simulated_annealing"

    def __init__(self, seed=0, t0=30.0, t_min=0.05, alpha=0.995, iters_per_t=None):
        super().__init__(seed)
        self.t0, self.t_min, self.alpha = t0, t_min, alpha
        self.iters_per_t = iters_per_t

    def allocate(self, prob):
        _prepare(prob)
        assign, _ = csp_start(prob)
        counts = prob.lane_counts(assign)
        used = set(s for s in assign if s is not None)
        cur = prob.total(assign)
        best, best_cost = list(assign), cur
        k = self.iters_per_t or max(10, 2 * len(prob))
        t = self.t0
        while t > self.t_min:
            for mv in _neighbours(prob, assign, self.rng, k, used):
                d = _delta(prob, assign, counts, mv)
                if d < 0 or self.rng.random() < math.exp(-d / t):
                    _apply(prob, assign, counts, mv, used)
                    cur += d
                    if cur < best_cost - 1e-9:
                        best, best_cost = list(assign), cur
            t *= self.alpha
        self.last_info = {"cost": best_cost}
        return best


class GeneticAllocator(Allocator):
    """Chromosome: a permutation of the candidate slot pool; car i takes the
    slot in position i (positions >= n are spare slots). Order crossover keeps
    it a permutation, so no slot is ever given to two cars. Fitness is minus
    the total cost minus a penalty for every broken hard rule."""

    name = "genetic"

    def __init__(self, seed=0, pop_size=60, generations=150, tournament=3,
                 mutation_rate=0.6, elite=2, time_limit=2.0, random_starts=6, crossover="ox"):
        super().__init__(seed)
        self.crossover = crossover
        self.random_starts = random_starts
        self.pop_size, self.generations = pop_size, generations
        self.tournament, self.mutation_rate, self.elite = tournament, mutation_rate, elite
        self.time_limit = time_limit

    # ---- encoding
    def _decode(self, prob, chrom):
        n = len(prob)
        return [chrom[i] for i in range(n)]

    def _fitness(self, prob, chrom):
        assign = self._decode(prob, chrom)
        bad = 0
        clean = []
        for i, s in enumerate(assign):
            if s is None or s not in prob.domains[i]:
                bad += s is not None
                clean.append(None)
            else:
                clean.append(s)
        return -(prob.total(clean) + config.VIOLATION_PENALTY * bad)

    def _encode(self, prob, assign, pool):
        used = [s for s in assign]
        rest = [s for s in pool if s not in set(x for x in assign if x is not None)]
        self.rng.shuffle(rest)
        chrom, it = [], iter(rest)
        for s in used:
            chrom.append(s if s is not None else next(it, None))
        chrom.extend(it)
        return chrom

    # ---- operators
    def _select(self, pop, fits):
        idx = max(self.rng.sample(range(len(pop)), self.tournament), key=lambda k: fits[k])
        return pop[idx]

    def _cut(self, L, n):
        hi = max(1, min(n, L))
        return sorted(self.rng.sample(range(hi), 2)) if hi > 1 else (0, 0)

    def _order_crossover(self, p1, p2, n):
        """Order crossover (OX1). Copy p1[a..b]; then, starting after b and
        wrapping round, fill the free positions with p2's genes in p2's order
        (also read from just after b), skipping genes already copied. The cut
        points fall inside the first n genes, which are the cars."""
        L = len(p1)
        a, b = self._cut(L, n)
        child = [None] * L
        child[a:b + 1] = p1[a:b + 1]
        seg = Counter(child[a:b + 1])
        fill = []
        for k in range(L):
            x = p2[(b + 1 + k) % L]
            if seg[x] > 0:
                seg[x] -= 1
                continue
            fill.append(x)
        it = iter(fill)
        for k in range(L - (b - a + 1)):
            child[(b + 1 + k) % L] = next(it)
        return child

    def _pmx_crossover(self, p1, p2, n):
        """Partially mapped crossover: like OX it keeps a permutation, but
        genes outside the segment keep their position in p2 where possible,
        which suits an encoding where position = car."""
        L = len(p1)
        a, b = self._cut(L, n)
        child = list(p2)
        child[a:b + 1] = p1[a:b + 1]
        # map p1 segment -> p2 segment to resolve duplicates outside the segment
        pos_in_child = {}
        for k in range(L):
            if not (a <= k <= b) and child[k] is not None:
                pos_in_child[child[k]] = k
        mapping = {p1[k]: p2[k] for k in range(a, b + 1)}
        seg_vals = set(x for x in p1[a:b + 1] if x is not None)
        for x in seg_vals:
            if x in pos_in_child:  # duplicate outside the segment
                y = mapping[x]
                while y in seg_vals:
                    y = mapping[y]
                child[pos_in_child[x]] = y
        # keep the number of Nones equal (Nones are interchangeable)
        need_none = p1.count(None) - child.count(None)
        if need_none:
            present = set(x for x in child if x is not None)
            missing = [x for x in p1 if x is not None and x not in present]
            if need_none > 0:  # too few Nones: duplicates exist -> replace extras with None
                seen = set()
                for k, x in enumerate(child):
                    if x is not None and x in seen and need_none:
                        child[k] = None
                        need_none -= 1
                    seen.add(x)
            else:  # too many Nones: give back missing genes
                it = iter(missing)
                for k in range(L):
                    if child[k] is None and need_none < 0:
                        child[k] = next(it)
                        need_none += 1
        return child

    def _mutate(self, chrom, n, prob, force=False):
        """Swap mutation, steered towards legal genes: pick a car, pick one of
        its legal slots, and swap that slot into the car's position."""
        if not (force or self.rng.random() < self.mutation_rate) or len(chrom) < 2:
            return
        i = self.rng.randrange(n)
        dom = prob._dom_list[i]
        if dom and self.rng.random() < 0.9:
            x = self.rng.choice(dom)
            j = chrom.index(x)
        else:
            j = self.rng.randrange(len(chrom))
        chrom[i], chrom[j] = chrom[j], chrom[i]

    def allocate(self, prob):
        n = len(prob)
        if n == 0:
            return []
        t0 = time.perf_counter()
        pool = sorted(set().union(*prob.domains)) if any(prob.domains) else []
        pool = pool + [None] * max(0, n - len(pool))
        _prepare(prob)
        # initial population: the cost-ordered CSP solution, the greedy answer,
        # a few random legal CSP solutions (diversity), then mutated copies
        seeds = [csp_start(prob)[0], GreedyAllocator().allocate(prob)]
        seeds += [csp_start(prob, self.rng)[0] for _ in range(self.random_starts)]
        pop = [self._encode(prob, a, pool) for a in seeds]
        while len(pop) < self.pop_size:
            c = list(pop[len(pop) % len(seeds)])
            for _ in range(self.rng.randint(1, 5)):
                self._mutate(c, n, prob, force=True)
            pop.append(c)
        fits = [self._fitness(prob, c) for c in pop]
        gens = 0
        for gens in range(1, self.generations + 1):
            order = sorted(range(len(pop)), key=lambda k: -fits[k])
            new = [list(pop[k]) for k in order[:self.elite]]
            while len(new) < self.pop_size:
                cross = self._pmx_crossover if self.crossover == "pmx" else self._order_crossover
                child = cross(self._select(pop, fits), self._select(pop, fits), n)
                self._mutate(child, n, prob)
                new.append(child)
            pop = new
            fits = [self._fitness(prob, c) for c in pop]
            if time.perf_counter() - t0 > self.time_limit:
                break  # cap run time at the gate
        best = pop[max(range(len(pop)), key=lambda k: fits[k])]
        assign = [s if (s is not None and s in prob.domains[i]) else None
                  for i, s in enumerate(self._decode(prob, best))]
        # repair: place any car left without a slot if a legal one is unused
        used = set(s for s in assign if s is not None)
        for i, s in enumerate(assign):
            if s is None:
                cand = [x for x in prob.domains[i] if x not in used]
                if cand:
                    assign[i] = min(cand, key=lambda x: prob.base[i][x])
                    used.add(assign[i])
        self.last_info = {"cost": prob.total(assign), "generations": gens}
        return assign


ALLOCATORS = {
    "random": RandomAllocator,
    "nearest": NearestAllocator,
    "greedy": GreedyAllocator,
    "hill_climbing": HillClimbingAllocator,
    "simulated_annealing": SimulatedAnnealingAllocator,
    "genetic": GeneticAllocator,
}


def make_allocator(name: str, seed: int = 0, **kw) -> Allocator:
    return ALLOCATORS[name](seed=seed, **kw)
