"""Grid model of a multi-level parking lot.

A lot is a stack of floors. Each floor is a 2-D grid of cells. A cell is a
wall, a driving lane, a parking slot, an entry gate, a ramp, a lift or the
pedestrian exit. Positions are triples ``(floor, row, col)``.

Driving graph: vehicles move between adjacent lane/gate/ramp cells (cost 1)
and between floors through ramp cells (cost ``RAMP_COST``). A slot cell can be
entered but never driven through.

Walking graph: pedestrians may walk on every non-wall cell and change floors
with the lift (cost ``LIFT_COST``).
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field

from . import config

WALL, LANE, SLOT, GATE, RAMP, LIFT, EXIT = "#", ".", "S", "G", "R", "L", "E"
DRIVABLE = {LANE, GATE, RAMP}

Pos = tuple  # (floor, row, col)


@dataclass
class Slot:
    idx: int                 # dense index 0..n-1, used by the optimisers
    sid: str                 # human id, e.g. "F2-17"
    pos: Pos
    stype: str               # one of config.SLOT_TYPES
    lane: tuple              # (floor, lane_index) the slot opens onto
    access: Pos              # lane cell in front of the slot

    @property
    def floor(self):
        return self.pos[0]

    @property
    def capacity(self):
        return config.SLOT_CAPACITY[self.stype]


@dataclass
class ParkingLot:
    name: str
    grids: list                              # grids[floor][row][col] -> cell char
    slots: list = field(default_factory=list)
    gates: dict = field(default_factory=dict)    # gate name -> Pos
    exit: Pos = None
    lifts: list = field(default_factory=list)    # one Pos per floor
    ramps: list = field(default_factory=list)    # ramp Pos (one per floor, same row/col)

    # caches filled by build()
    _walk_to_exit: dict = field(default_factory=dict, repr=False)
    _walk_to_lift: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ grid
    @property
    def floors(self):
        return len(self.grids)

    @property
    def height(self):
        return len(self.grids[0])

    @property
    def width(self):
        return len(self.grids[0][0])

    def cell(self, pos: Pos) -> str:
        f, r, c = pos
        return self.grids[f][r][c]

    def in_bounds(self, pos: Pos) -> bool:
        f, r, c = pos
        return 0 <= f < self.floors and 0 <= r < self.height and 0 <= c < self.width

    def slot_at(self, pos: Pos):
        return self._slot_by_pos.get(pos)

    def slot_by_id(self, sid: str) -> Slot:
        return self._slot_by_id[sid]

    # --------------------------------------------------------------- driving
    def drive_neighbors(self, pos: Pos, goal: Pos | None = None):
        """Yield (neighbor, step_cost) in the driving graph.

        Slot cells are only entered when they are the goal.
        """
        f, r, c = pos
        if self.cell(pos) == SLOT:  # parked: can only reverse out
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (f, r + dr, c + dc)
                if self.in_bounds(n) and self.cell(n) in DRIVABLE:
                    yield n, 1
            return
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (f, r + dr, c + dc)
            if not self.in_bounds(n):
                continue
            ch = self.cell(n)
            if ch in DRIVABLE or (ch == SLOT and n == goal):
                yield n, 1
        if self.cell(pos) == RAMP:
            for df in (-1, 1):
                n = (f + df, r, c)
                if self.in_bounds(n) and self.cell(n) == RAMP:
                    yield n, config.RAMP_COST

    # --------------------------------------------------------------- walking
    def walk_neighbors(self, pos: Pos):
        f, r, c = pos
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (f, r + dr, c + dc)
            if self.in_bounds(n) and self.cell(n) != WALL:
                yield n, 1
        if self.cell(pos) == LIFT:
            for df in (-1, 1):
                n = (f + df, r, c)
                if self.in_bounds(n) and self.cell(n) == LIFT:
                    yield n, config.LIFT_COST

    def _dijkstra_walk(self, sources, same_floor_only=False):
        dist = {s: 0 for s in sources}
        pq = [(0, s) for s in sources]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in self.walk_neighbors(u):
                if same_floor_only and v[0] != u[0]:
                    continue
                nd = d + w
                if nd < dist.get(v, 1 << 30):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    def walk_distance(self, slot: Slot, destination: str) -> int:
        """Walking distance from a slot to the driver's destination ('exit' or 'lift')."""
        if destination == "exit":
            return self._walk_to_exit[slot.pos]
        return self._walk_to_lift[slot.pos]

    # ------------------------------------------------------------- building
    def build(self):
        self._slot_by_pos = {s.pos: s for s in self.slots}
        self._slot_by_id = {s.sid: s for s in self.slots}
        self._walk_to_exit = self._dijkstra_walk([self.exit])
        self._walk_to_lift = self._dijkstra_walk(self.lifts, same_floor_only=True)
        lanes = {}
        for s in self.slots:
            lanes.setdefault(s.lane, []).append(s.idx)
        self.lanes = lanes
        return self

    def summary(self) -> dict:
        counts = {}
        for s in self.slots:
            counts[s.stype] = counts.get(s.stype, 0) + 1
        return {"name": self.name, "floors": self.floors, "size": (self.height, self.width),
                "slots": len(self.slots), "by_type": counts}

    def render_ascii(self, occupied: set | None = None) -> str:
        occupied = occupied or set()
        code = {"regular": "r", "compact": "c", "large": "l", "ev": "e",
                "disabled": "d", "reserved": "v"}
        out = []
        for f in range(self.floors):
            out.append(f"Floor {f + 1}")
            for r in range(self.height):
                row = []
                for c in range(self.width):
                    p = (f, r, c)
                    ch = self.cell(p)
                    if ch == SLOT:
                        s = self.slot_at(p)
                        ch = "X" if s.idx in occupied else code[s.stype]
                    row.append(ch)
                out.append("".join(row))
            out.append("")
        return "\n".join(out)


# ---------------------------------------------------------------------------
# Layout generator
# ---------------------------------------------------------------------------
def generate_lot(spec: config.LayoutSpec | str = "medium", seed: int = 0) -> ParkingLot:
    """Build a lot from a LayoutSpec (or the name of one in config.LAYOUTS).

    Grid of one floor (lane_rows=2, slot_cols=4)::

        #####L###      L = lift (top wall), R = ramp
        #.ssss.R#      s = slot, . = lane
        G.......#      G = gate A (left), gate B on the right of the last lane
        #.ssss..#
        #.ssss..#
        #.......G
        #.ssss..#
        ####E####      E = pedestrian exit (floor 1 only)
    """
    if isinstance(spec, str):
        spec = config.LAYOUTS[spec]
    rng = random.Random(seed)
    H = 3 * spec.lane_rows + 2
    W = spec.slot_cols + 4
    lane_row = [2 + 3 * k for k in range(spec.lane_rows)]
    mid = W // 2

    grids = []
    slots_raw = []  # (pos, lane)
    for f in range(spec.floors):
        g = [[WALL] * W for _ in range(H)]
        for r in range(1, H - 1):
            g[r][1] = LANE
            g[r][W - 2] = LANE
        for k, lr in enumerate(lane_row):
            for c in range(1, W - 1):
                g[lr][c] = LANE
            for sr in (lr - 1, lr + 1):
                for c in range(2, W - 2):
                    g[sr][c] = SLOT
                    slots_raw.append(((f, sr, c), (f, k), (f, lr, c)))
        g[0][mid] = LIFT
        g[1][W - 2] = RAMP
        grids.append(g)

    gates = {"A": (0, lane_row[0], 0), "B": (0, lane_row[-1], W - 1)}
    grids[0][lane_row[0]][0] = GATE
    grids[0][lane_row[-1]][W - 1] = GATE
    exit_pos = (0, H - 1, mid)
    grids[0][H - 1][mid] = EXIT

    lot = ParkingLot(
        name=spec.name, grids=grids, gates=gates, exit=exit_pos,
        lifts=[(f, 0, mid) for f in range(spec.floors)],
        ramps=[(f, 1, W - 2) for f in range(spec.floors)],
    )

    # Assign slot types. Disabled and reserved bays go closest to the lifts
    # (as building codes require); the rest are shuffled with the seed.
    n = len(slots_raw)
    counts = {t: int(round(spec.slot_mix.get(t, 0) * n)) for t in config.SLOT_TYPES}
    counts["regular"] += n - sum(counts.values())
    tmp = ParkingLot(name="tmp", grids=grids, exit=exit_pos, lifts=lot.lifts)
    lift_dist = tmp._dijkstra_walk(lot.lifts, same_floor_only=True)
    order = sorted(range(n), key=lambda i: (lift_dist[slots_raw[i][0]], slots_raw[i][0]))
    types = [None] * n
    cursor = 0
    for t in ("disabled", "reserved"):
        for i in order[cursor:cursor + counts[t]]:
            types[i] = t
        cursor += counts[t]
    rest = order[cursor:]
    pool = [t for t in ("regular", "compact", "large", "ev") for _ in range(counts[t])]
    rng.shuffle(pool)
    for i, t in zip(rest, pool):
        types[i] = t

    per_floor = {}
    for i, (pos, lane, access) in enumerate(slots_raw):
        per_floor[pos[0]] = per_floor.get(pos[0], 0) + 1
        sid = f"F{pos[0] + 1}-{per_floor[pos[0]]:02d}"
        lot.slots.append(Slot(i, sid, pos, types[i], lane, access))
    return lot.build()
