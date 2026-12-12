"""Stretch goal: predict how many slots will be free in the next hour.

Training data comes from simulated days (or the Parking Birmingham CSV if it
has been placed in ``data/``). Features: hour of day, day of week, current
occupancy. Target: free slots one hour later. Uses scikit-learn's decision
tree when installed, otherwise a from-scratch least-squares linear model.
"""
from __future__ import annotations

import random
import statistics

from .allocators import make_allocator
from .simulator import Simulator

WEEKDAY_DEMAND = [1.0, 1.0, 1.05, 1.0, 1.1, 0.8, 0.6]  # Mon..Sun


def simulate_days(lot, days=14, seed=0):
    """Rows of (hour, weekday, occupied_now, free_in_1h) from simulated days."""
    rows = []
    for d in range(days):
        wd = d % 7
        sim = Simulator(lot, make_allocator("greedy", seed + d), seed=seed + d,
                        demand_scale=WEEKDAY_DEMAND[wd])
        res = sim.run()
        occ = dict(res.occupancy)
        n = len(lot.slots)
        for t in range(0, len(occ) - 60, 15):
            rows.append((sim.start_hour + t / 60.0, wd, occ[t], n - occ[t + 60]))
    return rows


class _LinearModel:
    """Ordinary least squares with an hour-of-day one-hot encoding."""

    def _x(self, r):
        hour, wd, occ = r
        onehot = [1.0 if int(hour) == h else 0.0 for h in range(24)]
        return onehot + [wd / 6.0, occ, 1.0]

    def fit(self, X, y):
        A = [self._x(r) for r in X]
        k = len(A[0])
        # normal equations with a small ridge term, solved by Gaussian elimination
        M = [[sum(a[i] * a[j] for a in A) + (1e-3 if i == j else 0) for j in range(k)] for i in range(k)]
        b = [sum(a[i] * yy for a, yy in zip(A, y)) for i in range(k)]
        for col in range(k):
            piv = max(range(col, k), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            b[col], b[piv] = b[piv], b[col]
            for r in range(k):
                if r != col and M[col][col]:
                    f = M[r][col] / M[col][col]
                    M[r] = [x - f * y_ for x, y_ in zip(M[r], M[col])]
                    b[r] -= f * b[col]
        self.w = [b[i] / M[i][i] if M[i][i] else 0.0 for i in range(k)]
        return self

    def predict(self, X):
        return [sum(w * x for w, x in zip(self.w, self._x(r))) for r in X]


def train(rows, seed=0):
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    cut = int(0.8 * len(rows))
    tr, te = rows[:cut], rows[cut:]
    Xtr, ytr = [r[:3] for r in tr], [r[3] for r in tr]
    Xte, yte = [r[:3] for r in te], [r[3] for r in te]
    try:
        from sklearn.tree import DecisionTreeRegressor
        model = DecisionTreeRegressor(max_depth=6, random_state=seed).fit(Xtr, ytr)
        kind = "decision_tree (scikit-learn)"
        pred = list(model.predict(Xte))
    except ImportError:
        model = _LinearModel().fit(Xtr, ytr)
        kind = "linear_regression (from scratch)"
        pred = model.predict(Xte)
    mae = statistics.fmean(abs(p - y) for p, y in zip(pred, yte))
    baseline = statistics.fmean(abs(statistics.fmean(ytr) - y) for y in yte)
    return model, {"model": kind, "train_rows": len(tr), "test_rows": len(te),
                   "mae_free_slots": mae, "mae_predict_mean": baseline}
