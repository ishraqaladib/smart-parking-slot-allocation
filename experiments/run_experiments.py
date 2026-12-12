"""Run every experiment from the proposal and write tables and charts to results/.

    python experiments/run_experiments.py            # 10 seeds (full)
    python experiments/run_experiments.py --quick    # 3 seeds, for a fast check

Experiments
  1. Routing: A* vs BFS vs UCS on all layouts (path length, nodes expanded, time)
  2. Allocation quality at 50 / 80 / 95 % starting occupancy, all allocators vs baselines
  3. Peak-hour batches of 10 / 25 / 50 cars: greedy vs hill climbing vs SA vs GA
  4. Sensitivity of the drive/walk trade-off to the weights w1..w4
  5. Full simulated day (Poisson arrivals with peaks) for every allocator
  6. Stretch goal: free-slot prediction one hour ahead
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from smart_parking import config  # noqa: E402
from smart_parking.allocators import ALLOCATORS, make_allocator  # noqa: E402
from smart_parking.demand import load_birmingham_profile, use_profile  # noqa: E402
from smart_parking.lot import generate_lot  # noqa: E402
from smart_parking.predictor import simulate_days, train  # noqa: E402
from smart_parking.search import ALGORITHMS, RouteCache  # noqa: E402
from smart_parking.simulator import Simulator, make_batch_scenario, run_batch  # noqa: E402
from smart_parking.visualize import export_replay_html, plot_lot  # noqa: E402

OUT = os.path.join(ROOT, "results")
ORDER = list(ALLOCATORS)
COLORS = {"random": "#adb5bd", "nearest": "#868e96", "greedy": "#339af0",
          "hill_climbing": "#20c997", "simulated_annealing": "#f59f00", "genetic": "#e64980"}


def mean_std(df, by, cols):
    g = df.groupby(by, sort=False)[cols]
    m, s = g.mean(), g.std(ddof=0).fillna(0)
    out = m.copy().astype(object)
    for c in cols:
        p = 3 if c.endswith("ms") else 2
        out[c] = [f"{a:.{p}f} ± {b:.{p}f}" for a, b in zip(m[c], s[c])]
    return out.reset_index(), m.reset_index(), s.reset_index()


def md_table(df) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
def exp1_routing(seeds):
    rows = []
    for layout in config.LAYOUTS:
        for seed in seeds:
            lot = generate_lot(layout, seed)
            for gate, gpos in lot.gates.items():
                for s in lot.slots:
                    res = {name: fn(lot, gpos, s.pos) for name, fn in ALGORITHMS.items()}
                    for name, r in res.items():
                        rows.append({"layout": layout, "seed": seed, "algorithm": name,
                                     "path_cost": r.cost, "expanded": r.expanded,
                                     "us": r.seconds * 1e6,
                                     "matches_astar": r.cost == res["astar"].cost})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "exp1_routing_raw.csv"), index=False)
    per_seed = df.groupby(["layout", "algorithm", "seed"], sort=False).mean(numeric_only=True).reset_index()
    table, m, _ = mean_std(per_seed, ["layout", "algorithm"], ["path_cost", "expanded", "us"])
    match = df.groupby(["layout", "algorithm"], sort=False)["matches_astar"].mean().mul(100).round(1).values
    table["optimal_paths_%"] = match

    fig, ax = plt.subplots(figsize=(7, 3.6))
    layouts = list(config.LAYOUTS)
    w = 0.2
    labels = {"astar": "A*", "ucs": "UCS", "bfs": "BFS", "greedy_bfs": "Greedy best-first"}
    for k, alg in enumerate(ALGORITHMS):
        vals = [m[(m.layout == L) & (m.algorithm == alg)].expanded.values[0] for L in layouts]
        ax.bar([i + (k - 1.5) * w for i in range(len(layouts))], vals, w, label=labels[alg])
    ax.set_xticks(range(len(layouts)), layouts)
    ax.set_ylabel("Nodes expanded (mean per route)")
    ax.set_title("Exp 1 - routing: nodes expanded")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp1_routing.png"), dpi=130)
    plt.close(fig)
    return table


def exp2_quality(seeds, n_cars=15):
    rows = []
    for occ in (0.5, 0.8, 0.95):
        for seed in seeds:
            lot = generate_lot("medium", seed)
            routes = RouteCache(lot)
            prob = make_batch_scenario(lot, occ, n_cars, seed, routes=routes)
            for name in ORDER:
                r = run_batch(prob, make_allocator(name, seed))
                r.pop("assign")
                rows.append({"occupancy": f"{int(occ * 100)}%", "allocator": name, "seed": seed, **r})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "exp2_quality_raw.csv"), index=False)
    cols = ["total_cost", "avg_drive", "avg_walk", "rejected_pct", "violations", "decision_ms"]
    table, m, s = mean_std(df, ["occupancy", "allocator"], cols)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, col, lab in zip(axes, ["avg_drive", "avg_walk", "rejected_pct"],
                            ["Avg driving distance (cells)", "Avg walking distance (cells)", "Rejected vehicles (%)"]):
        occs = list(dict.fromkeys(m.occupancy))
        w = 0.13
        for k, name in enumerate(ORDER):
            vals = [m[(m.occupancy == o) & (m.allocator == name)][col].values[0] for o in occs]
            errs = [s[(s.occupancy == o) & (s.allocator == name)][col].values[0] for o in occs]
            ax.bar([i + (k - 2.5) * w for i in range(len(occs))], vals, w, yerr=errs,
                   color=COLORS[name], label=name, capsize=2)
        ax.set_xticks(range(len(occs)), [f"{o} full" for o in occs])
        ax.set_title(lab, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(ORDER), fontsize=8, frameon=False)
    fig.suptitle(f"Exp 2 - allocation quality ({n_cars} arriving cars, medium lot)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "exp2_quality.png"), dpi=130)
    plt.close(fig)
    return table


def exp3_batches(seeds, occ=0.5):
    rows = []
    names = ["greedy", "hill_climbing", "simulated_annealing", "genetic", "nearest", "random"]
    for n in (10, 25, 50):
        for seed in seeds:
            lot = generate_lot("crowded", seed)
            prob = make_batch_scenario(lot, occ, n, seed, routes=RouteCache(lot))
            for name in names:
                r = run_batch(prob, make_allocator(name, seed))
                r.pop("assign")
                rows.append({"batch": n, "allocator": name, "seed": seed, **r})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "exp3_batches_raw.csv"), index=False)
    # cost relative to greedy on the same scenario
    g = df[df.allocator == "greedy"].set_index(["batch", "seed"]).total_cost
    df["cost_vs_greedy_%"] = [100 * (c / g[(b, s)] - 1) for c, b, s in zip(df.total_cost, df.batch, df.seed)]
    cols = ["total_cost", "cost_vs_greedy_%", "rejected_pct", "violations", "decision_ms"]
    table, m, s = mean_std(df, ["batch", "allocator"], cols)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in names[:4]:
        sub, ss = m[m.allocator == name], s[s.allocator == name]
        axes[0].errorbar(sub.batch, sub["cost_vs_greedy_%"], yerr=ss["cost_vs_greedy_%"],
                         marker="o", label=name, color=COLORS[name], capsize=3)
        axes[1].plot(sub.batch, sub.decision_ms, marker="o", label=name, color=COLORS[name])
    axes[0].axhline(0, color="#999", lw=0.8)
    axes[0].set_title("Total batch cost vs greedy (%)  - lower is better", fontsize=10)
    axes[1].set_title("Decision time per batch (ms)", fontsize=10)
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("cars in batch")
        ax.set_xticks([10, 25, 50])
    axes[0].legend(fontsize=8)
    fig.suptitle("Exp 3 - peak-hour batches (crowded lot, 50% full)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp3_batches.png"), dpi=130)
    plt.close(fig)
    return table


def exp4_sensitivity(seeds):
    settings = [
        ("drive only", config.Weights(1, 0, 1, 1)),
        ("drive x4", config.Weights(1, 0.25, 1, 1)),
        ("drive x2", config.Weights(1, 0.5, 1, 1)),
        ("equal", config.Weights(1, 1, 1, 1)),
        ("walk x2", config.Weights(0.5, 1, 1, 1)),
        ("walk x4", config.Weights(0.25, 1, 1, 1)),
        ("walk only", config.Weights(0, 1, 1, 1)),
        ("no lane term", config.Weights(1, 1, 0, 1)),
        ("no type term", config.Weights(1, 1, 1, 0)),
    ]
    rows = []
    for label, wts in settings:
        for seed in seeds:
            lot = generate_lot("medium", seed)
            prob = make_batch_scenario(lot, 0.5, 25, seed, routes=RouteCache(lot), weights=wts)
            assign = make_allocator("simulated_annealing", seed).allocate(prob)
            lanes = prob.lane_counts(assign)
            waste = sum(max(0, lot.slots[s].capacity - v.size) for v, s in zip(prob.vehicles, assign)
                        if s is not None and lot.slots[s].stype in ("regular", "compact", "large"))
            d = [prob.model.terms(v, lot.slots[s])[0] for v, s in zip(prob.vehicles, assign) if s is not None]
            wk = [prob.model.terms(v, lot.slots[s])[1] for v, s in zip(prob.vehicles, assign) if s is not None]
            rows.append({"weights": label, "w1..w4": str(wts.as_tuple()), "seed": seed,
                         "avg_drive": statistics.fmean(d), "avg_walk": statistics.fmean(wk),
                         "max_cars_per_lane": max(lanes.values()), "size_classes_wasted": waste})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "exp4_sensitivity_raw.csv"), index=False)
    table, m, _ = mean_std(df, ["weights", "w1..w4"], ["avg_drive", "avg_walk", "max_cars_per_lane",
                                                      "size_classes_wasted"])
    fig, ax = plt.subplots(figsize=(6, 4))
    trade = m.iloc[:7]
    ax.plot(trade.avg_drive, trade.avg_walk, "-o", color="#339af0")
    for _, r in trade.iterrows():
        ax.annotate(r.weights, (r.avg_drive, r.avg_walk), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Average driving distance (cells)")
    ax.set_ylabel("Average walking distance (cells)")
    ax.set_title("Exp 4 - drive vs walk trade-off as w1:w2 changes")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp4_sensitivity.png"), dpi=130)
    plt.close(fig)
    return table


def exp5_day(seeds, demand_scale=1.15):
    rows, curves = [], {}
    for name in ORDER:
        batch_window = 1 if name in ("random", "nearest", "greedy") else 3
        kw = {"time_limit": 0.25, "generations": 60} if name == "genetic" else {}
        if name == "hill_climbing":
            kw = {"restarts": 3}
        for seed in seeds:
            lot = generate_lot("medium", seed)
            sim = Simulator(lot, make_allocator(name, seed, **kw), seed=seed,
                            demand_scale=demand_scale, batch_window=batch_window,
                            record_trace=(seed == seeds[0]))
            t0 = time.perf_counter()
            res = sim.run()
            rows.append({"seed": seed, "batch_window_min": batch_window, **res.metrics(),
                         "wall_s": time.perf_counter() - t0})
            if seed == seeds[0]:
                curves[name] = res.occupancy
                if name in ("greedy", "random", "simulated_annealing"):
                    export_replay_html(lot, res, os.path.join(OUT, f"replay_{name}.html"),
                                       title=f"Smart Parking replay - {name} allocator")
        log(f"   day sim: {name} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "exp5_day_raw.csv"), index=False)
    cols = ["avg_drive", "avg_walk", "violations", "rejected_pct", "utilisation_pct",
            "stolen_bookings", "decision_ms"]
    table, m, s = mean_std(df, ["allocator", "batch_window_min"], cols)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    lot_n = len(generate_lot("medium", seeds[0]).slots)
    for name, occ in curves.items():
        axes[0].plot([7 + t / 60 for t, _ in occ], [100 * o / lot_n for _, o in occ],
                     label=name, color=COLORS[name], lw=1.2)
    axes[0].set_xlabel("hour of day")
    axes[0].set_ylabel("occupancy (%)")
    axes[0].set_title("Occupancy over the simulated day (seed 0)", fontsize=10)
    axes[0].legend(fontsize=7)
    x = range(len(ORDER))
    axes[1].bar([i - 0.2 for i in x], m.avg_drive, 0.4, yerr=s.avg_drive, label="drive", color="#339af0")
    axes[1].bar([i + 0.2 for i in x], m.avg_walk, 0.4, yerr=s.avg_walk, label="walk", color="#f59f00")
    axes[1].set_xticks(list(x), [a.replace("_", "\n") for a in m.allocator], fontsize=8)
    axes[1].set_title("Average distance per parked vehicle (cells)", fontsize=10)
    axes[1].legend()
    fig.suptitle("Exp 5 - full simulated day, medium lot")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp5_day.png"), dpi=130)
    plt.close(fig)
    return table


def exp6_prediction(seed=0, days=14):
    lot = generate_lot("medium", seed)
    rows = simulate_days(lot, days=days, seed=seed)
    _, info = train(rows, seed)
    info = {k: round(v, 2) if isinstance(v, float) else v for k, v in info.items()}
    return pd.DataFrame([info])


def lot_snapshot():
    lot = generate_lot("medium", 0)
    prob = make_batch_scenario(lot, 0.55, 6, 3, routes=RouteCache(lot))
    assign = make_allocator("simulated_annealing", 0).allocate(prob)
    taken = set(range(len(lot.slots))) - prob.free
    palette = ["#e03131", "#1971c2", "#2f9e44", "#f08c00", "#9c36b5", "#0c8599"]
    routes = [(prob.model.routes.route(v.gate, lot.slots[s]).path, palette[k % 6])
              for k, (v, s) in enumerate(zip(prob.vehicles, assign)) if s is not None]
    fig, ax = plt.subplots(figsize=(11, 5))
    plot_lot(lot, taken, routes, ax=ax, title="Medium lot: 6 arriving cars and their A* routes (black = occupied)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "lot_snapshot.png"), dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 seeds instead of 10")
    ap.add_argument("--only", nargs="*", type=int, help="run only these experiment numbers")
    args = ap.parse_args()
    seeds = list(range(3 if args.quick else 10))
    os.makedirs(OUT, exist_ok=True)
    profile = load_birmingham_profile()
    use_profile(profile)
    exps = [
        (1, "Routing: A* vs BFS vs UCS", exp1_routing),
        (2, "Allocation quality vs baselines (15 arriving cars, medium lot)", exp2_quality),
        (3, "Peak-hour batches (crowded lot, 50% full)", exp3_batches),
        (4, "Weight sensitivity (simulated annealing, 25 cars, medium lot, 50% full)", exp4_sensitivity),
        (5, "Full simulated day (medium lot)", exp5_day),
        (6, "Stretch goal: free slots in one hour", lambda s: exp6_prediction()),
    ]
    report = ["# Experiment results", "",
              f"Seeds: {len(seeds)} · values are mean ± standard deviation across seeds. "
              f"Demand profile: {'Parking Birmingham CSV' if profile else 'built-in peak curve'}.", ""]
    for num, title, fn in exps:
        if args.only and num not in args.only:
            continue
        log(f"Experiment {num}: {title}")
        t0 = time.perf_counter()
        table = fn(seeds)
        log(f"   finished in {time.perf_counter() - t0:.1f}s")
        report += [f"## {num}. {title}", "", md_table(table), ""]
        png = {1: "exp1_routing.png", 2: "exp2_quality.png", 3: "exp3_batches.png",
               4: "exp4_sensitivity.png", 5: "exp5_day.png"}.get(num)
        if png:
            report += [f"![]({png})", ""]
    lot_snapshot()
    report += ["## Lot snapshot", "", "![](lot_snapshot.png)", ""]
    if args.only:  # partial run: print, but keep the full report intact
        print("\n".join(report))
        return
    with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
        f.write("\n".join(report))
    log(f"Wrote {os.path.join(OUT, 'RESULTS.md')}")


if __name__ == "__main__":
    main()
