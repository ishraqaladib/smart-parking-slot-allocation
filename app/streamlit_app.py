"""Streamlit dashboard for the smart parking allocator.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from smart_parking import config  # noqa: E402
from smart_parking.allocators import ALLOCATORS, make_allocator  # noqa: E402
from smart_parking.csp import rule_violations  # noqa: E402
from smart_parking.lot import generate_lot  # noqa: E402
from smart_parking.search import ALGORITHMS, RouteCache  # noqa: E402
from smart_parking.simulator import Simulator, make_batch_scenario, run_batch  # noqa: E402
from smart_parking.single_car import REASONS, plan_single_car  # noqa: E402
from smart_parking.vehicles import Vehicle  # noqa: E402
from smart_parking.visualize import export_replay_html, park_car_html, plot_lot  # noqa: E402

st.set_page_config(page_title="Smart Parking Slot Allocation", layout="wide")

NICE = {"random": "Random (baseline)", "nearest": "Nearest free slot (baseline)", "greedy": "Greedy best-first",
        "hill_climbing": "Hill climbing + restarts", "simulated_annealing": "Simulated annealing",
        "genetic": "Genetic algorithm"}
ROUTE_COLORS = ["#e03131", "#1971c2", "#2f9e44", "#f08c00", "#9c36b5", "#0c8599", "#d6336c", "#5c940d"]


@st.cache_resource
def get_lot(layout, seed):
    lot = generate_lot(layout, seed)
    return lot, RouteCache(lot)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Parking lot")
    layout = st.selectbox("Layout", list(config.LAYOUTS), index=1)
    seed = st.number_input("Random seed", 0, 999, 0)
    st.header("Cost weights")
    st.caption("cost(v,s) = w1·drive + w2·walk + w3·lane + w4·type")
    w1 = st.slider("w1 driving distance", 0.0, 3.0, 1.0, 0.25)
    w2 = st.slider("w2 walking distance", 0.0, 3.0, 1.0, 0.25)
    w3 = st.slider("w3 lane congestion", 0.0, 3.0, 1.0, 0.25)
    w4 = st.slider("w4 slot-type waste", 0.0, 3.0, 1.0, 0.25)
    weights = config.Weights(w1, w2, w3, w4)

lot, routes = get_lot(layout, int(seed))
summary = lot.summary()

st.title("Smart Parking Slot Allocation")
st.caption("A* search · constraint satisfaction (MRV, LCV, forward checking, AC-3) · "
           "hill climbing · simulated annealing · genetic algorithm")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Floors", summary["floors"])
c2.metric("Slots", summary["slots"])
c3.metric("EV / disabled / reserved", f'{summary["by_type"].get("ev", 0)} / {summary["by_type"].get("disabled", 0)} '
          f'/ {summary["by_type"].get("reserved", 0)}')
c4.metric("Grid per floor", f'{summary["size"][0]} × {summary["size"][1]}')

tab_park, tab_batch, tab_day, tab_route, tab_results = st.tabs(
    ["Park a car", "Allocate a batch", "Simulate a day", "Routing (A* vs BFS vs UCS)", "Experiment results"])

# ------------------------------------------------------------ one-car tab
with tab_park:
    st.caption("Watch one car try to park: the gate checks the rules, scores every legal slot, "
               "plans the A* route, and the car drives in.")
    left, right = st.columns([1, 4])
    with left:
        vtype = st.selectbox("Vehicle", ["car", "suv", "ev", "motorbike"], key="pc_vtype",
                             format_func={"car": "Car", "suv": "SUV", "ev": "Electric car (EV)",
                                          "motorbike": "Motorbike"}.get)
        pc_gate = st.radio("Arrives at gate", sorted(lot.gates), horizontal=True, key="pc_gate")
        pc_dest = st.radio("Driver is going to", ["lift", "exit"], horizontal=True, key="pc_dest")
        permit = st.checkbox("Has a disabled-access permit", key="pc_permit", disabled=vtype == "motorbike")
        pc_occ = st.slider("How full is the car park", 0.0, 0.95, 0.6, 0.05, key="pc_occ")
        pc_seed = st.number_input("Which cars are already parked (seed)", 0, 999, 1, key="pc_seed")
        snap = make_batch_scenario(lot, pc_occ, 0, int(pc_seed), routes=routes, weights=weights)
        free_reserved = sorted(lot.slots[i].sid for i in snap.free if lot.slots[i].stype == "reserved")
        booking = st.selectbox("Booked slot", ["none"] + free_reserved, key="pc_booking",
                               disabled=vtype == "motorbike" or not free_reserved,
                               help="Only free reserved slots can be booked.")
        run_park = st.button("▶ Find Parking", type="primary", key="pc_run", use_container_width=True)
    settings = (layout, int(seed), weights.as_tuple(), vtype, pc_gate, pc_dest, permit, pc_occ, int(pc_seed), booking)
    if run_park:
        car = Vehicle(vtype, gate=pc_gate, destination=pc_dest, disabled_permit=permit and vtype != "motorbike",
                      reservation=None if booking == "none" or vtype == "motorbike" else booking)
        st.session_state["park"] = (settings, plan_single_car(lot, routes, snap.model, car, snap.free, snap.lane_load))
    last = st.session_state.get("park")
    if last is None:
        with right:
            st.info("Choose the vehicle and the car park on the left, then press **▶ Find Parking** "
                    "to watch the car find its slot.")
    elif last[0] != settings:
        with right:
            st.info("The settings have changed. Press **▶ Find Parking** to watch this car park.")
    else:
        story = last[1]
        with right:
            components.html(park_car_html(lot, story), height=760, scrolling=True)
        if story["candidates"]:
            st.subheader("Every legal slot, cheapest first")
            st.dataframe(pd.DataFrame([{"slot": c["sid"], "slot type": c["type"], "drive": c["drive"],
                                        "walk": c["walk"], "lane traffic": c["lane"],
                                        "slot waste": c["type_penalty"], "cost": round(c["cost"], 2),
                                        "chosen": "yes" if k == 0 else ""}
                                       for k, c in enumerate(story["candidates"])]),
                         hide_index=True, use_container_width=True)
        if story["illegal"]:
            with st.expander(f'Why {len(story["illegal"])} free slots were not allowed'):
                st.dataframe(pd.DataFrame([{"slot": lot.slots[i].sid, "slot type": lot.slots[i].stype,
                                            "reason": ", ".join(REASONS[r] for r in rs)}
                                           for i, rs in story["illegal"].items()]),
                             hide_index=True, use_container_width=True)

# ------------------------------------------------------------- batch tab
with tab_batch:
    left, right = st.columns([1, 3])
    with left:
        occ = st.slider("Starting occupancy", 0.0, 0.95, 0.5, 0.05)
        n_cars = st.slider("Cars waiting at the gates", 1, 50, 8)
        scen_seed = st.number_input("Scenario seed", 0, 999, 1)
        alg = st.selectbox("Allocator", list(ALLOCATORS), index=4, format_func=NICE.get)
        compare = st.checkbox("Compare all allocators", value=True)
    prob = make_batch_scenario(lot, occ, n_cars, int(scen_seed), routes=routes, weights=weights)
    res = run_batch(prob, make_allocator(alg, int(scen_seed)))
    assign = res["assign"]
    with right:
        taken = set(range(len(lot.slots))) - prob.free
        paths = [(routes.route(v.gate, lot.slots[s]).path, ROUTE_COLORS[k % len(ROUTE_COLORS)])
                 for k, (v, s) in enumerate(zip(prob.vehicles, assign)) if s is not None]
        fig, ax = plt.subplots(figsize=(12, 5.2))
        plot_lot(lot, taken, paths, ax=ax, title=f"{NICE[alg]}: assigned slots and A* routes (black = already occupied)")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total cost", f'{res["total_cost"]:.0f}')
    m2.metric("Avg drive", f'{res["avg_drive"]:.1f} cells')
    m3.metric("Avg walk", f'{res["avg_walk"]:.1f} cells')
    m4.metric("Rejected", f'{res["rejected"]} / {n_cars}')
    m5.metric("Rule violations", res["violations"])

    rows = []
    counts = prob.lane_counts(assign)
    for k, (v, s) in enumerate(zip(prob.vehicles, assign)):
        row = {"#": k + 1, "vehicle": v.vtype, "gate": v.gate, "goes to": v.destination,
               "permit": "yes" if v.disabled_permit else "", "booking": v.reservation or "",
               "legal slots": len(prob.domains[k])}
        if s is None:
            row.update({"slot": "REJECTED"})
        else:
            slot = lot.slots[s]
            d, wk, _, pt = prob.model.terms(v, slot)
            row.update({"slot": slot.sid, "slot type": slot.stype, "drive": d, "walk": wk,
                        "cars on lane": prob.lane_load.get(slot.lane, 0) + counts[slot.lane] - 1,
                        "type penalty": pt, "broken rules": ", ".join(rule_violations(v, slot))})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if compare:
        st.subheader("All allocators on this scenario")
        comp = []
        for name in ALLOCATORS:
            r = run_batch(prob, make_allocator(name, int(scen_seed)))
            comp.append({"allocator": NICE[name], "total cost": round(r["total_cost"], 1),
                         "avg drive": round(r["avg_drive"], 2), "avg walk": round(r["avg_walk"], 2),
                         "rejected": r["rejected"], "violations": r["violations"],
                         "time (ms)": round(r["decision_ms"], 2)})
        st.dataframe(pd.DataFrame(comp), hide_index=True, use_container_width=True)

# --------------------------------------------------------------- day tab
with tab_day:
    left, right = st.columns([1, 3])
    with left:
        day_alg = st.selectbox("Allocator ", list(ALLOCATORS), index=2, format_func=NICE.get)
        demand = st.slider("Demand (× normal)", 0.5, 1.6, 1.0, 0.05)
        window = st.select_slider("Batch window (minutes)", [1, 2, 3, 5, 10], value=1,
                                  help="1 = each car is placed as it arrives; >1 = cars are pooled into peak-hour batches")
        hours = st.slider("Hours simulated", 7, 22, (7, 22))
        run = st.button("Run simulation", type="primary")
    if run:
        kw = {"time_limit": 0.25, "generations": 60} if day_alg == "genetic" else {}
        sim = Simulator(lot, make_allocator(day_alg, int(seed), **kw), seed=int(seed), weights=weights,
                        start_hour=hours[0], end_hour=hours[1], demand_scale=demand,
                        batch_window=window, record_trace=True)
        with st.spinner("Simulating..."):
            out = sim.run()
        st.session_state["day"] = (out, hours[0])
    if "day" in st.session_state:
        out, h0 = st.session_state["day"]
        met = out.metrics()
        with right:
            a, b, c = st.columns(3)
            a.metric("Arrivals", met["arrivals"])
            b.metric("Avg drive", f'{met["avg_drive"]:.1f} cells')
            c.metric("Avg walk", f'{met["avg_walk"]:.1f} cells')
            d, e, f = st.columns(3)
            d.metric("Rejected", f'{met["rejected_pct"]:.1f}%')
            e.metric("Utilisation", f'{met["utilisation_pct"]:.1f}%')
            f.metric("Rule violations", met["violations"])
            fig, ax = plt.subplots(figsize=(10, 2.6))
            ax.plot([h0 + t / 60 for t, _ in out.occupancy],
                    [100 * o / len(lot.slots) for _, o in out.occupancy], color="#1c7ed6", lw=1.4)
            ax.axhline(100, color="#adb5bd", lw=0.8, ls="--")
            ax.set_xlim(h0, h0 + len(out.occupancy) / 60)
            ax.set_ylim(0, 105)
            ax.set_xlabel("hour of day")
            ax.set_ylabel("occupied %")
            ax.set_title(f"Occupancy over the day - {NICE[out.allocator]}", fontsize=10)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        st.subheader("Animated replay")
        with tempfile.NamedTemporaryFile("r+", suffix=".html", delete=False) as tmp:
            export_replay_html(lot, out, tmp.name, title=f"Replay - {NICE[out.allocator]}", start_hour=h0)
            html = open(tmp.name).read()
        components.html(html, height=620, scrolling=True)
        st.download_button("Download replay (HTML)", html, file_name=f"replay_{out.allocator}.html")
    else:
        with right:
            st.info("Pick an allocator and press **Run simulation**.")

# ------------------------------------------------------------- routing tab
with tab_route:
    left, right = st.columns([1, 3])
    with left:
        gate = st.radio("Entry gate", sorted(lot.gates), horizontal=True)
        sid = st.selectbox("Target slot", [s.sid for s in lot.slots],
                           index=min(len(lot.slots) - 1, [s.sid for s in lot.slots].index("F2-17")
                                     if "F2-17" in [s.sid for s in lot.slots] else 0))
    target = lot.slot_by_id(sid)
    results = {name: fn(lot, lot.gates[gate], target.pos) for name, fn in ALGORITHMS.items()}
    labels = {"astar": "A*", "ucs": "Uniform-cost", "bfs": "BFS", "greedy_bfs": "Greedy best-first"}
    route_table = pd.DataFrame([{"algorithm": labels[k], "path cost": r.cost, "nodes expanded": r.expanded,
                                 "optimal": "yes" if r.cost == results["astar"].cost else "no",
                                 "time (µs)": round(r.seconds * 1e6)} for k, r in results.items()])
    with left:
        st.caption("A* uses h(n) = Manhattan distance, via the ramp when floors differ. "
                   "It never overestimates, so A* is optimal and expands far fewer cells than BFS/UCS. "
                   "Greedy best-first uses h(n) only: few expansions, but no optimality guarantee.")
    with right:
        fig, ax = plt.subplots(figsize=(12, 5.2))
        plot_lot(lot, (), [(results["astar"].path, "#e03131"), (results["greedy_bfs"].path, "#1971c2")]
                 if results["greedy_bfs"].cost != results["astar"].cost else [(results["astar"].path, "#e03131")],
                 ax=ax, title=f"Gate {gate} → {sid}  (red = A*" +
                 (", blue = greedy best-first)" if results["greedy_bfs"].cost != results["astar"].cost else ")"))
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    st.dataframe(route_table, hide_index=True, use_container_width=True)

# ------------------------------------------------------------- results tab
with tab_results:
    rpath = os.path.join(ROOT, "results", "RESULTS.md")
    if os.path.exists(rpath):
        text = open(rpath).read()
        for block in text.split("\n\n"):
            if block.startswith("![]("):
                img = os.path.join(ROOT, "results", block[4:-1])
                if os.path.exists(img):
                    st.image(img)
            else:
                st.markdown(block)
    else:
        st.info("Run `python experiments/run_experiments.py` to generate the results.")
