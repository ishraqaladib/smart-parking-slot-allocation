"""Streamlit dashboard for the smart parking allocator.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html as _html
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
from smart_parking.visualize import (ACCENT, SERIES, export_replay_html, park_car_html,  # noqa: E402
                                     plot_lot, use_chart_style)

st.set_page_config(page_title="Smart Parking Slot Allocation", page_icon="🅿️", layout="wide")
use_chart_style()

REPO = "https://github.com/ishraqaladib/smart-parking-slot-allocation"
NICE = {"random": "Random (baseline)", "nearest": "Nearest free slot (baseline)", "greedy": "Greedy best-first",
        "hill_climbing": "Hill climbing + restarts", "simulated_annealing": "Simulated annealing",
        "genetic": "Genetic algorithm"}
SEARCH = {"astar": "A*", "ucs": "Uniform-cost", "bfs": "BFS", "greedy_bfs": "Greedy best-first"}
VEHICLES = {"car": "Car", "suv": "SUV", "ev": "Electric car (EV)", "motorbike": "Motorbike"}


@st.cache_resource
def get_lot(layout, seed):
    lot = generate_lot(layout, seed)
    return lot, RouteCache(lot)


def css():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css")) as f:
        st.html(f"<style>{f.read()}</style>")


def section(title, text="", top=0):
    st.html(f'<div class="sec" style="margin-top:{top}px"><h3>{title}</h3>' + (f"<p>{text}</p>" if text else "")
            + "</div>")


def label(text):
    st.html(f'<div class="sub">{text}</div>')


def show(fig):
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def empty_state(title, text):
    st.html(f'<div style="background:#fff;border:1px dashed #CBD5E1;border-radius:12px;padding:64px 28px;'
            f'text-align:center"><div style="width:46px;height:46px;border-radius:12px;background:#E6F4F1;'
            f'color:{ACCENT};display:inline-flex;align-items:center;justify-content:center;font-weight:800;'
            f'font-size:22px">P</div><div style="font-size:16px;font-weight:700;color:#0F172A;margin-top:14px">'
            f'{title}</div><div style="font-size:14px;color:#64748B;margin-top:4px">{text}</div></div>')


css()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.html('<div class="brand"><div class="mark">P</div><div><b>Smart Parking</b>'
            '<span>Slot allocation control panel</span></div></div>')
    st.html('<div class="side-label">Car park</div>')
    layout = st.selectbox("Layout", list(config.LAYOUTS), index=1,
                          format_func=lambda n: f"{n.capitalize()} · {len(get_lot(n, 0)[0].slots)} slots")
    seed = st.number_input("Slot-type seed", 0, 999, 0, help="Shuffles which bays are EV, compact, large and so on.")
    st.html('<div class="side-label">Cost weights</div>'
            '<div class="formula">cost = w1·drive + w2·walk<br>'
            '&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ w3·lane + w4·waste</div>')
    w1 = st.slider("w1 · Driving distance", 0.0, 3.0, 1.0, 0.25)
    w2 = st.slider("w2 · Walking distance", 0.0, 3.0, 1.0, 0.25)
    w3 = st.slider("w3 · Lane congestion", 0.0, 3.0, 1.0, 0.25)
    w4 = st.slider("w4 · Slot-type waste", 0.0, 3.0, 1.0, 0.25)
    weights = config.Weights(w1, w2, w3, w4)
    st.html(f'<div class="side-foot">A higher weight makes that factor count more when a slot is chosen.<br><br>'
            f'<a href="{REPO}" target="_blank">Source code on GitHub →</a></div>')

lot, routes = get_lot(layout, int(seed))
summary = lot.summary()
by = summary["by_type"]

# ------------------------------------------------------------------- header
st.html(f"""
<div class="hero">
  <div>
    <div class="eyebrow">AI car-park controller</div>
    <h1>Smart Parking Slot Allocation</h1>
    <p>Every arriving car gets the best legal slot and the shortest route, chosen with search,
       constraint satisfaction and optimisation.</p>
  <div class="chips"><span>A* search</span><span>CSP · MRV · LCV · AC-3</span><span>Hill climbing</span>
    <span>Simulated annealing</span><span>Genetic algorithm</span></div>
  </div>
</div>
<div class="kpis">
  <div class="kpi"><div class="k">Floors</div><div class="v">{summary["floors"]}</div>
    <div class="s">linked by a ramp and a lift</div></div>
  <div class="kpi"><div class="k">Parking slots</div><div class="v">{summary["slots"]}</div>
    <div class="s">{layout.capitalize()} layout</div></div>
  <div class="kpi"><div class="k">Special bays</div>
    <div class="v">{by.get("ev", 0) + by.get("disabled", 0) + by.get("reserved", 0)}</div>
    <div class="s">EV {by.get("ev", 0)} · Disabled {by.get("disabled", 0)} · Reserved {by.get("reserved", 0)}</div></div>
  <div class="kpi"><div class="k">Grid per floor</div><div class="v">{summary["size"][0]} × {summary["size"][1]}</div>
    <div class="s">cells, rows × columns</div></div>
</div>
""")

tab_park, tab_batch, tab_day, tab_route, tab_results = st.tabs(
    [":material/directions_car: Park a car", ":material/grid_view: Allocate a batch",
     ":material/schedule: Simulate a day", ":material/route: Routing", ":material/insights: Experiment results"])

# ------------------------------------------------------------ one-car tab
with tab_park:
    section("Park a car", "Watch the gate handle one car: it rules out the slots the car may not use, scores every "
                          "legal slot, plans the A* route to the cheapest one, and the car drives in.")
    left, right = st.columns([1, 3.4], gap="medium")
    with left, st.container(border=True):
        label("Vehicle")
        vtype = st.selectbox("Vehicle type", list(VEHICLES), key="pc_vtype", format_func=VEHICLES.get)
        pc_gate = st.radio("Arrives at gate", sorted(lot.gates), horizontal=True, key="pc_gate")
        pc_dest = st.radio("Driver is going to", ["lift", "exit"], horizontal=True, key="pc_dest",
                           format_func=str.capitalize)
        permit = st.checkbox("Disabled-access permit", key="pc_permit", disabled=vtype == "motorbike")
        label("Car park")
        pc_occ = st.slider("How full is it", 0.0, 0.95, 0.6, 0.05, key="pc_occ")
        pc_seed = st.number_input("Parked-cars seed", 0, 999, 1, key="pc_seed",
                                  help="Changes which slots are already taken.")
        snap = make_batch_scenario(lot, pc_occ, 0, int(pc_seed), routes=routes, weights=weights)
        free_reserved = sorted(lot.slots[i].sid for i in snap.free if lot.slots[i].stype == "reserved")
        booking = st.selectbox("Booked slot", ["none"] + free_reserved, key="pc_booking",
                               disabled=vtype == "motorbike" or not free_reserved,
                               format_func=lambda b: "No booking" if b == "none" else b,
                               help="Only free reserved slots can be booked.")
        run_park = st.button("Find Parking", icon=":material/play_arrow:", type="primary", key="pc_run",
                             width="stretch")
    settings = (layout, int(seed), weights.as_tuple(), vtype, pc_gate, pc_dest, permit, pc_occ, int(pc_seed), booking)
    if run_park:
        car = Vehicle(vtype, gate=pc_gate, destination=pc_dest, disabled_permit=permit and vtype != "motorbike",
                      reservation=None if booking == "none" or vtype == "motorbike" else booking)
        st.session_state["park"] = (settings, plan_single_car(lot, routes, snap.model, car, snap.free, snap.lane_load))
    last = st.session_state.get("park")
    fresh = last is not None and last[0] == settings
    with right:
        if last is None:
            empty_state("Ready when you are", "Choose the vehicle and the car park on the left, "
                                              "then press <b>Find Parking</b> to watch the car find its slot.")
        elif not fresh:
            empty_state("Settings changed", "Press <b>Find Parking</b> to watch the car park with the new settings.")
        else:
            components.html(park_car_html(lot, last[1]), height=800, scrolling=True)
    if fresh:
        story = last[1]
        c1, c2 = st.columns([3, 2], gap="medium")
        if story["candidates"]:
            with c1, st.container(border=True):
                label(f'Every legal slot, cheapest first · {len(story["candidates"])} slots')
                st.dataframe(pd.DataFrame([{"Slot": c["sid"], "Type": c["type"], "Drive": c["drive"],
                                            "Walk": c["walk"], "Lane traffic": c["lane"],
                                            "Slot waste": c["type_penalty"], "Cost": round(c["cost"], 2),
                                            "Chosen": "✓" if k == 0 else ""}
                                           for k, c in enumerate(story["candidates"])]),
                             hide_index=True, width="stretch", height=280)
        if story["illegal"]:
            with c2, st.container(border=True):
                label(f'Free but not allowed · {len(story["illegal"])} slots')
                st.dataframe(pd.DataFrame([{"Slot": lot.slots[i].sid, "Type": lot.slots[i].stype,
                                            "Reason": ", ".join(REASONS[r] for r in rs)}
                                           for i, rs in story["illegal"].items()]),
                             hide_index=True, width="stretch", height=280)

# ------------------------------------------------------------- batch tab
with tab_batch:
    section("Allocate a batch", "Several cars wait at the gates at the same moment. The chosen method assigns all of "
                                "them together, keeping every rule and the total cost as low as it can.")
    left, right = st.columns([1, 3.4], gap="medium")
    with left, st.container(border=True):
        label("Scenario")
        occ = st.slider("Starting occupancy", 0.0, 0.95, 0.5, 0.05)
        n_cars = st.slider("Cars waiting at the gates", 1, 50, 8)
        scen_seed = st.number_input("Scenario seed", 0, 999, 1)
        label("Method")
        alg = st.selectbox("Allocator", list(ALLOCATORS), index=4, format_func=NICE.get)
        compare = st.toggle("Compare all methods", value=True)
    prob = make_batch_scenario(lot, occ, n_cars, int(scen_seed), routes=routes, weights=weights)
    res = run_batch(prob, make_allocator(alg, int(scen_seed)))
    assign = res["assign"]
    with right:
        with st.container(border=True):
            taken = set(range(len(lot.slots))) - prob.free
            paths = [(routes.route(v.gate, lot.slots[s]).path, SERIES[k % len(SERIES)])
                     for k, (v, s) in enumerate(zip(prob.vehicles, assign)) if s is not None]
            fig, ax = plt.subplots(figsize=(12, 5.0))
            plot_lot(lot, taken, paths, ax=ax, title=f"{NICE[alg]}: assigned slots and their A* routes")
            show(fig)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total cost", f'{res["total_cost"]:.0f}')
        m2.metric("Avg drive", f'{res["avg_drive"]:.1f}')
        m3.metric("Avg walk", f'{res["avg_walk"]:.1f}')
        m4.metric("Rejected", f'{res["rejected"]} / {n_cars}')
        m5.metric("Rule breaks", res["violations"])

    rows = []
    counts = prob.lane_counts(assign)
    for k, (v, s) in enumerate(zip(prob.vehicles, assign)):
        row = {"#": k + 1, "Vehicle": v.vtype, "Gate": v.gate, "Going to": v.destination,
               "Permit": "yes" if v.disabled_permit else "", "Booking": v.reservation or "",
               "Legal slots": len(prob.domains[k])}
        if s is None:
            row.update({"Slot": "REJECTED"})
        else:
            slot = lot.slots[s]
            d, wk, _, pt = prob.model.terms(v, slot)
            row.update({"Slot": slot.sid, "Slot type": slot.stype, "Drive": d, "Walk": wk,
                        "Cars on lane": prob.lane_load.get(slot.lane, 0) + counts[slot.lane] - 1,
                        "Waste": pt, "Broken rules": ", ".join(rule_violations(v, slot))})
        rows.append(row)
    with st.container(border=True):
        label("Car by car")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if compare:
        comp = []
        for name in ALLOCATORS:
            r = run_batch(prob, make_allocator(name, int(scen_seed)))
            comp.append({"Method": NICE[name], "Total cost": round(r["total_cost"], 1),
                         "Avg drive": round(r["avg_drive"], 2), "Avg walk": round(r["avg_walk"], 2),
                         "Rejected": r["rejected"], "Rule breaks": r["violations"],
                         "Time (ms)": round(r["decision_ms"], 2)})
        comp = pd.DataFrame(comp)
        best = comp["Total cost"].min()
        styled = (comp.style
                  .apply(lambda row: ["background-color: #E6F4F1; font-weight: 700"
                                      if row["Total cost"] == best else "" for _ in row], axis=1)
                  .format({"Total cost": "{:.1f}", "Avg drive": "{:.2f}", "Avg walk": "{:.2f}",
                           "Time (ms)": "{:.2f}"}))
        with st.container(border=True):
            label("All six methods on this scenario · lowest total cost highlighted")
            st.dataframe(styled, hide_index=True, width="stretch")

# --------------------------------------------------------------- day tab
with tab_day:
    section("Simulate a day", "Cars arrive at random from 7:00 to 22:00, with a morning and an evening rush, "
                              "park for a while and leave. See how well each method copes over a whole day.")
    left, right = st.columns([1, 3.4], gap="medium")
    with left, st.container(border=True):
        label("Simulation")
        day_alg = st.selectbox("Allocator ", list(ALLOCATORS), index=2, format_func=NICE.get)
        demand = st.slider("Demand (× normal)", 0.5, 1.6, 1.0, 0.05,
                           help="1.0 = a normal day; 1.5 = 50% more cars than normal.")
        window = st.select_slider("Batch window (minutes)", [1, 2, 3, 5, 10], value=1,
                                  help="1 = each car is placed as it arrives; >1 = cars are pooled into batches")
        hours = st.slider("Hours simulated", 7, 22, (7, 22))
        run = st.button("Run simulation", icon=":material/play_arrow:", type="primary", width="stretch")
    if run:
        kw = {"time_limit": 0.25, "generations": 60} if day_alg == "genetic" else {}
        sim = Simulator(lot, make_allocator(day_alg, int(seed), **kw), seed=int(seed), weights=weights,
                        start_hour=hours[0], end_hour=hours[1], demand_scale=demand,
                        batch_window=window, record_trace=True)
        with st.spinner("Simulating the day…"):
            out = sim.run()
        st.session_state["day"] = (out, hours[0])
    with right:
        if "day" in st.session_state:
            out, h0 = st.session_state["day"]
            met = out.metrics()
            a, b, c = st.columns(3)
            a.metric("Arrivals", met["arrivals"])
            b.metric("Avg drive", f'{met["avg_drive"]:.1f} cells')
            c.metric("Avg walk", f'{met["avg_walk"]:.1f} cells')
            d, e, f = st.columns(3)
            d.metric("Rejected", f'{met["rejected_pct"]:.1f}%')
            e.metric("Utilisation", f'{met["utilisation_pct"]:.1f}%')
            f.metric("Rule breaks", met["violations"])
            with st.container(border=True):
                xs = [h0 + t / 60 for t, _ in out.occupancy]
                ys = [100 * o / len(lot.slots) for _, o in out.occupancy]
                fig, ax = plt.subplots(figsize=(10, 2.8))
                ax.fill_between(xs, ys, color=ACCENT, alpha=0.12, lw=0)
                ax.plot(xs, ys, color=ACCENT, lw=1.8)
                ax.axhline(100, color="#94A3B8", lw=0.9, ls=(0, (4, 3)))
                ax.text(h0 + 0.05, 101.5, "full", fontsize=8.5, color="#64748B", va="bottom")
                ax.set_xlim(h0, h0 + len(out.occupancy) / 60)
                ax.set_ylim(0, 112)
                ax.set_xlabel("Hour of day")
                ax.set_ylabel("Occupied %")
                ax.set_title(f"Occupancy over the day · {NICE[out.allocator]}")
                show(fig)
        else:
            empty_state("No simulation yet", "Pick a method and press <b>Run simulation</b>.")
    if "day" in st.session_state:
        out, h0 = st.session_state["day"]
        section("Animated replay", "Every car of the day: where it was sent and the route it drove. "
                                   "Use the slider to jump to any time.", top=14)
        with tempfile.NamedTemporaryFile("r+", suffix=".html", delete=False) as tmp:
            export_replay_html(lot, out, tmp.name, title=f"Replay · {NICE[out.allocator]}", start_hour=h0)
            html = open(tmp.name).read()
        components.html(html, height=640, scrolling=True)
        st.download_button("Download replay (HTML)", html, file_name=f"replay_{out.allocator}.html",
                           icon=":material/download:")

# ------------------------------------------------------------- routing tab
with tab_route:
    section("Routing: A* vs BFS vs UCS", "Pick a gate and any slot. Four search algorithms find a way there; "
                                         "A* finds the shortest route while exploring the fewest cells.")
    left, right = st.columns([1, 3.4], gap="medium")
    with left, st.container(border=True):
        label("Trip")
        gate = st.radio("Entry gate", sorted(lot.gates), horizontal=True)
        sids = [s.sid for s in lot.slots]
        sid = st.selectbox("Target slot", sids, index=sids.index("F2-17") if "F2-17" in sids else 0)
        st.html('<div class="note">A* uses h(n) = Manhattan distance, via the ramp when floors differ. It never '
                'overestimates, so A* is optimal and expands far fewer cells than BFS or UCS. Greedy best-first '
                'uses h(n) only: few expansions, but no guarantee of the shortest route.</div>')
    target = lot.slot_by_id(sid)
    results = {name: fn(lot, lot.gates[gate], target.pos) for name, fn in ALGORITHMS.items()}
    differs = results["greedy_bfs"].cost != results["astar"].cost
    with right:
        with st.container(border=True):
            fig, ax = plt.subplots(figsize=(12, 5.0))
            plot_lot(lot, (), [(results["astar"].path, ACCENT)] +
                     ([(results["greedy_bfs"].path, "#2563EB")] if differs else []), ax=ax,
                     title=f"Gate {gate} → {sid} · A* route in teal" +
                     (", greedy best-first in blue" if differs else ""))
            show(fig)
        cols = st.columns(4)
        for col, (k, r) in zip(cols, results.items()):
            col.metric(SEARCH[k], f"{r.expanded} cells", help=f"Cells explored before finding the route. Path cost {r.cost:g}.")
    with st.container(border=True):
        label("Comparison")
        st.dataframe(pd.DataFrame([{"Algorithm": SEARCH[k], "Path cost": r.cost, "Cells expanded": r.expanded,
                                    "Shortest route": "yes" if r.cost == results["astar"].cost else "no",
                                    "Time (µs)": round(r.seconds * 1e6)} for k, r in results.items()]),
                     hide_index=True, width="stretch")

# ------------------------------------------------------------- results tab
with tab_results:
    rpath = os.path.join(ROOT, "results", "RESULTS.md")
    if not os.path.exists(rpath):
        empty_state("No results yet", "Run <code>python experiments/run_experiments.py</code> to generate them.")
    else:
        section("Experiment results", "Each experiment from the proposal, run over several seeds. "
                                      "Values are mean ± standard deviation.")
        for block in open(rpath).read().split("\n\n"):
            block = block.strip()
            if not block or block.startswith("# "):
                continue
            if block.startswith("## "):
                section(_html.escape(block[3:]), top=16)
            elif block.startswith("![]("):
                img = os.path.join(ROOT, "results", block[4:-1])
                if os.path.exists(img):
                    with st.container(border=True):
                        st.image(img, width="stretch")
            elif block.startswith("|"):
                lines = [ln for ln in block.splitlines() if ln.startswith("|")]
                head = [h.strip().replace("_", " ").capitalize() for h in lines[0].strip("|").split("|")]
                body = [[NICE.get(c.strip(), SEARCH.get(c.strip(), c.strip())) for c in ln.strip("|").split("|")]
                        for ln in lines[2:]]
                st.dataframe(pd.DataFrame(body, columns=head), hide_index=True, width="stretch")
            else:
                st.markdown(block)
