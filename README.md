# Smart Parking Slot Allocation Using AI Search and Constraint Satisfaction

An AI agent that gives each arriving vehicle the best free parking slot in a
multi-level car park, plus the shortest route to it. It implements the project
proposal *Smart Parking Slot Allocation Using AI Search and Constraint
Satisfaction* (MD Ishraq Al Adib).

The agent works in three layers:

```
Entry gate ──► CSP filter ──► Cost scoring ──► Optimiser ──► Slot + route
(type, permit,  (drops illegal   (A* drive + walk   (greedy, hill     (shown on gate
 booking)        slots: MRV,       distance, lane     climbing, SA, GA)  display)
                 LCV, FC, AC-3)    congestion, type)
                      ▲                 ▲                                  │
                      └──── reads ──────┴──── Occupancy state ◄── marks slot taken
                                                    ▲
                                         Departures free slots
```

All core algorithms (A*, BFS, UCS, the CSP solver, hill climbing, simulated
annealing and the genetic algorithm) are written from scratch in pure Python.
Libraries are only used for plots, tables, the dashboard and the
stretch-goal predictor.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

| What | Command |
|---|---|
| Interactive dashboard (the "Park a car" tab animates one car parking, step by step) | `streamlit run app/streamlit_app.py` |
| All experiments, 10 seeds (about 3 minutes) | `python experiments/run_experiments.py` |
| Quick experiment check, 3 seeds | `python experiments/run_experiments.py --quick` |
| Tests | `python -m pytest -q tests` |
| Walkthrough notebook | `jupyter notebook notebooks/walkthrough.ipynb` |

The experiments write tables and charts to `results/RESULTS.md`, along with
animated replays of a simulated day (`results/replay_*.html`; open them in any
browser).

## Project layout

```
smart_parking/
  config.py       slot and vehicle mix, cost weights w1..w4, the three lot layouts
  lot.py          multi-level grid model: lanes, slots, gates, ramps, lifts, exit
  vehicles.py     vehicle profile read at the gate (type, permit, booking, destination)
  search.py       A*, uniform-cost search, BFS, greedy best-first search; route cache
  csp.py          hard rules, AC-3, backtracking with MRV, LCV and forward checking
  cost.py         cost(v,s) and the batch problem, with fast move/swap cost updates
  allocators.py   random and nearest baselines; greedy, hill climbing, SA, GA
  simulator.py    Poisson arrivals with peaks, departures, metrics, batch scenarios
  single_car.py   one car step by step: rules, scores, chosen slot, A* route, walk
  demand.py       hourly demand curve (built in, or from the Parking Birmingham CSV)
  predictor.py    stretch goal: free slots one hour ahead (decision tree)
  visualize.py    Matplotlib lot plot, the animated day replay and the one-car animation
app/streamlit_app.py           dashboard
experiments/run_experiments.py experiments 1-6
notebooks/walkthrough.ipynb    step-by-step walkthrough
tests/                         31 tests (rules, admissible heuristic, CSP, allocators, simulator)
```

## How each part maps to the proposal

| Proposal objective | Implementation |
|---|---|
| 1. Multi-level grid lot with typed slots, lanes, entrances, exits and lifts | `lot.generate_lot`: three layouts, `small` (64 slots), `medium` (108) and `crowded` (192), each with 2 floors, 2 gates, 1 exit, 1 lift per floor and a ramp. Disabled and reserved bays are placed nearest the lifts. |
| 2. A* routing compared with BFS and UCS | `search.py`. h(n) = Manhattan distance on the same floor; when floors differ, the distance via the best ramp plus the ramp cost. This is admissible, which a test checks against true UCS distances. Greedy best-first search is added as an extra comparison. |
| 3. CSP with backtracking, MRV, LCV, forward checking and AC-3 | `csp.ParkingCSP`. Unary rules build the domains (node consistency); all-different is the binary constraint. A node limit plus a matching-based fallback rejects a vehicle only when no legal assignment can include it. |
| 4. Weighted cost function | `cost.CostModel`: `w1·D_drive + w2·D_walk + w3·C_lane + w4·P_type`. C_lane counts cars still manoeuvring on the lane plus other cars from the same batch, so the batch cost is not separable. |
| 5. Greedy, hill climbing, SA and GA for peak-hour batches | `allocators.py`. Hill climbing uses steepest-descent moves and swaps with random restarts from random CSP solutions. SA cools geometrically. The GA uses a permutation chromosome, a fitness penalty for broken rules, tournament selection, order crossover (OX1), swap mutation, elitism and a time cap. |
| 6. Simulator with random arrivals and departures, plus a visual display | `simulator.Simulator`: a Poisson process with an hourly rate that peaks morning and evening, lognormal stays and a fixed seed. Display: the Streamlit dashboard and the HTML replay. |
| 7. Comparison with the random and nearest-free-slot baselines | `experiments/run_experiments.py` reports experiments 1-4 from the proposal, a full-day simulation (5) and the stretch-goal predictor (6) as mean ± standard deviation over 10 seeds. |

### Hard rules (never broken by the AI allocators)

* A slot is free and holds one vehicle.
* The vehicle fits: compact bays take motorbikes; regular and EV bays take up to car size; large, disabled and reserved bays take SUVs.
* EV charging bays go only to EVs.
* Disabled-access bays go only to permit holders.
* A reserved bay goes only to the driver who booked it. A driver with a booking is sent to that bay.

The random baseline models a driver choosing any free slot the car fits into.
It can therefore break the EV, disabled and reserved rules, and those breaks
are counted as violations.

## Results (10 seeds, mean ± std)

Full tables and charts are in [`results/RESULTS.md`](results/RESULTS.md).

**Routing.** A*, UCS and BFS always return the same, optimal path length. A*
expands about 2.2 times fewer cells: 22 vs 49 per route on the medium lot,
and 32 vs 77 on the crowded lot. Greedy best-first search expands even fewer
cells (18), but 11% of its medium-lot routes are longer than optimal. That's
why A* adds g(n).

**Peak-hour batches** (crowded lot, half full), total cost compared with greedy:

| cars | hill climbing | simulated annealing | genetic algorithm | nearest-free | random |
|---|---|---|---|---|---|
| 10 | −2.1% (9 ms) | −2.2% (19 ms) | −1.7% (175 ms) | +41% | +85% (2.4 violations) |
| 25 | −2.3% (53 ms) | −2.5% (47 ms) | −1.3% (240 ms) | +37% | +73% (5.6 violations) |
| 50 | −2.0% (229 ms) | −2.2% (103 ms) | −0.9% (455 ms) | +41% | +58% (12.6 violations) |

Simulated annealing gives the best batches and is the fastest of the three
optimisers once batches reach 25 cars. The GA comes last of the three and is
the slowest, which matches the proposal's risk table ("fall back to simulated
annealing at the gate").

**Full simulated day** (medium lot, demand 1.15 × normal, so peaks overflow the lot):

| | drive + walk per car | rejected | rule violations / day |
|---|---|---|---|
| random | 27.1 | 12.0% | 156 |
| nearest free slot | 24.1 | 15.3% | 0 |
| greedy (per car) | 24.1 | 14.3% | 0 |
| simulated annealing (3-min batches) | 23.4 | 12.4% | 0 |
| genetic (3-min batches) | 23.3 | 12.5% | 0 |

* The batch optimisers beat both baselines on total distance travelled, and beat nearest-free-slot on rejections, with zero rule violations.
* Nearest-free-slot has the shortest *driving* distance, since that is all it minimises. The AI cuts walking distance by about 12% for a slightly longer drive.
* Random rejects about as few cars as the batch optimisers, but only because it breaks a rule about 156 times a day by parking in EV, disabled and reserved bays.
* Rejections fall when arrivals are pooled into 3-minute batches rather than placed one car at a time. The likely reason: the CSP solves each batch as a whole (a maximum matching), so a scarce large bay goes to the SUV that needs it rather than to whichever car arrived first.

**Weights.** Moving weight from w1 (drive) to w2 (walk) moves the agent smoothly
along the trade-off from drive 12.8 / walk 8.5 to drive 17.6 / walk 5.5.
Without the lane term, up to 9 cars are sent down one lane (5–6 with it).
Without the type term, about 3 size classes are wasted per batch (0 with it).

**Stretch goal.** A decision tree predicts the number of free slots one hour
ahead with a mean absolute error of 6.7 slots. Always predicting the mean
gives 15.6.

### Notes and limits

* Slot types change with the seed but the lot geometry doesn't, so the routing figures have zero spread across seeds.
* With one ramp per floor, BFS (which counts moves) and UCS (which counts cost) happen to find equally good paths. A lot with several ramps of different lengths would separate them.
* The demand curve is a built-in approximation of the Parking Birmingham occupancy shape. Put the real CSV in `data/` (see `data/README.md`) to use it.
