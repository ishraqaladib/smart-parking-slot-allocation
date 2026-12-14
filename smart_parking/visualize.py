"""Visual display of the lot.

* ``plot_lot``          - static Matplotlib figure: slot types, occupancy, A* routes
* ``export_replay_html`` - self-contained animated HTML replay of a simulated
                           day (cars arriving, being assigned, following A* routes)
"""
from __future__ import annotations

import json

from .lot import EXIT, GATE, LANE, LIFT, RAMP, SLOT, WALL

SLOT_COLORS = {
    "regular": "#D5DEE9", "compact": "#E4D7F5", "large": "#F8D9B5",
    "ev": "#BFE8D2", "disabled": "#C7DCF7", "reserved": "#F7D0DE",
}
CELL_COLORS = {WALL: "#1E293B", LANE: "#F1F5F9", GATE: "#E5484D", RAMP: "#F59E0B",
               LIFT: "#3B82F6", EXIT: "#7C3AED"}
VEHICLE_COLORS = {"car": "#2563EB", "ev": "#059669", "suv": "#EA580C", "motorbike": "#9333EA"}
PARKED_COLOR = "#64748B"

# Shared look for every chart in the dashboard and the experiments.
INK, MUTED, GRID, ACCENT = "#0F172A", "#64748B", "#EEF2F6", "#0F766E"
SERIES = ["#0F766E", "#2563EB", "#EA580C", "#9333EA", "#DB2777", "#CA8A04", "#0891B2", "#64748B"]


def use_chart_style():
    """Matplotlib defaults that match the dashboard theme."""
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update({
        "font.size": 10, "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#CBD5E1",
        "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.9, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white", "axes.prop_cycle": cycler(color=SERIES),
    })


def plot_lot(lot, occupied=(), routes=(), ax=None, title=None):
    """Draw every floor side by side. ``routes``: iterable of (path, color)."""
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    occupied = set(occupied)
    gap = 2
    W = lot.width
    if ax is None:
        _, ax = plt.subplots(figsize=(4 + 3.2 * lot.floors * W / 10, 1.2 + lot.height * 0.42))
    ax.grid(False)

    def box(x, y, w, h, color, r=0.12, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=color, ec="none", zorder=z))

    for f in range(lot.floors):
        ox = f * (W + gap)
        ax.add_patch(Rectangle((ox, -lot.height + 1), W, lot.height, fc=CELL_COLORS[WALL], ec="none", zorder=0))
        for r in range(lot.height):
            for c in range(W):
                ch = lot.grids[f][r][c]
                if ch == SLOT:
                    s = lot.slot_at((f, r, c))
                    ax.add_patch(Rectangle((ox + c, -r), 1, 1, fc=CELL_COLORS[LANE], ec="none", zorder=0.5))
                    box(ox + c + 0.07, -r + 0.07, 0.86, 0.86, SLOT_COLORS[s.stype])
                    if s.idx in occupied:
                        box(ox + c + 0.24, -r + 0.18, 0.52, 0.64, PARKED_COLOR, r=0.1, z=2)
                elif ch == WALL:
                    continue
                else:
                    ax.add_patch(Rectangle((ox + c, -r), 1, 1, fc=CELL_COLORS[ch], ec="none", zorder=0.5))
                    if ch in (GATE, RAMP, LIFT, EXIT):
                        ax.text(ox + c + 0.5, -r + 0.5, ch, ha="center", va="center",
                                fontsize=7, color="white", weight="bold", zorder=3)
        ax.text(ox, 1.35, f"Floor {f + 1}", ha="left", fontsize=10, weight="bold", color=INK)
    for path, color in routes:
        seg = []
        for p in path + [None]:
            if p is None or (seg and p[0] != seg[-1][0]):
                if len(seg) > 1:
                    ox = seg[0][0] * (W + gap)
                    ax.plot([ox + q[2] + 0.5 for q in seg], [-q[1] + 0.5 for q in seg], color=color, lw=2.4,
                            solid_capstyle="round", zorder=4,
                            path_effects=[pe.Stroke(linewidth=4.4, foreground="white"), pe.Normal()])
                seg = []
            if p is not None:
                seg.append(p)
        end = path[-1]
        ax.plot(end[0] * (W + gap) + end[2] + 0.5, -end[1] + 0.5, "o", color=color, ms=7, mec="white",
                mew=1.6, zorder=5)
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in SLOT_COLORS.values()] + [Rectangle((0, 0), 1, 1, fc=PARKED_COLOR)]
    labels = [{"ev": "EV"}.get(t, t.capitalize()) for t in SLOT_COLORS] + ["Occupied"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=7, fontsize=8.5,
              frameon=False, handlelength=1.1, handleheight=1.1, columnspacing=1.4, labelcolor=MUTED)
    ax.set_xlim(-0.5, lot.floors * (W + gap) - gap + 0.5)
    ax.set_ylim(-lot.height + 0.5, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK, weight="bold")
    return ax


def lot_to_json(lot) -> dict:
    return {
        "floors": lot.floors, "height": lot.height, "width": lot.width,
        "grids": ["".join(row) for g in lot.grids for row in g],
        "slots": [{"idx": s.idx, "sid": s.sid, "pos": list(s.pos), "type": s.stype} for s in lot.slots],
    }


def export_replay_html(lot, result, path, title="Smart Parking - simulated day", start_hour=7):
    """Write a standalone HTML file that animates the simulation trace."""
    data = {
        "lot": lot_to_json(lot), "trace": result.trace, "startHour": start_hour,
        "minutes": len(result.occupancy), "metrics": result.metrics(),
        "colors": {"slot": SLOT_COLORS, "cell": CELL_COLORS, "vehicle": VEHICLE_COLORS},
    }
    html = _REPLAY_TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data))
    with open(path, "w") as f:
        f.write(html)
    return path


_REPLAY_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 *{box-sizing:border-box}
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,"Helvetica Neue",Arial,sans-serif;margin:0;background:#F4F6FA;color:#0F172A;-webkit-font-smoothing:antialiased}
 header{padding:14px 18px;background:#fff;border-bottom:1px solid #E2E8F0}
 header h1{font-size:16px;margin:0;font-weight:700;letter-spacing:-.01em}
 header p{margin:3px 0 0;font-size:13px;color:#64748B}
 main{display:flex;gap:14px;padding:14px;flex-wrap:wrap;align-items:flex-start}
 body.embed{background:transparent} body.embed header{display:none} body.embed main{padding:2px 2px 10px}
 #wrap,.card{background:#fff;border:1px solid #E2E8F0;border-radius:12px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
 #wrap{padding:12px}
 aside{min-width:260px;flex:1;max-width:360px}
 .card{padding:12px 14px;margin-bottom:12px}
 .card>b{display:block;font-size:11px!important;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#64748B;margin-bottom:6px}
 .stat{display:flex;justify-content:space-between;font-size:13.5px;padding:4px 0;border-bottom:1px solid #F1F5F9;color:#475569}
 .stat b{font-variant-numeric:tabular-nums;color:#0F172A}
 .controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px}
 button{border:1px solid #0F766E;background:#0F766E;color:#fff;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:600;cursor:pointer}
 select{border:1px solid #CBD5E1;border-radius:8px;padding:4px 6px;font-size:13px;background:#fff}
 input[type=range]{width:100%;accent-color:#0F766E}
 #log{font-size:12px;height:220px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;line-height:1.6;color:#334155}
 .legend span{display:inline-flex;align-items:center;margin:6px 12px 0 0;font-size:12px;color:#475569;text-transform:capitalize}
 .legend i{width:12px;height:12px;border-radius:3px;margin-right:5px;display:inline-block}
 .bad{color:#E5484D}
</style></head><body>
<header><h1>__TITLE__</h1><p>Each car is assigned a slot at the gate; its A* route is drawn as it drives in.</p></header>
<main>
 <div id="wrap"><canvas id="cv"></canvas>
  <div class="legend" id="legend"></div></div>
 <aside>
  <div class="card">
   <div class="controls"><button id="play">Pause</button>
    <label style="font-size:13px">Speed <select id="speed"><option>1</option><option selected>4</option><option>10</option><option>30</option></select> min/s</label></div>
   <input id="slider" type="range" min="0" value="0">
   <div class="stat"><span>Clock</span><b id="clock"></b></div>
   <div class="stat"><span>Occupied</span><b id="occ"></b></div>
   <div class="stat"><span>Parked so far</span><b id="parked"></b></div>
   <div class="stat"><span>Rejected</span><b id="rej"></b></div>
   <div class="stat"><span>Rule violations</span><b id="viol"></b></div>
  </div>
  <div class="card"><b style="font-size:13px">Day totals</b><div id="totals"></div></div>
  <div class="card"><b style="font-size:13px">Event log</b><div id="log"></div></div>
 </aside>
</main>
<script>
const D = __DATA__;
if (window.self !== window.top) document.body.classList.add('embed');   // inside the dashboard
const L = D.lot, CS = 22, GAP = 2;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
cv.width = (L.floors * (L.width + GAP) - GAP) * CS; cv.height = (L.height + 1) * CS;
const cell = (f, r, c) => L.grids[f * L.height + r][c];
const slotAt = {}; L.slots.forEach(s => slotAt[s.pos.join(',')] = s);
const byMinute = {}; D.trace.forEach(e => (byMinute[e.t] = byMinute[e.t] || []).push(e));
const fmt = m => { const h = D.startHour + Math.floor(m / 60), mm = Math.floor(m % 60); return String(h).padStart(2,'0') + ':' + String(mm).padStart(2,'0'); };
const NAME = k => ({ev: 'EV', suv: 'SUV'}[k] || k);
document.getElementById('legend').innerHTML = Object.entries(D.colors.slot).map(([k,v]) => `<span><i style="background:${v}"></i>${NAME(k)}</span>`).join('')
  + Object.entries(D.colors.vehicle).map(([k,v]) => `<span><i style="background:${v};border-radius:50%"></i>${NAME(k)}</span>`).join('');
const M = D.metrics;
document.getElementById('totals').innerHTML = [
  ['Allocator', M.allocator], ['Arrivals', M.arrivals], ['Avg drive (cells)', M.avg_drive.toFixed(1)],
  ['Avg walk (cells)', M.avg_walk.toFixed(1)], ['Rejected', M.rejected_pct.toFixed(1) + '%'],
  ['Utilisation', M.utilisation_pct.toFixed(1) + '%'], ['Violations', M.violations],
  ['Decision time', M.decision_ms.toFixed(2) + ' ms']].map(([a,b]) => `<div class="stat"><span>${a}</span><b>${b}</b></div>`).join('');

let state, minute = 0, playing = true;
function reset() { state = {occ: {}, routes: [], parked: 0, rej: 0, viol: 0, log: []}; minute = 0; }
function step(m) {
  (byMinute[m] || []).forEach(e => {
    if (e.ev === 'park') { state.occ[e.slot] = e.vtype; state.parked++; state.viol += e.violations.length;
      state.routes.push({path: e.path, color: D.colors.vehicle[e.vtype], born: m});
      state.log.unshift(`${fmt(m)} ${e.v} → ${L.slots[e.slot].sid}` + (e.violations.length ? ` <span class="bad">[${e.violations}]</span>` : ''));
    } else if (e.ev === 'depart') { delete state.occ[e.slot];
    } else if (e.ev === 'reject') { state.rej++; state.log.unshift(`${fmt(m)} <span class="bad">${e.v} rejected (lot full)</span>`); }
  });
  state.routes = state.routes.filter(r => m - r.born < 3);
  state.log = state.log.slice(0, 80);
}
function seek(target) { reset(); for (let m = 0; m <= target; m++) step(m); minute = target; }
function draw(frac) {
  ctx.clearRect(0, 0, cv.width, cv.height);
  for (let f = 0; f < L.floors; f++) {
    const ox = f * (L.width + GAP) * CS;
    ctx.fillStyle = '#0F172A'; ctx.font = '600 12px -apple-system, Segoe UI, sans-serif'; ctx.fillText('Floor ' + (f + 1), ox + 2, 14);
    for (let r = 0; r < L.height; r++) for (let c = 0; c < L.width; c++) {
      const ch = cell(f, r, c), x = ox + c * CS, y = (r + 1) * CS;
      if (ch === 'S') { const s = slotAt[[f, r, c].join(',')];
        ctx.fillStyle = D.colors.cell['.']; ctx.fillRect(x, y, CS, CS);
        ctx.fillStyle = D.colors.slot[s.type]; ctx.beginPath(); ctx.roundRect(x + 1.5, y + 1.5, CS - 3, CS - 3, 3); ctx.fill();
        if (state.occ[s.idx]) { ctx.fillStyle = D.colors.vehicle[state.occ[s.idx]];
          ctx.beginPath(); ctx.roundRect(x + 5, y + 4, CS - 10, CS - 8, 3); ctx.fill(); }
      } else { ctx.fillStyle = D.colors.cell[ch]; ctx.fillRect(x, y, CS, CS);
        if ('GRLE'.includes(ch)) { ctx.fillStyle = '#fff'; ctx.font = 'bold 11px system-ui'; ctx.fillText(ch, x + 7, y + 15); } }
    }
  }
  state.routes.forEach(rt => {
    const age = (minute - rt.born) + frac, n = rt.path.length, upto = Math.min(n, Math.ceil(n * Math.min(1, age / 1.2)));
    ctx.strokeStyle = rt.color; ctx.lineWidth = 3; ctx.globalAlpha = Math.max(0.15, 1 - age / 3);
    ctx.beginPath(); let prevF = null;
    for (let i = 0; i < upto; i++) { const [f, r, c] = rt.path[i], x = f * (L.width + GAP) * CS + c * CS + CS / 2, y = (r + 1) * CS + CS / 2;
      if (f !== prevF) ctx.moveTo(x, y); else ctx.lineTo(x, y); prevF = f; }
    ctx.stroke(); ctx.globalAlpha = 1;
  });
  const occ = Object.keys(state.occ).length;
  document.getElementById('clock').textContent = fmt(minute);
  document.getElementById('occ').textContent = `${occ} / ${L.slots.length} (${(100 * occ / L.slots.length).toFixed(0)}%)`;
  document.getElementById('parked').textContent = state.parked;
  document.getElementById('rej').textContent = state.rej;
  document.getElementById('viol').textContent = state.viol;
  document.getElementById('log').innerHTML = state.log.join('<br>');
  document.getElementById('slider').value = minute;
}
const slider = document.getElementById('slider'); slider.max = D.minutes - 1;
slider.oninput = () => { seek(+slider.value); draw(0); };
document.getElementById('play').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
reset(); step(0);
let acc = 0, last = performance.now();
function loop(now) {
  const dt = (now - last) / 1000; last = now;
  if (playing && minute < D.minutes - 1) { acc += dt * +document.getElementById('speed').value;
    while (acc >= 1 && minute < D.minutes - 1) { acc -= 1; minute++; step(minute); } }
  draw(playing ? acc : 0); requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script></body></html>
"""


# ---------------------------------------------------------------------------
# One car, step by step
# ---------------------------------------------------------------------------
def park_car_html(lot, story, title="A car is trying to park") -> str:
    """Self-contained HTML animation of ``single_car.plan_single_car``:
    the car arrives, the rules cross out slots, the legal slots are scored,
    A* plans the route, the car drives in and the driver walks away."""
    data = {
        "lot": lot_to_json(lot), "story": story,
        "colors": {"slot": SLOT_COLORS, "cell": CELL_COLORS, "vehicle": VEHICLE_COLORS},
    }
    return _PARK_TEMPLATE.replace("__TITLE__", title).replace("__DATA__", json.dumps(data))


_PARK_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 *{box-sizing:border-box}
 body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,"Helvetica Neue",Arial,sans-serif;margin:0;background:transparent;color:#0F172A;-webkit-font-smoothing:antialiased}
 main{display:flex;gap:12px;padding:2px 2px 10px;flex-wrap:wrap;align-items:flex-start}
 .card,#stage{background:#fff;border:1px solid #E2E8F0;border-radius:12px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
 #stage{flex:1 1 100%;padding:14px 16px 12px}
 #cv{width:100%;height:auto;display:block}
 #caption{font-size:16px;font-weight:600;min-height:50px;padding:12px 2px 4px;line-height:1.4;letter-spacing:-.005em}
 #caption .tag{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;
   color:#0F766E;background:#E6F4F1;border-radius:999px;padding:2px 9px;margin-right:8px;vertical-align:2px}
 #caption small{display:block;font-weight:400;font-size:13px;color:#64748B;margin-top:3px}
 aside{flex:1 1 100%;display:flex;gap:12px;flex-wrap:wrap;align-items:stretch}
 aside .card{flex:1 1 170px;padding:12px 14px}
 aside .card.wide{flex:2 1 300px}
 .controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:13px;color:#475569}
 button{border:1px solid #0F766E;background:#0F766E;color:#fff;padding:7px 14px;border-radius:8px;font-size:13px;font-weight:600;cursor:pointer}
 button.ghost{background:#fff;color:#0F766E;border-color:#CBD5E1}
 select{border:1px solid #CBD5E1;border-radius:8px;padding:5px 6px;font-size:13px;background:#fff;color:#0F172A}
 ol{margin:0;padding-left:0;list-style:none}
 ol li{display:flex;gap:9px;align-items:center;padding:6px 6px;border-radius:8px;font-size:13px;color:#94A3B8;cursor:pointer}
 ol li b{display:inline-flex;width:20px;height:20px;border-radius:50%;background:#F1F5F9;color:#64748B;
        align-items:center;justify-content:center;font-size:11px;flex:none}
 ol li.done{color:#0F172A} ol li.done b{background:#0F766E;color:#fff}
 ol li.now{background:#E6F4F1;color:#0F172A;font-weight:600} ol li.now b{background:#F59E0B;color:#fff}
 table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
 th{font-weight:600;color:#64748B;font-size:11px;text-transform:uppercase;letter-spacing:.04em}
 th,td{text-align:right;padding:5px 5px;border-bottom:1px solid #F1F5F9} th:first-child,td:first-child{text-align:left}
 tr.best td{background:#FEF3C7;font-weight:700}
 .legend{display:flex;flex-wrap:wrap;gap:4px 14px;padding-top:2px}
 .legend span{display:inline-flex;align-items:center;font-size:12px;color:#475569}
 .legend i{width:12px;height:12px;border-radius:3px;margin-right:6px;display:inline-block}
 .h{font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#64748B;margin-bottom:8px}
 .muted{color:#64748B;font-size:12px}
</style></head><body>
<main>
 <div id="stage">
  <canvas id="cv"></canvas>
  <div id="caption"></div>
  <div class="legend">
   <span><i style="background:#64748B"></i>Already taken</span>
   <span><i style="background:#fff;border:2px solid #E5484D"></i>Not allowed</span>
   <span><i style="background:#fff;border:2px solid #16A34A"></i>Legal choice</span>
   <span><i style="background:#F59E0B"></i>Chosen slot</span>
   <span><i style="background:#0F766E;height:3px"></i>A* route</span>
   <span><i style="background:#2563EB;border-radius:50%"></i>Driver walking</span>
  </div>
 </div>
 <aside>
  <div class="card">
   <div class="controls"><button id="replay">↻ Replay</button><button id="pause" class="ghost">Pause</button>
    <label>Speed <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label></div>
  </div>
  <div class="card"><div class="h">What the smart gate does</div><ol id="steps"></ol></div>
  <div class="card wide"><div class="h">Cheapest legal slots</div><div id="cands" class="muted"></div></div>
 </aside>
</main>
<script>
const D = __DATA__, L = D.lot, S = D.story, V = S.vehicle;
const CS = 30, GAP = 2, PAD = CS, TOP = CS;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const DPR = Math.max(1, window.devicePixelRatio || 1);
const CW = PAD * 2 + (L.floors * (L.width + GAP) - GAP) * CS, CH = TOP + L.height * CS + 6;
cv.width = CW * DPR; cv.height = CH * DPR; ctx.scale(DPR, DPR);
const cell = (f, r, c) => L.grids[f * L.height + r][c];
const X = (f, c) => PAD + (f * (L.width + GAP) + c) * CS + CS / 2;
const Y = r => TOP + r * CS + CS / 2;
const slotAt = {}; L.slots.forEach(s => slotAt[s.pos.join(',')] = s);
const occupied = new Set(S.occupied), legal = new Map(S.candidates.map(c => [c.idx, c]));
const illegal = new Map(Object.entries(S.illegal).map(([k, v]) => [+k, v]));
const NAME = {car: 'car', ev: 'electric car', suv: 'SUV', motorbike: 'motorbike'};
const REASON = {size: 'too small', ev_only: 'EV-only bay', disabled_only: 'disabled bay',
                reserved_only: 'booked by someone else', booked_elsewhere: 'not the booked slot'};
const chosen = S.chosen === null ? null : L.slots[S.chosen];
const best = S.candidates[0];
const fmt = x => (Math.round(x * 10) / 10).toString();
const nIllegal = illegal.size, nLegal = legal.size, nTaken = occupied.size;
const reasonCounts = {}; illegal.forEach(v => v.forEach(r => reasonCounts[r] = (reasonCounts[r] || 0) + 1));
const reasonText = Object.entries(reasonCounts).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${n} ${REASON[k]}`).join(', ');

// ------------------------------------------------------------ timeline
const route = S.route, walk = S.walk;
const segT = (a, b) => a[0] !== b[0] ? 3 : 1;          // a ramp or lift between floors takes longer
const prefix = p => { const out = [0]; for (let i = 1; i < p.length; i++) out.push(out[i - 1] + segT(p[i - 1], p[i])); return out; };
const routeT = prefix(route), walkT = prefix(walk);
const driveDur = route.length ? Math.max(2.2, 0.28 * routeT[routeT.length - 1]) : 0;
const walkDur = walk.length ? Math.max(1.5, 0.2 * walkT[walkT.length - 1]) : 0;
const who = `${V.permit ? 'permit-holding ' : ''}${NAME[V.vtype]}`;
const dest = V.destination === 'lift' ? 'the lift' : 'the exit';
const PH = [
  {key: 'arrive', dur: 2.4, label: 'A car arrives at the gate',
   cap: () => [`${/^([aeiou]|SUV)/.test(who) ? 'An' : 'A'} ${who} arrives at gate ${V.gate}.`,
               `Its driver is heading to ${dest}` + (V.booking ? `, and has booked slot ${V.booking}.` : '.')]},
  {key: 'rules', dur: 3.2, label: 'Check the rules (CSP)',
   cap: () => [`Checking the rules: ${nTaken} slots are taken, ${nIllegal} are not allowed, ${nLegal} are legal.`,
               nIllegal ? `Crossed out: ${reasonText}.` : 'Every free slot is allowed for this vehicle.']},
];
if (chosen) PH.push(
  {key: 'score', dur: 3.6, label: 'Score every legal slot',
   cap: () => [`Scoring the ${nLegal} legal slot${nLegal > 1 ? 's' : ''}: cost = drive + walk + lane traffic + slot waste.`,
               `Lowest cost wins: ${best.sid} (${fmt(best.cost)}).`]},
  {key: 'plan', dur: 2.2, label: 'Plan the route (A*)',
   cap: () => [`A* plans the shortest route to ${chosen.sid}: ${fmt(S.route_cost)} cells of driving.`,
               `It only needed to explore ${S.expanded} cells to be sure it is the shortest.`]},
  {key: 'drive', dur: driveDur, label: 'Drive to the slot',
   cap: () => [`Driving to ${chosen.sid}${chosen.pos[0] > 0 ? ` on floor ${chosen.pos[0] + 1}, up the ramp` : ''}…`, '']},
  {key: 'walk', dur: walkDur + 2.5, label: 'Park and walk away',
   cap: () => [`Parked in ${chosen.sid}. The driver walks ${best.walk} cells to ${dest}.`,
               'Every legal slot was compared, so this is the best one for these weights.']});
else PH.push({key: 'reject', dur: 3, label: 'No legal slot', cap: () => ['No free slot is legal for this vehicle, so the gate turns it away.',
               'Try a lower occupancy, or a different vehicle.']});
let acc = 0; PH.forEach(p => { p.t0 = acc; acc += p.dur; }); const TOTAL = acc;
const phaseAt = t => PH.find(p => t < p.t0 + p.dur) || PH[PH.length - 1];
const local = (t, key) => { const p = PH.find(q => q.key === key); return p ? Math.max(0, Math.min(1, (t - p.t0) / p.dur)) : 0; };
const reached = (t, key) => { const p = PH.find(q => q.key === key); return p && t >= p.t0; };
const ease = x => x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;

// ------------------------------------------------------------ side panel
document.getElementById('steps').innerHTML = PH.map((p, i) => `<li data-i="${i}"><b>${i + 1}</b><span>${p.label}</span></li>`).join('');
document.querySelectorAll('#steps li').forEach(li => li.onclick = () => { T = PH[+li.dataset.i].t0 + 0.001; playing = true; });
document.getElementById('cands').innerHTML = S.candidates.length ?
  `<table><tr><th>slot</th><th>drive</th><th>walk</th><th>lane</th><th>waste</th><th>cost</th></tr>` +
  S.candidates.slice(0, 6).map((c, i) => `<tr class="${i ? '' : 'best'}"><td>${c.sid} <span class="muted">${c.type}</span></td>` +
    `<td>${fmt(c.drive)}</td><td>${fmt(c.walk)}</td><td>${fmt(c.lane)}</td><td>${fmt(c.type_penalty)}</td><td>${fmt(c.cost)}</td></tr>`).join('') +
  `</table><div style="margin-top:6px">Weights w1–w4: ${S.weights.map(fmt).join(' · ')}. Cost = w1·drive + w2·walk + w3·lane + w4·waste.</div>`
  : 'No legal slot.';

// ------------------------------------------------------------ drawing
function rr(x, y, w, h, r) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); }
function drawCar(x, y, ang, color, alpha = 1, scale = 1) {
  const len = (V.vtype === 'motorbike' ? 0.5 : V.vtype === 'suv' ? 0.86 : 0.74) * CS * scale;
  const wid = (V.vtype === 'motorbike' ? 0.26 : V.vtype === 'suv' ? 0.56 : 0.5) * CS * scale;
  ctx.save(); ctx.globalAlpha = alpha; ctx.translate(x, y); ctx.rotate(ang);
  ctx.shadowColor = 'rgba(0,0,0,.35)'; ctx.shadowBlur = 5;
  ctx.fillStyle = color; rr(-len / 2, -wid / 2, len, wid, wid * 0.3); ctx.fill(); ctx.shadowBlur = 0;
  ctx.fillStyle = 'rgba(255,255,255,.85)'; rr(len * 0.08, -wid / 2 + 2.5, len * 0.2, wid - 5, 2); ctx.fill();   // windscreen
  ctx.fillStyle = '#fff3bf'; ctx.fillRect(len / 2 - 2, -wid / 2 + 2, 2, 3); ctx.fillRect(len / 2 - 2, wid / 2 - 5, 2, 3);  // lights
  ctx.restore();
}
function pointOn(path, times, d) {          // position and heading at distance d along path
  if (d <= 0) { const a = path[0], b = path[1] || a; return {x: X(a[0], a[2]), y: Y(a[1]), ang: Math.atan2(b[1] - a[1], b[2] - a[2]), alpha: 1}; }
  let i = 1; while (i < path.length - 1 && times[i] < d) i++;
  const a = path[i - 1], b = path[i], u = Math.max(0, Math.min(1, (d - times[i - 1]) / (times[i] - times[i - 1])));
  if (a[0] !== b[0]) {                        // changing floor: fade out on one ramp, in on the other
    const p = u < 0.5 ? a : b;
    return {x: X(p[0], p[2]), y: Y(p[1]), ang: -Math.PI / 2, alpha: Math.abs(1 - 2 * u), floorHop: true};
  }
  return {x: X(a[0], a[2]) + (X(b[0], b[2]) - X(a[0], a[2])) * u, y: Y(a[1]) + (Y(b[1]) - Y(a[1])) * u,
          ang: Math.atan2(b[1] - a[1], b[2] - a[2]), alpha: 1};
}
function strokePath(path, times, d, color, width, dash) {
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath(); let prevF = null;
  for (let i = 0; i < path.length; i++) {
    if (times[i] > d) {
      if (i > 0 && path[i - 1][0] === path[i][0]) { const q = pointOn(path, times, d); ctx.lineTo(q.x, q.y); }
      break;
    }
    const [f, r, c] = path[i], x = X(f, c), y = Y(r);
    if (f !== prevF) ctx.moveTo(x, y); else ctx.lineTo(x, y); prevF = f;
  }
  ctx.stroke(); ctx.restore();
}

function draw(t) {
  ctx.clearRect(0, 0, CW, CH);
  const ph = phaseAt(t);
  const kRules = local(t, 'rules'), kScore = local(t, 'score');
  for (let f = 0; f < L.floors; f++) {
    ctx.fillStyle = '#0F172A'; ctx.font = '600 13px -apple-system, Segoe UI, sans-serif'; ctx.textAlign = 'left';
    ctx.fillText('Floor ' + (f + 1), X(f, 0) - CS / 2, TOP - 9);
    for (let r = 0; r < L.height; r++) for (let c = 0; c < L.width; c++) {
      const ch = cell(f, r, c), x = X(f, c) - CS / 2, y = Y(r) - CS / 2;
      if (ch !== 'S') {
        ctx.fillStyle = D.colors.cell[ch]; ctx.fillRect(x, y, CS, CS);
        if ('GRLE'.includes(ch)) { ctx.fillStyle = '#fff'; ctx.font = '700 12px -apple-system, Segoe UI, sans-serif'; ctx.textAlign = 'center'; ctx.fillText(ch, x + CS / 2, y + CS / 2 + 4); }
        continue;
      }
      const s = slotAt[[f, r, c].join(',')];
      ctx.fillStyle = D.colors.cell['.']; ctx.fillRect(x, y, CS, CS);
      ctx.fillStyle = D.colors.slot[s.type]; rr(x + 2, y + 2, CS - 4, CS - 4, 4); ctx.fill();
      if (occupied.has(s.idx)) {             // a parked car
        ctx.fillStyle = '#64748B'; rr(x + 7, y + 4, CS - 14, CS - 8, 4); ctx.fill();
        ctx.fillStyle = 'rgba(255,255,255,.5)'; ctx.fillRect(x + 10, y + 7, CS - 20, 4);
      } else if (illegal.has(s.idx) && kRules > 0) {
        const a = Math.min(1, kRules * 2.2);
        ctx.fillStyle = `rgba(255,255,255,${0.62 * a})`; ctx.fillRect(x + 1, y + 1, CS - 2, CS - 2);
        ctx.strokeStyle = `rgba(229,72,77,${a})`; ctx.lineWidth = 2.2; ctx.beginPath();
        ctx.moveTo(x + 8, y + 8); ctx.lineTo(x + CS - 8, y + CS - 8); ctx.moveTo(x + CS - 8, y + 8); ctx.lineTo(x + 8, y + CS - 8); ctx.stroke();
      } else if (legal.has(s.idx) && kRules > 0) {
        const a = Math.min(1, kRules * 2.2);
        ctx.strokeStyle = `rgba(22,163,74,${a})`; ctx.lineWidth = 2.5; ctx.strokeRect(x + 2.5, y + 2.5, CS - 5, CS - 5);
        const rank = S.candidates.findIndex(q => q.idx === s.idx);
        if (reached(t, 'score') && kScore * nLegal * 1.6 > rank) {
          ctx.fillStyle = 'rgba(255,255,255,.9)'; rr(x + 3, y + CS / 2 - 8, CS - 6, 16, 3); ctx.fill();
          ctx.fillStyle = '#0F172A'; ctx.font = '700 11px -apple-system, Segoe UI, sans-serif'; ctx.textAlign = 'center';
          ctx.fillText(fmt(legal.get(s.idx).cost), x + CS / 2, y + CS / 2 + 4);
        }
      }
    }
  }
  // the chosen slot
  if (chosen && (reached(t, 'score') && kScore > 0.62 || reached(t, 'plan'))) {
    const x = X(chosen.pos[0], chosen.pos[2]), y = Y(chosen.pos[1]);
    const pulse = 1 + 0.12 * Math.sin(t * 6);
    ctx.save(); ctx.strokeStyle = '#F59E0B'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(x, y, CS * 0.72 * pulse, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = 'rgba(245,158,11,.4)'; ctx.fillRect(x - CS / 2 + 1, y - CS / 2 + 1, CS - 2, CS - 2); ctx.restore();
  }
  // the A* route
  if (route.length && reached(t, 'plan')) {
    const total = routeT[routeT.length - 1];
    const drawn = total * ease(local(t, 'plan'));
    strokePath(route, routeT, drawn, 'rgba(15,118,110,.92)', 4, [8, 5]);
  }
  // the car
  const color = D.colors.vehicle[V.vtype];
  if (ph.key === 'arrive' || ph.key === 'rules' || ph.key === 'score' || ph.key === 'plan' || ph.key === 'reject') {
    const gate = {f: V.gate_pos[0], r: V.gate_pos[1], c: V.gate_pos[2]};
    const dir = gate.c === 0 ? 1 : -1;
    const k = ease(local(t, 'arrive'));
    let x = X(gate.f, gate.c) - dir * CS * 1.4 * (1 - k), y = Y(gate.r), alpha = 1;
    if (ph.key === 'reject') { const kr = local(t, 'reject'); x -= dir * CS * 1.4 * ease(kr); alpha = 1 - kr; }
    drawCar(x, y, dir > 0 ? 0 : Math.PI, color, alpha, 1.05);
  } else if (ph.key === 'drive') {
    const q = pointOn(route, routeT, routeT[routeT.length - 1] * ease(local(t, 'drive')));
    drawCar(q.x, q.y, q.ang, color, q.alpha, 1.05);
  } else if (ph.key === 'walk') {
    const end = route[route.length - 1], prev = route[route.length - 2] || end;
    drawCar(X(end[0], end[2]), Y(end[1]), Math.atan2(end[1] - prev[1], end[2] - prev[2]), color, 1, 1.05);
    const d = walkT[walkT.length - 1] * Math.min(1, (t - PH.find(p => p.key === 'walk').t0) / walkDur);
    strokePath(walk, walkT, d, 'rgba(37,99,235,.9)', 2.5, [2, 5]);
    const w = pointOn(walk, walkT, d);
    ctx.save(); ctx.globalAlpha = w.alpha; ctx.fillStyle = '#2563EB'; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(w.x, w.y, 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); ctx.restore();
  }
  // captions and step list
  const [a, b] = ph.cap();
  document.getElementById('caption').innerHTML = `<span class="tag">Step ${PH.indexOf(ph) + 1} of ${PH.length}</span>${a}<small>${b}</small>`;
  document.querySelectorAll('#steps li').forEach((li, i) => {
    li.className = PH[i] === ph && t < TOTAL ? 'now' : (t >= PH[i].t0 + PH[i].dur || (PH[i] === ph && t >= TOTAL) || PH.indexOf(ph) > i) ? 'done' : '';
  });
}
let T = 0, playing = true, last = performance.now();
document.getElementById('replay').onclick = () => { T = 0; playing = true; document.getElementById('pause').textContent = 'Pause'; };
document.getElementById('pause').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
function loop(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (playing) T = Math.min(TOTAL, T + dt * +document.getElementById('speed').value);
  draw(T); requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script></body></html>
"""
