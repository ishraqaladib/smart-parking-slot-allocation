"""Visual display of the lot.

* ``plot_lot``          - static Matplotlib figure: slot types, occupancy, A* routes
* ``export_replay_html`` - self-contained animated HTML replay of a simulated
                           day (cars arriving, being assigned, following A* routes)
"""
from __future__ import annotations

import json

from .lot import EXIT, GATE, LANE, LIFT, RAMP, SLOT, WALL

SLOT_COLORS = {
    "regular": "#9aa5b1", "compact": "#c3a6e0", "large": "#f2b36b",
    "ev": "#5cc98a", "disabled": "#5aa9e6", "reserved": "#e6c84f",
}
CELL_COLORS = {WALL: "#2b2f36", LANE: "#e9ecef", GATE: "#ff6b6b", RAMP: "#ffa94d",
               LIFT: "#4dabf7", EXIT: "#ff8787"}
VEHICLE_COLORS = {"car": "#1c7ed6", "ev": "#2b8a3e", "suv": "#e8590c", "motorbike": "#862e9c"}


def plot_lot(lot, occupied=(), routes=(), ax=None, title=None):
    """Draw every floor side by side. ``routes``: iterable of (path, color)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    occupied = set(occupied)
    gap = 2
    W = lot.width
    if ax is None:
        _, ax = plt.subplots(figsize=(4 + 3.2 * lot.floors * W / 10, 1.2 + lot.height * 0.42))
    for f in range(lot.floors):
        ox = f * (W + gap)
        for r in range(lot.height):
            for c in range(W):
                ch = lot.grids[f][r][c]
                if ch == SLOT:
                    s = lot.slot_at((f, r, c))
                    col = SLOT_COLORS[s.stype]
                    ax.add_patch(Rectangle((ox + c, -r), 1, 1, fc=col, ec="white", lw=0.8))
                    if s.idx in occupied:
                        ax.add_patch(Rectangle((ox + c + 0.2, -r + 0.2), 0.6, 0.6, fc="#212529", ec="none"))
                else:
                    ax.add_patch(Rectangle((ox + c, -r), 1, 1, fc=CELL_COLORS[ch], ec="none"))
                    if ch in (GATE, RAMP, LIFT, EXIT):
                        ax.text(ox + c + 0.5, -r + 0.5, ch, ha="center", va="center",
                                fontsize=7, color="white", weight="bold")
        ax.text(ox + W / 2, 1.3, f"Floor {f + 1}", ha="center", fontsize=10, weight="bold")
    for path, color in routes:
        seg = []
        for p in path + [None]:
            if p is None or (seg and p[0] != seg[-1][0]):
                if len(seg) > 1:
                    ox = seg[0][0] * (W + gap)
                    ax.plot([ox + q[2] + 0.5 for q in seg], [-q[1] + 0.5 for q in seg],
                            color=color, lw=2.2, alpha=0.9)
                seg = []
            if p is not None:
                seg.append(p)
        end = path[-1]
        ax.plot(end[0] * (W + gap) + end[2] + 0.5, -end[1] + 0.5, "o", color=color, ms=7, mec="white")
    handles = [Rectangle((0, 0), 1, 1, fc=c) for c in SLOT_COLORS.values()]
    ax.legend(handles, list(SLOT_COLORS), loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=6, fontsize=8, frameon=False)
    ax.set_xlim(-0.5, lot.floors * (W + gap) - gap + 0.5)
    ax.set_ylim(-lot.height + 0.5, 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)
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
 body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#1f2328}
 header{padding:14px 20px;background:#1f2328;color:#fff}
 header h1{font-size:18px;margin:0}
 header p{margin:4px 0 0;font-size:13px;color:#c9d1d9}
 main{display:flex;gap:16px;padding:16px;flex-wrap:wrap}
 #wrap{background:#fff;border-radius:10px;padding:10px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
 aside{min-width:260px;flex:1;max-width:360px}
 .card{background:#fff;border-radius:10px;padding:12px 14px;margin-bottom:12px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
 .stat{display:flex;justify-content:space-between;font-size:14px;padding:3px 0}
 .stat b{font-variant-numeric:tabular-nums}
 .controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
 button{border:0;background:#1c7ed6;color:#fff;padding:7px 14px;border-radius:6px;font-size:14px;cursor:pointer}
 input[type=range]{width:100%}
 #log{font-size:12px;height:220px;overflow:auto;font-family:ui-monospace,monospace;line-height:1.5}
 .legend span{display:inline-flex;align-items:center;margin:2px 8px 2px 0;font-size:12px}
 .legend i{width:12px;height:12px;border-radius:2px;margin-right:4px;display:inline-block}
 .bad{color:#c92a2a}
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
const L = D.lot, CS = 22, GAP = 2;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
cv.width = (L.floors * (L.width + GAP) - GAP) * CS; cv.height = (L.height + 1) * CS;
const cell = (f, r, c) => L.grids[f * L.height + r][c];
const slotAt = {}; L.slots.forEach(s => slotAt[s.pos.join(',')] = s);
const byMinute = {}; D.trace.forEach(e => (byMinute[e.t] = byMinute[e.t] || []).push(e));
const fmt = m => { const h = D.startHour + Math.floor(m / 60), mm = Math.floor(m % 60); return String(h).padStart(2,'0') + ':' + String(mm).padStart(2,'0'); };
document.getElementById('legend').innerHTML = Object.entries(D.colors.slot).map(([k,v]) => `<span><i style="background:${v}"></i>${k}</span>`).join('')
  + Object.entries(D.colors.vehicle).map(([k,v]) => `<span><i style="background:${v};border-radius:50%"></i>${k}</span>`).join('');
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
    ctx.fillStyle = '#1f2328'; ctx.font = 'bold 12px system-ui'; ctx.fillText('Floor ' + (f + 1), ox + 4, 14);
    for (let r = 0; r < L.height; r++) for (let c = 0; c < L.width; c++) {
      const ch = cell(f, r, c), x = ox + c * CS, y = (r + 1) * CS;
      if (ch === 'S') { const s = slotAt[[f, r, c].join(',')];
        ctx.fillStyle = D.colors.slot[s.type]; ctx.fillRect(x + 1, y + 1, CS - 2, CS - 2);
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
