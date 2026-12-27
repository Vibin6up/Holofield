# Copyright 2026 Vibin6up
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Holofield Neural & Dialogue Observatory: --tui, --web, --snapshot PNG & 0o600 JSONL.

Launch modes:
  Terminal TUI:     python3 -m holofield.observatory --tui --steps 60 --delay 0.25
  Browser Web UI:   python3 -m holofield.observatory --web --port 8765
  PNG Snapshot:     python3 -m holofield.observatory --snapshot out.png --steps 48
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

from holofield.marmoset_world import DualMarmosetWorld


class TelemetryBus:
    """Thread-safe ring buffer + optional 0o600 JSONL writer."""

    def __init__(self, jsonl_path: str | Path | None = None, max_history: int = 200) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.max_history = max_history
        self._lock = threading.Lock()
        self._latest: Dict[str, object] = {}
        self._ring: List[Dict[str, object]] = []
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.jsonl_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.close(fd)
            os.chmod(str(self.jsonl_path), 0o600)

    def publish(self, frame: Dict[str, object]) -> None:
        with self._lock:
            self._latest = frame
            self._ring.append(frame)
            if len(self._ring) > self.max_history:
                self._ring = self._ring[-self.max_history :]
        if self.jsonl_path is not None:
            line = (json.dumps(frame) + "\n").encode("utf-8")
            fd = os.open(str(self.jsonl_path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)

    def latest(self) -> Dict[str, object]:
        with self._lock:
            return dict(self._latest)


def _render_rich_dashboard(frame: Dict[str, object]):
    """Build a crisp multi-pane Rich dashboard layout."""
    from rich.layout import Layout
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=11),
    )
    layout["body"].split_row(
        Layout(name="brain_a"),
        Layout(name="room", ratio=1),
        Layout(name="brain_b"),
    )

    ba = frame["brain_a"]  # type: ignore[assignment]
    bb = frame["brain_b"]  # type: ignore[assignment]
    hdr = Text(
        f" HOLOFIELD OBSERVATORY  |  Step {frame['step']}  |  Stage {frame['stage']}  |  "
        f"Event: {frame['event']}  |  Overlaps: {frame['overlap_count']}  |  "
        f"A: {ba['sleep_mode']} (A={ba['drives']['adenosine']:.2f})  B: {bb['sleep_mode']} (A={bb['drives']['adenosine']:.2f})",
        style="bold cyan",
    )
    layout["header"].update(Panel(hdr, border_style="cyan"))

    def _brain_table(b: Dict[str, object], color: str) -> Panel:
        tbl = Table(expand=True, show_edge=False, pad_edge=False)
        tbl.add_column("Ganglion", ratio=3)
        tbl.add_column("M", width=3)
        tbl.add_column("Fire", width=8)
        tbl.add_column("Myelin", width=6)
        tbl.add_column("CP", width=4)
        tbl.add_column("N", width=5)
        for g in b["ganglia"]:  # type: ignore[index]
            fire = float(g["firing"])
            bar = "█" * int(round(fire * 6)) + "░" * (6 - int(round(fire * 6)))
            cp = "PNN" if g["cp_state"] == "PNN_LOCKED" else ("OPN" if g["cp_state"] == "OPEN" else "PRE")
            name_s = ("★" if g["trn_winner"] else " ") + g["name"][:18]
            tbl.add_row(
                name_s,
                g["manifold"],
                f"[{color}]{bar}[/]",
                f"{g['myelin']:.2f}",
                cp,
                f"{g['mature']}/{g['immature']}",
            )
        sub = f"H={b['drives']['hunger']:.2f} T={b['drives']['thirst']:.2f} A={b['drives']['adenosine']:.2f} DA={b['da_rpe']:+.2f}"
        return Panel(tbl, title=f"{b['name']} (~{b['active_bytes'] // 1024} KiB)", subtitle=sub, border_style=color)

    layout["brain_a"].update(_brain_table(ba, "bright_green"))
    layout["brain_b"].update(_brain_table(bb, "bright_magenta"))

    # ASCII 2D Room
    room = frame["room"]  # type: ignore[assignment]
    w, h = int(room["width"]), int(room["height"])
    grid = [[" . " for _ in range(w)] for _ in range(h)]
    icon = {"food": " F ", "drink": " W ", "key": " K ", "door": " D ", "danger": " ! "}
    for obj in room["objects"]:  # type: ignore[index]
        ox, oy = int(obj["pos"][0]), int(obj["pos"][1])
        if 0 <= ox < w and 0 <= oy < h:
            grid[oy][ox] = " d " if (obj["kind"] == "door" and not obj["locked"]) else icon.get(obj["kind"], " o ")
    ax, ay = int(round(ba["position"][0])), int(round(ba["position"][1]))
    bx, by = int(round(bb["position"][0])), int(round(bb["position"][1]))
    ax, ay = max(0, min(w - 1, ax)), max(0, min(h - 1, ay))
    bx, by = max(0, min(w - 1, bx)), max(0, min(h - 1, by))
    grid[ay][ax] = "[A]"
    grid[by][bx] = "[B]"
    room_txt = "\n".join("".join(r) for r in grid)
    room_txt += "\n\nLegend: [A]=Marmoset-A  [B]=Marmoset-B\nF=food W=drink K=key D=door !=danger"
    layout["room"].update(Panel(room_txt, title="2D Occluded Room", border_style="yellow"))

    # Live Micro-English Dialogue
    d_lines = []
    for row in frame["dialogue"][-8:]:  # type: ignore[index]
        spk = row["speaker"]
        clr = "bright_green" if "A" in spk else "bright_magenta"
        d_lines.append(
            f"[dim]{row['step']:03d}[/] [{clr}]{spk}[/]: [bold]{row['text']}[/]  "
            f"[dim]({row['src_tag']}, vig={row['vigilance']:.2f})[/]"
        )
    layout["footer"].update(Panel("\n".join(d_lines) or "Waiting for first utterance...", title="SharedTextChannel (Plain UTF-8 Micro-English)", border_style="white"))
    return layout


def run_tui(steps: int = 60, delay: float = 0.20, jsonl_path: str | None = None, seed: int = 20261227) -> None:
    """Run live terminal observatory using Rich."""
    from rich.live import Live

    world = DualMarmosetWorld(seed=seed)
    bus = TelemetryBus(jsonl_path=jsonl_path)
    with Live(refresh_per_second=8, screen=False) as live:
        for _ in range(steps):
            frame = world.step()
            bus.publish(frame)
            live.update(_render_rich_dashboard(frame))
            if delay > 0:
                time.sleep(delay)


_WEB_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Holofield Neural & Dialogue Observatory</title>
<style>
  :root { --bg:#090d16; --panel:#111827; --border:#1f2937; --text:#e5e7eb; --a:#34d399; --b:#e879f9; --bus:#38bdf8; --warn:#fbbf24; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; background:var(--bg); color:var(--text); }
  header { display:flex; align-items:center; justify-content:space-between; padding:10px 18px; background:#0d1322; border-bottom:1px solid var(--border); }
  h1 { margin:0; font-size:15px; letter-spacing:0.06em; color:var(--bus); }
  .controls button { margin-left:6px; padding:5px 11px; border-radius:6px; border:1px solid #334155; background:#1e293b; color:var(--text); cursor:pointer; font-family:inherit; font-size:12px; }
  .controls button:hover { background:#334155; }
  main { display:grid; grid-template-columns:1.2fr 0.9fr 1.2fr; gap:12px; padding:12px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px; }
  .card h2 { margin:0 0 8px 0; font-size:12px; text-transform:uppercase; letter-spacing:0.08em; color:#94a3b8; display:flex; justify-content:space-between; }
  canvas { width:100%; display:block; border-radius:8px; background:#070b13; }
  .bars { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:8px; font-size:11px; }
  .bar { background:#0b1220; border-radius:6px; padding:5px 7px; }
  .track { height:5px; background:#1f2937; border-radius:4px; margin-top:3px; overflow:hidden; }
  .fill { height:100%; border-radius:4px; transition:width 0.2s; }
  .bottom { display:grid; grid-template-columns:1.6fr 1fr; gap:12px; padding:0 12px 12px 12px; }
  .log { height:190px; overflow-y:auto; font-size:12px; line-height:1.55; padding:4px 6px; }
  .msg { border-bottom:1px solid #182235; padding:2px 0; }
  .tag { color:#64748b; font-size:10px; margin-left:6px; }
</style>
</head>
<body>
<header>
  <h1>HOLOFIELD OBSERVATORY · <span id="meta">Loading...</span></h1>
  <div class="controls">
    <button onclick="act('toggle')" id="btnToggle">Pause</button>
    <button onclick="act('step')">Step +1</button>
    <button onclick="act('teach')">Teach D6 (hungry/thirsty)</button>
  </div>
</header>
<main>
  <section class="card">
    <h2><span style="color:var(--a)">Marmoset-A · 12 Ganglia</span><span id="infoA"></span></h2>
    <canvas id="brainA" width="460" height="320"></canvas>
    <div class="bars" id="barsA"></div>
  </section>
  <section class="card">
    <h2><span>2D Room & Wave Bus</span><span id="waveInfo"></span></h2>
    <canvas id="room" width="340" height="220"></canvas>
    <canvas id="bus" width="340" height="96" style="margin-top:8px;"></canvas>
  </section>
  <section class="card">
    <h2><span style="color:var(--b)">Marmoset-B · 12 Ganglia</span><span id="infoB"></span></h2>
    <canvas id="brainB" width="460" height="320"></canvas>
    <div class="bars" id="barsB"></div>
  </section>
</main>
<section class="bottom">
  <div class="card"><h2>SharedTextChannel · Plain UTF-8 Micro-English</h2><div class="log" id="log"></div></div>
  <div class="card"><h2>Holon Growth, Myelin & Vigilance</h2><div class="log" id="stats"></div></div>
</section>
<script>
let paused = false;
async function act(kind) {
  await fetch('/api/control?cmd=' + kind, {method:'POST'});
  if (kind === 'toggle') { paused = !paused; document.getElementById('btnToggle').textContent = paused ? 'Resume' : 'Pause'; }
  poll();
}
function drawBrain(id, b, accent) {
  const c = document.getElementById(id), ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!b || !b.ganglia) return;
  const gs = b.ganglia;
  const core = gs.filter(g => g.role_tier !== 'periphery');
  // Draw myelinated edges between nodes and core
  gs.forEach((g, i) => {
    core.forEach(t => {
      if (t.name === g.name) return;
      ctx.beginPath();
      ctx.moveTo(g.x * W, g.y * H);
      ctx.lineTo(t.x * W, t.y * H);
      ctx.strokeStyle = accent;
      ctx.globalAlpha = 0.08 + 0.35 * g.myelin;
      ctx.lineWidth = 0.8 + 3.5 * g.myelin;
      ctx.stroke();
    });
  });
  ctx.globalAlpha = 1.0;
  gs.forEach(g => {
    const x = g.x * W, y = g.y * H, r = 10 + 11 * g.firing;
    const grd = ctx.createRadialGradient(x, y, 2, x, y, r * 1.9);
    grd.addColorStop(0, g.trn_winner ? accent : '#38bdf8');
    grd.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grd;
    ctx.beginPath(); ctx.arc(x, y, r * 1.9, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, r * 0.72, 0, Math.PI * 2);
    ctx.fillStyle = g.trn_winner ? accent : '#1e293b';
    ctx.fill();
    ctx.lineWidth = g.cp_state === 'PNN_LOCKED' ? 3 : 1.5;
    ctx.strokeStyle = g.cp_state === 'PNN_LOCKED' ? '#fbbf24' : '#cbd5e1';
    ctx.stroke();
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '10px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(g.name.replace(/_/g, ' ').slice(0, 14), x, y + r * 0.72 + 12);
    if (g.immature > 0) {
      ctx.fillStyle = '#fbbf24';
      ctx.fillText('+' + g.immature, x + r, y - r * 0.4);
    }
  });
}
function drawRoom(frame) {
  const c = document.getElementById('room'), ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const rw = frame.room.width, rh = frame.room.height;
  ctx.strokeStyle = '#1f2937';
  for (let x = 0; x <= rw; x++) { ctx.beginPath(); ctx.moveTo(x*W/rw,0); ctx.lineTo(x*W/rw,H); ctx.stroke(); }
  for (let y = 0; y <= rh; y++) { ctx.beginPath(); ctx.moveTo(0,y*H/rh); ctx.lineTo(W,y*H/rh); ctx.stroke(); }
  const col = {food:'#22c55e', drink:'#38bdf8', key:'#60a5fa', door:'#f87171', danger:'#ef4444'};
  frame.room.objects.forEach(o => {
    const x = (o.pos[0]+0.5)*W/rw, y = (o.pos[1]+0.5)*H/rh;
    ctx.fillStyle = (o.kind==='door' && !o.locked) ? '#4ade80' : (col[o.kind]||'#eab308');
    ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#e5e7eb'; ctx.font = '10px monospace'; ctx.textAlign='center';
    ctx.fillText(o.name, x, y + 18);
  });
  [[frame.brain_a, '#34d399', 'A'], [frame.brain_b, '#e879f9', 'B']].forEach(([b, clr, lbl]) => {
    const x = b.position[0]*W/rw, y = b.position[1]*H/rh;
    ctx.fillStyle = clr; ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#090d16'; ctx.font = 'bold 12px monospace'; ctx.textAlign='center'; ctx.fillText(lbl, x, y+4);
    if (b.last_speech) {
      ctx.fillStyle = '#0f172a'; ctx.strokeStyle = clr; ctx.lineWidth = 1;
      const tw = Math.min(180, ctx.measureText(b.last_speech).width + 14);
      const bx = Math.max(4, Math.min(W - tw - 4, x - tw/2)), by = Math.max(4, y - 34);
      ctx.fillRect(bx, by, tw, 18); ctx.strokeRect(bx, by, tw, 18);
      ctx.fillStyle = '#f8fafc'; ctx.font = '10px monospace'; ctx.fillText(b.last_speech, bx + tw/2, by + 12);
    }
  });
}
function drawBus(frame) {
  const c = document.getElementById('bus'), ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const t = frame.step * 0.45, R = frame.brain_a.order_r || 0.6;
  ctx.strokeStyle = frame.brain_a.phase === 'ENCODE' ? '#38bdf8' : '#a78bfa';
  ctx.lineWidth = 2; ctx.beginPath();
  for (let x = 0; x < W; x++) {
    const y = H/2 + Math.sin(x * 0.045 + t) * (16 + 20 * R) * Math.sin(x * 0.012);
    if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px monospace';
  ctx.fillText(`WaveBus M=1024 | Phase=${frame.brain_a.phase} | R_sync=${R.toFixed(2)}`, 10, 16);
}
function renderBars(id, b, accent) {
  const d = b.drives;
  document.getElementById(id).innerHTML = `
    <div class="bar">Hunger ${d.hunger.toFixed(2)}<div class="track"><div class="fill" style="width:${d.hunger*100}%;background:#f59e0b"></div></div></div>
    <div class="bar">Thirst ${d.thirst.toFixed(2)}<div class="track"><div class="fill" style="width:${d.thirst*100}%;background:#38bdf8"></div></div></div>
    <div class="bar">Adenosine ${d.adenosine.toFixed(2)}<div class="track"><div class="fill" style="width:${d.adenosine*100}%;background:${accent}"></div></div></div>`;
}
async function poll() {
  const r = await fetch('/api/state');
  const frame = await r.json();
  if (!frame || !frame.step) return;
  document.getElementById('meta').textContent = `Step ${frame.step} · ${frame.stage} · ${frame.event} · Overlaps ${frame.overlap_count}`;
  document.getElementById('infoA').textContent = `${frame.brain_a.sleep_mode} · DA ${frame.brain_a.da_rpe.toFixed(2)} · ~${Math.round(frame.brain_a.active_bytes/1024)} KiB`;
  document.getElementById('infoB').textContent = `${frame.brain_b.sleep_mode} · DA ${frame.brain_b.da_rpe.toFixed(2)} · ~${Math.round(frame.brain_b.active_bytes/1024)} KiB`;
  document.getElementById('waveInfo').textContent = frame.brain_a.phase;
  drawBrain('brainA', frame.brain_a, '#34d399');
  drawBrain('brainB', frame.brain_b, '#e879f9');
  drawRoom(frame);
  drawBus(frame);
  renderBars('barsA', frame.brain_a, '#34d399');
  renderBars('barsB', frame.brain_b, '#e879f9');
  document.getElementById('log').innerHTML = frame.dialogue.slice().reverse().map(m =>
    `<div class="msg"><span style="color:${m.speaker.includes('A')?'#34d399':'#e879f9'}">[${String(m.step).padStart(3,'0')}] ${m.speaker}:</span> <strong>${m.text}</strong><span class="tag">${m.src_tag} · vig=${m.vigilance}</span></div>`
  ).join('');
  document.getElementById('stats').innerHTML = [frame.brain_a, frame.brain_b].map(b => {
    const hs = Object.entries(b.holons).map(([k,v]) => `${k}: ${v.channels}ch/${v.spawns}sp`).join(' · ');
    return `<div class="msg"><strong>${b.name}</strong> · rel=${b.partner_reliability} · ${hs}</div>`;
  }).join('');
}
setInterval(poll, 450);
poll();
</script>
</body>
</html>
"""


def create_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    seed: int = 20261227,
    jsonl_path: str | None = None,
    auto_step: bool = True,
    step_interval: float = 0.7,
):
    """Create a zero-dependency localhost web Observatory HTTP server."""
    world = DualMarmosetWorld(seed=seed)
    bus = TelemetryBus(jsonl_path=jsonl_path)
    state_flag = {"paused": False}
    bus.publish(world.step())

    stop_event = threading.Event()

    def _loop() -> None:
        while not stop_event.is_set():
            if auto_step and not state_flag["paused"]:
                bus.publish(world.step())
            time.sleep(step_interval)

    worker = threading.Thread(target=_loop, daemon=True)
    worker.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/state"):
                data = json.dumps(bus.latest()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            data = _WEB_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            if "cmd=toggle" in self.path:
                state_flag["paused"] = not state_flag["paused"]
            elif "cmd=step" in self.path:
                bus.publish(world.step())
            elif "cmd=teach" in self.path:
                world.teach_d6()
                bus.publish(world.step())
            body = json.dumps({"ok": True, "paused": state_flag["paused"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host, port), Handler)
    server.stop_event = stop_event  # type: ignore[attr-defined]
    server.world = world  # type: ignore[attr-defined]
    server.bus = bus  # type: ignore[attr-defined]
    return server


def render_snapshot_png(
    out_path: str | Path,
    steps: int = 48,
    seed: int = 20261227,
    jsonl_path: str | None = None,
) -> Path:
    """Render a crisp 6-panel Matplotlib PNG dashboard snapshot from a dual-Marmoset run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    world = DualMarmosetWorld(seed=seed)
    bus = TelemetryBus(jsonl_path=jsonl_path)
    da_hist_a, da_hist_b, ad_hist_a, ad_hist_b = [], [], [], []
    myelin_hist_a, step_hist = [], []
    for _ in range(steps):
        frame = world.step()
        bus.publish(frame)
        step_hist.append(int(frame["step"]))
        ba = frame["brain_a"]
        bb = frame["brain_b"]
        da_hist_a.append(float(ba["da_rpe"]))  # type: ignore[index]
        da_hist_b.append(float(bb["da_rpe"]))  # type: ignore[index]
        ad_hist_a.append(float(ba["drives"]["adenosine"]))  # type: ignore[index]
        ad_hist_b.append(float(bb["drives"]["adenosine"]))  # type: ignore[index]
        gs = ba["ganglia"]  # type: ignore[index]
        myelin_hist_a.append(sum(float(g["myelin"]) for g in gs) / len(gs))

    frame = bus.latest()
    fig = plt.figure(figsize=(15.5, 9.2), facecolor="#0b1020")
    fig.suptitle(
        f"Holofield Neural & Dialogue Observatory  |  Step {frame['step']} · Stage {frame['stage']} · "
        f"Event: {frame['event']} · Overlaps: {frame['overlap_count']}",
        color="#38bdf8",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    gs_grid = fig.add_gridspec(2, 3, left=0.04, right=0.97, top=0.90, bottom=0.06, wspace=0.22, hspace=0.28)

    short_labels = {
        "sensory_colliculus": "SC",
        "trn_thalamic_gate": "TRN",
        "basal_action_gate": "Basal/PAG",
        "interoceptive_drive": "Hypothal",
        "cerebellar_predictor": "Cerebellum",
        "ventral_what": "Ventral",
        "dorsal_where": "Dorsal",
        "auditory_text_comprehension": "Text-Ear",
        "vocal_text_production": "Text-Voice",
        "parietal_numeric_compute": "Parietal S7",
        "granular_pfc_planner": "PFC (h3)",
        "social_other_tracker": "Social",
    }

    def _plot_brain(ax, b: Dict[str, object], accent: str) -> None:
        ax.set_facecolor("#0f172a")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(1.0, 0.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ganglia = b["ganglia"]  # type: ignore[index]
        cores = [g for g in ganglia if g["role_tier"] != "periphery"]
        for g in ganglia:
            for t in cores:
                if t["name"] == g["name"]:
                    continue
                ax.plot(
                    [g["x"], t["x"]],
                    [g["y"], t["y"]],
                    color=accent,
                    alpha=0.10 + 0.45 * float(g["myelin"]),
                    linewidth=0.6 + 2.8 * float(g["myelin"]),
                    zorder=1,
                )
        for g in ganglia:
            x, y = float(g["x"]), float(g["y"])
            r = 0.032 + 0.025 * float(g["firing"])
            edge = "#fbbf24" if g["cp_state"] == "PNN_LOCKED" else "#e2e8f0"
            lw = 2.6 if g["cp_state"] == "PNN_LOCKED" else 1.2
            fc = accent if g["trn_winner"] else "#1e293b"
            ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=edge, linewidth=lw, zorder=3))
            lbl = short_labels.get(g["name"], g["name"][:10])
            ax.text(x, y + r + 0.028, lbl, color="#e2e8f0", fontsize=7.6, fontweight="bold", ha="center", va="top")
        ax.set_title(
            f"{b['name']} (~{b['active_bytes'] // 1024} KiB | {b['sleep_mode']})",
            color=accent,
            fontsize=11,
            fontweight="bold",
        )

    _plot_brain(fig.add_subplot(gs_grid[0, 0]), frame["brain_a"], "#34d399")  # type: ignore[arg-type]
    _plot_brain(fig.add_subplot(gs_grid[0, 2]), frame["brain_b"], "#e879f9")  # type: ignore[arg-type]

    # Room panel
    ax_r = fig.add_subplot(gs_grid[0, 1])
    ax_r.set_facecolor("#0f172a")
    rw, rh = frame["room"]["width"], frame["room"]["height"]  # type: ignore[index]
    ax_r.set_xlim(0, rw)
    ax_r.set_ylim(rh, 0)
    ax_r.grid(color="#1f2937", linewidth=0.8)
    ocol = {"food": "#22c55e", "drink": "#38bdf8", "key": "#60a5fa", "door": "#f87171", "danger": "#ef4444"}
    for o in frame["room"]["objects"]:  # type: ignore[index]
        ox, oy = o["pos"]
        cc = "#4ade80" if (o["kind"] == "door" and not o["locked"]) else ocol.get(o["kind"], "#fbbf24")
        ax_r.add_patch(Circle((ox + 0.5, oy + 0.5), 0.30, facecolor=cc, edgecolor="#0f172a", linewidth=1.2))
        ax_r.text(ox + 0.5, oy + 0.95, o["name"], color="#e5e7eb", fontsize=8, ha="center")
    for b, clr, tag in ((frame["brain_a"], "#34d399", "A"), (frame["brain_b"], "#e879f9", "B")):
        bx, by = b["position"]  # type: ignore[index]
        ax_r.add_patch(Circle((bx, by), 0.38, facecolor=clr, edgecolor="#ffffff", linewidth=1.4, zorder=4))
        ax_r.text(bx, by + 0.04, tag, color="#090d16", fontsize=10, fontweight="bold", ha="center", va="center", zorder=5)
    ax_r.set_title("2D Occluded Room (Zero Shared Weights)", color="#fbbf24", fontsize=11, fontweight="bold")
    ax_r.set_xticks(range(rw + 1))
    ax_r.set_yticks(range(rh + 1))
    ax_r.tick_params(colors="#64748b", labelsize=8)

    # Bottom-left: Adenosine & OMP-1 Myelin curves
    ax_m = fig.add_subplot(gs_grid[1, 0])
    ax_m.set_facecolor("#0f172a")
    ax_m.plot(step_hist, ad_hist_a, color="#34d399", linewidth=2.0, label="Adenosine A (Marmoset-A)")
    ax_m.plot(step_hist, ad_hist_b, color="#e879f9", linewidth=2.0, label="Adenosine A (Marmoset-B)")
    ax_m.plot(step_hist, myelin_hist_a, color="#fbbf24", linewidth=2.0, linestyle="--", label="Mean OMP-1 Myelin (A)")
    ax_m.axhline(0.65, color="#f87171", linestyle=":", linewidth=1.1, label="NREM Threshold")
    ax_m.set_ylim(0.0, 0.96)
    ax_m.set_title("Astrocytic Adenosine & OMP-1 Myelination", color="#e5e7eb", fontsize=10.5, fontweight="bold")
    ax_m.tick_params(colors="#94a3b8", labelsize=8)
    ax_m.legend(loc="upper left", facecolor="#111827", edgecolor="#334155", labelcolor="#e5e7eb", fontsize=7.4)
    ax_m.grid(color="#1f2937", linewidth=0.6)

    # Bottom-center: Dopamine RPE
    ax_d = fig.add_subplot(gs_grid[1, 1])
    ax_d.set_facecolor("#0f172a")
    ax_d.axhline(0.0, color="#64748b", linewidth=0.8)
    ax_d.bar([s - 0.18 for s in step_hist], da_hist_a, width=0.35, color="#34d399", label="DA RPE (A)")
    ax_d.bar([s + 0.18 for s in step_hist], da_hist_b, width=0.35, color="#e879f9", label="DA RPE (B)")
    ax_d.set_title("VTA Dopamine RPE & D2 Danger Signals", color="#e5e7eb", fontsize=10.5, fontweight="bold")
    ax_d.tick_params(colors="#94a3b8", labelsize=8)
    ax_d.legend(facecolor="#111827", edgecolor="#334155", labelcolor="#e5e7eb", fontsize=8)
    ax_d.grid(color="#1f2937", linewidth=0.6)

    # Bottom-right: Plain UTF-8 Micro-English Transcript
    ax_t = fig.add_subplot(gs_grid[1, 2])
    ax_t.set_facecolor("#0f172a")
    ax_t.set_xticks([])
    ax_t.set_yticks([])
    ax_t.set_title("SharedTextChannel · Micro-English Transcript", color="#e5e7eb", fontsize=10.5, fontweight="bold")
    ax_t.add_patch(FancyBboxPatch((0.02, 0.03), 0.96, 0.94, boxstyle="round,pad=0.02", facecolor="#0b1220", edgecolor="#1f2937"))
    rows = frame["dialogue"][-12:]  # type: ignore[index]
    y_pos = 0.92
    for row in rows:
        clr = "#34d399" if "A" in row["speaker"] else "#e879f9"
        txt = f"[{row['step']:02d}] {row['speaker']}: {row['text']}  (vig={row['vigilance']:.2f})"
        ax_t.text(0.05, y_pos, txt, color=clr, fontsize=8.0, family="monospace", va="top")
        y_pos -= 0.072

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Holofield Neural & Dialogue Observatory")
    parser.add_argument("--tui", action="store_true", help="Launch live Rich terminal dashboard")
    parser.add_argument("--web", action="store_true", help="Launch localhost browser HTML5 Observatory")
    parser.add_argument("--snapshot", type=str, default="", help="Render headless PNG snapshot to path")
    parser.add_argument("--steps", type=int, default=48, help="Simulation steps for --tui / --snapshot")
    parser.add_argument("--delay", type=float, default=0.20, help="Delay seconds per step in --tui")
    parser.add_argument("--port", type=int, default=8765, help="Port for --web server on 127.0.0.1")
    parser.add_argument("--jsonl", type=str, default="", help="Optional 0o600 JSONL telemetry output path")
    parser.add_argument("--seed", type=int, default=20261227, help="Base deterministic seed")
    args = parser.parse_args(argv)

    jsonl = args.jsonl or None
    if args.snapshot:
        out = render_snapshot_png(args.snapshot, steps=args.steps, seed=args.seed, jsonl_path=jsonl)
        print(f"Saved Observatory PNG snapshot to {out}")
        return
    if args.web:
        srv = create_web_server(host="127.0.0.1", port=args.port, seed=args.seed, jsonl_path=jsonl)
        print(f"Holofield Observatory live at http://127.0.0.1:{args.port}/ (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop_event.set()  # type: ignore[attr-defined]
            srv.server_close()
        return
    run_tui(steps=args.steps, delay=args.delay, jsonl_path=jsonl, seed=args.seed)


if __name__ == "__main__":
    main()
