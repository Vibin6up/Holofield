# Copyright 2026 Michael Rainwater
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
  Local Browser UI: python3 -m holofield.observatory --web --port 8765
  Phone / WiFi LAN: python3 -m holofield.observatory --web --lan --port 8765
  PNG Snapshot:     python3 -m holofield.observatory --snapshot out.png --steps 48
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List
from urllib.parse import parse_qs, urlparse

from holofield.marmoset_world import DualMarmosetWorld


def compute_aspa_stability_flux(
    axial_core: object,
    polar_north: object,
    polar_south: object,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """ASPA axial-core stability vs. polar-boundary flux diagnostic readout.

    Measures axial_stability = 1 / (1 + var(||axial_core||)) against normalized
    north-south polar flux asymmetry ||N - S|| / (||N|| + ||S|| + eps).
    """
    import torch

    core = torch.as_tensor(axial_core, dtype=torch.float64)
    p_n = torch.as_tensor(polar_north, dtype=torch.float64).reshape(-1)
    p_s = torch.as_tensor(polar_south, dtype=torch.float64).reshape(-1)
    c_norms = core.norm(dim=-1) if core.dim() >= 2 else core.abs()
    axial_var = float(c_norms.var(unbiased=False).item()) if c_norms.numel() > 1 else 0.0
    axial_stability = 1.0 / (1.0 + axial_var)
    n_use = min(p_n.numel(), p_s.numel())
    if n_use == 0:
        polar_flux = 0.0
    else:
        pn, ps = p_n[:n_use], p_s[:n_use]
        polar_flux = float((pn - ps).norm().item() / (pn.norm().item() + ps.norm().item() + float(eps)))
    return {
        "axial_stability": axial_stability,
        "polar_flux": polar_flux,
        "aspa_ratio": axial_stability * polar_flux,
    }


def detect_lan_ip() -> str:
    """Detect primary LAN IPv4 address dynamically without sending network packets."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def is_private_client(ip_str: str) -> bool:
    """Allow only loopback or RFC-1918 / private-network clients (blocks public internet)."""
    raw = ip_str.strip()
    if raw.startswith("::ffff:"):
        raw = raw[7:]
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return False
    return bool(addr.is_loopback or addr.is_private)


class TelemetryBus:
    """Thread-safe ring buffer + optional persistent 0o600 JSONL writer."""

    def __init__(self, jsonl_path: str | Path | None = None, max_history: int = 32) -> None:
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.max_history = max_history
        self._lock = threading.Lock()
        self._latest: Dict[str, object] = {}
        self._ring: List[Dict[str, object]] = []
        self._append_fd: int | None = None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.jsonl_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.close(fd)
            os.chmod(str(self.jsonl_path), 0o600)
            self._append_fd = os.open(str(self.jsonl_path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)

    def close(self) -> None:
        with self._lock:
            if self._append_fd is not None:
                try:
                    os.close(self._append_fd)
                except OSError:
                    pass
                self._append_fd = None

    def __del__(self) -> None:
        fd = getattr(self, "_append_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            self._append_fd = None

    def publish(self, frame: Dict[str, object]) -> None:
        with self._lock:
            self._latest = frame
            self._ring.append(frame)
            if len(self._ring) > self.max_history:
                self._ring = self._ring[-self.max_history :]
            if self.jsonl_path is not None:
                line = (json.dumps(frame) + "\n").encode("utf-8")
                if self._append_fd is None:
                    self._append_fd = os.open(str(self.jsonl_path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                os.write(self._append_fd, line)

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
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<meta name="theme-color" content="#090d16"/>
<title>Holofield Neural & Dialogue Observatory</title>
<style>
  :root { --bg:#090d16; --panel:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --a:#34d399; --b:#e879f9; --bus:#38bdf8; --warn:#fbbf24; }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  body { margin:0; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; background:var(--bg); color:var(--text); padding-bottom:env(safe-area-inset-bottom); }
  header { position:sticky; top:0; z-index:20; padding:10px 12px; background:rgba(13,19,34,0.96); backdrop-filter:blur(8px); border-bottom:1px solid var(--border); }
  .hdr-top { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; }
  h1 { margin:0; font-size:14px; letter-spacing:0.04em; color:var(--bus); line-height:1.3; }
  .controls { display:flex; flex-wrap:wrap; gap:6px; }
  .controls button { min-height:40px; padding:6px 12px; border-radius:999px; border:1px solid #334155; background:#1e293b; color:var(--text); cursor:pointer; font-family:inherit; font-size:12px; font-weight:600; }
  .controls button:active { background:#334155; transform:scale(0.98); }
  .controls button.active { border-color:var(--bus); color:var(--bus); background:#0c1d31; }
  .tabs { display:none; gap:6px; margin-top:8px; }
  .tabs button { flex:1; min-height:38px; border-radius:8px; border:1px solid #263248; background:#0f172a; color:var(--muted); font-family:inherit; font-size:12px; font-weight:600; cursor:pointer; }
  .tabs button.active { background:#1e293b; color:#f8fafc; border-color:var(--bus); }
  .dashboard { display:grid; grid-template-columns:repeat(6, minmax(0, 1fr)); gap:12px; padding:12px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:10px; min-width:0; }
  .card h2 { margin:0 0 8px 0; font-size:11px; text-transform:uppercase; letter-spacing:0.07em; color:var(--muted); display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
  canvas { width:100%; height:auto; display:block; border-radius:8px; background:#070b13; }
  .bars { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:8px; font-size:11px; }
  .bar { background:#0b1220; border-radius:6px; padding:5px 7px; }
  .track { height:5px; background:#1f2937; border-radius:4px; margin-top:3px; overflow:hidden; }
  .fill { height:100%; border-radius:4px; transition:width 0.2s; }
  .chat-scroll { height:260px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; padding:4px 2px; -webkit-overflow-scrolling:touch; }
  .bubble-row { display:flex; flex-direction:column; max-width:86%; }
  .bubble-row.a { align-self:flex-start; }
  .bubble-row.b { align-self:flex-end; }
  .bubble-row.h { align-self:center; max-width:94%; }
  .bubble-row.adv { align-self:center; max-width:94%; }
  .bubble { padding:8px 12px; border-radius:14px; font-size:14px; line-height:1.35; border:1px solid #263248; word-break:break-word; }
  .bubble-row.a .bubble { background:rgba(52,211,153,0.12); border-color:rgba(52,211,153,0.45); border-bottom-left-radius:4px; }
  .bubble-row.b .bubble { background:rgba(232,121,249,0.12); border-color:rgba(232,121,249,0.45); border-bottom-right-radius:4px; }
  .bubble-row.h .bubble { background:rgba(56,189,248,0.15); border-color:rgba(56,189,248,0.55); border-radius:12px; }
  .bubble-row.adv .bubble { background:rgba(251,191,36,0.14); border-color:rgba(251,191,36,0.55); border-radius:12px; }
  .bubble-meta { font-size:10px; color:var(--muted); margin-top:2px; padding:0 4px; }
  .bubble-row.b .bubble-meta { text-align:right; }
  .bubble-row.h .bubble-meta { text-align:center; color:#7dd3fc; }
  .bubble-row.adv .bubble-meta { text-align:center; color:#fcd34d; }
  .chat-input-bar { display:flex; gap:6px; margin-top:6px; align-items:center; }
  .chat-input-bar input { flex:1; min-width:0; height:36px; border-radius:999px; border:1px solid #334155; background:#0b1220; color:var(--text); padding:0 12px; font-family:inherit; font-size:14px; outline:none; }
  .chat-input-bar input:focus { border-color:var(--bus); }
  .chat-status { font-size:10px; color:var(--muted); margin-top:3px; min-height:12px; padding:0 6px; }
  .milestone-pill { align-self:center; font-size:10.5px; font-weight:700; color:#fbbf24; background:rgba(251,191,36,0.12); border:1px solid rgba(251,191,36,0.45); border-radius:999px; padding:2px 10px; }
  .mini-btn { min-height:28px; padding:2px 9px; border-radius:999px; border:1px solid #334155; background:#0f172a; color:var(--muted); font-family:inherit; font-size:10px; cursor:pointer; }
  .mini-btn.on { color:var(--a); border-color:rgba(52,211,153,0.5); }
  .stats-list { max-height:260px; overflow-y:auto; font-size:12px; line-height:1.5; }
  .stat-item { border-bottom:1px solid #182235; padding:6px 2px; }
  .lex-box { margin-top:6px; border:1px solid #1f2937; border-radius:8px; background:#0b1220; padding:6px 8px; }
  .lex-box summary { cursor:pointer; font-size:11px; font-weight:700; color:#e2e8f0; list-style:none; display:flex; justify-content:space-between; align-items:center; }
  .lex-row { display:flex; justify-content:space-between; gap:8px; font-size:11px; padding:2px 0; border-bottom:1px dashed #182235; }
  .lex-row:last-child { border-bottom:none; }
  .cos-hi { color:#34d399; font-weight:700; }
  .cos-mid { color:#38bdf8; }
  .lex-chips { display:flex; flex-wrap:wrap; gap:4px; margin-top:5px; }
  .lex-chip { font-size:10px; padding:1px 6px; border-radius:999px; background:#111827; border:1px solid #263248; color:#cbd5e1; }
  .mem-pill { font-size:10px; padding:1px 7px; border-radius:999px; background:rgba(167,139,250,0.14); border:1px solid rgba(167,139,250,0.45); color:#ddd6fe; }
  .eye-row { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:5px; font-size:10px; color:#94a3b8; }
  .eye-pair { display:inline-flex; align-items:center; gap:5px; }
  .eye-slot { display:inline-flex; flex-direction:column; align-items:center; gap:3px; }
  .eye-lbl { font-size:9.5px; color:#94a3b8; }
  .eye-cv { width:38px; height:38px; image-rendering:pixelated; border:1px solid #334155; border-radius:4px; background:#05080f; display:inline-block; }
  .eye-tags { display:none; flex-wrap:wrap; justify-content:center; gap:4px; max-width:100%; }
  .eye-tag { font-size:10px; padding:1px 7px; border-radius:999px; background:rgba(56,189,248,0.14); border:1px solid rgba(56,189,248,0.45); color:#bae6fd; }
  .panel-brain.show-eyes #brainA, .panel-brain.show-eyes #brainB { display:none; }
  .panel-brain.show-eyes .eye-row { flex:1 1 auto; min-height:0; flex-direction:column; justify-content:center; align-items:center; gap:8px; margin-top:4px; }
  .panel-brain.show-eyes .eye-pair { width:100%; justify-content:center; gap:14px; flex:1 1 auto; min-height:0; align-items:center; }
  .panel-brain.show-eyes .eye-slot { flex:1 1 0; max-width:46%; height:100%; justify-content:center; }
  .panel-brain.show-eyes .eye-cv { width:min(100%, 230px); height:auto; aspect-ratio:1 / 1; max-height:calc(100% - 18px); border-width:2px; border-color:#475569; border-radius:8px; }
  .panel-brain.show-eyes .eye-lbl { font-size:11px; font-weight:700; color:#e2e8f0; }
  .panel-brain.show-eyes .eye-tags { display:flex; }
  #room { cursor:grab; touch-action:none; }
  #room.dragging { cursor:grabbing; }
  .map-tools { display:inline-flex; align-items:center; gap:4px; }
  .map-tools .mini-btn { min-height:22px; padding:1px 7px; font-size:10px; line-height:1.2; }
  @media (min-width: 901px) {
    body { height:100vh; display:flex; flex-direction:column; overflow:hidden; }
    header { flex:0 0 auto; padding:8px 12px; }
    .dashboard {
      flex:1 1 auto;
      min-height:0;
      grid-template-columns:minmax(340px, 31%) repeat(2, minmax(0, 1fr));
      grid-template-rows:minmax(0, 1.05fr) minmax(0, 0.95fr);
      gap:10px;
      padding:10px;
      align-items:stretch;
    }
    .panel-chat {
      grid-column:1;
      grid-row:1 / 3;
      position:static;
      height:100%;
      min-height:0;
      display:flex;
      flex-direction:column;
    }
    .panel-chat .chat-scroll {
      flex:1 1 auto;
      height:auto;
      min-height:0;
    }
    .panel-room, .panel-stats, .panel-brain-a, .panel-brain-b {
      min-height:0;
      display:flex;
      flex-direction:column;
      overflow:hidden;
    }
    .panel-room    { grid-column:2; grid-row:1; }
    .panel-stats   { grid-column:3; grid-row:1; }
    .panel-brain-a { grid-column:2; grid-row:2; }
    .panel-brain-b { grid-column:3; grid-row:2; }
    .panel-room #room { flex:1 1 auto; min-height:0; width:100%; height:100%; }
    .panel-room #bus { flex:0 0 54px; height:54px; width:100%; margin-top:6px !important; }
    .panel-brain canvas { flex:1 1 auto; min-height:0; width:100%; height:100%; }
    .panel-brain .bars { flex:0 0 auto; margin-top:6px; font-size:10.5px; }
    .panel-stats .stats-list { flex:1 1 auto; min-height:0; max-height:none; overflow-y:auto; }
  }
  @media (max-width: 900px) {
    header { padding:7px 10px; }
    h1 { font-size:12px; }
    .controls button { min-height:34px; padding:4px 10px; font-size:11px; }
    .tabs { display:flex; margin-top:6px; }
    .tabs button { min-height:32px; font-size:11px; }
    .dashboard { display:flex; flex-direction:column; padding:8px; gap:8px; }
    .card { padding:6px 8px; }
    .card h2 { margin-bottom:5px; font-size:10px; }
    .bubble { padding:6px 10px; font-size:14px; line-height:1.25; }
    .bubble-meta { font-size:9.5px; }
    .chat-scroll { height:21vh; min-height:125px; max-height:185px; gap:5px; }
    .chat-input-bar input { font-size:16px; }
    #room { max-height:31vh; width:auto; max-width:100%; margin:0 auto; }
    #bus { max-height:54px; width:100%; margin-top:5px !important; }
    body.tab-chat .panel-brain { display:none; }
    body.tab-chat .panel-stats { display:none; }
    body.tab-brains .panel-room { display:none; }
    body.tab-brains .panel-chat { display:none; }
    body.tab-all .panel-brain, body.tab-all .panel-room, body.tab-all .panel-chat, body.tab-all .panel-stats { display:block; }
  }
</style>
</head>
<body class="tab-chat">
<header>
  <div class="hdr-top">
    <h1>HOLOFIELD OBSERVATORY<br/><span id="meta" style="color:#94a3b8;font-size:11px;font-weight:400;">Connecting...</span></h1>
    <div class="controls">
      <button onclick="act('toggle')" id="btnToggle">Pause</button>
      <button onclick="act('step')">Step +1</button>
      <button onclick="act('fast50')">Fast +50</button>
      <button onclick="cycleSpeed()" id="btnSpeed">1x</button>
      <button onclick="act('teach')">Teach D6</button>
      <button onclick="act('flip_rule')">Flip Rule</button>
      <button onclick="act('pragmatic')" id="btnPragmatic">Pragmatic</button>
      <button onclick="act('layout')" id="btnLayout">4-Room</button>
      <button onclick="act('advisor')" id="btnAdvisor">Advisor</button>
      <button onclick="act('pixel_only')" id="btnPixels">Pixels</button>
      <button onclick="toggleAllEyes()" id="btnEyes">Eyes</button>
      <button onclick="act('save')">Save</button>
      <button onclick="act('reset')">Reset D0</button>
    </div>
  </div>
  <nav class="tabs">
    <button id="tabBtn-chat" class="active" onclick="setTab('chat')">Chat &amp; Room</button>
    <button id="tabBtn-brains" onclick="setTab('brains')">Brains A &amp; B</button>
    <button id="tabBtn-all" onclick="setTab('all')">All Panels</button>
  </nav>
</header>
<main class="dashboard">
  <section class="card panel-chat">
    <h2>
      <span>SharedTextChannel · Micro-English Chat</span>
      <button id="btnAutoScroll" class="mini-btn on" onclick="toggleAutoScroll()">Auto-scroll: ON</button>
    </h2>
    <div class="chat-scroll" id="log"></div>
    <div class="chat-input-bar">
      <button id="btnChatTarget" class="mini-btn" onclick="cycleChatTarget()">To: Both</button>
      <input id="chatInput" type="text" maxlength="120" enterkeyhint="send" placeholder="Talk (blue door locked) or water := blue drink" onkeydown="if(event.key==='Enter'){sendChat();}" />
      <button class="mini-btn on" onclick="sendChat()">Send</button>
    </div>
    <div class="chat-status" id="chatStatus"></div>
  </section>
  <section class="card panel-room">
    <h2>
      <span>2D Room &amp; Wave Bus</span>
      <span class="map-tools">
        <button class="mini-btn" onclick="zoomMap(1/1.25)" title="Zoom out">−</button>
        <button class="mini-btn" id="btnMapReset" onclick="resetMapView()" title="Reset view (double-click map)">1.0x</button>
        <button class="mini-btn" onclick="zoomMap(1.25)" title="Zoom in">+</button>
        <span id="waveInfo"></span>
      </span>
    </h2>
    <canvas id="room" width="360" height="240"></canvas>
    <canvas id="bus" width="360" height="54" style="margin-top:8px;"></canvas>
  </section>
  <section class="card panel-brain panel-brain-a" id="panelBrainA">
    <h2><span style="color:var(--a)" id="titleA">Marmoset-A · 14 Ganglia</span><span style="display:inline-flex;align-items:center;gap:6px;"><button class="mini-btn" id="btnEyeA" onclick="toggleBrainEyes('A')">Eyes</button><span id="infoA"></span></span></h2>
    <canvas id="brainA" width="460" height="320"></canvas>
    <div class="eye-row">
      <span class="eye-pair">
        <span class="eye-slot"><span class="eye-lbl">L-Eye</span><canvas class="eye-cv" id="eyeAL" width="24" height="24"></canvas></span>
        <span class="eye-slot"><span class="eye-lbl">R-Eye</span><canvas class="eye-cv" id="eyeAR" width="24" height="24"></canvas></span>
      </span>
      <span id="visInfoA">V1 S² waiting...</span>
      <div class="eye-tags" id="visTagsA"></div>
    </div>
    <div class="bars" id="barsA"></div>
  </section>
  <section class="card panel-brain panel-brain-b" id="panelBrainB">
    <h2><span style="color:var(--b)" id="titleB">Marmoset-B · 14 Ganglia</span><span style="display:inline-flex;align-items:center;gap:6px;"><button class="mini-btn" id="btnEyeB" onclick="toggleBrainEyes('B')">Eyes</button><span id="infoB"></span></span></h2>
    <canvas id="brainB" width="460" height="320"></canvas>
    <div class="eye-row">
      <span class="eye-pair">
        <span class="eye-slot"><span class="eye-lbl">L-Eye</span><canvas class="eye-cv" id="eyeBL" width="24" height="24"></canvas></span>
        <span class="eye-slot"><span class="eye-lbl">R-Eye</span><canvas class="eye-cv" id="eyeBR" width="24" height="24"></canvas></span>
      </span>
      <span id="visInfoB">V1 S² waiting...</span>
      <div class="eye-tags" id="visTagsB"></div>
    </div>
    <div class="bars" id="barsB"></div>
  </section>
  <section class="card panel-stats">
    <h2><span>Holon Growth, Myelin &amp; Vigilance</span></h2>
    <div class="stats-list" id="stats"></div>
  </section>
</main>
<script>
const SHORT = {
  sensory_colliculus:'SC', trn_thalamic_gate:'TRN', basal_action_gate:'Basal/PAG',
  interoceptive_drive:'Hypothal', cerebellar_predictor:'Cerebellum', ventral_what:'Ventral',
  dorsal_where:'Dorsal', auditory_text_comprehension:'Text-Ear', vocal_text_production:'Text-Voice',
  parietal_numeric_compute:'Parietal S7', granular_pfc_planner:'PFC (h3)', social_other_tracker:'Social',
  visual_v1_left:'L-V1 (S2)', visual_v1_right:'R-V1 (S2)'
};
const SPEEDS = [{label:'1x', val:'normal'}, {label:'3x', val:'fast'}, {label:'Slow', val:'slow'}];
const CHAT_TARGETS = [{label:'To: Both', val:'both'}, {label:'To: A', val:'A'}, {label:'To: B', val:'B'}];
let speedIdx = 0;
let chatTargetIdx = 0;
let paused = false;
let autoScroll = true;
let lexOpen = true;
let seedOpen = false;
const eyesMode = { A: false, B: false };
function syncEyeButtons() {
  const bA = document.getElementById('btnEyeA');
  const bB = document.getElementById('btnEyeB');
  const pA = document.getElementById('panelBrainA');
  const pB = document.getElementById('panelBrainB');
  const bAll = document.getElementById('btnEyes');
  if (pA) pA.classList.toggle('show-eyes', eyesMode.A);
  if (pB) pB.classList.toggle('show-eyes', eyesMode.B);
  if (bA) { bA.textContent = eyesMode.A ? 'Brain' : 'Eyes'; bA.classList.toggle('on', eyesMode.A); }
  if (bB) { bB.textContent = eyesMode.B ? 'Brain' : 'Eyes'; bB.classList.toggle('on', eyesMode.B); }
  if (bAll) {
    const both = eyesMode.A && eyesMode.B;
    bAll.textContent = both ? 'Brains' : 'Eyes';
    bAll.classList.toggle('active', both);
  }
}
function toggleBrainEyes(which) {
  eyesMode[which] = !eyesMode[which];
  syncEyeButtons();
  if (lastFrame && !eyesMode[which]) {
    if (which === 'A') drawBrain('brainA', lastFrame.brain_a, '#34d399');
    else drawBrain('brainB', lastFrame.brain_b, '#e879f9');
  }
}
function toggleAllEyes() {
  const next = !(eyesMode.A && eyesMode.B);
  eyesMode.A = next;
  eyesMode.B = next;
  syncEyeButtons();
  if (lastFrame && !next) {
    drawBrain('brainA', lastFrame.brain_a, '#34d399');
    drawBrain('brainB', lastFrame.brain_b, '#e879f9');
  }
}
function renderEyeTags(id, probs) {
  const el = document.getElementById(id);
  if (!el || !probs) return;
  const active = Object.entries(probs).filter(([, p]) => Number(p) >= 0.45).sort((a, b) => b[1] - a[1]);
  el.innerHTML = active.length
    ? active.map(([k, p]) => `<span class="eye-tag">${escapeHtml(k)} ${Math.round(Number(p) * 100)}%</span>`).join('')
    : '<span style="color:#64748b;font-size:10px;">no salient objects >=45%</span>';
}
let lastMsgKey = '';

function cycleChatTarget() {
  chatTargetIdx = (chatTargetIdx + 1) % CHAT_TARGETS.length;
  document.getElementById('btnChatTarget').textContent = CHAT_TARGETS[chatTargetIdx].label;
}
async function sendChat() {
  const inp = document.getElementById('chatInput');
  const st = document.getElementById('chatStatus');
  const text = inp.value.trim();
  if (!text) return;
  const target = CHAT_TARGETS[chatTargetIdx].val;
  try {
    const r = await fetch('/api/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json','X-Holofield-CSRF':'__HOLOFIELD_CSRF__'},
      body:JSON.stringify({text, target})
    });
    const res = await r.json();
    if (res.ok) {
      inp.value = '';
      st.textContent = res.mode === 'TEACH' ? `Taught "${res.word}" := ${res.definition} (drift=${res.base_drift})` : `Sent to ${res.target}: "${res.text}"`;
      lastMsgKey = '';
      poll();
    } else {
      st.textContent = `Rejected: ${res.reason || 'invalid input'}`;
    }
  } catch (e) {
    st.textContent = 'Send failed';
  }
}

function setTab(name) {
  document.body.className = 'tab-' + name;
  ['chat','brains','all'].forEach(t => {
    document.getElementById('tabBtn-' + t).classList.toggle('active', t === name);
  });
}
function toggleAutoScroll() {
  autoScroll = !autoScroll;
  const b = document.getElementById('btnAutoScroll');
  b.textContent = 'Auto-scroll: ' + (autoScroll ? 'ON' : 'OFF');
  b.classList.toggle('on', autoScroll);
}
async function act(kind, val) {
  const qs = val ? '&val=' + encodeURIComponent(val) : '';
  await fetch('/api/control?cmd=' + kind + qs, {method:'POST', headers:{'X-Holofield-CSRF':'__HOLOFIELD_CSRF__'}});
  if (kind === 'toggle') {
    paused = !paused;
    document.getElementById('btnToggle').textContent = paused ? 'Resume' : 'Pause';
  }
  poll();
}
function cycleSpeed() {
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  const s = SPEEDS[speedIdx];
  document.getElementById('btnSpeed').textContent = s.label;
  act('speed', s.val);
}
function prepCanvas(id, baseW, baseH, fitBox) {
  const c = document.getElementById(id);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let W = baseW, H = baseH;
  if (fitBox && c.clientWidth > 20 && c.clientHeight > 20) {
    W = c.clientWidth;
    H = c.clientHeight;
  }
  const bw = Math.round(W * dpr), bh = Math.round(H * dpr);
  if (c.width !== bw || c.height !== bh) {
    c.width = bw;
    c.height = bh;
  }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  return {ctx, W, H};
}
const mapCam = { zoom: 1.0, panX: 0, panY: 0, dragging: false, lastX: 0, lastY: 0 };
let lastFrame = null;
function updateMapResetLabel() {
  const el = document.getElementById('btnMapReset');
  if (el) el.textContent = mapCam.zoom.toFixed(1) + 'x';
}
function zoomMap(factor, anchorX, anchorY) {
  const c = document.getElementById('room');
  const W = c.clientWidth || 360, H = c.clientHeight || 240;
  const ax = typeof anchorX === 'number' ? anchorX : W / 2;
  const ay = typeof anchorY === 'number' ? anchorY : H / 2;
  const oldZ = mapCam.zoom;
  const newZ = Math.max(0.5, Math.min(4.0, oldZ * factor));
  const ratio = newZ / oldZ;
  mapCam.panX = (ax - W / 2) - ratio * ((ax - W / 2) - mapCam.panX);
  mapCam.panY = (ay - H / 2) - ratio * ((ay - H / 2) - mapCam.panY);
  mapCam.zoom = newZ;
  updateMapResetLabel();
  if (lastFrame) drawRoom(lastFrame);
}
function resetMapView() {
  mapCam.zoom = 1.0;
  mapCam.panX = 0;
  mapCam.panY = 0;
  updateMapResetLabel();
  if (lastFrame) drawRoom(lastFrame);
}
(function initMapControls() {
  const c = document.getElementById('room');
  if (!c) return;
  c.addEventListener('wheel', e => {
    e.preventDefault();
    const rect = c.getBoundingClientRect();
    zoomMap(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - rect.left, e.clientY - rect.top);
  }, { passive: false });
  c.addEventListener('pointerdown', e => {
    mapCam.dragging = true;
    mapCam.lastX = e.clientX;
    mapCam.lastY = e.clientY;
    c.classList.add('dragging');
    if (c.setPointerCapture) c.setPointerCapture(e.pointerId);
  });
  c.addEventListener('pointermove', e => {
    if (!mapCam.dragging) return;
    mapCam.panX += e.clientX - mapCam.lastX;
    mapCam.panY += e.clientY - mapCam.lastY;
    mapCam.lastX = e.clientX;
    mapCam.lastY = e.clientY;
    if (lastFrame) drawRoom(lastFrame);
  });
  const endDrag = e => {
    mapCam.dragging = false;
    c.classList.remove('dragging');
    if (c.releasePointerCapture && e && e.pointerId != null) {
      try { c.releasePointerCapture(e.pointerId); } catch (_) {}
    }
  };
  c.addEventListener('pointerup', endDrag);
  c.addEventListener('pointercancel', endDrag);
  c.addEventListener('dblclick', () => resetMapView());
  window.addEventListener('resize', () => {
    if (!lastFrame) return;
    drawBrain('brainA', lastFrame.brain_a, '#34d399');
    drawBrain('brainB', lastFrame.brain_b, '#e879f9');
    drawRoom(lastFrame);
    drawBus(lastFrame);
  });
})();
const HEMI_POS = {
  visual_v1_left: [0.10, 0.25],
  granular_pfc_planner: [0.30, 0.25],
  parietal_numeric_compute: [0.15, 0.44],
  dorsal_where: [0.35, 0.44],
  ventral_what: [0.15, 0.64],
  sensory_colliculus: [0.35, 0.69],
  cerebellar_predictor: [0.24, 0.85],
  trn_thalamic_gate: [0.50, 0.52],
  social_other_tracker: [0.70, 0.25],
  visual_v1_right: [0.90, 0.25],
  auditory_text_comprehension: [0.65, 0.44],
  vocal_text_production: [0.86, 0.44],
  basal_action_gate: [0.84, 0.66],
  interoceptive_drive: [0.70, 0.84]
};
function _roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}
function drawBrain(id, b, accent) {
  const {ctx, W, H} = prepCanvas(id, 460, 320, true);
  if (!b || !b.ganglia) return;
  const scale = Math.max(0.52, Math.min(W / 460, H / 320, 1.0));
  const hemi = b.hemispheres || { alpha_logic: 0.65, callosal_coherence: 0.70, dominant: 'LOGIC' };
  const aL = Math.max(0.15, Math.min(0.85, Number(hemi.alpha_logic ?? 0.65)));
  const aR = 1.0 - aL;
  const coh = Math.max(0.0, Math.min(1.0, Number(hemi.callosal_coherence ?? 0.70)));
  const dom = hemi.dominant || 'LOGIC';

  // Left (LOGIC h3) & Right (CREATIVE SU2) hemisphere lobe backdrops
  const padY = 20, lobeH = H - padY - 6, lobeW = W * 0.44;
  _roundRect(ctx, W * 0.03, padY, lobeW, lobeH, 14);
  ctx.fillStyle = `rgba(56,189,248,${(0.04 + 0.12 * aL).toFixed(3)})`;
  ctx.fill();
  ctx.strokeStyle = dom === 'LOGIC' ? `rgba(56,189,248,${(0.45 + 0.40 * aL).toFixed(3)})` : 'rgba(56,189,248,0.25)';
  ctx.lineWidth = dom === 'LOGIC' ? 1.8 : 1.0;
  ctx.stroke();

  _roundRect(ctx, W * 0.53, padY, lobeW, lobeH, 14);
  ctx.fillStyle = `rgba(192,132,252,${(0.04 + 0.12 * aR).toFixed(3)})`;
  ctx.fill();
  ctx.strokeStyle = dom === 'CREATIVE' ? `rgba(192,132,252,${(0.45 + 0.40 * aR).toFixed(3)})` : 'rgba(192,132,252,0.25)';
  ctx.lineWidth = dom === 'CREATIVE' ? 1.8 : 1.0;
  ctx.stroke();

  // Midline fissure
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(148,163,184,0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(W * 0.50, padY + 4); ctx.lineTo(W * 0.50, H - 8); ctx.stroke();
  ctx.restore();

  // Hemisphere header labels
  const hdrPx = Math.max(8.5, Math.round(10 * scale));
  ctx.font = `bold ${hdrPx}px monospace`;
  ctx.textAlign = 'left';
  ctx.fillStyle = dom === 'LOGIC' ? '#7dd3fc' : 'rgba(125,211,252,0.65)';
  ctx.fillText(`L · LOGIC (h3) ${Math.round(aL * 100)}%`, W * 0.05, 13);
  ctx.textAlign = 'right';
  ctx.fillStyle = dom === 'CREATIVE' ? '#e9d5ff' : 'rgba(216,180,254,0.65)';
  ctx.fillText(`R · CREATIVE (SU2) ${Math.round(aR * 100)}%`, W * 0.95, 13);

  const posOf = g => {
    const p = HEMI_POS[g.name];
    return p ? [p[0] * W, p[1] * H] : [g.x * W, g.y * H];
  };
  const gs = b.ganglia;
  const byName = {};
  gs.forEach(g => { byName[g.name] = g; });

  // Corpus Callosum arch bridge (PFC h3 <-> Social SU2)
  if (byName.granular_pfc_planner && byName.social_other_tracker) {
    const [lx, ly] = posOf(byName.granular_pfc_planner);
    const [rx, ry] = posOf(byName.social_other_tracker);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.quadraticCurveTo(W * 0.50, Math.min(ly, ry) - 22 * scale, rx, ry);
    ctx.strokeStyle = `rgba(251,191,36,${(0.28 + 0.62 * coh).toFixed(3)})`;
    ctx.lineWidth = (1.6 + 4.0 * coh) * scale;
    ctx.stroke();
    ctx.restore();
    ctx.textAlign = 'center';
    ctx.font = `bold ${Math.max(8, hdrPx - 1)}px monospace`;
    ctx.fillStyle = '#fde68a';
    ctx.fillText(`Callosum ${coh.toFixed(2)}`, W * 0.50, 13);
  }

  // Myelinated core-periphery tracts
  const core = gs.filter(g => g.role_tier !== 'periphery');
  gs.forEach(g => {
    const [gx, gy] = posOf(g);
    core.forEach(t => {
      if (t.name === g.name) return;
      const [tx, ty] = posOf(t);
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(tx, ty);
      ctx.strokeStyle = accent;
      ctx.globalAlpha = 0.08 + 0.34 * g.myelin;
      ctx.lineWidth = (0.7 + 3.0 * g.myelin) * scale;
      ctx.stroke();
    });
  });
  ctx.globalAlpha = 1.0;

  // Ganglia nodes
  const fontPx = Math.max(8.0, Math.round(10.5 * scale));
  gs.forEach(g => {
    const [x, y] = posOf(g);
    const r = (9.0 + 9.5 * g.firing) * scale;
    const isLeft = (HEMI_POS[g.name] ? HEMI_POS[g.name][0] : g.x) < 0.48;
    const isMid = g.name === 'trn_thalamic_gate';
    const lobeTint = isMid ? '#fbbf24' : (isLeft ? '#38bdf8' : '#c084fc');
    const grd = ctx.createRadialGradient(x, y, 1.5, x, y, r * 1.9);
    grd.addColorStop(0, g.trn_winner ? accent : lobeTint);
    grd.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grd;
    ctx.beginPath(); ctx.arc(x, y, r * 1.9, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, r * 0.72, 0, Math.PI * 2);
    ctx.fillStyle = g.trn_winner ? accent : '#1e293b';
    ctx.fill();
    ctx.lineWidth = (g.cp_state === 'PNN_LOCKED' ? 2.6 : 1.4) * scale;
    ctx.strokeStyle = g.cp_state === 'PNN_LOCKED' ? '#fbbf24' : lobeTint;
    ctx.stroke();
    ctx.fillStyle = '#e2e8f0';
    ctx.font = `bold ${fontPx}px monospace`;
    ctx.textAlign = 'center';
    const ly = Math.min(H - 5, y + r * 0.72 + fontPx + 1);
    const lx = Math.max(26, Math.min(W - 26, x));
    ctx.fillText(SHORT[g.name] || g.name.slice(0, 10), lx, ly);
    if (g.immature > 0) {
      ctx.fillStyle = '#fbbf24';
      ctx.fillText('+' + g.immature, Math.min(W - 10, x + r + 2), Math.max(padY + fontPx, y - r * 0.35));
    }
  });
}
function drawRoom(frame) {
  const {ctx, W, H} = prepCanvas('room', 360, 240, true);
  const rw = frame.room.width, rh = frame.room.height;
  const cell = Math.max(10, Math.min((W - 24) / rw, (H - 24) / rh));
  const mapW = cell * rw, mapH = cell * rh;
  const ox0 = (W - mapW) / 2, oy0 = (H - mapH) / 2;
  ctx.save();
  ctx.translate(W / 2 + mapCam.panX, H / 2 + mapCam.panY);
  ctx.scale(mapCam.zoom, mapCam.zoom);
  ctx.translate(-W / 2, -H / 2);
  ctx.strokeStyle = '#1f2937';
  ctx.lineWidth = 1 / Math.max(1, mapCam.zoom * 0.5);
  for (let x = 0; x <= rw; x++) {
    ctx.beginPath(); ctx.moveTo(ox0 + x * cell, oy0); ctx.lineTo(ox0 + x * cell, oy0 + mapH); ctx.stroke();
  }
  for (let y = 0; y <= rh; y++) {
    ctx.beginPath(); ctx.moveTo(ox0, oy0 + y * cell); ctx.lineTo(ox0 + mapW, oy0 + y * cell); ctx.stroke();
  }
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1.5;
  ctx.strokeRect(ox0, oy0, mapW, mapH);
  if (Array.isArray(frame.room.walls) && frame.room.walls.length) {
    ctx.strokeStyle = '#475569'; ctx.lineWidth = Math.max(2.5, cell * 0.10);
    frame.room.walls.forEach(wl => {
      if (wl.axis === 'h') {
        const wy = oy0 + wl.pos * cell;
        let cur = 0;
        (wl.gaps || []).slice().sort((a, b) => a[0] - b[0]).forEach(([g0, g1]) => {
          if (g0 > cur) { ctx.beginPath(); ctx.moveTo(ox0 + cur * cell, wy); ctx.lineTo(ox0 + g0 * cell, wy); ctx.stroke(); }
          cur = Math.max(cur, g1);
        });
        if (cur < rw) { ctx.beginPath(); ctx.moveTo(ox0 + cur * cell, wy); ctx.lineTo(ox0 + mapW, wy); ctx.stroke(); }
      } else if (wl.axis === 'v') {
        const wx = ox0 + wl.pos * cell;
        let cur = 0;
        (wl.gaps || []).slice().sort((a, b) => a[0] - b[0]).forEach(([g0, g1]) => {
          if (g0 > cur) { ctx.beginPath(); ctx.moveTo(wx, oy0 + cur * cell); ctx.lineTo(wx, oy0 + g0 * cell); ctx.stroke(); }
          cur = Math.max(cur, g1);
        });
        if (cur < rh) { ctx.beginPath(); ctx.moveTo(wx, oy0 + cur * cell); ctx.lineTo(wx, oy0 + mapH); ctx.stroke(); }
      }
    });
  } else if (typeof frame.room.wall_y === 'number') {
    const wy = oy0 + frame.room.wall_y * cell;
    ctx.strokeStyle = '#475569'; ctx.lineWidth = Math.max(2.5, cell * 0.10);
    ctx.beginPath(); ctx.moveTo(ox0, wy); ctx.lineTo(ox0 + 3.8 * cell, wy); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ox0 + 5.2 * cell, wy); ctx.lineTo(ox0 + mapW, wy); ctx.stroke();
  }
  const objR = Math.max(5.5, cell * 0.24);
  const lblPx = Math.max(7.5, Math.round(cell * 0.26));
  const col = {food:'#22c55e', drink:'#38bdf8', danger:'#ef4444'};
  frame.room.objects.forEach(o => {
    const x = ox0 + (o.pos[0] + 0.5) * cell, y = oy0 + (o.pos[1] + 0.5) * cell;
    if (o.kind === 'switch') {
      ctx.fillStyle = o.locked ? '#f59e0b' : '#4ade80';
      ctx.beginPath();
      ctx.moveTo(x, y - objR * 1.15);
      ctx.lineTo(x + objR * 1.15, y);
      ctx.lineTo(x, y + objR * 1.15);
      ctx.lineTo(x - objR * 1.15, y);
      ctx.closePath();
      ctx.fill();
    } else if (o.kind === 'gate') {
      ctx.fillStyle = o.locked ? '#fbbf24' : '#4ade80';
      ctx.beginPath(); ctx.arc(x, y, objR * 0.9, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1.2; ctx.stroke();
    } else {
      let fill = col[o.kind] || '#eab308';
      if (o.kind === 'door') fill = o.locked ? (o.color === 'red' ? '#f87171' : '#60a5fa') : '#4ade80';
      else if (o.kind === 'key') fill = o.color === 'red' ? '#f87171' : '#60a5fa';
      ctx.fillStyle = fill;
      ctx.beginPath(); ctx.arc(x, y, objR, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = '#e5e7eb'; ctx.font = `bold ${lblPx}px monospace`; ctx.textAlign = 'center';
    ctx.fillText(o.name, x, y + objR + lblPx);
  });
  const agR = Math.max(8, cell * 0.30);
  [[frame.brain_a, '#34d399', 'A'], [frame.brain_b, '#e879f9', 'B']].forEach(([b, clr, lbl]) => {
    const x = ox0 + b.position[0] * cell, y = oy0 + b.position[1] * cell;
    ctx.fillStyle = clr; ctx.beginPath(); ctx.arc(x, y, agR, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#090d16'; ctx.font = `bold ${Math.round(agR * 1.15)}px monospace`; ctx.textAlign = 'center';
    ctx.fillText(lbl, x, y + agR * 0.38);
    if (b.last_speech) {
      ctx.font = `bold ${lblPx}px monospace`;
      const tw = Math.min(mapW * 0.9, ctx.measureText(b.last_speech).width + 12);
      const bh = lblPx + 8;
      const bx = x - tw / 2, by = y - agR - bh - 4;
      ctx.fillStyle = 'rgba(15,23,42,0.92)'; ctx.strokeStyle = clr; ctx.lineWidth = 1.2;
      ctx.fillRect(bx, by, tw, bh); ctx.strokeRect(bx, by, tw, bh);
      ctx.fillStyle = '#f8fafc'; ctx.fillText(b.last_speech, bx + tw / 2, by + bh - 5);
    }
  });
  ctx.restore();
}
function drawBus(frame) {
  const {ctx, W, H} = prepCanvas('bus', 360, 54, true);
  const R = frame.brain_a.order_r || 0.0;
  const samples = Array.isArray(frame.brain_a.wave_samples) ? frame.brain_a.wave_samples : null;
  ctx.strokeStyle = 'rgba(148,163,184,0.22)';
  ctx.lineWidth = 1.0; ctx.beginPath();
  ctx.moveTo(0, H * 0.58); ctx.lineTo(W, H * 0.58); ctx.stroke();
  ctx.strokeStyle = frame.brain_a.phase === 'ENCODE' ? '#38bdf8' : '#a78bfa';
  ctx.lineWidth = 1.8; ctx.beginPath();
  if (samples && samples.length > 1) {
    let maxAbs = 1e-4;
    for (let i = 0; i < samples.length; i++) {
      const a = Math.abs(samples[i] || 0);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = (H * 0.34) / maxAbs;
    for (let i = 0; i < samples.length; i++) {
      const x = (i / (samples.length - 1)) * W;
      const y = H * 0.58 - (samples[i] || 0) * scale;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
  } else {
    ctx.moveTo(0, H * 0.58); ctx.lineTo(W, H * 0.58);
  }
  ctx.stroke();
  const wE = Number(frame.brain_a.wave_energy || 0);
  ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 10px monospace';
  ctx.fillText(`WaveBus M=1024 | ${frame.brain_a.phase} | R=${R.toFixed(2)} | E=${wE.toFixed(2)}`, 8, 13);
}
function drawEye(id, b64, size) {
  const c = document.getElementById(id);
  if (!c || !b64) return;
  const sz = Number(size || 24);
  if (c.width !== sz || c.height !== sz) { c.width = sz; c.height = sz; }
  const ctx = c.getContext('2d');
  const raw = atob(b64);
  const imgData = ctx.createImageData(sz, sz);
  const d = imgData.data;
  for (let i = 0, j = 0; i < raw.length && j < d.length; i += 3, j += 4) {
    d[j] = raw.charCodeAt(i);
    d[j + 1] = raw.charCodeAt(i + 1);
    d[j + 2] = raw.charCodeAt(i + 2);
    d[j + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}
function renderBars(id, b, accent) {
  const d = b.drives;
  document.getElementById(id).innerHTML = `
    <div class="bar">Hunger ${d.hunger.toFixed(2)}<div class="track"><div class="fill" style="width:${d.hunger*100}%;background:#f59e0b"></div></div></div>
    <div class="bar">Thirst ${d.thirst.toFixed(2)}<div class="track"><div class="fill" style="width:${d.thirst*100}%;background:#38bdf8"></div></div></div>
    <div class="bar">Adenosine ${d.adenosine.toFixed(2)}<div class="track"><div class="fill" style="width:${d.adenosine*100}%;background:${accent}"></div></div></div>`;
}
function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
async function poll() {
  if (typeof document !== 'undefined' && document.hidden) return;
  try {
    const r = await fetch('/api/state', {cache:'no-store'});
    if (!r.ok) return;
    const frame = await r.json();
    if (!frame || !frame.step) return;
    lastFrame = frame;
    const lrn = frame.learning || {};
    const modeLbl = (frame.mode || 'autonomous').toUpperCase();
    const gPct = Math.round((lrn.grounded_acc || 0) * 100);
    const ruleLbl = lrn.lever_rule || 'MATCH_COLOR';
    document.getElementById('meta').textContent = `LIVE ${modeLbl} · Step ${frame.step} · ${frame.stage} · ${gPct}% · Doors ${lrn.doors_opened || 0} · Barters ${lrn.barters || 0} · Rule ${ruleLbl} · Rev ${lrn.rule_revisions || 0} · Sleeps ${lrn.sleep_cycles || 0} · Ckpts ${lrn.checkpoints || 0}`;
    document.getElementById('infoA').textContent = `${frame.brain_a.sleep_mode} · DA ${frame.brain_a.da_rpe.toFixed(2)} · ~${Math.round(frame.brain_a.active_bytes/1024)} KiB`;
    document.getElementById('infoB').textContent = `${frame.brain_b.sleep_mode} · DA ${frame.brain_b.da_rpe.toFixed(2)} · ~${Math.round(frame.brain_b.active_bytes/1024)} KiB`;
    document.getElementById('waveInfo').textContent = frame.brain_a.phase;
    const tA = document.getElementById('titleA'); if (tA) tA.textContent = `Marmoset-A · ${frame.brain_a.ganglia.length} Ganglia`;
    const tB = document.getElementById('titleB'); if (tB) tB.textContent = `Marmoset-B · ${frame.brain_b.ganglia.length} Ganglia`;
    const vA = frame.brain_a.vision || {}, vB = frame.brain_b.vision || {};
    if (vA.enabled) {
      drawEye('eyeAL', vA.eye_l, vA.size); drawEye('eyeAR', vA.eye_r, vA.size);
      const el = document.getElementById('visInfoA');
      if (el) el.textContent = `disp=${Number(vA.disparity || 0).toFixed(3)} · vis=${Math.round(Number(vA.acc || 0) * 100)}%`;
      renderEyeTags('visTagsA', vA.probs);
    }
    if (vB.enabled) {
      drawEye('eyeBL', vB.eye_l, vB.size); drawEye('eyeBR', vB.eye_r, vB.size);
      const el = document.getElementById('visInfoB');
      if (el) el.textContent = `disp=${Number(vB.disparity || 0).toFixed(3)} · vis=${Math.round(Number(vB.acc || 0) * 100)}%`;
      renderEyeTags('visTagsB', vB.probs);
    }
    if (!eyesMode.A) drawBrain('brainA', frame.brain_a, '#34d399');
    if (!eyesMode.B) drawBrain('brainB', frame.brain_b, '#e879f9');
    drawRoom(frame);
    drawBus(frame);
    renderBars('barsA', frame.brain_a, '#34d399');
    renderBars('barsB', frame.brain_b, '#e879f9');
    const logEl = document.getElementById('log');
    const dRows = frame.dialogue || [];
    const msRows = frame.milestones || [];
    const newKey = (dRows.length ? (dRows[dRows.length-1].step + ':' + dRows[dRows.length-1].text) : '') + '|' + msRows.length;
    if (newKey !== lastMsgKey) {
      lastMsgKey = newKey;
      const items = [];
      dRows.forEach(m => items.push({kind:'msg', step:m.step, data:m}));
      msRows.forEach(m => items.push({kind:'ms', step:m.step, data:m}));
      items.sort((x, y) => x.step - y.step);
      logEl.innerHTML = items.map(it => {
        if (it.kind === 'ms') {
          return `<div class="milestone-pill">[${String(it.step).padStart(3,'0')}] ${escapeHtml(it.data.text)}</div>`;
        }
        const m = it.data;
        const isH = m.speaker === 'Human';
        const isAdv = m.speaker === 'Advisor';
        const isA = m.speaker.includes('A');
        const cls = isH ? 'h' : (isAdv ? 'adv' : (isA ? 'a' : 'b'));
        const swap = m.deictic_swap && m.deictic_swap !== m.text ? ` · swap: "${escapeHtml(m.deictic_swap)}"` : '';
        return `<div class="bubble-row ${cls}">
          <div class="bubble">${escapeHtml(m.text)}</div>
          <div class="bubble-meta">[${String(m.step).padStart(3,'0')}] ${escapeHtml(m.speaker)} · ${m.stage} · vig=${m.vigilance}${swap}</div>
        </div>`;
      }).join('');
      if (autoScroll) logEl.scrollTop = logEl.scrollHeight;
    }
    document.getElementById('btnPragmatic').classList.toggle('active', Boolean(lrn.pragmatic_only));
    const btnPx = document.getElementById('btnPixels');
    if (btnPx) { btnPx.classList.toggle('active', Boolean(lrn.pixel_only)); btnPx.textContent = lrn.pixel_only ? 'Pixels ONLY' : 'Pixels'; }
    const btnLay = document.getElementById('btnLayout');
    if (btnLay) { btnLay.textContent = (lrn.layout === '4room') ? '2-Room' : '4-Room'; btnLay.classList.toggle('active', lrn.layout === '4room'); }
    const llm = lrn.llm || {};
    const btnAdv = document.getElementById('btnAdvisor');
    if (btnAdv) { btnAdv.classList.toggle('active', Boolean(llm.enabled)); btnAdv.textContent = llm.enabled ? 'Advisor ON' : 'Advisor'; }
    const advLast = llm.last_proposal ? ` · Last: "${escapeHtml(llm.last_proposal)}" [${escapeHtml(llm.last_verdict || '')}]` : '';
    const llmLine = `Advisor(${escapeHtml(llm.model || llm.mode || 'mock')}): ${llm.enabled ? 'ON' : 'OFF'} · Q=${llm.queries || 0} · Recalls=${llm.holon_recalls || 0} · Sleep=${llm.mdl_sleep || 0} · Lies=${llm.rejected_lies || 0} · Unreach=${llm.rejected_unreachable || 0} · Cert=${llm.certified || 0} · T=${(llm.trust ?? 0.75).toFixed(2)}${advLast}`;
    const p4bLine = `Sheaf E=${(lrn.sheaf_energy_a ?? 0).toFixed(2)}/${(lrn.sheaf_energy_b ?? 0).toFixed(2)} · Sleep κ=${(lrn.sleep_kappa_a ?? 0).toFixed(2)}/${(lrn.sleep_kappa_b ?? 0).toFixed(2)} · Glial Byp=${lrn.glial_bypasses || 0}`;
    const lex = lrn.lexicon || {};
    const taughtList = lex.taught || [];
    const certList = lex.certified_memories || [];
    const baseList = lex.base_words || [];
    const taughtHtml = taughtList.length
      ? taughtList.map(it => {
          const c = Number(it.cos_ab ?? 0);
          const cc = c >= 0.85 ? 'cos-hi' : 'cos-mid';
          return `<div class="lex-row"><span><strong>${escapeHtml(it.word)}</strong> <span style="color:#94a3b8">:= ${escapeHtml(it.definition)}</span></span><span class="${cc}">A↔B ${c.toFixed(2)}</span></div>`;
        }).join('')
      : '<div style="color:#64748b;font-size:10.5px;">No custom words taught yet.</div>';
    const certHtml = certList.length
      ? `<div class="lex-chips" style="margin-top:6px;">${certList.map(m => `<span class="mem-pill">${escapeHtml(m.brain)}[ch${m.ch}]: ${escapeHtml(m.hint)}</span>`).join('')}</div>`
      : '<div style="color:#64748b;font-size:10.5px;margin-top:4px;">No certified advisor memories yet.</div>';
    const baseHtml = baseList.length
      ? `<details class="lex-box" id="seedDetails" ${seedOpen ? 'open' : ''}><summary><span>Base Seed Words (${baseList.length})</span><span style="color:#94a3b8">tap to toggle</span></summary><div class="lex-chips">${baseList.map(w => `<span class="lex-chip">${escapeHtml(w)}</span>`).join('')}</div></details>`
      : '';
    const lexSection = `<details class="lex-box" id="lexDetails" ${lexOpen ? 'open' : ''}><summary><span>Lexicon (${taughtList.length} taught · ${certList.length} certified)</span><span style="color:#94a3b8">A↔B align</span></summary><div style="margin-top:4px;">${taughtHtml}</div><div style="margin-top:6px;font-size:10px;color:#c4b5fd;font-weight:700;">Certified Holon Memories (Recall-Before-Wake)</div>${certHtml}${baseHtml}</details>`;
    document.getElementById('stats').innerHTML = `<div class="stat-item"><strong>Phase 5A State</strong> · Map: ${escapeHtml((lrn.layout || '2room').toUpperCase())} · Core: ${escapeHtml((lrn.integrator || 'BAOAB').toUpperCase())}+WK · Vision: ${lrn.pixel_only ? 'PIXEL-ONLY' : 'HYBRID'} · Rule: ${escapeHtml(lrn.lever_rule || 'MATCH_COLOR')} · Rev: ${lrn.rule_revisions || 0} · Switches: ${lrn.switches_activated || 0}<br/><span style="color:#94a3b8;font-size:11px;">Hemi A: ${escapeHtml(lrn.dominant_a || 'LOGIC')} (${(lrn.alpha_logic_a ?? 0.65).toFixed(2)}) · B: ${escapeHtml(lrn.dominant_b || 'LOGIC')} (${(lrn.alpha_logic_b ?? 0.65).toFixed(2)}) · Coh: ${(lrn.callosal_coh_a ?? 0.7).toFixed(2)}/${(lrn.callosal_coh_b ?? 0.7).toFixed(2)} · Creative Wins: ${lrn.creative_breakthroughs || 0}<br/>Glial Tension: A=${(lrn.glial_tension_a ?? 0).toFixed(3)} B=${(lrn.glial_tension_b ?? 0).toFixed(3)} · OOD: ${(lrn.glial_ood_a ?? 0).toFixed(3)}/${(lrn.glial_ood_b ?? 0).toFixed(3)}<br/>Vision S² Disp: A=${(lrn.vision_disparity_a ?? 0).toFixed(3)} B=${(lrn.vision_disparity_b ?? 0).toFixed(3)} · VisAcc: ${Math.round((lrn.vision_acc_a ?? 0)*100)}%/${Math.round((lrn.vision_acc_b ?? 0)*100)}%<br/>${p4bLine}<br/>${llmLine}<br/>Taught: ${lrn.custom_words_taught || 0} · Spoken: ${lrn.custom_words_spoken || 0} · Mode: ${lrn.pragmatic_only ? 'PRAGMATIC' : 'GROUNDED'} (R=${lrn.pragmatic_rewards || 0})<br/>Trust(Human): A=${(lrn.human_trust_a ?? 0.8).toFixed(2)} B=${(lrn.human_trust_b ?? 0.8).toFixed(2)} · Lies: ${lrn.contradictions_caught || 0} · Grad: ${lrn.neurogenesis_graduated || 0} · Sleeps: ${lrn.sleep_cycles || 0}<br/>EvidenceLedger SHA-256: ${lrn.ledger_ok === false ? 'ERROR' : 'OK'} (A=${lrn.ledger_a || 0}, B=${lrn.ledger_b || 0}) · CB-Err ${(lrn.cb_err || 0).toFixed(3)} · RSS ${(lrn.rss_mib ?? 0).toFixed(0)} MiB</span></div>` + [frame.brain_a, frame.brain_b].map(b => {
      const hs = Object.entries(b.holons).map(([k,v]) => `${k}: ${v.channels}ch/${v.spawns}sp`).join(' · ');
      const meanM = (b.ganglia.reduce((acc, g) => acc + g.myelin, 0) / b.ganglia.length).toFixed(3);
      return `<div class="stat-item"><strong>${escapeHtml(b.name)}</strong> (${b.sleep_mode}) · rel=${b.partner_reliability} · mean myelin=${meanM}<br/><span style="color:#94a3b8;font-size:11px;">${escapeHtml(hs)}</span></div>`;
    }).join('') + lexSection;
    const lexEl = document.getElementById('lexDetails');
    if (lexEl) lexEl.addEventListener('toggle', () => { lexOpen = lexEl.open; });
    const seedEl = document.getElementById('seedDetails');
    if (seedEl) seedEl.addEventListener('toggle', () => { seedOpen = seedEl.open; });
  } catch (e) {}
}
setInterval(poll, 450);
if (typeof document !== 'undefined' && document.addEventListener) {
  document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });
}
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
    checkpoint_dir: str | Path | None = None,
    enable_rule_flips: bool = False,
    pragmatic_only: bool = False,
    layout: str | None = None,
    llm_config: object | None = None,
    pixel_only: bool = False,
    async_callosum: bool = True,
):
    """Create a zero-dependency web Observatory HTTP server with private-LAN guard."""
    world = DualMarmosetWorld(
        seed=seed,
        checkpoint_dir=checkpoint_dir,
        enable_rule_flips=enable_rule_flips,
        pragmatic_only=pragmatic_only,
        layout=layout,  # type: ignore[arg-type]
        llm_config=llm_config,  # type: ignore[arg-type]
        pixel_only=pixel_only,
    )
    bus = TelemetryBus(jsonl_path=jsonl_path)
    world_lock = threading.RLock()
    csrf_token = secrets.token_hex(16)
    html_bytes = _WEB_HTML.replace("__HOLOFIELD_CSRF__", csrf_token).encode("utf-8")
    state_flag = {"paused": False, "interval": float(step_interval)}
    callosum_daemon = None
    if async_callosum:
        from holofield.async_callosum import AsyncCallosumWaveDaemon

        callosum_daemon = AsyncCallosumWaveDaemon(seed=seed)
        callosum_daemon.start()

    def _enrich_callosum(frame: Dict[str, object]) -> Dict[str, object]:
        out = dict(frame)
        learning = out.get("learning")
        if isinstance(learning, dict) and "prime_graph_gap" in learning:
            out["prime_graph_gap"] = learning["prime_graph_gap"]
        if callosum_daemon is not None:
            snap = callosum_daemon.read_watch()
            if snap is not None:
                out["async_callosum"] = snap.to_dict()
        return out

    with world_lock:
        bus.publish(_enrich_callosum(world.step()))

    stop_event = threading.Event()

    def _loop() -> None:
        while not stop_event.is_set():
            if auto_step and not state_flag["paused"]:
                with world_lock:
                    bus.publish(_enrich_callosum(world.step()))
            time.sleep(max(0.15, float(state_flag["interval"])))
        if callosum_daemon is not None:
            callosum_daemon.stop()

    worker = threading.Thread(target=_loop, daemon=True)
    worker.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _check_private(self) -> bool:
            client_ip = str(self.client_address[0])
            if not is_private_client(client_ip):
                body = b"403 Forbidden: private LAN or loopback access only\n"
                self.send_response(403)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return False
            return True

        def _check_csrf(self) -> bool:
            sec_fetch = str(self.headers.get("Sec-Fetch-Site", "")).strip().lower()
            if sec_fetch == "cross-site":
                self.send_response(403)
                self.end_headers()
                return False
            origin = str(self.headers.get("Origin", "")).strip()
            host_hdr = str(self.headers.get("Host", "")).strip().lower()
            token = str(self.headers.get("X-Holofield-CSRF", "")).strip()
            if origin:
                orig_netloc = urlparse(origin).netloc.lower()
                if orig_netloc and host_hdr and orig_netloc != host_hdr:
                    self.send_response(403)
                    self.end_headers()
                    return False
                if not secrets.compare_digest(token, csrf_token):
                    self.send_response(403)
                    self.end_headers()
                    return False
            elif token and not secrets.compare_digest(token, csrf_token):
                self.send_response(403)
                self.end_headers()
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_private():
                return
            if self.path.startswith("/api/state"):
                payload = bus.latest()
                if callosum_daemon is not None:
                    snap = callosum_daemon.read_watch()
                    if snap is not None:
                        payload["async_callosum"] = snap.to_dict()
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            data = html_bytes
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_private() or not self._check_csrf():
                return
            parsed_url = urlparse(self.path)
            qs = parse_qs(parsed_url.query)
            if parsed_url.path == "/api/chat":
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 2048:
                    err = json.dumps({"ok": False, "reason": "INVALID_BODY_SIZE"}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                try:
                    req = json.loads(self.rfile.read(length).decode("utf-8"))
                    text = str(req.get("text", ""))
                    target = str(req.get("target", "both"))
                except Exception:
                    err = json.dumps({"ok": False, "reason": "INVALID_JSON"}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                with world_lock:
                    res = world.human_say(text, target=target)  # type: ignore[arg-type]
                    if res.get("ok"):
                        latest = dict(bus.latest() or {})
                        if latest:
                            latest["dialogue"] = list(world.dialogue_log[-24:])
                            latest["milestones"] = list(world.milestones[-6:])
                            if isinstance(latest.get("learning"), dict):
                                lrn = dict(latest["learning"])
                                lrn["ledger_a"] = len(world.brain_a.evidence_ledger)
                                lrn["ledger_b"] = len(world.brain_b.evidence_ledger)
                                lrn["ledger_ok"] = (
                                    world.brain_a.evidence_ledger.verify_chain_fast()[0]
                                    and world.brain_b.evidence_ledger.verify_chain_fast()[0]
                                )
                                latest["learning"] = lrn
                            bus.publish(latest)
                body = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            cmd = (qs.get("cmd") or [""])[0]
            val = (qs.get("val") or [""])[0]
            with world_lock:
                if cmd == "toggle":
                    state_flag["paused"] = not state_flag["paused"]
                elif cmd == "step":
                    bus.publish(world.step())
                elif cmd == "fast50":
                    bus.publish(world.fast_train(50))
                elif cmd == "reset":
                    bus.publish(world.reset_to_d0())
                elif cmd == "teach":
                    world.teach_d6()
                    bus.publish(world.step())
                elif cmd == "flip_rule":
                    world.flip_lever_rule()
                    bus.publish(world.step())
                elif cmd == "pragmatic":
                    world.pragmatic_only = not world.pragmatic_only
                    bus.publish(world.step())
                elif cmd == "layout":
                    nxt = "2room" if world.layout == "4room" else "4room"
                    world.switch_layout(nxt)  # type: ignore[arg-type]
                    bus.publish(world.step())
                elif cmd == "advisor":
                    world.llm_bridge.set_enabled(not world.llm_bridge.cfg.enabled)
                    bus.publish(world.step())
                elif cmd == "pixel_only":
                    world.pixel_only = not world.pixel_only
                    bus.publish(world.step())
                elif cmd == "save":
                    world.save_checkpoint()
                    body = json.dumps(
                        {
                            "ok": True,
                            "checkpoints": world.checkpoint_count,
                            "paused": state_flag["paused"],
                            "interval": state_flag["interval"],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                elif cmd == "speed":
                    if val == "fast":
                        state_flag["interval"] = 0.25
                    elif val == "slow":
                        state_flag["interval"] = 1.60
                    else:
                        state_flag["interval"] = float(step_interval)
            body = json.dumps(
                {"ok": True, "paused": state_flag["paused"], "interval": state_flag["interval"]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def server_close(self) -> None:
            stop_event.set()
            if callosum_daemon is not None:
                callosum_daemon.stop()
            super().server_close()

    server = ReusableThreadingHTTPServer((host, port), Handler)
    server.stop_event = stop_event  # type: ignore[attr-defined]
    server.world = world  # type: ignore[attr-defined]
    server.bus = bus  # type: ignore[attr-defined]
    server.world_lock = world_lock  # type: ignore[attr-defined]
    server.csrf_token = csrf_token  # type: ignore[attr-defined]
    server.callosum_daemon = callosum_daemon  # type: ignore[attr-defined]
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
        "visual_v1_left": "L-V1 (S2)",
        "visual_v1_right": "R-V1 (S2)",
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
    parser.add_argument("--web", action="store_true", help="Launch browser HTML5 Observatory")
    parser.add_argument("--lan", action="store_true", help="Serve --web on private LAN (0.0.0.0, RFC-1918/loopback only)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host for --web (default 127.0.0.1)")
    parser.add_argument("--interval", type=float, default=0.7, help="Seconds per simulation step in --web")
    parser.add_argument("--snapshot", type=str, default="", help="Render headless PNG snapshot to path")
    parser.add_argument("--steps", type=int, default=48, help="Simulation steps for --tui / --snapshot")
    parser.add_argument("--delay", type=float, default=0.20, help="Delay seconds per step in --tui")
    parser.add_argument("--port", type=int, default=8765, help="Port for --web server")
    parser.add_argument("--checkpoint-dir", type=str, default="", help="Optional 0o600 NVMe checkpoint & EvidenceLedger dir")
    parser.add_argument("--rule-flips", action="store_true", help="Enable periodic MATCH_COLOR <-> INVERT_COLOR rule reversals")
    parser.add_argument("--pragmatic-only", action="store_true", help="Pure pragmatic language rewards (zero perceptual-target grading)")
    parser.add_argument("--pixel-only", action="store_true", help="Drive perception strictly from binocular 24x24 RGB eyes (zero symbolic coordinates)")
    parser.add_argument("--async-callosum", action="store_true", default=True, help="Enable non-blocking async GPU Callosum Wave Daemon + SeqLock telemetry (default: on)")
    parser.add_argument("--no-async-callosum", dest="async_callosum", action="store_false", help="Disable async GPU Callosum Wave Daemon")
    parser.add_argument("--world", type=str, choices=("2room", "4room", "3d"), default="", help="Optional room layout override (2room, 4room, or 3d portal)")
    parser.add_argument("--troop", type=int, default=4, help="Number of marmosets in --world 3d (2..6, default 4: Momo, Pip, Kiki, Luna)")
    parser.add_argument("--eye-size", type=int, default=64, help="Stereo eye resolution in --world 3d (32 or 64)")
    parser.add_argument("--day-length", type=float, default=900.0, help="Circadian day/night cycle length in seconds (default 900 = 15 min)")
    parser.add_argument("--llm-mock", action="store_true", help="Enable offline deterministic mock Qwen advisor")
    parser.add_argument("--llm-url", type=str, default="", help="Optional OpenAI-compatible local LLM base URL (e.g. http://127.0.0.1:11434/v1)")
    parser.add_argument("--llm-model", type=str, default="qwen2.5:7b", help="Model name for --llm-url")
    parser.add_argument("--jsonl", type=str, default="", help="Optional 0o600 JSONL telemetry output path")
    parser.add_argument("--seed", type=int, default=20261227, help="Base deterministic seed")
    args = parser.parse_args(argv)

    jsonl = args.jsonl or None
    if args.snapshot:
        out = render_snapshot_png(args.snapshot, steps=args.steps, seed=args.seed, jsonl_path=jsonl)
        print(f"Saved Observatory PNG snapshot to {out}")
        return
    if args.web:
        bind_host = "0.0.0.0" if args.lan else args.host
        ckpt_dir = args.checkpoint_dir or None
        llm_cfg = None
        if args.llm_mock or args.llm_url:
            from holofield.llm_bridge import LLMBridgeConfig

            llm_cfg = LLMBridgeConfig(
                enabled=True,
                base_url=args.llm_url,
                model=args.llm_model,
            )
        if args.world == "3d":
            from holofield.portal3d import create_3d_portal_server

            srv = create_3d_portal_server(
                host=bind_host,
                port=args.port,
                seed=args.seed,
                step_interval=min(float(args.interval), 0.14),
                checkpoint_dir=ckpt_dir,
                enable_rule_flips=args.rule_flips,
                pragmatic_only=args.pragmatic_only,
                llm_config=llm_cfg,
                troop_size=max(2, min(6, int(args.troop))),
                eye_size=int(args.eye_size),
                day_length_sec=float(args.day_length),
            )
            display_ip = detect_lan_ip() if bind_host == "0.0.0.0" else bind_host
            print(f"Holofield 3D Portal live at http://{display_ip}:{args.port}/ (private LAN/loopback only, Ctrl+C to stop)")
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                if ckpt_dir is not None:
                    srv.portal.brain_world.save_checkpoint()  # type: ignore[attr-defined]
                srv.stop_event.set()  # type: ignore[attr-defined]
                srv.server_close()
            return
        srv = create_web_server(
            host=bind_host,
            port=args.port,
            seed=args.seed,
            jsonl_path=jsonl,
            step_interval=args.interval,
            checkpoint_dir=ckpt_dir,
            enable_rule_flips=args.rule_flips,
            pragmatic_only=args.pragmatic_only,
            layout=(args.world or None),
            llm_config=llm_cfg,
            pixel_only=args.pixel_only,
            async_callosum=bool(args.async_callosum),
        )
        display_ip = detect_lan_ip() if bind_host == "0.0.0.0" else bind_host
        print(f"Holofield Observatory live at http://{display_ip}:{args.port}/ (private LAN/loopback only, Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if ckpt_dir is not None:
                srv.world.save_checkpoint()  # type: ignore[attr-defined]
            srv.stop_event.set()  # type: ignore[attr-defined]
            srv.server_close()
        return
    run_tui(steps=args.steps, delay=args.delay, jsonl_path=jsonl, seed=args.seed)


if __name__ == "__main__":
    main()
