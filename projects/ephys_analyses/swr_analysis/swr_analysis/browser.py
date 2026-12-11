"""A self-contained HTML page for inspecting every online detection of a session by eye: all contacts raw
and at 150–250 Hz, the stimulus, the offline methods that found the same event, and a verdict per event
(kept in the browser, exported as CSV). No server, no external files: open the HTML in any browser."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .compare import match_online
from .session import Session
from .responses import CGRID, local_csd
from .signal import bandpass, fill_gap, ripple_band

DISPLAY_HZ = 2000.0
PROFILE_MS = (-10.0, 40.0)        # the stretch the laminar profiles are measured over, from the detection
CSD_WIN_UM = 100.0                # the ripple field changes over a short distance: fit within ±100 µm
CSD_ZOOM_MS = 40.0                # the CSD panel shows ±this around the detection


def _events(s: Session, half_ms: float, max_events: int | None):
    c = s.cfg["detection"]
    det = s.online.detections[:max_events] if max_events else s.online.detections
    found = {m: match_online(det, s.offline[m], c.get("match_before_ms", 20.0), c.get("match_after_ms", 20.0))[0] for m in "ABCDE"}
    fs = s.rec.fs
    step = int(round(fs / DISPLAY_HZ))
    h, pad = int(half_ms / 1000 * fs), int(0.1 * fs)
    st = s.cfg["stimulation"]
    b0, b1 = st.get("blank_ms", [-1.0, 5.0])
    short = s.online.stim_width_ms <= float(st.get("blank_max_width_ms", 5.0))
    blanks = np.c_[s.online.stim_on[short] + b0 / 1000, s.online.stim_off[short] + b1 / 1000] if short.any() else np.zeros((0, 2))
    out, raw_b, rip_b, csd_b = [], [], [], []
    g = s.good; zg, sg = s.lay.z[g], s.lay.col[g].astype(float)
    P, W = int(0.4 * s.fs), int(half_ms / 1000 * s.fs)
    w0, w1 = int(PROFILE_MS[0] / 1000 * s.fs), int(PROFILE_MS[1] / 1000 * s.fs)
    bl0, bl1 = int(0.25 * s.fs), int(0.15 * s.fs)
    nan = lambda v: [None if not np.isfinite(x) else round(float(x), 2) for x in v]
    for i, d in enumerate(det):
        k = int(s.rec.index_of(d))
        Y = s.rec.block(k - h - pad, k + h + pad, s.lay.names).T
        if Y.shape[1] < 2 * (h + pad):
            continue
        Yb, spans = Y.copy(), []
        for a, b in blanks[(blanks[:, 1] > d - half_ms / 1000 - 0.1) & (blanks[:, 0] < d + half_ms / 1000 + 0.1)]:
            j0 = int(round((a - d) * fs)) + h + pad; j1 = int(round((b - d) * fs)) + h + pad
            fill_gap(Yb, j0, j1, int(fs / 1000), axis=1)
            spans.append([round((a - d) * 1000, 2), round((b - d) * 1000, 2)])
        R = ripple_band(Yb, fs, 150, 250, axis=-1)
        # laminar view from the decimated signal (stimulus artefacts already filled there)
        ii = int(s.at(d))
        if ii - P < 0 or ii + P >= s.t.size:
            continue
        L = bandpass(s.X[:, ii - P:ii + P + 1].astype(float), s.fs, 1.0, 40.0, axis=-1)
        L = L - L[:, P - bl0:P - bl1].mean(1, keepdims=True)
        sw = L[:, P + w0:P + w1 + 1].mean(1); sw[~g] = np.nan
        rp = s.E[:, ii + w0:ii + w1 + 1].max(1) / np.maximum(s.cen, 1e-9); rp[~g] = np.nan
        # CSD of the 150–250 Hz signal at the display rate (full-rate band-pass, artefact filled)
        Rd = R[:, slice(pad, pad + 2 * h, step)]
        C = local_csd(Rd[g], zg, sg, CSD_WIN_UM)
        k0 = int(round((half_ms + PROFILE_MS[0]) / 1000 * DISPLAY_HZ)); k1 = int(round((half_ms + PROFILE_MS[1]) / 1000 * DISPLAY_HZ))
        cp = np.sqrt(np.mean(C[:, k0:k1] ** 2, 1))
        csd_b.append(C)
        Y = Y - np.median(Y, 1, keepdims=True)
        sl = slice(pad, pad + 2 * h, step)
        raw_b.append(Y[:, sl]); rip_b.append(R[:, sl])
        out.append(dict(n=i + 1, t=round(float(d - s.t[0]), 3), stim=bool(s.online.stimulated[i]),
                        lat=None if not s.online.stimulated[i] else round(float(s.online.stim_latency_ms[i]), 2),
                        found="".join(m for m in "ABCDE" if found[m][i] >= 0), blank=spans,
                        rest=bool(s.rest[s.at(d)]), theta=bool(s.theta[s.at(d)]),
                        prof=dict(rip=nan(rp), sw=nan(sw), csd=nan(cp))))
    raw = np.stack(raw_b); rip = np.stack(rip_b); csd = np.stack(csd_b)
    q_raw = max(np.percentile(np.abs(raw), 99.9) / 30000, 1e-3)
    q_rip = max(np.percentile(np.abs(rip), 99.9) / 30000, 1e-3)
    q_csd = max(np.nanpercentile(np.abs(csd), 99.9) / 30000, 1e-3)
    csd_i = np.where(np.isfinite(csd), (csd / q_csd).clip(-32767, 32767), -32768).astype("<i2")   # −32768 = no estimate
    return (out, (raw / q_raw).clip(-32767, 32767).astype("<i2"), (rip / q_rip).clip(-32767, 32767).astype("<i2"),
            csd_i, q_raw, q_rip, q_csd)


def write_browser(s: Session, path: Path, half_ms: float = 150.0, max_events: int | None = None) -> Path:
    ev, raw, rip, csd, q_raw, q_rip, q_csd = _events(s, half_ms, max_events)
    meta = dict(session=s.label, folder=s.folder.name, notes=s.notes, names=s.lay.names, z=s.lay.z.tolist(),
                good=s.good.tolist(), online_contact=s.cfg["detection"]["online_contact"],
                layer=s.cfg["detection"]["layer"], fs=DISPLAY_HZ, half_ms=half_ms, n_samples=int(raw.shape[2]),
                q_raw=q_raw, q_rip=q_rip, q_csd=q_csd, csd_grid=CGRID.tolist(), csd_n=int(csd.shape[2]), csd_zoom_ms=CSD_ZOOM_MS,
                profile_ms=list(PROFILE_MS), events=ev,
                methods={"A": "NSS 120–200", "B": "NSS 150–250", "C": "consensus", "D": "laminar", "E": "sharp wave"})
    html = TEMPLATE.replace("/*META*/", json.dumps(meta)) \
                   .replace("/*RAW*/", base64.b64encode(raw.tobytes()).decode()) \
                   .replace("/*RIP*/", base64.b64encode(rip.tobytes()).decode()) \
                   .replace("/*CSD*/", base64.b64encode(csd.tobytes()).decode())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SWR event browser</title>
<style>
:root { --bg:#f6f7f8; --fg:#1c2328; --muted:#5d6a73; --rule:#d9dee2; --panel:#ffffff; --trace:#1c2328; --bad:#c2622d;
        --mark:#1f6aa5; --stim:#c0392b; --yes:#2e7d4f; --no:#b03a2e; --maybe:#b7791f; }
@media (prefers-color-scheme: dark) { :root { --bg:#12171b; --fg:#e4e9ec; --muted:#9aa7b0; --rule:#2c363d; --panel:#1a2126;
        --trace:#dfe6ea; --bad:#e0895a; --mark:#6fb0e3; --stim:#ff6b5b; --yes:#5cc28a; --no:#ef7a6d; --maybe:#e0b04f; color-scheme: dark; } }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui, sans-serif; }
header { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; padding:10px 16px; border-bottom:1px solid var(--rule); background:var(--panel); position:sticky; top:0; }
h1 { font-size:16px; margin:0; } .muted { color:var(--muted); } .mono { font-family:ui-monospace, monospace; font-variant-numeric:tabular-nums; }
button { font:inherit; padding:5px 10px; border:1px solid var(--rule); border-radius:5px; background:var(--panel); color:var(--fg); cursor:pointer; }
button:focus-visible { outline:2px solid var(--mark); outline-offset:1px; }
button.v-yes[aria-pressed=true] { background:var(--yes); color:#fff; } button.v-no[aria-pressed=true] { background:var(--no); color:#fff; }
button.v-maybe[aria-pressed=true] { background:var(--maybe); color:#fff; }
main { display:grid; grid-template-columns:1fr 1fr 0.85fr 0.75fr; gap:10px; padding:10px 16px; }
.plot { position:relative; background:var(--panel); border:1px solid var(--rule); border-radius:6px; height:calc(100vh - 150px); min-height:420px; }
.plot canvas { position:absolute; inset:0; width:100%; height:100%; }
.cap { position:absolute; top:4px; left:8px; font-size:12px; color:var(--muted); }
footer { padding:0 16px 12px; color:var(--muted); font-size:12.5px; }
input[type=range] { width:120px; }
@media (max-width: 1200px) { main { grid-template-columns:1fr 1fr; } .plot { height:80vh; } }
@media (max-width: 700px) { main { grid-template-columns:1fr; } }
</style></head><body>
<header>
  <h1 id="title"></h1>
  <span class="mono" id="info"></span>
  <span><button id="prev" aria-label="previous event">‹</button> <span class="mono" id="pos"></span> <button id="next" aria-label="next event">›</button></span>
  <span>verdict: <button class="v-yes" data-v="swr">1 SWR</button> <button class="v-no" data-v="no">2 not</button> <button class="v-maybe" data-v="unsure">3 unsure</button></span>
  <label>gain <input id="gain" type="range" min="-3" max="3" step="0.25" value="0"></label>
  <label><input id="unjudged" type="checkbox"> skip judged</label>
  <button id="export">Export CSV</button>
  <span class="muted mono" id="tally"></span>
</header>
<main>
  <div class="plot"><canvas id="c1"></canvas><div class="cap">raw (median removed)</div></div>
  <div class="plot"><canvas id="c2"></canvas><div class="cap">150–250 Hz (shaded: artefact filled)</div></div>
  <div class="plot"><canvas id="c3"></canvas><div class="cap">CSD of 150–250 Hz, ±40 ms (sink blue, source red)</div></div>
  <div class="plot"><canvas id="c4"></canvas><div class="cap" id="profcap">laminar profiles</div></div>
</main>
<footer id="foot"></footer>
<script>
const M = /*META*/;
function dec(b64){ const s=atob(b64), u=new Uint8Array(s.length); for(let i=0;i<s.length;i++) u[i]=s.charCodeAt(i); return new Int16Array(u.buffer); }
const RAW = dec("/*RAW*/"), RIP = dec("/*RIP*/"), CSD = dec("/*CSD*/");
const NC = M.names.length, NS = M.n_samples, KEY = "swr-verdicts:" + M.folder;
let i = 0, verdicts = {};
try { verdicts = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(verdicts)); } catch (e) {} };
document.getElementById("title").textContent = `${M.session} · ${M.events.length} online detections`;
document.getElementById("foot").textContent = `${M.folder}. ${M.notes} Blue lane: the online contact (${M.online_contact}); orange labels: contacts left out. Dashed: detection; red: stimulus. CSD of the 150–250 Hz signal on the good contacts (quadratic in depth plus a column term within ±100 µm; grey = no estimate: heights without good contacts on both sides). Profiles over the outlined stretch: ripple-band envelope over its rest median, the 1–40 Hz deflection (sharp wave), and the RMS of the ripple-band CSD. Keys: ← → step, 1/2/3 verdict, + − gain. Offline: ` + Object.entries(M.methods).map(([k,v])=>`${k} ${v}`).join(", ") + ".";
function css(n){ return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
function draw(cv, data, q, gainMul, shade){
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = r.width * dpr; cv.height = r.height * dpr;
  const g = cv.getContext("2d"); g.setTransform(dpr,0,0,dpr,0,0); g.clearRect(0,0,r.width,r.height);
  const L = 92, R = 8, T = 22, B = 36, W = r.width - L - R, H = r.height - T - B, lane = H / NC;
  const off = i * NC * NS, ev = M.events[i];
  // scale: median 98th percentile across good lanes = one lane
  const amps = [];
  for (let c = 0; c < NC; c++) { if (!M.good[c]) continue; const a = []; for (let k = 0; k < NS; k++) a.push(Math.abs(data[off + c*NS + k])); a.sort((x,y)=>x-y); amps.push(a[Math.floor(a.length*0.98)]); }
  amps.sort((x,y)=>x-y); const ref = amps[Math.floor(amps.length/2)] || 1;
  const sc = lane / ref * Math.pow(2, +document.getElementById("gain").value) * gainMul;
  const x = k => L + k / (NS - 1) * W, t2x = ms => L + (ms + M.half_ms) / (2 * M.half_ms) * W;
  if (shade) for (const [a, b] of ev.blank || []) { g.fillStyle = css("--rule"); g.fillRect(t2x(a), T, Math.max(t2x(b) - t2x(a), 1), H); }
  g.strokeStyle = css("--rule"); g.lineWidth = 1; g.beginPath(); g.moveTo(t2x(0), T); g.lineTo(t2x(0), T + H); g.setLineDash([4,3]); g.stroke(); g.setLineDash([]);
  if (ev.stim) { g.strokeStyle = css("--stim"); g.beginPath(); g.moveTo(t2x(ev.lat), T); g.lineTo(t2x(ev.lat), T + H); g.stroke(); }
  g.font = "10px ui-monospace, monospace"; g.textAlign = "right"; g.textBaseline = "middle";
  for (let c = 0; c < NC; c++) {
    const y0 = T + (c + 0.5) * lane, name = M.names[c];
    g.fillStyle = M.good[c] ? css("--muted") : css("--bad"); g.fillText(`${name} ${M.z[c]}`, L - 4, y0);
    g.strokeStyle = name === M.online_contact ? css("--mark") : (M.good[c] ? css("--trace") : css("--bad"));
    g.lineWidth = name === M.online_contact ? 1.1 : 0.7; g.beginPath();
    for (let k = 0; k < NS; k++) { const v = Math.max(-1.6*lane, Math.min(1.6*lane, data[off + c*NS + k] * sc)); k ? g.lineTo(x(k), y0 - v) : g.moveTo(x(k), y0 - v); }
    g.stroke();
  }
  g.fillStyle = css("--muted"); g.textAlign = "center"; g.textBaseline = "top";
  for (const ms of [-M.half_ms, -M.half_ms/2, 0, M.half_ms/2, M.half_ms]) { g.textAlign = ms === -M.half_ms ? "left" : ms === M.half_ms ? "right" : "center"; g.fillText(`${ms} ms`, t2x(ms), T + H + 4); }
  g.textAlign = "right"; g.fillText(`${(ref * q / Math.pow(2, +document.getElementById("gain").value) / gainMul).toFixed(0)} µV per lane`, L + W, T + H + 18);
}
function geom(cv){
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = r.width * dpr; cv.height = r.height * dpr;
  const g = cv.getContext("2d"); g.setTransform(dpr,0,0,dpr,0,0); g.clearRect(0,0,r.width,r.height);
  return {g, w: r.width, h: r.height};
}
// heights → the same vertical positions as the lanes of the trace panels (contacts are 25 µm apart, top first)
function yOf(h, T, lane){ return T + ((M.z[0] - h) / 25 + 0.5) * lane; }
function rdbu(v){ // −1 blue … 0 white … +1 red
  const a = [33,102,172], m = [247,247,247], b = [178,24,43], t = Math.max(-1, Math.min(1, v));
  const p = t < 0 ? a : b, f = Math.abs(t);
  return [0,1,2].map(k => Math.round(m[k] + (p[k] - m[k]) * f));
}
function drawCSD(){
  const {g, w, h} = geom(document.getElementById("c3"));
  const L = 8, R = 8, T = 22, B = 36, W = w - L - R, H = h - T - B, lane = H / NC;
  const G = M.csd_grid, n = M.csd_n, off = i * G.length * n, Z = M.csd_zoom_ms;
  // only ±Z ms are drawn: a ripple cycle is ~5 ms, too narrow to read over the traces' full window
  const c0 = Math.round((M.half_ms - Z) / (2 * M.half_ms) * (n - 1)), c1 = Math.round((M.half_ms + Z) / (2 * M.half_ms) * (n - 1)), nz = c1 - c0 + 1;
  let mx = 0; for (let r = 0; r < G.length; r++) for (let c = c0; c <= c1; c++) { const v = CSD[off + r * n + c]; if (v !== -32768) mx = Math.max(mx, Math.abs(v)); }
  mx = mx || 1;
  const img = g.createImageData(nz, G.length);
  for (let r = 0; r < G.length; r++) for (let c = 0; c < nz; c++) {
    const v = CSD[off + r * n + c0 + c], p = (r * nz + c) * 4;
    if (v === -32768) { img.data[p] = img.data[p+1] = img.data[p+2] = 200; img.data[p+3] = 90; continue; }
    const [cr, cg, cb] = rdbu(v / mx); img.data[p] = cr; img.data[p+1] = cg; img.data[p+2] = cb; img.data[p+3] = 255;
  }
  const off2 = document.createElement("canvas"); off2.width = nz; off2.height = G.length; off2.getContext("2d").putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false;
  const yTop = yOf(G[0], T, lane) - lane / 2, yBot = yOf(G[G.length - 1], T, lane) + lane / 2;
  // grid rows run from 0 µm upward: flip so the top of the image is the shallowest height
  g.save(); g.translate(0, yTop + yBot); g.scale(1, -1); g.drawImage(off2, L, yTop, W, yBot - yTop); g.restore();
  const t2x = ms => L + (Math.max(-Z, Math.min(Z, ms)) + Z) / (2 * Z) * W, ev = M.events[i];
  g.strokeStyle = css("--fg"); g.globalAlpha = 0.5; g.setLineDash([4,3]); g.beginPath(); g.moveTo(t2x(0), T); g.lineTo(t2x(0), T + H); g.stroke(); g.setLineDash([]);
  g.globalAlpha = 1; g.strokeStyle = css("--muted"); g.strokeRect(t2x(M.profile_ms[0]), T, t2x(M.profile_ms[1]) - t2x(M.profile_ms[0]), H);
  if (ev.stim) { g.strokeStyle = css("--stim"); g.beginPath(); g.moveTo(t2x(ev.lat), T); g.lineTo(t2x(ev.lat), T + H); g.stroke(); }
  g.fillStyle = css("--muted"); g.font = "10px ui-monospace, monospace"; g.textAlign = "center"; g.textBaseline = "top";
  for (const ms of [-Z, -Z / 2, 0, Z / 2, Z]) { g.textAlign = ms === -Z ? "left" : ms === Z ? "right" : "center"; g.fillText(`${ms} ms`, t2x(ms), T + H + 4); }
  g.textAlign = "right"; g.fillText(`colour ±${(mx * M.q_csd).toFixed(0)} µV/mm²`, L + W, T + H + 18);
}
function drawProfiles(){
  const {g, w, h} = geom(document.getElementById("c4"));
  const T = 22, B = 36, H = h - T - B, lane = H / NC, gap = 10, pw = (w - 8 - 2 * gap) / 3, ev = M.events[i];
  const sets = [["ripple ×rest", ev.prof.rip, M.z, css("--mark"), false], ["1–40 Hz µV", ev.prof.sw, M.z, css("--fg"), true],
                ["ripple CSD rms", ev.prof.csd, M.csd_grid, css("--stim"), false]];
  document.getElementById("profcap").textContent = `laminar profiles, ${M.profile_ms[0]} to +${M.profile_ms[1]} ms`;
  g.font = "10px ui-monospace, monospace";
  sets.forEach(([name, v, hs, col, sym], k) => {
    const x0 = 4 + k * (pw + gap), vals = v.filter(x => x !== null);
    if (!vals.length) return;
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (sym) { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1; lo = -m; hi = m; } else if (name.startsWith("ripple ×")) { lo = Math.min(lo, 1); hi = Math.max(hi, 1); } else { lo = 0; }
    const X = x => x0 + (x - lo) / (hi - lo || 1) * pw;
    g.strokeStyle = css("--rule"); g.beginPath(); const ref = sym ? 0 : name.startsWith("ripple ×") ? 1 : 0; g.moveTo(X(ref), T); g.lineTo(X(ref), T + H); g.stroke();
    g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 1.4; g.beginPath(); let started = false;
    v.forEach((x, j) => { if (x === null) { started = false; return; } const yy = yOf(hs[j], T, lane);
      started ? g.lineTo(X(x), yy) : g.moveTo(X(x), yy); started = true; });
    g.stroke();
    v.forEach((x, j) => { if (x !== null) { g.beginPath(); g.arc(X(x), yOf(hs[j], T, lane), 2, 0, 7); g.fill(); } });
    g.fillStyle = css("--muted"); g.textAlign = "center"; g.textBaseline = "top"; g.fillText(name, x0 + pw / 2, T + H + 4);
    g.fillText(`${lo.toFixed(sym ? 0 : 1)} … ${hi.toFixed(sym ? 0 : 1)}`, x0 + pw / 2, T + H + 18);
  });
}
function render(){
  const ev = M.events[i];
  document.getElementById("pos").textContent = `${i + 1} / ${M.events.length}`;
  document.getElementById("info").textContent = `#${ev.n} · ${ev.t.toFixed(2)} s · ${ev.stim ? "stimulated +" + ev.lat + " ms" : "not stimulated"} · ${ev.rest ? "rest" : ev.theta ? "theta" : "other state"} · offline ${ev.found || "—"}`;
  for (const b of document.querySelectorAll("[data-v]")) b.setAttribute("aria-pressed", verdicts[ev.n] === b.dataset.v);
  const n = Object.values(verdicts); document.getElementById("tally").textContent = `judged ${n.length}: SWR ${n.filter(v=>v==="swr").length}, not ${n.filter(v=>v==="no").length}, unsure ${n.filter(v=>v==="unsure").length}`;
  draw(document.getElementById("c1"), RAW, M.q_raw, 1, false); draw(document.getElementById("c2"), RIP, M.q_rip, 1, true);
  drawCSD(); drawProfiles();
}
function step(d){ let j = i; do { j = Math.max(0, Math.min(M.events.length - 1, j + d)); } while (document.getElementById("unjudged").checked && verdicts[M.events[j].n] && j > 0 && j < M.events.length - 1 && j !== i); i = j; render(); }
function judge(v){ const n = M.events[i].n; verdicts[n] = verdicts[n] === v ? undefined : v; if (!verdicts[n]) delete verdicts[n]; save(); step(1); }
document.getElementById("prev").onclick = () => step(-1); document.getElementById("next").onclick = () => step(1);
for (const b of document.querySelectorAll("[data-v]")) b.onclick = () => judge(b.dataset.v);
document.getElementById("gain").oninput = render;
document.getElementById("export").onclick = () => {
  const rows = ["n,time_s,stimulated,latency_ms,state,offline,verdict"].concat(M.events.map(e => [e.n, e.t, e.stim, e.lat ?? "", e.rest ? "rest" : e.theta ? "theta" : "other", e.found, verdicts[e.n] || ""].join(",")));
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([rows.join("\n")], {type: "text/csv"}));
  a.download = `verdicts_${M.folder}.csv`; a.click();
};
addEventListener("keydown", e => {
  if (e.key === "ArrowRight") step(1); else if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "1") judge("swr"); else if (e.key === "2") judge("no"); else if (e.key === "3") judge("unsure");
  else if (e.key === "+" || e.key === "=") { const g = document.getElementById("gain"); g.value = +g.value + 0.25; render(); }
  else if (e.key === "-") { const g = document.getElementById("gain"); g.value = +g.value - 0.25; render(); }
});
addEventListener("resize", render);
render();
</script></body></html>
"""
