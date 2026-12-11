"""Closed-loop latency compared across sessions (was notebooks/latency_comparison*.ipynb).

Each saline test feeds an audio test pulse to the headstage, lets the Ripple Detector fire on it and the stimulator
respond; the pulse also goes to a digital input, so every trial has three edges on one clock: the **digital input**,
the **OpenEphys detection time** and the **trigger**. Per session: digital input → detection, detection → trigger
(the wait for the next tick of a 10 ms grid with Windows Audio), and the whole loop; then compared stage by stage,
with Mann–Whitney / Levene between every pair and pooled by the config's `group_keys`.

Config: top-level `max_lat_ms`, `grid_ms`, `stim_merge_ms`, `stim_min_ms`, `group_keys`, `in_pre_ms`/`in_post_ms`,
`raw_pre_ms`/`raw_post_ms`; `[session_defaults]` (stream, show, audio, trigger, stim as [source, line]) and one
`[[sessions]]` per recording (label, path, optional input = [stream, channel], t_range, and any grouping keys).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import stats

from . import common, config
from .common import plt

from dataanalyzer import io as dio  # noqa: E402

DIN, DET, TRG = "digital input", "OpenEphys detection time", "trigger"
STAGES = [("a2t", f"{DIN} → {DET}"), ("t2s", f"{DET} → {TRG}"), ("a2s", f"{DIN} → {TRG}")]
DEFAULTS = dict(max_lat_ms=50.0, grid_ms=10.0, stim_merge_ms=1.0, stim_min_ms=0.0, group_keys=["group"],
                raw_pre_ms=5.0, raw_post_ms=25.0, in_pre_ms=1.0, in_post_ms=6.0)


def params(cfg):
    return common.params(cfg, DEFAULTS)


def rising(ts, source, line, merge_ms=0.0, min_ms=0.0):
    hit = [l for l in ts.ttl if l["source"] == source and l["line"] == line and (l["stream"] or ts.stream) == ts.stream]
    if not hit:
        raise ValueError(f"no {source} TTL{line} on {ts.stream}: {[(l['source'], l['line']) for l in ts.ttl]}")
    on, off = np.sort(hit[0]["on"]), np.sort(hit[0]["off"])
    k = np.searchsorted(off, on, "right")
    end = np.where(k < off.size, off[np.minimum(k, off.size - 1)], on)
    wide = (end - on) * 1000.0 >= min_ms                           # glitches narrower than min_ms are dropped
    on, end = on[wide], end[wide]
    if merge_ms <= 0 or on.size < 2:
        return on
    keep = np.r_[True, on[1:] - end[:-1] > merge_ms / 1000.0]     # a pulse starting within merge_ms of the last one's end joins it
    return on[keep]


def follow(ref_t, ev_t, max_ms):
    """Latency (ms) of the first event after each reference edge, NaN where none follows within max_ms."""
    k = np.searchsorted(ref_t, ev_t, "right") - 1
    lat = np.full(ref_t.size, np.nan)
    for j in np.flatnonzero(k >= 0)[::-1]:
        d = (ev_t[j] - ref_t[k[j]]) * 1000.0
        if d <= max_ms:
            lat[k[j]] = d
    return lat


def grid_check(trig, t2s, grid_ms):
    """Share of detection -> trigger latencies equal (within 0.25 ms) to the wait for the next grid tick of the
    previous trigger's grid (which follows the grid's slow drift against the recording clock)."""
    ok = np.flatnonzero(np.isfinite(t2s))
    s = trig[ok] + t2s[ok] / 1000.0
    wait = np.mod(s[:-1] - trig[ok][1:], grid_ms / 1000.0) * 1000.0
    lat = t2s[ok][1:]
    on_tick = np.abs(lat - wait) < 0.25
    late = np.abs(lat - wait - grid_ms) < 0.25
    off_grid = np.diff(s) * 1000.0 / grid_ms
    return {"wait": wait, "lat": lat, "on_tick": int(on_tick.sum()), "next_tick": int(late.sum()), "n": lat.size,
            "grid_err_ms": float(np.percentile(np.abs(off_grid - np.round(off_grid)) * grid_ms, 95)) if off_grid.size else np.nan}


def input_traces(path, stream, channel, audio, pre_ms, post_ms):
    src = dio.load(path, stream=stream)
    fs = float(src.fs)
    w0, w1 = int(round(pre_ms / 1000 * fs)), int(round(post_ms / 1000 * fs))
    idx = np.searchsorted(src.t, audio, "left")
    ok = np.flatnonzero((idx - w0 >= 0) & (idx + w1 + 1 <= src.n))
    ok = ok[np.abs(src.t[idx[ok] + w1] - src.t[idx[ok] - w0] - (w0 + w1) / fs) < 0.5 / fs]
    X = np.array([src.block(int(i - w0), int(i + w1 + 1), [channel])[:, 0] for i in idx[ok]])
    X -= X[:, :max(w0, 1)].mean(1, keepdims=True)
    return np.arange(-w0, w1 + 1) / fs * 1000.0, X, src.unit(channel), fs, ok


def cut_raw(ts, times, channel, pre_ms, post_ms, base_ms=2.0):
    fs = float(ts.fs)
    r0, r1, nb = int(round(pre_ms / 1000 * fs)), int(round(post_ms / 1000 * fs)), int(round(base_ms / 1000 * fs))
    idx = np.searchsorted(ts.t, times, "left")
    ok = np.flatnonzero((idx - r0 >= 0) & (idx + r1 + 1 <= ts.n))
    ok = ok[np.abs(ts.t[idx[ok] + r1] - ts.t[idx[ok] - r0] - (r0 + r1) / fs) < 0.5 / fs]
    X = np.array([ts.block(int(i - r0), int(i + r1 + 1), [channel])[:, 0] for i in idx[ok]])
    X -= X[:, r0 - nb:r0].mean(1, keepdims=True)
    return np.arange(-r0, r1 + 1) / fs * 1000.0, X


def sessions(cfg) -> list[dict]:
    base = cfg.get("session_defaults", {})
    out = []
    for s in cfg["sessions"]:
        s = {**base, **s}
        s["path"] = config.data(s["path"])
        s.setdefault("input", [s["stream"], s["show"]])
        for k in ("audio", "trigger", "stim", "input"):
            s[k] = tuple(s[k])
        out.append(s)
    return out


def measure(cfg, p) -> list[dict]:
    results = []
    for s in sessions(cfg):
        if not s["path"].is_dir():
            print(f"MISSING, left out: {s['label']} ({s['path']})")
            continue
        ts = dio.load(s["path"], stream=s["stream"])
        audio, trig = rising(ts, *s["audio"]), rising(ts, *s["trigger"])
        stim = rising(ts, *s["stim"], merge_ms=p.stim_merge_ms, min_ms=p.stim_min_ms)
        if s.get("t_range"):
            t0, t1 = s["t_range"]
            audio, trig, stim = (x[(x >= t0) & (x <= t1)] for x in (audio, trig, stim))
        r = dict(s, ts=ts, audio=audio, trig=trig, stim=stim, duration=ts.duration,
                 a2t=follow(audio, trig, p.max_lat_ms), t2s=follow(trig, stim, p.max_lat_ms), a2s=follow(audio, stim, p.max_lat_ms))
        r["grid"] = grid_check(trig, r["t2s"], p.grid_ms)
        r["in_t"], r["in_X"], r["in_unit"], r["in_fs"], r["in_ok"] = input_traces(s["path"], *s["input"], audio, p.in_pre_ms, p.in_post_ms)
        rd = ts.recording_meta.get("processors", {}).get("Ripple Detector", {}).get(ts.stream, {})
        r["detector"] = {k: rd.get(k) for k in ("ripple_input", "detect_mode", "pulse_sds", "pulse_thresh")}
        xml = next(Path(s["path"]).glob("Record Node*/settings.xml"), None)
        m = re.search(r'<AUDIO sampleRate="([\d.]+)" bufferSize="(\d+)" deviceType="([^"]*)"', xml.read_text()) if xml else None
        r["buffer"] = f"{m.group(2)} @ {float(m.group(1)) / 1000:g} kHz = {int(m.group(2)) / float(m.group(1)) * 1000:.2f} ms, {m.group(3)}" if m else None
        results.append(r)
        print(f"{s['label']:40s} {Path(s['path']).name}  {ts.duration:5.0f} s  {DIN} {audio.size}, detections {trig.size}, {TRG}s {stim.size}  "
              f"audio buffer {r['buffer']}  Ripple Detector {r['detector']}"
              + (f"  (kept {s['t_range'][0]:g}–{s['t_range'][1]:g} s)" if s.get("t_range") else ""))
    if not results:
        raise FileNotFoundError("none of this run's sessions were found under the data root (see MISSING above)")
    for i, r in enumerate(results):
        r["color"] = f"C{i}"
    return results


def fig_raw(results, p):
    """Each session's `show` electrode around the digital input, detection and trigger edges, every trial overlaid."""
    align = [("audio", DIN), ("trig", DET), ("stim", TRG)]
    raw = {(r["label"], key): cut_raw(r["ts"], r[key], r["show"], p.raw_pre_ms, p.raw_post_ms) for r in results for key, _ in align}
    lim = max(np.percentile(np.abs(X), 99.5) for _, X in raw.values())
    fig, ax = plt.subplots(len(results), 3, figsize=(15, 3.6 * len(results)), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for i, r in enumerate(results):
        for j, (key, name) in enumerate(align):
            t, X = raw[(r["label"], key)]
            a = ax[i, j]
            a.plot(t, X.T, color=r["color"], lw=0.6, alpha=min(0.3, 15 / len(X)))
            a.axvline(0, color="k", lw=1)
            a.set_ylim(-lim, lim)
            a.set_title(f"{r['label']}: aligned on {name}, {len(X)} trials", fontsize=10)
            if i == len(results) - 1:
                a.set_xlabel(f"time from {name} rising edge (ms)")
        ax[i, 0].set_ylabel(f"{r['show']} ({r['ts'].unit(r['show'])})")
    return fig


def fig_over_session(results):
    """Each stage against time, with its histogram on its side, one latency axis per stage shared by every session."""
    fig = plt.figure(figsize=(15, 3.0 * len(results) * len(STAGES)), layout="constrained")
    gs = fig.add_gridspec(len(STAGES) * len(results), 2, width_ratios=[4, 1])
    for si, (key, name) in enumerate(STAGES):
        vals = [r[key][np.isfinite(r[key])] for r in results]
        lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
        bw = 0.1 if hi - lo < 6 else 0.5
        bins = np.arange(np.floor(lo / bw) * bw, hi + bw, bw)
        pad = 0.05 * (hi - lo)
        for ri, r in enumerate(results):
            row = si * len(results) + ri
            a0 = fig.add_subplot(gs[row, 0])
            a1 = fig.add_subplot(gs[row, 1], sharey=a0)
            ok = np.isfinite(r[key])
            ref = r["audio"] if key.startswith("a") else r["trig"]
            v = r[key][ok]
            a0.plot(ref[ok] - r["ts"].t[0], v, ".", color=r["color"], ms=4)
            a0.axhline(np.median(v), color="C3", lw=1)
            a0.set_ylim(lo - pad, hi + pad)
            a0.set_ylabel("latency (ms)")
            a0.set_title(f"{name} · {r['label']}: {v.mean():.2f} ± {v.std():.2f} ms (median {np.median(v):.2f})", fontsize=10)
            a1.hist(v, bins=bins, orientation="horizontal", color=r["color"], edgecolor="white", lw=0.4)
            a1.axhline(np.median(v), color="C3", lw=1)
            a1.xaxis.get_major_locator().set_params(integer=True)
            a1.tick_params(labelleft=False)
            if row == len(STAGES) * len(results) - 1:
                a0.set_xlabel("time from the start of the recording (s)"); a1.set_xlabel("count")
    return fig


def fig_input_delay(results, p):
    """The detector's input around the digital input, detection time marked; for an LFP input the session's `show`
    electrode is drawn behind it in grey (the LFP timestamps lag what the detector processed)."""
    fig, ax = plt.subplots(len(results), 1, figsize=(12, 3.8 * len(results)), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for a, r in zip(ax[:, 0], results):
        stream, ch = r["input"]
        t_in, X_in = r["in_t"], r["in_X"]
        if (stream, ch) != (r["stream"], r["show"]):
            tb, Xb = cut_raw(r["ts"], r["audio"], r["show"], p.in_pre_ms, p.in_post_ms, base_ms=p.in_pre_ms)
            a.plot(tb, Xb.T, color="0.55", lw=0.5, alpha=min(0.3, 15 / len(Xb)))
            a.plot([], [], color="0.55", label=f"{r['show']} ({r['stream']}, {r['ts'].fs / 1000:g} kHz)")
        a.plot(t_in, X_in.T, color=r["color"], lw=0.6, alpha=min(0.35, 18 / len(X_in)))
        a.plot([], [], color=r["color"], label=f"{ch} ({stream}, {r['in_fs'] / 1000:g} kHz): the detector's input")
        fire = r["a2t"][r["in_ok"]]
        ok = np.isfinite(fire)
        y = [np.interp(f, t_in, x) for f, x in zip(fire[ok], X_in[ok])]
        a.plot(fire[ok], y, "o", color="C3", ms=3, alpha=0.7, label=DET)
        m = np.median(X_in, 0)
        half = t_in[np.argmax(m > 0.5 * m.max())]
        a.axvline(0, color="k", lw=1)
        a.axvline(np.median(fire[np.isfinite(fire)]), color="C3", ls="--", lw=1)
        a.set_title(f"{r['label']}: input reaches half its peak {half:.2f} ms after the {DIN} edge (as recorded); "
                    f"{DET} median {np.median(fire[np.isfinite(fire)]):.2f} ms (dashed)", fontsize=10)
        a.set_ylabel(r["in_unit"]); a.legend(frameon=False, loc="lower left", fontsize=8)
    ax[-1, 0].set_xlim(-p.in_pre_ms, p.in_post_ms)
    ax[-1, 0].set_xlabel(f"time from {DIN} rising edge (ms)")
    return fig


def fmt(v):
    return f"{v.mean():6.2f} ± {v.std():4.2f}  med {np.median(v):5.2f}  [{v.min():5.2f}, {v.max():5.2f}]"


def summary_table(results, p):
    for key, name in STAGES:
        print(f"\n{name} (ms)")
        for r in results:
            v = r[key][np.isfinite(r[key])]
            print(f"  {r['label']:40s} n {v.size:3d}/{r[key].size:3d}   {fmt(v)}")
    print(f"\n{TRG} grid")
    for r in results:
        g = r["grid"]
        print(f"  {r['label']:40s} next tick {g['on_tick']}/{g['n']}, missed one {g['next_tick']}, "
              f"{TRG}s off the {p.grid_ms:g} ms grid by ≤ {g['grid_err_ms']:.3f} ms (95 %)")


def fig_stages(results):
    """Same bins for every session within a stage (outlines), and the cumulative distributions."""
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained")
    for j, (key, name) in enumerate(STAGES):
        vals = [r[key][np.isfinite(r[key])] for r in results]
        lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
        bw = 0.1 if hi - lo < 4 else 0.5
        bins = np.arange(np.floor(lo / bw) * bw, hi + bw, bw)
        for r, v in zip(results, vals):
            c = r["color"]
            ax[0, j].hist(v, bins=bins, histtype="step", lw=1.6, color=c, label=f"{r['label']} (n={v.size})")
            ax[0, j].hist(v, bins=bins, color=c, alpha=0.15)
            ax[0, j].axvline(np.median(v), color=c, ls="--", lw=1)
            x = np.sort(v)
            ax[1, j].step(x, np.arange(1, x.size + 1) / x.size, where="post", color=c, lw=1.6, label=f"{r['label']}: {v.mean():.2f} ± {v.std():.2f}")
        ax[0, j].set_title(name); ax[0, j].set_ylabel("count"); ax[0, j].yaxis.get_major_locator().set_params(integer=True)
        ax[1, j].set_xlabel("latency (ms)"); ax[1, j].set_ylabel("fraction of trials ≤ latency")
        ax[1, j].legend(frameon=False, loc="lower right", fontsize=8)
    ax[0, 0].legend(frameon=False, fontsize=8)
    return fig


def pairwise_tests(results):
    """Mann–Whitney U (medians) and Levene (spread) on each stage for every pair of sessions."""
    for key, name in STAGES:
        print(f"\n{name}")
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                a = results[i][key][np.isfinite(results[i][key])]
                b = results[j][key][np.isfinite(results[j][key])]
                u = stats.mannwhitneyu(a, b, alternative="two-sided")
                lev = stats.levene(a, b)
                print(f"  {results[j]['label']} − {results[i]['label']}: median {np.median(b) - np.median(a):+.3f} ms "
                      f"(Mann–Whitney p = {u.pvalue:.2g}); SD {b.std():.2f} vs {a.std():.2f} ms (Levene p = {lev.pvalue:.2g})")


def fig_detector_saw(results):
    """Detector input around the digital input edge (median, 10–90 %), detection times below."""
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [2, 1]})
    for r in results:
        t, X = r["in_t"], r["in_X"]
        q10, q50, q90 = np.percentile(X, [10, 50, 90], axis=0)
        ax[0].fill_between(t, q10, q90, color=r["color"], alpha=0.2, lw=0)
        ax[0].plot(t, q50, color=r["color"], lw=1.6, label=f"{r['label']}: {r['input'][1]} ({r['in_fs'] / 1000:g} kHz)")
        v = r["a2t"][np.isfinite(r["a2t"])]
        ax[1].hist(v, bins=np.arange(-1, 6.05, 0.1), color=r["color"], alpha=0.5, label=r["label"])
    ax[0].axvline(0, color="k", lw=1); ax[1].axvline(0, color="k", lw=1)
    ax[0].set_ylabel(results[0]["in_unit"]); ax[0].legend(frameon=False, loc="upper right")
    ax[0].set_title(f"detector input around the {DIN} edge (median, 10–90 %)")
    ax[1].set_xlabel(f"time from {DIN} rising edge (ms)"); ax[1].set_ylabel("detections")
    ax[1].set_title(DET); ax[1].legend(frameon=False)
    ax[1].set_xlim(-1, 6)
    return fig


def fig_grid(results, p):
    """Detection → trigger against the wait to the next 10 ms tick: on the diagonal = sent on the next tick."""
    fig, ax = plt.subplots(1, len(results), figsize=(5 * len(results), 4.2), layout="constrained", squeeze=False)
    for a, r in zip(ax[0], results):
        g = r["grid"]
        a.plot(g["wait"], g["lat"], ".", color=r["color"], ms=5)
        a.plot([0, p.grid_ms], [0, p.grid_ms], "k:", lw=0.8)
        a.plot([0, p.grid_ms], [p.grid_ms, 2 * p.grid_ms], "k:", lw=0.8)
        a.set_xlabel("wait from detection to the next tick (ms)"); a.set_ylabel(f"{DET} → {TRG} (ms)")
        a.set_title(f"{r['label']}: {g['on_tick']}/{g['n']} on the next tick")
    return fig


def pooled(results, key_g):
    """Every stage's trials pooled per value of `key_g` (sessions without it left out): table, tests and figure."""
    groups = {}
    for r in results:
        if r.get(key_g):
            groups.setdefault(r[key_g], []).append(r)
    print(f"\n======== pooled by {key_g} ========")
    if len(groups) < 2:
        print("fewer than two groups: nothing to compare")
        return None
    pool = {g: {key: np.concatenate([r[key][np.isfinite(r[key])] for r in rs]) for key, _ in STAGES} for g, rs in groups.items()}
    gcolors = {g: f"C{i}" for i, g in enumerate(groups)}
    for key, name in STAGES:
        print(f"\n{name} (ms)")
        for g, rs in groups.items():
            v = pool[g][key]
            print(f"  {g:22s} {len(rs)} sessions, n {v.size:3d}   {fmt(v)}")
            for r in rs:
                w = r[key][np.isfinite(r[key])]
                print(f"      {r['label']:34s} {w.mean():6.2f} ± {w.std():4.2f}  med {np.median(w):5.2f}")
        names = list(groups)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = pool[names[i]][key], pool[names[j]][key]
                print(f"  {names[j]} − {names[i]}: median {np.median(b) - np.median(a):+.3f} ms "
                      f"(Mann–Whitney p = {stats.mannwhitneyu(a, b, alternative='two-sided').pvalue:.2g}); "
                      f"SD {b.std():.2f} vs {a.std():.2f} ms (Levene p = {stats.levene(a, b).pvalue:.2g})")
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained")
    for j, (key, name) in enumerate(STAGES):
        vals = list(pool[g][key] for g in groups)
        lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
        bw = 0.05 if hi - lo < 1.5 else 0.1 if hi - lo < 6 else 0.5
        bins = np.arange(np.floor(lo / bw) * bw, hi + bw, bw)
        for g, rs in groups.items():
            v, c = pool[g][key], gcolors[g]
            ax[0, j].hist(v, bins=bins, histtype="step", lw=1.8, color=c, density=True, label=f"{g} ({len(rs)} sessions, n={v.size})")
            ax[0, j].hist(v, bins=bins, color=c, alpha=0.15, density=True)
            ax[0, j].axvline(np.median(v), color=c, ls="--", lw=1)
            x = np.sort(v)
            ax[1, j].step(x, np.arange(1, x.size + 1) / x.size, where="post", color=c, lw=2, label=f"{g}: {v.mean():.2f} ± {v.std():.2f}")
            for r in rs:
                w = np.sort(r[key][np.isfinite(r[key])])
                ax[1, j].step(w, np.arange(1, w.size + 1) / w.size, where="post", color=c, lw=0.7, alpha=0.45)
        ax[0, j].set_title(name); ax[0, j].set_ylabel("density (per ms)")
        ax[1, j].set_xlabel("latency (ms)"); ax[1, j].set_ylabel("fraction of trials ≤ latency")
        ax[1, j].legend(frameon=False, loc="lower right", fontsize=8)
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"pooled by {key_g} (thin lines below: the group's individual sessions)")
    return fig


def run(cfg: dict, out: Path | None = None) -> dict:
    p = params(cfg)
    save = common.Saver(out)
    results = measure(cfg, p)
    save.fig(fig_raw(results, p), "raw_aligned")
    save.fig(fig_over_session(results), "over_session")
    save.fig(fig_input_delay(results, p), "detector_input")
    summary_table(results, p)
    save.fig(fig_stages(results), "stages")
    pairwise_tests(results)
    save.fig(fig_detector_saw(results), "detector_saw")
    save.fig(fig_grid(results, p), "grid")
    for k in p.group_keys:
        save.fig(pooled(results, k), f"pooled_{k}")
    save.summary["sessions"] = {r["label"]: {name: dict(n=int(np.isfinite(r[key]).sum()), mean=float(np.nanmean(r[key])),
                                                        sd=float(np.nanstd(r[key])), median=float(np.nanmedian(r[key])))
                                             for key, name in STAGES} for r in results}
    save.write()
    return save.summary
