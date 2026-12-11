"""Where in the hippocampus are we? (was notebooks/where_in_hippocampus.ipynb).

Generated from the notebook: each step below is one of its code cells, kept as it was, with the markdown
before it as the docstring. `_st` carries every variable from step to step (_st.name), and the UPPER_CASE
settings come from the config's [params] (_st._params). `run(cfg, out)` runs every step and saves each figure.

The notebook's introduction:

# Where in the hippocampus are we?

The 10-31 recordings at their three depths, and the 30-minute recording of 11-02 12:26 two days later. The drive moved 7/8 of a
turn (≈ 247 µm) between 11:39 and 12:04 and again between 12:20 and 13:16, and not otherwise on 10-31; whether it moved between
10-31 13:30 and 11-02 is not given, so section 5 measures it. Raw traces and the 4–10 Hz traces are drawn at one recording per
depth; the depth profiles use all nine. The kernel CSD of `theta_csd.ipynb` turned out close to the mean-centred LFP and is not used; section 4 has a direct CSD of the 4–10 Hz data, with how far contact gain errors move it.

**Why this profile.** Hippocampal theta keeps its frequency but changes phase with depth: from *s. oriens* and *s. pyramidale* to
the fissure and *s. lacunosum-moleculare* it turns by about 180°, through *s. radiatum*, where its amplitude passes through a
minimum, and the amplitude is largest near the fissure. Phase needs no ripples and no spikes, and it is measured against another
contact, so a shared signal from the reference does not set it.

**Stitching.** The probe spans 775 µm, the two moves add 494 µm. Height is put in tissue coordinates, height above the *13:30*
tip: `y = z + 494 − moved`. Recordings at different depths each have their own reference contact, so each is rotated by one
constant angle to match the part of the tissue it shares with those already placed. If the moves are right, the curves overlap.
"""
from __future__ import annotations

from . import common, config  # noqa: F401  (common puts DataAnalyzer on the path)
from .common import plt, State, run_steps  # noqa: F401

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
from dataanalyzer import io as dio, probe as pr, swr, channels as chq

STEPS = []


@STEPS.append
def s01(_st):
    """(no notes)"""
    INK, FLAG, MARK = _st._params['INK'], _st._params['FLAG'], _st._params['MARK']
    GROUP = _st._params['GROUP']   # one colour per depth (11-02: own colour, its move is measured)
    _st.keep(locals())


@STEPS.append
def s02_settings(_st):
    """## 1. Settings

`moved` is the drive's cumulative lowering in µm; for 11-02 it starts at 494 (no move after 10-31 13:30) and section 5 replaces it
by the move that best lays its theta profile onto 13:30's (`fit_move`). `show` marks the recording drawn for each depth. `pyr` is the
contact the offline ripples are detected on: in the presumed *s. pyramidale*, and for 11-02 the contact with the most units."""
    BASE = _st._params['BASE']
    COUPLED = _st._params['COUPLED']
    RECORDINGS = [dict(label=f"10-31 {l}", path=BASE / f"2026-10-31_{d}/Record Node 110", stream="BroadbandStream-A", pyr=p, exclude=e, moved=m, show=w, group=str(m))
                  for l, d, p, e, m, w in (("11:39", "11-39-23", "A_CH24", [], 0, True), ("12:04", "12-04-09", "A_CH6", [], 247, False),
                                           ("12:09", "12-09-49", "A_CH6", [], 247, False), ("12:15", "12-15-04", "A_CH6", [], 247, False),
                                           ("12:20", "12-20-32", "A_CH6", [], 247, True), ("13:16", "13-16-45", "A_CH12", COUPLED, 494, False),
                                           ("13:23", "13-23-46", "A_CH12", COUPLED, 494, False), ("13:30", "13-30-58", "A_CH12", COUPLED, 494, True))]
    RECORDINGS.append(dict(label="11-02 12:26", path=BASE.parent / "20261102TestRecording/2026-11-02_12-26-04/Record Node 110", stream="BroadbandStream-A",
                           pyr="A_CH11", exclude=COUPLED, moved=494, show=True, group="11-02", fit_move=True))
    TOTAL_MOVED = _st._params['TOTAL_MOVED']
    FS_TARGET = _st._params['FS_TARGET']
    THETA = _st._params['THETA']
    LFP_BAND = _st._params['LFP_BAND']
    TOP_FRAC = _st._params['TOP_FRAC']
    MIN_CYCLES = _st._params['MIN_CYCLES']
    HALF_MS = _st._params['HALF_MS']
    OUTLIER_MAD = _st._params['OUTLIER_MAD']
    BAND = _st._params['BAND']                   # the band of every trace and profile below; THETA only finds the events
    ALWAYS_OUT = _st._params['ALWAYS_OUT']  # flagged in most recordings: left out of the phase profiles in all, so curves compare
    MIN_PLV = _st._params['MIN_PLV']                        # a contact that does not follow the reference has no meaningful phase
    N_BOOT = _st._params['N_BOOT']
    SEED = _st._params['SEED']
    LANE_UM = _st._params['LANE_UM']
    _st.keep(locals())


@STEPS.append
def s03_probe_and_high_amplitude_theta(_st):
    """## 2. Probe and high-amplitude theta

High-amplitude theta is found exactly as before: the 6–10 Hz envelope of the largest-theta contact in its top fifth for at least
three cycles, with outlying cycles dropped. Those events are then filtered 4–10 Hz on every contact (`BAND`)."""
    BAND, FLAG, FS_TARGET, HALF_MS, INK, LANE_UM = _st.BAND, _st.FLAG, _st.FS_TARGET, _st.HALF_MS, _st.INK, _st.LANE_UM
    LFP_BAND, MARK, MIN_CYCLES, OUTLIER_MAD, RECORDINGS, SEED = _st.LFP_BAND, _st.MARK, _st.MIN_CYCLES, _st.OUTLIER_MAD, _st.RECORDINGS, _st.SEED
    THETA, TOP_FRAC = _st.THETA, _st.TOP_FRAC
    def bp(X, band, fs, order=3):
        return sosfiltfilt(butter(order, band, btype="band", fs=fs, output="sos"), X, axis=-1)

    def load(rec):
        ts = dio.load(rec["path"], stream=rec["stream"])
        layout = pr.auto_probe(ts.source, len(ts.headstage_channels())).layout(ts.names, ts.channel_info, ts.units)
        by = sorted(layout["contacts"], key=lambda c: -c["y_um"])
        names = [c["name"] for c in by]
        z = np.array([c["y_um"] for c in by], float)
        col = np.array([c["column"] for c in by])
        q = chq.channel_quality(ts, layout)
        bad = sorted(set(q.get("auto") or {}) | set(rec["exclude"]))
        t, X, fs = swr.decimated(ts, names, FS_TARGET)
        X = np.asarray(X, float)
        good = ~np.isin(names, bad)
        print(f"{rec['label']}: {ts.duration:.0f} s; columns at x = {sorted({c['x_um'] for c in by})} µm, {(col == 0).sum()} + {(col == 1).sum()} contacts, "
              f"{np.median(np.diff(z[col == 0][::-1])):.0f} µm apart, offset {abs(z[col == 0].min() - z[col == 1].min()):.0f} µm; "
              f"left out: {', '.join(bad) or 'none'}")
        return dict(rec, ts=ts, names=names, z=z, col=col, bad=bad, good=good, t=t, X=X, fs=fs)

    S = [load(r) for r in RECORDINGS]

    rng = np.random.default_rng(SEED)

    def theta_cycles(s):
        fs = s["fs"]
        th = bp(s["X"], THETA, fs)
        gi = np.flatnonzero(s["good"])
        amp = np.median(np.abs(hilbert(th[gi], axis=-1)), 1)
        ref = int(gi[np.argmax(amp)])
        env = np.abs(hilbert(th[ref]))
        env_s = np.convolve(env, np.ones(int(0.25 * fs)) / int(0.25 * fs), "same")
        thr = np.quantile(env_s, 1 - TOP_FRAC)
        hi = env_s >= thr
        d = np.diff(hi.astype(int)); a = np.flatnonzero(d == 1) + 1; b = np.flatnonzero(d == -1) + 1
        if hi[0]: a = np.insert(a, 0, 0)
        if hi[-1]: b = np.append(b, hi.size)
        fc = np.mean(THETA)
        keep = (b - a) >= MIN_CYCLES / fc * fs
        y = th[ref]
        troughs = []
        for i0, i1 in zip(a[keep], b[keep]):
            seg = np.arange(max(i0, 1), min(i1, y.size - 1))
            tr = seg[(y[seg] < y[seg - 1]) & (y[seg] <= y[seg + 1])]
            troughs += list(tr)
        w = int(HALF_MS / 1000 * fs)
        troughs = np.array([i for i in troughs if i - w >= 0 and i + w < y.size])
        freq = fs / np.median(np.diff(troughs)[np.diff(troughs) < fs / 4])
        L = bp(s["X"], LFP_BAND, fs)
        cyc = np.array([L[:, i - w:i + w + 1] for i in troughs])
        pp = np.ptp(cyc[:, s["good"]], 2)
        med = np.median(pp, 0); mad = 1.4826 * np.median(np.abs(pp - med), 0)
        ok = (pp <= med + OUTLIER_MAD * mad).all(1)
        s.update(th=th, ref=ref, env=env_s, thr=thr, hi=hi, epochs=np.c_[a[keep], b[keep]], troughs=troughs[ok], cyc=cyc[ok],
                 tm=np.arange(-w, w + 1) / fs * 1000, freq=freq, L=L)
        print(f"{s['label']}: reference {s['names'][ref]} ({s['z'][ref]:.0f} µm); {keep.sum()} stretches, {(b - a)[keep].sum() / fs:.0f} s; "
              f"{ok.sum()} of {ok.size} cycles kept; theta at {freq:.1f} Hz; envelope threshold {thr:.0f} µV")

    for s in S:
        theta_cycles(s)



    for s in S:
        s["bandpassed"] = bp(s["X"], BAND, s["fs"])
        w = int(HALF_MS / 1000 * s["fs"])
        s["cyc4"] = np.array([s["bandpassed"][:, i - w:i + w + 1] for i in s["troughs"]])
        s["mean4"] = s["cyc4"].mean(0)
    SHOW = [s for s in S if s["show"]]

    def lanes(a, s, labels=True):
        a.set_yticks(s["z"][::2]); a.set_ylim(-3 * LANE_UM, s["z"].max() + 3 * LANE_UM)
        if labels:
            a.set_yticklabels([f"{n} · {h:.0f}" for n, h in zip(s["names"][::2], s["z"][::2])], fontsize=6)
        a.tick_params(axis="y", length=0)

    def draw_traces(a, tm, X, s, sc, mark=(), clip=1.5):
        for j, n in enumerate(s["names"]):
            col = MARK if n in mark else (INK if s["good"][j] else FLAG)
            a.plot(tm, np.clip(X[j] * sc, -clip * LANE_UM, clip * LANE_UM) + s["z"][j], color=col, lw=0.4)
        a.set_xlim(tm[0], tm[-1])

    def typical_scale(X, s, q=98.0):
        return LANE_UM / max(np.median(np.percentile(np.abs(X[s["good"]]), q, axis=1)), 1.0)

    def raw(s, t0, t1):
        ts = s["ts"]; i0 = int(np.searchsorted(ts.t, t0)); i1 = i0 + int(round((t1 - t0) * float(ts.fs)))
        X = ts.block(i0, i1, s["names"]).T.astype(float)
        return ts.t[i0:i1], X - np.median(X, 1, keepdims=True)
    _st.keep(locals())


@STEPS.append
def s04_raw_traces(_st):
    """## 3. Raw traces

One second of high-amplitude theta at each depth, unfiltered, each contact on its lane, at the scale printed above each panel.
Blue lines are the troughs of the reference contact (blue trace), so a phase change with depth shows as peaks sliding off them.
Flagged contacts are vermillion. Excursions are cut at ±1.5 lanes."""
    LANE_UM, MARK, SHOW, draw_traces, lanes, raw = _st.LANE_UM, _st.MARK, _st.SHOW, _st.draw_traces, _st.lanes, _st.raw
    s, typical_scale = _st.s, _st.typical_scale
    fig, ax = plt.subplots(1, len(SHOW), figsize=(6.5 * len(SHOW), 10), sharey=True, layout="constrained")
    for a, s in zip(ax, SHOW):
        i, j = max(s["epochs"], key=lambda e: e[1] - e[0])
        c = (s["t"][i] + s["t"][j - 1]) / 2
        tt, X = raw(s, c - 0.5, c + 0.5)
        sc = typical_scale(X, s)
        for u in s["t"][s["troughs"]]:
            if abs(u - c) < 0.5:
                a.axvline((u - c) * 1000, color=MARK, lw=0.5, alpha=0.5)
        draw_traces(a, (tt - c) * 1000, X, s, sc, mark=(s["names"][s["ref"]],))
        lanes(a, s, a is ax[0])
        a.set_title(f"{s['label']}: {LANE_UM / sc:.0f} µV per lane", fontsize=10); a.set_xlabel("ms")
    ax[0].set_ylabel("contact · height above tip (µm)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s05_ripples_at_each_depth(_st):
    """### Ripples at each depth

Offline ripples (NSS on `pyr`, blue). Top: the event of median strength, raw. Bottom: the mean of up to 300 events, with its own
scale, the wave they sit on. A selection on the ripple band cannot by itself make a slow wave, but a sharp edge can make ripple-band
power, so read the mean beside the single events."""
    LANE_UM, MARK, SHOW, X, a, ax = _st.LANE_UM, _st.MARK, _st.SHOW, _st.X, _st.a, _st.ax
    c, draw_traces, lanes, raw, s, sc = _st.c, _st.draw_traces, _st.lanes, _st.raw, _st.s, _st.sc
    typical_scale, u = _st.typical_scale, _st.u
    fig, ax = plt.subplots(2, len(SHOW), figsize=(6.5 * len(SHOW), 18), sharey=True, layout="constrained")
    for r, s in enumerate(SHOW):
        t_, _, sig, _ = swr.nss_signal(s["ts"], s["pyr"], low_hz=120.0, high_hz=200.0, order=3, smooth_ms=swr.NSS_SMOOTH_MS)
        kept, _ = swr.nss_events(sig, t_, 2.0, 5.0, 15.0, 100.0, 30.0)
        tp = np.array([e["peak"] for e in kept]); tp = tp[(tp > s["ts"].t[0] + 1) & (tp < s["ts"].t[-1] - 1)]
        st = np.interp(tp, t_, sig); c = tp[np.argsort(st)[tp.size // 2]]
        tt, X = raw(s, c - 0.15, c + 0.15); tm = (np.arange(X.shape[1]) / float(s["ts"].fs) - 0.15) * 1000
        sc = typical_scale(X, s)
        draw_traces(ax[0, r], tm, X, s, sc, mark=(s["pyr"],))
        ax[0, r].set_title(f"{s['label']}: median ripple of {tp.size}, {LANE_UM / sc:.0f} µV per lane", fontsize=10)
        sum_ = 0.0; sub = tp[np.linspace(0, tp.size - 1, min(tp.size, 300)).round().astype(int)]
        for u in sub:
            sum_ = sum_ + raw(s, u - 0.15, u + 0.15)[1]
        M = sum_ / sub.size; M = M - np.median(M[:, :M.shape[1] // 5], 1, keepdims=True)
        sc = 2.5 * LANE_UM / max(np.abs(M[s["good"]]).max(), 1.0)
        draw_traces(ax[1, r], tm, M, s, sc, mark=(s["pyr"],), clip=3.0)
        ax[1, r].set_title(f"mean of {sub.size}, {LANE_UM / sc:.0f} µV per lane", fontsize=10)
        for a in ax[:, r]:
            a.axvline(0, color=MARK, ls="--", lw=0.7); a.set_xlabel("ms")
    for a in ax[:, 0]:
        lanes(a, SHOW[0])
    plt.show()
    _st.keep(locals())


@STEPS.append
def s06_the_bad_signal_beside_theta(_st):
    """### The bad signal beside theta

The events that made the group at 575–700 µm unusable: 1–200 Hz peaks on `A_CH11`, the contact just below the group, over 6 ×
its median absolute amplitude, at least 50 ms apart. First at 13:30, one second each and **on the theta panel's scale**, so
their size reads directly: high-amplitude theta on the left, then the strongest event, the 75th percentile and the median.
Traces are cut at ±4 lanes here. Then a close-up of the contacts from 450 to 775 µm, ±150 ms, one median event per recording
after the turn, at a scale that keeps the whole waveform. Vermillion = flagged or left out, blue = `A_CH11`."""
    LANE_UM, MARK, S, X, a, ax = _st.LANE_UM, _st.MARK, _st.S, _st.X, _st.a, _st.ax
    bp, c, draw_traces, i, j, lanes = _st.bp, _st.c, _st.draw_traces, _st.i, _st.j, _st.lanes
    raw, s, sc, sub, t_, tt = _st.raw, _st.s, _st.sc, _st.sub, _st.t_, _st.tt
    typical_scale = _st.typical_scale
    def bad_events(s, ch="A_CH11"):
        y = bp(s["X"][s["names"].index(ch)], (1.0, 200.0), s["fs"], order=4)
        pk, _ = find_peaks(y, height=6 * np.median(np.abs(y)), distance=int(0.05 * s["fs"]))
        t_ = s["t"][pk]; h = y[pk]
        ok = (t_ > s["ts"].t[0] + 1) & (t_ < s["ts"].t[-1] - 1)
        o = np.argsort(h[ok])
        return t_[ok][o], h[ok][o]

    AFTER = [s for s in S if s["group"] in ("494", "11-02")]
    for s in AFTER:
        s["bad_t"], s["bad_h"] = bad_events(s)
        print(f"{s['label']}: {s['bad_t'].size} events on A_CH11 ({s['bad_t'].size / s['ts'].duration * 60:.1f}/min), median peak {np.median(s['bad_h']):.0f} µV, largest {s['bad_h'].max():.0f} µV")

    s = next(x for x in AFTER if x["label"] == "10-31 13:30")
    i, j = max(s["epochs"], key=lambda e: e[1] - e[0])
    c0 = (s["t"][i] + s["t"][j - 1]) / 2
    tt, X0 = raw(s, c0 - 0.5, c0 + 0.5)
    sc = typical_scale(X0, s)
    n = s["bad_t"].size
    picks_ = [(s["bad_t"][-1], "strongest"), (s["bad_t"][int(0.75 * (n - 1))], "75th percentile"), (s["bad_t"][n // 2], "median")]
    fig, ax = plt.subplots(1, 4, figsize=(24, 10), sharey=True, layout="constrained")
    draw_traces(ax[0], (tt - c0) * 1000, X0, s, sc, mark=("A_CH11",), clip=4.0)
    ax[0].set_title(f"{s['label']}: high-amplitude theta, {LANE_UM / sc:.0f} µV per lane", fontsize=10)
    for a, (c, name) in zip(ax[1:], picks_):
        tt, X = raw(s, c - 0.5, c + 0.5)
        draw_traces(a, (tt - c) * 1000, X, s, sc, mark=("A_CH11",), clip=4.0)
        a.axvline(0, color=MARK, ls="--", lw=0.7)
        a.set_title(f"bad event, {name}, at {c - s['ts'].t[0]:.1f} s", fontsize=10)
    for a in ax:
        a.set_xlabel("ms")
    lanes(ax[0], s)
    ax[0].set_ylabel("contact · height above tip (µm)")
    plt.show()

    fig, ax = plt.subplots(1, len(AFTER), figsize=(5.5 * len(AFTER), 9), sharey=True, layout="constrained")
    for a, s in zip(ax, AFTER):
        c = s["bad_t"][s["bad_t"].size // 2]
        tt, X = raw(s, c - 0.15, c + 0.15)
        z_ = s["z"] >= 450
        sub = dict(s, names=[n_ for n_, k in zip(s["names"], z_) if k], z=s["z"][z_], good=s["good"][z_])
        sc = LANE_UM / max(np.percentile(np.abs(X[z_]), 99.5) / 3, 1.0)
        draw_traces(a, (tt - c) * 1000, X[z_], sub, sc, mark=("A_CH11",), clip=4.0)
        a.axvline(0, color=MARK, ls="--", lw=0.7); a.set_xlabel("ms")
        a.set_yticks(sub["z"]); a.set_yticklabels([f"{n_} · {h:.0f}" for n_, h in zip(sub["names"], sub["z"])], fontsize=7)
        a.tick_params(axis="y", length=0); a.set_ylim(sub["z"].min() - 3 * LANE_UM, sub["z"].max() + 3 * LANE_UM)
        a.set_title(f"{s['label']}: median event of {s['bad_t'].size}, {LANE_UM / sc:.0f} µV per lane", fontsize=10)
    ax[0].set_ylabel("contact · height above tip (µm)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s07_high_theta_events_4_10_hz_across_the_pro(_st):
    """## 4. High-theta events, 4–10 Hz, across the probe

The same high-amplitude stretches and the same cycles, every one of the 32 contacts band-passed 4–10 Hz (Butterworth order 3, zero
phase), so what is drawn here is filtered **LFP**, in µV. The CSD of the same data follows in its own figure.

First one second of the longest stretch at each depth, then the average over every cycle, aligned on the trough of the reference
contact. Lanes: the same µV scale in all panels of a figure. Heat maps: the same average with one colour scale across the depths.
Flagged contacts and the coupled group are drawn, in vermillion, because this figure is about the signal each contact recorded."""
    FLAG, INK, LANE_UM, MARK, SHOW, X = _st.FLAG, _st.INK, _st.LANE_UM, _st.MARK, _st.SHOW, _st.X
    a, ax, c, draw_traces, fig, i = _st.a, _st.ax, _st.c, _st.draw_traces, _st.fig, _st.i
    j, lanes, n, r, s, sc = _st.j, _st.lanes, _st.n, _st.r, _st.s, _st.sc
    tm, u = _st.tm, _st.u
    from matplotlib.colors import to_rgba

    def name_ticks(a, s):
        lanes(a, s)
        a.set_yticks(s["z"]); a.set_yticklabels([f"{n} · {h:.0f}" for n, h in zip(s["names"], s["z"])], fontsize=6)
        for lab, ok in zip(a.get_yticklabels(), s["good"]):
            lab.set_color(INK if ok else FLAG)

    fig, ax = plt.subplots(1, len(SHOW), figsize=(6.5 * len(SHOW), 10), sharey=True, layout="constrained")
    vals = []
    for s in SHOW:
        i, j = max(s["epochs"], key=lambda e: e[1] - e[0])
        c = (i + j) // 2; h = int(0.5 * s["fs"])
        i0 = max(c - h, 0)
        vals.append((i0, s["bandpassed"][:, i0:c + h], c))
    sc = LANE_UM / max(np.median(np.percentile(np.abs(X[s["good"]]), 98, axis=1)) for s, (_, X, _) in zip(SHOW, vals))
    for k, (a, s, (i0, X, c)) in enumerate(zip(ax, SHOW, vals)):
        tm = (np.arange(i0, i0 + X.shape[1]) - c) / s["fs"] * 1000
        for u in s["troughs"]:
            if abs(u - c) < 0.5 * s["fs"]:
                a.axvline((u - c) / s["fs"] * 1000, color=MARK, lw=0.5, alpha=0.5)
        draw_traces(a, tm, X, s, sc, mark=(s["names"][s["ref"]],), clip=3.0)
        a.set_title(f"{s['label']}: 4–10 Hz, longest high-theta stretch", fontsize=10); a.set_xlabel("ms")
    name_ticks(ax[0], SHOW[0])
    ax[0].set_ylabel("contact · height above tip (µm)")
    fig.suptitle(f"{LANE_UM / sc:.0f} µV per 25 µm lane; thin blue lines = reference troughs", fontsize=10)
    plt.show()

    sc = LANE_UM / max(np.median(np.abs(s["mean4"][s["good"]]).max(1)) for s in SHOW)
    v = max(np.abs(s["mean4"][s["good"]]).max() for s in SHOW)
    fig, ax = plt.subplots(2, len(SHOW), figsize=(6.5 * len(SHOW), 15), sharey=True, layout="constrained")
    for r, s in enumerate(SHOW):
        draw_traces(ax[0, r], s["tm"], s["mean4"], s, sc, mark=(s["names"][s["ref"]],), clip=3.0)
        ax[0, r].axvline(0, color=MARK, ls="--", lw=0.7)
        ax[0, r].set_title(f"{s['label']}: mean 4–10 Hz LFP over {len(s['troughs'])} cycles, {LANE_UM / sc:.0f} µV per lane", fontsize=10)
        o = np.argsort(s["z"])
        im = ax[1, r].pcolormesh(s["tm"], s["z"][o], s["mean4"][o], cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
        ax[1, r].axvline(0, color="k", lw=0.5); ax[1, r].set_xlabel("ms from the reference trough")
        ax[1, r].set_title(f"{s['label']}: the same, as a depth map", fontsize=10)
    name_ticks(ax[0, 0], SHOW[0]); name_ticks(ax[1, 0], SHOW[0])
    fig.colorbar(im, ax=ax[1], shrink=0.6, label="4–10 Hz LFP (µV)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s08_csd_of_the_same_4_10_hz_data(_st):
    """### CSD of the same 4–10 Hz data

The cycle average of section 4 turned into a CSD by the second derivative along depth: at each height a quadratic, plus a term for
the difference between the two sides of the zigzag, is fitted to the contacts within ±`CSD_WIN_UM`, and CSD = −2 × its curvature.
Height is what matters here: laminar currents barely change along the 43 µm sideways step. Heights without contacts on both sides
stay blank, which removes the two ends of the probe and the area around the coupled group. Values are relative (µV/mm²), conductivity
is not applied. **Sinks are blue, sources red.**

**Read the lower row before the maps.** A second derivative of closely spaced contacts magnifies any fixed difference between
them, and the left and right sides of the zigzag agree poorly even though odd and even cycles agree almost perfectly, which points
to errors fixed to each contact. So the profile at the trough is redrawn 300 times with a random 10 % gain error on every contact.
Where the grey 5–95 % band crosses zero, the data do not determine whether that depth is a sink or a source."""
    ALWAYS_OUT, INK, SEED, SHOW, a, ax = _st.ALWAYS_OUT, _st.INK, _st.SEED, _st.SHOW, _st.a, _st.ax
    fig, h, i, im, r, s = _st.fig, _st.h, _st.i, _st.im, _st.r, _st.s
    u, v, z_ = _st.u, _st.v, _st.z_
    CSD_WIN_UM = _st._params['CSD_WIN_UM']
    CSD_GAIN_SD = _st._params['CSD_GAIN_SD']
    CGRID = np.arange(0.0, 800.0, 25.0)

    def local_csd(L, z, side, win=CSD_WIN_UM, use_side=True):
        """−∂²φ/∂z², µV/mm²: quadratic in depth plus a side term fitted within ±win. NaN unless contacts reach 0.6 × win both ways."""
        out = np.full((CGRID.size,) + L.shape[1:], np.nan)
        for i, h in enumerate(CGRID):
            m = np.abs(z - h) <= win
            if m.sum() < (6 if use_side else 4) or z[m].min() > h - 0.6 * win or z[m].max() < h + 0.6 * win:
                continue
            u = (z[m] - h) / 1000
            A = np.c_[np.ones(m.sum()), u, u ** 2]
            if use_side:
                A = np.c_[A, side[m] - 0.5]
            out[i] = -2 * (np.linalg.pinv(A) @ L[m])[2]
        return out

    def corr(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 4 else np.nan

    rng_c = np.random.default_rng(SEED)
    for s in SHOW:
        g = s["good"] & ~np.isin(s["names"], ALWAYS_OUT)
        z_, side = s["z"][g], s["col"][g].astype(float)
        L_ = s["mean4"][g]
        s["csd"] = local_csd(L_, z_, side)
        f = np.abs(s["tm"]) <= 15
        s["csd_prof"] = s["csd"][:, f].mean(1)
        s["csd_boot"] = np.array([local_csd(L_ * (1 + CSD_GAIN_SD * rng_c.standard_normal((z_.size, 1))), z_, side)[:, f].mean(1) for _ in range(300)])
        lo, hi = np.percentile(s["csd_boot"], [5, 95], 0)
        ok = np.isfinite(lo)
        s["csd_lo"], s["csd_hi"] = lo, hi
        left = local_csd(L_[side == 0], z_[side == 0], side[side == 0], use_side=False)
        right = local_csd(L_[side == 1], z_[side == 1], side[side == 1], use_side=False)
        odd = local_csd(s["cyc4"][::2].mean(0)[g], z_, side); even = local_csd(s["cyc4"][1::2].mean(0)[g], z_, side)
        firm = (np.sign(lo) == np.sign(hi)) & ok
        s["csd_lr"] = corr(left, right)
        print(f"{s['label']}: left vs right r = {s['csd_lr']:.2f}, odd vs even r = {corr(odd, even):.2f}; sign holds under {CSD_GAIN_SD:.0%} gain error at {firm.sum()} of {ok.sum()} heights: "
              f"sinks {CGRID[firm & (s['csd_prof'] < 0)].astype(int).tolist()} µm, sources {CGRID[firm & (s['csd_prof'] > 0)].astype(int).tolist()} µm")

    v = max(np.nanpercentile(np.abs(s["csd"]), 99) for s in SHOW)
    fig, ax = plt.subplots(2, len(SHOW), figsize=(6.5 * len(SHOW), 14), sharey=True, layout="constrained", gridspec_kw={"height_ratios": [1, 1]})
    for r, s in enumerate(SHOW):
        a = ax[0, r]; a.set_facecolor("0.85")
        im = a.pcolormesh(s["tm"], CGRID, np.ma.masked_invalid(s["csd"]), cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
        a.axvline(0, color="k", lw=0.5); a.set_xlabel("ms from the reference trough")
        a.set_title(f"{s['label']}: CSD of 4–10 Hz LFP (left vs right r = {s['csd_lr']:.2f})", fontsize=10)
        b = ax[1, r]
        b.fill_betweenx(CGRID, s["csd_lo"], s["csd_hi"], color="0.8", lw=0, label="5–95 %, 10 % contact gain error")
        b.plot(s["csd_prof"], CGRID, color=INK, lw=1.4, label="as recorded")
        b.axvline(0, color="0.5", lw=0.8); b.set_xlabel("CSD at the trough (µV/mm², sink < 0)")
    ax[1, 0].legend(frameon=False, fontsize=8)
    ax[0, 0].set_ylabel("height above tip (µm)"); ax[1, 0].set_ylabel("height above tip (µm)")
    fig.colorbar(im, ax=ax[0], shrink=0.6, label="CSD (µV/mm², sink < 0)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s09_theta_phase_across_the_layers(_st):
    """## 5. Theta phase across the layers

Over the high-amplitude stretches each contact's theta is compared with the reference contact: `c = ⟨z_j z_ref* / |z_j z_ref|⟩`, its
angle is the phase and its length the phase locking. Stretches are resampled for the 5–95 % band, and each contact's amplitude
is the median envelope there. Contacts under `MIN_PLV` are not drawn. This figure is LFP only.

In these panels 0° is the deepest contact of each recording that locks, so phase is read going up the probe."""
    ALWAYS_OUT, GROUP, MIN_PLV, N_BOOT, S, SEED = _st.ALWAYS_OUT, _st.GROUP, _st.MIN_PLV, _st.N_BOOT, _st.S, _st.SEED
    ax, b, c, g, i, i0 = _st.ax, _st.b, _st.c, _st.g, _st.i, _st.i0
    j, k, o, r, s, u = _st.j, _st.k, _st.o, _st.r, _st.s, _st.u
    def phase_of(s):
        a_ = hilbert(s["bandpassed"], axis=-1)
        sel = np.zeros(a_.shape[1], bool)
        per = []
        u = a_ / np.maximum(np.abs(a_), 1e-9)
        for i, j in s["epochs"]:
            per.append((u[:, i:j] * np.conj(u[s["ref"], i:j])).mean(1)); sel[i:j] = True
        per = np.array(per)
        c = per.mean(0)
        rng_ = np.random.default_rng(SEED)
        boot = np.array([per[rng_.integers(0, len(per), len(per))].mean(0) for _ in range(N_BOOT)])
        s.update(c=c, c_boot=boot, plv=np.abs(c), amp=np.median(np.abs(a_[:, sel]), 1))

    def unwrap_up(z, c, keep):
        """Phase in degrees going up from the deepest kept contact, unwrapped along the probe."""
        o = np.argsort(z); o = o[keep[o]]
        ph = np.degrees(np.unwrap(np.angle(c[o])))
        return z[o], ph - ph[0]

    def half_way(zz, ph):
        """Height where the phase has turned half of its total, going up from the deepest contact."""
        e = ph[np.argmax(np.abs(ph))]
        r = ph / e if e else ph
        i = int(np.argmax(r >= 0.5))
        return zz[i] if i == 0 else zz[i - 1] + (0.5 - r[i - 1]) / (r[i] - r[i - 1]) * (zz[i] - zz[i - 1])

    for s in S:
        phase_of(s)

    MOVE_TRIALS = np.arange(-300.0, 301.0, 5.0)    # µm further down after 10-31 13:30 (+ = deeper)
    MIN_OVERLAP_UM = _st._params['MIN_OVERLAP_UM']

    def profile_match(s, r, d, c=None):
        """How well s's phase (rotation-free) and log-amplitude profiles lie on r's when s sits d µm deeper than r."""
        c = s["c"] if c is None else c
        kr, ks = (x["good"] & (x["plv"] >= MIN_PLV) & ~np.isin(x["names"], ALWAYS_OUT) for x in (r, s))
        o = np.argsort(r["z"][kr]); zr = r["z"][kr][o]
        ur = (r["c"][kr] / np.abs(r["c"][kr]))[o]; ar = np.log(r["amp"][kr])[o]
        y = s["z"][ks] - d                       # s's contacts in r's coordinates
        m = (y >= zr[0]) & (y <= zr[-1])
        if not m.any() or np.ptp(y[m]) < MIN_OVERLAP_UM:
            return np.nan, np.nan
        g = np.interp(y[m], zr, ur.real) + 1j * np.interp(y[m], zr, ur.imag)
        us = c[ks][m] / np.abs(c[ks][m])
        ph = np.abs(np.mean(us * np.conj(g / np.abs(g))))
        return ph, np.corrcoef(np.log(s["amp"][ks][m]), np.interp(y[m], zr, ar))[0, 1]

    REF_FIT = next(s for s in S if s["label"] == "10-31 13:30")
    for s in S:
        if not s.get("fit_move"):
            continue
        sc_ = np.array([profile_match(s, REF_FIT, d) for d in MOVE_TRIALS])
        tot = sc_[:, 0] + sc_[:, 1]
        best = MOVE_TRIALS[np.nanargmax(tot)]
        boot = [MOVE_TRIALS[np.nanargmax([sum(profile_match(s, REF_FIT, d, c=cb)) for d in MOVE_TRIALS])] for cb in s["c_boot"][:60]]
        s["move_scan"], s["moved"] = sc_, 494 + float(best)
        i0 = int(np.flatnonzero(MOVE_TRIALS == 0)[0])
        print(f"{s['label']}: theta profile lies best {best:+.0f} µm deeper than 10-31 13:30 (phase match {sc_[np.nanargmax(tot), 0]:.3f}, "
              f"amplitude r {sc_[np.nanargmax(tot), 1]:.2f}; at 0 µm: {sc_[i0, 0]:.3f}, {sc_[i0, 1]:.2f}); over resampled stretches "
              f"{np.percentile(boot, 5):+.0f} to {np.percentile(boot, 95):+.0f} µm")

    fig, ax = plt.subplots(1, 1, figsize=(6, 3.2), layout="constrained")
    for s in S:
        if s.get("fit_move"):
            ax.plot(MOVE_TRIALS, s["move_scan"][:, 0], color=GROUP[s["group"]], label="phase match (1 = identical)")
            ax.plot(MOVE_TRIALS, s["move_scan"][:, 1], color=GROUP[s["group"]], ls="--", label="log amplitude r")
    ax.axvline(0, color="0.5", lw=0.7); ax.set_xlabel("11-02 placed this far deeper than 10-31 13:30 (µm)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("how far the probe moved after 10-31 13:30, from the theta profile", fontsize=10)
    plt.show()

    fig, ax = plt.subplots(1, 3, figsize=(16, 7), sharey=True, layout="constrained")
    seen = set()
    for s in S:
        k = s["keep"] = s["good"] & (s["plv"] >= MIN_PLV) & ~np.isin(s["names"], ALWAYS_OUT)
        col = GROUP[s["group"]]; lab = None if s["group"] in seen else (s["label"] if s["group"] == "11-02" else f"moved {s['moved']:.0f} µm"); seen.add(s["group"])
        zz, ph = unwrap_up(s["z"], s["c"], k)
        lw = 1.6 if s["show"] else 0.7
        ax[0].plot(s["amp"][k], s["z"][k], color=col, lw=lw, label=lab)
        ax[1].plot(ph, zz, color=col, lw=lw)
        ax[2].plot(s["plv"][k], s["z"][k], color=col, lw=lw)
        if s["show"]:
            b = np.array([unwrap_up(s["z"], x, k)[1] for x in s["c_boot"]])
            ax[1].fill_betweenx(zz, *np.percentile(b, [5, 95], 0), color=col, alpha=0.2, lw=0)
        half = half_way(zz, ph)
        s["span"], s["half"] = ph.max() - ph.min(), half
        print(f"{s['label']}: reference {s['names'][s['ref']]}; phase turns {ph.max() - ph.min():.0f}° over the probe; half-way at {half:.0f} µm; "
              f"theta smallest at {s['z'][s['good']][np.argmin(s['amp'][s['good']])]:.0f} µm, largest at {s['z'][s['good']][np.argmax(s['amp'][s['good']])]:.0f} µm; {k.sum()} contacts over PLV {MIN_PLV}")
    ax[0].set_xlabel("4–10 Hz amplitude (µV)"); ax[1].set_xlabel("phase from the deepest contact (°)"); ax[2].set_xlabel("phase locking to the reference")
    ax[0].set_ylabel("height above tip (µm)"); ax[0].legend(frameon=False, fontsize=8)
    plt.show()
    _st.keep(locals())


@STEPS.append
def s10_one_profile_through_the_tissue(_st):
    """## 6. One profile through the tissue

The same measures in tissue coordinates (height above the 13:30 tip), each recording rotated by one angle onto those already
placed, starting from 13:30. `overlap r` is how well a recording agrees with the rest where they share tissue. Left: theta
amplitude. Middle: LFP phase. Right: phase of the theta current from the CSD, drawn only where the current is at least a fifth of
that recording's largest, since a phase means nothing where there is no current. A wrong move would pull the groups apart."""
    GROUP, S, TOTAL_MOVED, ax, c, col = _st.GROUP, _st.S, _st.TOTAL_MOVED, _st.ax, _st.c, _st.col
    g, lw, o, ok, s, u = _st.g, _st.lw, _st.o, _st.ok, _st.s, _st.u
    YG = np.arange(-300.0, 1300.0, 25.0)

    def on_grid(y, c, reach=40.0):
        o = np.argsort(y); y_, c_ = y[o], c[o]
        out = np.interp(YG, y_, c_.real) + 1j * np.interp(YG, y_, c_.imag)
        out[np.abs(YG[:, None] - y_[None, :]).min(1) > reach] = np.nan
        return out

    def stitch(items):
        """items: (s, y, c). Rotates each onto the running mean of those placed; returns [(s, rotated grid values, overlap r)]."""
        done, base = [], np.zeros(YG.size, complex)
        for s, y, c in items:
            g = on_grid(y, c / np.maximum(np.abs(c), 1e-12))
            ok = np.isfinite(g) & (np.abs(base) > 0)
            rot = np.angle(np.sum(base[ok] * np.conj(g[ok]))) if ok.any() else 0.0
            g = g * np.exp(1j * rot)
            d = np.abs(np.angle(g[ok] * np.conj(base[ok]))) if ok.any() else np.array([np.nan])
            base = base + np.nan_to_num(g)
            done.append((s, g, np.degrees(np.median(d))))
        return done, base

    order = sorted([s for s in S if not s.get("fit_move")], key=lambda s: -s["moved"]) + [s for s in S if s.get("fit_move")]
    lfp, base_l = stitch([(s, s["z"][s["keep"]] + TOTAL_MOVED - s["moved"], s["c"][s["keep"]]) for s in order])
    def up_deg(g, ref):
        ok = np.isfinite(g) & np.isfinite(ref)
        out = np.full(g.size, np.nan)
        out[ok] = np.degrees(np.angle(g[ok] * np.conj(ref[ok])))
        return out

    def unwrapped(g, ref):
        """Phase along the grid, unwrapped over the stretch with data only, so a gap adds no false turn."""
        d = up_deg(g, ref); ok = np.isfinite(d)
        d[ok] = np.degrees(np.unwrap(np.radians(d[ok])))
        return d

    def near(d, base):
        """A whole turn added or taken off, so a curve sits on those already drawn where they share tissue."""
        ok = np.isfinite(d) & np.isfinite(base)
        return d if not ok.any() else d - 360.0 * np.round(np.median(d[ok] - base[ok]) / 360.0)

    fig, ax = plt.subplots(1, 2, figsize=(11, 9), sharey=True, layout="constrained")
    for s in S:
        col = GROUP[s["group"]]; lw = 1.6 if s["show"] else 0.7
        ax[0].plot(s["amp"][s["keep"]], s["z"][s["keep"]] + TOTAL_MOVED - s["moved"], color=col, lw=lw)
    ref_l = base_l[np.flatnonzero(np.abs(base_l) > 0)[0]] * np.ones(YG.size)
    drawn_l = np.full(YG.size, np.nan)
    for s, g, d in lfp:
        col = GROUP[s["group"]]; lw = 1.6 if s["show"] else 0.7
        u = near(unwrapped(g, ref_l), drawn_l)
        drawn_l = np.where(np.isfinite(drawn_l), drawn_l, u)
        ax[1].plot(u, YG, color=col, lw=lw)
        print(f"{s['label']}: median disagreement with the others where they overlap {d:.0f}°")
    for m, c in GROUP.items():
        ax[0].plot([], [], color=c, label=f"moved {m} µm" if m != "11-02" else f"11-02 12:26, placed {S[-1]['moved']:.0f} µm")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_xlabel("4–10 Hz amplitude (µV)"); ax[1].set_xlabel("4–10 Hz LFP phase (°)")
    ax[0].set_ylabel("height in tissue above the 13:30 tip (µm)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s11_what_the_spikes_look_like(_st):
    """## 7. What the spikes look like

The units that place *s. pyramidale*, at 10-31 13:30 and 11-02 12:26. Spike band 300–6000 Hz (Butterworth order 3, zero phase) on
eight 20 s stretches spread over each recording. A spike is a negative crossing of `SPK_SD` × the contact's noise (MAD / 0.6745),
1 ms refractory per contact; crossings shared by `SPK_ARTEFACT_N` or more contacts within ±0.5 ms are dropped as artefacts. These are
threshold crossings, not sorted units: one contact may carry several cells.

First 150 ms of spike-band signal on every contact around the busiest moment in the unit band, at one scale. Then for each good
contact with at least `SPK_MIN_HZ` the mean waveform (black) over 40 single spikes (grey), with its trough-to-peak width. Last, the
footprint: the mean of the largest contact's spikes on **every** contact by depth. A cell is seen on a few neighbouring contacts and
fades with distance; something on all contacts at once is not a cell."""
    INK, LANE_UM, M, MARK, S, X = _st.INK, _st.LANE_UM, _st.M, _st.MARK, _st.S, _st.X
    a, ax, best, draw_traces, fig, h = _st.a, _st.ax, _st.best, _st.draw_traces, _st.fig, _st.h
    i, i0, j, k, m, n = _st.i, _st.i0, _st.j, _st.k, _st.m, _st.n
    name_ticks, r, s, sc, tm, w = _st.name_ticks, _st.r, _st.s, _st.sc, _st.tm, _st.w
    SPK_BAND = _st._params['SPK_BAND']
    SPK_SD = _st._params['SPK_SD']
    SPK_ARTEFACT_N = _st._params['SPK_ARTEFACT_N']
    SPK_MIN_HZ = _st._params['SPK_MIN_HZ']
    SPK_SEG_S, SPK_NSEG = _st._params['SPK_SEG_S'], _st._params['SPK_NSEG']
    SPK_HALF_MS = _st._params['SPK_HALF_MS']

    def spike_band(s):
        ts, fs = s["ts"], float(s["ts"].fs)
        hp = butter(3, SPK_BAND, btype="band", fs=fs, output="sos")
        seg = int(SPK_SEG_S * fs)
        starts = np.linspace(int(5 * fs), ts.n - seg - int(5 * fs), SPK_NSEG).astype(int)
        Ys = [sosfiltfilt(hp, ts.block(a, a + seg, s["names"]).T.astype(float), axis=-1) for a in starts]
        noise = np.median([np.median(np.abs(Y), 1) / 0.6745 for Y in Ys], 0)
        w = int(SPK_HALF_MS / 1000 * fs); ref_n = int(0.001 * fs); tol = int(0.0005 * fs)
        spikes = [[] for _ in s["names"]]
        for k, Y in enumerate(Ys):
            cross = []
            for j in range(Y.shape[0]):
                x = np.flatnonzero((Y[j, 1:] < -SPK_SD * noise[j]) & (Y[j, :-1] >= -SPK_SD * noise[j])) + 1
                pk = []
                for i in x:
                    if pk and i - pk[-1] < ref_n:
                        continue
                    e = min(i + int(0.0005 * fs), Y.shape[1]); pk.append(i + int(np.argmin(Y[j, i:e])))
                cross.append(np.array(pk, int))
            allc = np.sort(np.concatenate(cross)) if cross else np.array([], int)
            for j, pk in enumerate(cross):
                n_near = np.searchsorted(allc, pk + tol, "right") - np.searchsorted(allc, pk - tol, "left")
                for i in pk[(n_near < SPK_ARTEFACT_N) & (pk > w) & (pk < Y.shape[1] - w - 1)]:
                    spikes[j].append((k, i))
        s["spk"] = dict(Ys=Ys, noise=noise, spikes=spikes, w=w, fs=fs, dur=SPK_NSEG * SPK_SEG_S)
        rate = np.array([len(x) for x in spikes]) / s["spk"]["dur"]
        s["spk"]["rate"] = rate
        act = s["good"] & (rate >= SPK_MIN_HZ)
        print(f"{s['label']}: noise {np.median(noise[s['good']]):.1f} µV (median), threshold {SPK_SD} ×; contacts over {SPK_MIN_HZ}/s: "
              + ", ".join(f"{n} ({h:.0f} µm, {r:.1f}/s)" for n, h, r, a in zip(s["names"], s["z"], rate, act) if a))

    def waves(s, j, chans=None, n=None):
        p = s["spk"]; w = p["w"]
        ev = p["spikes"][j] if n is None else [p["spikes"][j][i] for i in np.linspace(0, len(p["spikes"][j]) - 1, min(n, len(p["spikes"][j]))).round().astype(int)]
        chans = [j] if chans is None else chans
        return np.array([p["Ys"][k][chans, i - w:i + w + 1] for k, i in ev])

    SPK = [s for s in S if s["label"] in ("10-31 13:30", "11-02 12:26")]
    for s in SPK:
        spike_band(s)

    fig, ax = plt.subplots(1, len(SPK), figsize=(8 * len(SPK), 11), sharey=True, layout="constrained")
    for a, s in zip(ax, SPK):
        p = s["spk"]; fs = p["fs"]; band = (s["z"] >= 475) & s["good"]
        best = (0, 0, -1)
        for k in range(SPK_NSEG):
            ii = np.concatenate([[i for kk, i in p["spikes"][j] if kk == k] for j in np.flatnonzero(band)] or [[]]).astype(int)
            if ii.size:
                h, e = np.histogram(ii, bins=np.arange(0, p["Ys"][k].shape[1], int(0.15 * fs)))
                if h.max() > best[2]:
                    best = (k, int(e[np.argmax(h)]), h.max())
        k, i0 = best[0], best[1]; L = int(0.15 * fs)
        X = p["Ys"][k][:, i0:i0 + L]; tm = np.arange(L) / fs * 1000
        sc = LANE_UM / (6 * np.median(p["noise"][s["good"]]))
        draw_traces(a, tm, X, s, sc, clip=3.0)
        a.set_title(f"{s['label']}: 300–6000 Hz, {6 * np.median(p['noise'][s['good']]):.0f} µV per lane (= 6 × noise)", fontsize=10); a.set_xlabel("ms")
    name_ticks(ax[0], SPK[0]); ax[0].set_ylabel("contact · height above tip (µm)")
    plt.show()

    for s in SPK:
        p = s["spk"]; act = np.flatnonzero(s["good"] & (p["rate"] >= SPK_MIN_HZ))
        act = act[np.argsort(-s["z"][act])]
        nc = min(len(act), 6); nr = -(-len(act) // nc)
        fig, ax = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.4 * nr), squeeze=False, layout="constrained")
        tm = np.arange(-p["w"], p["w"] + 1) / p["fs"] * 1000
        for a, j in zip(ax.flat, act):
            W = waves(s, j)[:, 0]; m = W.mean(0)
            for x in waves(s, j, n=40)[:, 0]:
                a.plot(tm, x, color="0.75", lw=0.4)
            a.plot(tm, m, color=INK, lw=1.4)
            it = int(np.argmin(m)); ip = it + int(np.argmax(m[it:]))
            a.set_title(f"{s['names'][j]} · {s['z'][j]:.0f} µm\n{len(W)} spikes, {p['rate'][j]:.1f}/s, {m[it]:.0f} µV, {tm[ip] - tm[it]:.2f} ms", fontsize=7)
            a.tick_params(labelsize=6); a.axhline(0, color="0.6", lw=0.5)
        for a in ax.flat[len(act):]:
            a.set_visible(False)
        fig.suptitle(f"{s['label']}: mean waveform per contact (black) over 40 single spikes (grey), µV against ms; trough-to-peak in the title", fontsize=10)
        plt.show()

    fig, ax = plt.subplots(1, len(SPK), figsize=(5.5 * len(SPK), 10), sharey=True, layout="constrained")
    for a, s in zip(ax, SPK):
        p = s["spk"]; act = np.flatnonzero(s["good"] & (p["rate"] >= SPK_MIN_HZ))
        j = act[np.argmin([waves(s, x)[:, 0].mean(0).min() for x in act])]
        M = waves(s, j, chans=list(range(len(s["names"])))).mean(0)
        tm = np.arange(-p["w"], p["w"] + 1) / p["fs"] * 1000
        sc = 1.2 * LANE_UM / abs(M[j].min())
        draw_traces(a, tm, M, s, sc, mark=(s["names"][j],), clip=3.0)
        a.axvline(0, color=MARK, ls="--", lw=0.6); a.set_xlabel("ms")
        a.set_title(f"{s['label']}: mean of {len(p['spikes'][j])} spikes on {s['names'][j]} ({s['z'][j]:.0f} µm), on every contact\n{abs(M[j].min()) / 1.2:.0f} µV per lane", fontsize=9)
        frac = np.abs(M.min(1)) / abs(M[j].min())
        print(f"{s['label']}: {s['names'][j]}'s spike reaches half its size on " + ", ".join(f"{n} ({h:.0f} µm)" for n, h, f_ in zip(s["names"], s["z"], frac) if f_ >= 0.5))
    name_ticks(ax[0], SPK[0]); ax[0].set_ylabel("contact · height above tip (µm)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s12_are_they_spikes(_st):
    """### Are they spikes?

Two checks on the same stretches. **Polarity:** an extracellular spike is negative on the contact nearest the cell, while noise
crosses `+SPK_SD` as often as `−SPK_SD`; so the ratio of negative to positive crossings is about 1 for noise (lower for an artefact
that goes positive) and clearly above 1 where there are cells. **Mains:** the phase of every negative crossing on the 60 Hz cycle;
a histogram far from flat means the crossings follow the line, not the tissue. A contact whose ratio stands out from the others,
with no 60 Hz locking, is the only evidence of spiking here; the waveform panels above cannot tell a cell from noise that just
crossed threshold."""
    GROUP, SPK, SPK_SD, ax, col, fs = _st.GROUP, _st.SPK, _st.SPK_SD, _st.ax, _st.col, _st.fs
    g, h, j, p, ph, s = _st.g, _st.h, _st.j, _st.p, _st.ph, _st.s
    x = _st.x
    for s in SPK:
        p = s["spk"]; fs = p["fs"]
        neg = np.zeros(len(s["names"])); pos = np.zeros(len(s["names"])); ph = []
        for k, Y in enumerate(p["Ys"]):
            for j in range(Y.shape[0]):
                y = Y[j] / p["noise"][j]
                dn = np.flatnonzero((y[1:] < -SPK_SD) & (y[:-1] >= -SPK_SD)); up = np.flatnonzero((y[1:] > SPK_SD) & (y[:-1] <= SPK_SD))
                neg[j] += dn.size; pos[j] += up.size
                ph.append((dn / fs * 60) % 1)
        ph = np.concatenate(ph); h = np.histogram(ph, bins=12, range=(0, 1))[0]
        ratio = neg / np.maximum(pos, 1)
        g = s["good"]
        s["spk"]["ratio"] = ratio
        print(f"{s['label']}: negative / positive crossings, median over good contacts {np.median(ratio[g]):.2f}; 60 Hz phase histogram max/min "
              f"{h.max() / max(h.min(), 1):.1f}; highest ratios: " + ", ".join(f"{s['names'][j]} ({s['z'][j]:.0f} µm) {ratio[j]:.2f}" for j in np.argsort(-np.where(g, ratio, -1))[:4]))

    fig, ax = plt.subplots(1, 2, figsize=(10, 7), sharey=True, layout="constrained")
    for s in SPK:
        p = s["spk"]; g = s["good"]; col = GROUP[s["group"]]
        ax[0].plot(p["ratio"][g], s["z"][g], "o-", color=col, ms=3, label=s["label"])
        ax[1].plot(np.array([len(x) for x in p["spikes"]])[g] / p["dur"], s["z"][g], "o-", color=col, ms=3)
    ax[0].axvline(1, color="0.5", lw=0.8); ax[0].set_xlabel("negative / positive crossings (1 = noise)")
    ax[1].set_xlabel("negative crossings kept (/s)"); ax[0].set_ylabel("height above tip (µm)"); ax[0].legend(frameon=False, fontsize=8)
    plt.show()
    _st.keep(locals())


@STEPS.append
def s13_contact_impedances_11_02(_st):
    """## 8. Contact impedances, 11-02

`surgeryRoomImpedance11022026.xml` (Intan, 1 kHz) beside the recordings. The file names contacts `CH1`–`CH32`; they are taken to
be headstage inputs, the same numbers as `A_CH1`–`A_CH32`. A working contact has a phase of roughly −35° to −50°; one near −90°
is a capacitor, i.e. open. Drawn by height on the probe with the contacts this notebook leaves out marked."""
    ALWAYS_OUT, BASE, COUPLED, FLAG, INK, MARK = _st.ALWAYS_OUT, _st.BASE, _st.COUPLED, _st.FLAG, _st.INK, _st.MARK
    S, a, ax, c, h, lab = _st.S, _st.a, _st.ax, _st.c, _st.h, _st.lab
    n, s, v, x = _st.n, _st.s, _st.v, _st.x
    import xml.etree.ElementTree as ET
    IMP = {c.get("name"): (float(c.get("magnitude")) / 1e6, float(c.get("phase")))
           for h in ET.parse(BASE.parent / "surgeryRoomImpedance11022026.xml").getroot() for c in h}
    s = S[-1]
    mag = np.array([IMP[n.replace("A_", "")][0] for n in s["names"]]); phs = np.array([IMP[n.replace("A_", "")][1] for n in s["names"]])
    out = ~s["good"] | np.isin(s["names"], ALWAYS_OUT)
    fig, ax = plt.subplots(1, 2, figsize=(9, 7), sharey=True, layout="constrained")
    for a, v, lab in ((ax[0], mag, "|Z| at 1 kHz (MΩ)"), (ax[1], phs, "phase at 1 kHz (°)")):
        a.plot(v, s["z"], "o", ms=4, color=INK, mfc="none")
        a.plot(v[out], s["z"][out], "o", ms=5, color=FLAG, label="flagged or left out")
        a.plot(v[np.isin(s["names"], COUPLED)], s["z"][np.isin(s["names"], COUPLED)], "x", ms=6, color=MARK, label="coupled group")
        a.set_xlabel(lab)
    ax[0].set_xscale("log"); ax[0].set_ylabel("height above tip (µm)"); ax[1].legend(frameon=False, fontsize=8)
    plt.show()
    for n, m_, p_ in sorted(zip(s["names"], mag, phs), key=lambda x: x[2])[:8]:
        print(f"{n}: {m_:.1f} MΩ, {p_:.0f}°{' (left out)' if n in ALWAYS_OUT or n in COUPLED or not s['good'][s['names'].index(n)] else ''}")
    print(f"median of the rest: {np.median(np.sort(mag)[:-8]):.1f} MΩ")
    _st.keep(locals())


def run(cfg: dict, out=None) -> dict:
    return run_steps(STEPS, cfg, out)
