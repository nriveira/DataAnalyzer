"""Raw traces on every electrode site (was notebooks/raw_events.ipynb).

Generated from the notebook: each step below is one of its code cells, kept as it was, with the markdown
before it as the docstring. `_st` carries every variable from step to step (_st.name), and the UPPER_CASE
settings come from the config's [params] (_st._params). `run(cfg, out)` runs every step and saves each figure.

The notebook's introduction:

# Raw traces on every electrode site

Theta and the other events of the two latest depths, on **all 32 contacts**, as recorded: Record Node 110 (Channel Map
only), 30 kHz, no filter, no re-referencing, referenced to the cerebellum. Each trace only has its own median over the
window taken off so it sits on its lane. Lanes are drawn at the contact's height above the tip, so the zigzag's two sides
alternate; every figure states its µV per lane (25 µm).

Contacts the channel check flags or the theta CSD left out are drawn, not hidden, in vermillion. The contact an event was
detected on, or the theta reference, is blue.

So that the examples are not only the best ones, each event type shows ranks across its strength: the strongest, then the
90th, 75th, 50th and 25th percentile. The last panel is the mean of the raw traces over the events. Online detections
have no strength of their own, so those are taken evenly through the recording.
"""
from __future__ import annotations

from . import common, config  # noqa: F401  (common puts DataAnalyzer on the path)
from .common import plt, State, run_steps  # noqa: F401

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, hilbert, find_peaks
from dataanalyzer import io as dio, probe as pr, swr, channels as chq, detect

STEPS = []


@STEPS.append
def s01(_st):
    """(no notes)"""
    INK, FLAG, MARK = _st._params['INK'], _st._params['FLAG'], _st._params['MARK']
    _st.keep(locals())


@STEPS.append
def s02_settings(_st):
    """## 1. Settings

`pyr` is the contact for the offline ripples: the presumed *s. pyramidale* of each depth. `det` is the online detector's
input. `pos` is where the large positive events are looked for: `A_CH11`, just below the coupled group, at 13:30 (the rule
in section 3 lands on a contact with so much theta that its threshold is 1.7 mV), else that rule. `exclude` are the coupled
contacts at 13:30."""
    FLAG, INK, MARK = _st.FLAG, _st.INK, _st.MARK
    BASE = _st._params['BASE']
    RECORDINGS = _st._params['RECORDINGS']
    STREAM = _st._params['STREAM']
    FS_LFP = _st._params['FS_LFP']
    THETA = _st._params['THETA']
    TOP_FRAC = _st._params['TOP_FRAC']                      # high-amplitude theta: the envelope in this top fraction...
    MIN_CYCLES = _st._params['MIN_CYCLES']                       # ...for at least this many cycles
    RANKS = _st._params['RANKS']        # percentiles of event strength shown
    MAX_MEAN = _st._params['MAX_MEAN']                       # events in the mean panel, evenly through the set
    LANE_UM = _st._params['LANE_UM']
    CLIP_LANES = _st._params['CLIP_LANES']                     # drawn excursions stop here, stated in every figure
    FAST_HZ = _st._params['FAST_HZ']                      # the second row of the event figures: everything above this, mains harmonics notched
    LINE_HZ = _st._params['LINE_HZ']
    PAD_S = _st._params['PAD_S']                          # read either side of a window, so the notches settle outside it
    SEED = _st._params['SEED']

    def bp(X, band, fs, order=3):
        return sosfiltfilt(butter(order, band, btype="band", fs=fs, output="sos"), X, axis=-1)

    def load(rec):
        ts = dio.load(rec["path"], stream=STREAM)
        layout = pr.auto_probe(ts.source, len(ts.headstage_channels())).layout(ts.names, ts.channel_info, ts.units)
        by = sorted(layout["contacts"], key=lambda c: -c["y_um"])
        names = [c["name"] for c in by]
        z = np.array([c["y_um"] for c in by], float)
        auto = sorted(chq.channel_quality(ts, layout).get("auto") or {})
        bad = sorted(set(auto) | set(rec["exclude"]))
        t, X, fs = swr.decimated(ts, names, FS_LFP)
        print(f"{rec['label']}: {ts.duration:.0f} s; flagged: {', '.join(auto) or 'none'}; coupled group: {', '.join(rec['exclude']) or 'none'}")
        return dict(rec, ts=ts, names=names, z=z, bad=bad, good=~np.isin(names, bad), t=t, X=np.asarray(X, float), fs=fs)

    S = [load(r) for r in RECORDINGS]

    def raw(s, t0, t1):
        """(time, contacts × samples): the recorded µV around each trace's own median. Always round((t1 − t0) × fs) samples."""
        ts = s["ts"]
        i0 = int(np.searchsorted(ts.t, t0)); i1 = i0 + int(round((t1 - t0) * float(ts.fs)))
        X = ts.block(i0, i1, s["names"]).T.astype(float)
        return ts.t[i0:i1], X - np.median(X, 1, keepdims=True)

    def draw(a, tm, X, s, sc, mark=(), clip=CLIP_LANES):
        """One lane per contact. Excursions are cut at ±clip lanes so one large event does not cover the whole probe."""
        for j, name in enumerate(s["names"]):
            col = MARK if name in mark else (INK if s["good"][j] else FLAG)
            a.plot(tm, np.clip(X[j] * sc, -clip * LANE_UM, clip * LANE_UM) + s["z"][j], color=col, lw=0.45)
        a.set_ylim(s["z"].min() - 3 * LANE_UM, s["z"].max() + 3 * LANE_UM)
        a.tick_params(axis="y", length=0); a.set_xlim(tm[0], tm[-1])

    def name_lanes(a, s):
        """After every panel of a shared y axis is drawn: contact and height on the left."""
        a.set_yticks(s["z"]); a.set_yticklabels([f"{n} · {h:.0f}" for n, h in zip(s["names"], s["z"])], fontsize=5.5)

    def scale_of(Xs, s, q=98.0):
        """µV→lane scale: for the typical good contact the q-th percentile of |signal| spans a lane."""
        X = np.concatenate(Xs, axis=1)[s["good"]]
        return LANE_UM / max(np.median(np.percentile(np.abs(X), q, axis=1)), 1.0)
    _st.keep(locals())


@STEPS.append
def s03_theta(_st):
    """## 2. Theta

High-amplitude stretches are those of `theta_csd.ipynb`. The three longest, 2 s each, then the quietest 2 s of theta in
the recording. The grey band marks the stretch; thin vertical lines are the theta troughs of the reference contact, so a
phase shift across depth shows as peaks sliding away from them."""
    CLIP_LANES, LANE_UM, MARK, MIN_CYCLES, S, THETA = _st.CLIP_LANES, _st.LANE_UM, _st.MARK, _st.MIN_CYCLES, _st.S, _st.THETA
    TOP_FRAC, bp, draw, name_lanes, raw, scale_of = _st.TOP_FRAC, _st.bp, _st.draw, _st.name_lanes, _st.raw, _st.scale_of
    def theta_of(s):
        fs = s["fs"]
        th = bp(s["X"], THETA, fs)
        gi = np.flatnonzero(s["good"])
        ref = int(gi[np.argmax(np.median(np.abs(hilbert(th[gi], axis=-1)), 1))])
        env = np.abs(hilbert(th[ref]))
        n = int(0.25 * fs)
        env_s = np.convolve(env, np.ones(n) / n, "same")
        hi = env_s >= np.quantile(env_s, 1 - TOP_FRAC)
        d = np.diff(hi.astype(int)); a = np.flatnonzero(d == 1) + 1; b = np.flatnonzero(d == -1) + 1
        if hi[0]: a = np.insert(a, 0, 0)
        if hi[-1]: b = np.append(b, hi.size)
        keep = (b - a) >= MIN_CYCLES / np.mean(THETA) * fs
        ep = np.c_[a[keep], b[keep]]
        ep = ep[np.argsort(ep[:, 0] - ep[:, 1])]
        y = th[ref]
        tr = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:])) + 1
        m = int(2 * fs)
        quiet = np.convolve(env_s, np.ones(m) / m, "valid")[int(fs):-int(fs)]
        q = int(np.argmin(quiet)) + int(fs)
        s.update(ref=ref, ep=ep, tr=tr, quiet=q + m // 2)
        print(f"{s['label']}: reference {s['names'][ref]} ({s['z'][ref]:.0f} µm), {len(ep)} stretches; longest " +
              ", ".join(f"{(j - i) / fs:.2f} s" for i, j in ep[:3]) + f"; median {np.median(ep[:, 1] - ep[:, 0]) / fs:.2f} s")

    for s in S:
        theta_of(s)

    def theta_fig(s, half_s, mark_troughs=True):
        t = s["t"]
        centres = [(t[i] + t[j - 1]) / 2 for i, j in s["ep"][:3]] + [t[s["quiet"]]]
        data = [raw(s, c - half_s, c + half_s) for c in centres]
        sc = scale_of([X for _, X in data[:3]], s)
        fig, ax = plt.subplots(1, 4, figsize=(22, 9), sharey=True, layout="constrained")
        ref = s["names"][s["ref"]]
        for k, (a, c, (tt, X)) in enumerate(zip(ax, centres, data)):
            tm = tt - c
            if k < 3:
                i, j = s["ep"][k]
                a.axvspan(t[i] - c, t[j - 1] - c, color="0.9", lw=0)
            if mark_troughs:
                for u in t[s["tr"]]:
                    if abs(u - c) < half_s:
                        a.axvline(u - c, color=MARK, lw=0.4, alpha=0.5)
            draw(a, tm, X, s, sc, mark=(ref,))
            a.set_title((f"high theta, {t[s['ep'][k][1] - 1] - t[s['ep'][k][0]]:.1f} s stretch" if k < 3 else "quietest theta") +
                        f"\nat {c - t[0]:.1f} s", fontsize=10)
            a.set_xlabel("s")
        name_lanes(ax[0], s)
        fig.suptitle(f"{s['label']}: raw, every contact, {LANE_UM / sc:.0f} µV per 25 µm lane (same scale in all panels, cut at ±{CLIP_LANES:.0f} lanes); "
                     f"{ref} blue, flagged contacts vermillion", fontsize=11)
        plt.show()

    for s in S:
        theta_fig(s, 1.0)
    _st.keep(locals())


@STEPS.append
def s04_one_cycle_at_full_resolution(_st):
    """### One cycle at full resolution

The same stretches, ±200 ms: about three theta cycles, with the spikes riding on them."""
    S, s, theta_fig = _st.S, _st.s, _st.theta_fig
    for s in S:
        theta_fig(s, 0.2)
    _st.keep(locals())


@STEPS.append
def s05_finding_the_other_events(_st):
    """## 3. Finding the other events

- **Offline ripples**: the standard NSS method (120–200 Hz, peak over 5 SD, edges at 2 SD, 15–100 ms) on `pyr`; strength =
  the peak NSS.
- **Online detections**: the Ripple Detector's TTL, marked confirmed when the same NSS method on its input agrees within
  50 ms, as in `swr_events.ipynb`.
- **Large positive events**: 1–200 Hz peaks over 6 × the median absolute amplitude, 50 ms apart at least, on `pos` or else
  the good contact where they are largest: the dentate-spike rule, here the way to find the 1–5 mV events of the coupled
  contacts. Strength = peak height.
- **Spiking bursts**: 300–3000 Hz, median across good contacts removed, rectified and scaled per contact, averaged over the
  good contacts, smoothed over 20 ms, peaks over 6 robust SD at least 100 ms apart. Strength = peak z.
- **Random times**, the same number as the offline ripples."""
    S, SEED, bp, s = _st.S, _st.SEED, _st.bp, _st.s
    def nss(s, ch):
        ts = s["ts"]
        t, _, sig, _ = swr.nss_signal(ts, ch, low_hz=120.0, high_hz=200.0, order=3, smooth_ms=swr.NSS_SMOOTH_MS)
        kept, _ = swr.nss_events(sig, t, 2.0, 5.0, 15.0, 100.0, 30.0)
        return t, sig, kept

    def positive(s):
        Y = bp(s["X"], (1.0, 200.0), s["fs"], order=4)
        best = None
        for j in ([s["names"].index(s["pos"])] if s["pos"] else np.flatnonzero(s["good"])):
            thr = 6 * np.median(np.abs(Y[j]))
            pk, _ = find_peaks(Y[j], height=thr, distance=int(0.05 * s["fs"]))
            if pk.size and (best is None or np.mean(Y[j, pk]) > best[2]):
                best = (j, pk, np.mean(Y[j, pk]), Y[j, pk], thr)
        return best

    def bursts(s, chunk_s=10.0, pad_s=0.1, bin_ms=5.0):
        ts = s["ts"]; fs = float(ts.fs)
        sos = butter(3, (300.0, 3000.0), btype="band", fs=fs, output="sos")
        names = [n for n, g in zip(s["names"], s["good"]) if g]
        n = int(chunk_s * fs); p = int(pad_s * fs); b = int(bin_ms / 1000 * fs)
        scale = None; out = []
        for i in range(p, ts.t.size - n - p, n):
            Y = sosfiltfilt(sos, ts.block(i - p, i + n + p, names).T.astype(float), axis=-1)
            Y = (Y - np.median(Y, 0))[:, p:p + n]
            if scale is None:
                scale = 1.4826 * np.median(np.abs(Y), 1, keepdims=True)
            A = np.abs(Y / scale).mean(0)
            out.append(A[:A.size // b * b].reshape(-1, b).mean(1))
        y = np.concatenate(out)
        y = np.convolve(y, np.ones(4) / 4, "same")
        z = (y - np.median(y)) / (1.4826 * np.median(np.abs(y - np.median(y))))
        tb = ts.t[p] + (np.arange(y.size) + 0.5) * b / fs
        pk, _ = find_peaks(z, height=6.0, distance=int(100 / bin_ms))
        return tb[pk], z[pk]

    rng = np.random.default_rng(SEED)
    for s in S:
        ts = s["ts"]; E = {}
        t, sig, kept = nss(s, s["pyr"])
        tp = np.array([e["peak"] for e in kept])
        E["ripple"] = (tp, np.interp(tp, t, sig))
        line = next(l for l in ts.ttl if l.get("source") == "Ripple Detector")
        on = np.asarray(line["on"], float)
        on = on[(on > ts.t[0] + 1) & (on < ts.t[-1] - 1)]
        _, _, kd = nss(s, s["det"])
        cmp = detect.compare({"name": "off", "label": "off", "events": kd, "rejected": [], "t0": float(ts.t[0]), "t1": float(ts.t[-1])},
                             {"name": "on", "label": "on", "events": [{"start": float(a), "end": float(a), "peak": float(a)} for a in on],
                              "t0": float(ts.t[0]), "t1": float(ts.t[-1])}, tol_ms=50.0, include_rejected=True)
        conf = np.array([r["status"] == "matched" for r in sorted(cmp["rows_b"], key=lambda r: r["start"])])
        E["online"] = (on, conf)
        j, pk, _, h, thr = positive(s)
        s["pos_ch"] = s["names"][j]
        E["positive"] = (s["t"][pk], h)
        E["burst"] = bursts(s)
        E["random"] = (np.sort(rng.uniform(ts.t[0] + 1, ts.t[-1] - 1, max(tp.size, 20))), None)
        s["E"] = E
        dur = ts.duration / 60
        print(f"{s['label']}: {tp.size} offline ripples on {s['pyr']} ({tp.size / dur:.1f}/min); {on.size} online on {s['det']} ({on.size / dur:.1f}/min), "
              f"{conf.sum()} confirmed ({conf.mean() * 100:.0f} %); {pk.size} positive events on {s['pos_ch']} (> {thr:.0f} µV, {pk.size / dur:.1f}/min); "
              f"{E['burst'][0].size} spiking bursts ({E['burst'][0].size / dur:.1f}/min)")
    _st.keep(locals())


@STEPS.append
def s06_the_events_raw(_st):
    """## 4. The events, raw

One figure per event type and recording: five examples at one µV scale, and the mean over the events at its own scale. Top
row raw; bottom row the same data above 100 Hz with the mains harmonics notched, where ripples and spikes are visible
without the slow waves they ride on and without the steady 180 Hz. The scale of the examples fits the typical contact, so a
contact far larger than the rest is cut at ±3 lanes; the means are scaled to their largest good contact."""
    CLIP_LANES, FAST_HZ, LANE_UM, LINE_HZ, MARK, MAX_MEAN = _st.CLIP_LANES, _st.FAST_HZ, _st.LANE_UM, _st.LINE_HZ, _st.MARK, _st.MAX_MEAN
    PAD_S, RANKS, draw, h, name_lanes, raw = _st.PAD_S, _st.RANKS, _st.draw, _st.h, _st.name_lanes, _st.raw
    s, scale_of = _st.s, _st.scale_of
    def picks(times, strength):
        """Indices of the examples and their captions."""
        if times.size == 0:
            return [], []
        if strength is None or strength.dtype == bool:
            idx = np.linspace(0, times.size - 1, 5).round().astype(int)
            cap = ["confirmed" if strength is not None and strength[i] else ("not confirmed" if strength is not None else "") for i in idx]
            return list(idx), cap
        o = np.argsort(strength)
        idx = [o[int(round(r / 100 * (o.size - 1)))] for r in RANKS]
        return idx, ["strongest" if r == 100 else f"{r}th pct" for r in RANKS]

    def fast_part(X, fs):
        """Above FAST_HZ with the mains harmonics up to 480 Hz notched: on these recordings 180 Hz otherwise fills the row."""
        for k in range(2, 9):
            b, a = iirnotch(LINE_HZ * k, 30.0, fs)
            X = filtfilt(b, a, X, axis=-1)
        return sosfiltfilt(butter(3, FAST_HZ, btype="high", fs=fs, output="sos"), X, axis=-1)

    def gallery(s, key, half_ms, what, mark=(), q=98.0):
        times, strength = s["E"][key]
        h = half_ms / 1000; fs = float(s["ts"].fs); w = h + PAD_S; n = int(round(PAD_S * fs))
        inside = (times - w >= s["ts"].t[0]) & (times + w < s["ts"].t[-1])
        times = times[inside]; strength = None if strength is None else strength[inside]
        if times.size == 0:
            print(f"{s['label']}: no {what}"); return
        idx, cap = picks(times, strength)
        trim = lambda X: X[:, n:X.shape[1] - n]
        data = [raw(s, times[i] - w, times[i] + w)[1] for i in idx]
        tw = (np.arange(data[0].shape[1] - 2 * n) / fs - h) * 1000
        sub = times[np.linspace(0, times.size - 1, min(times.size, MAX_MEAN)).round().astype(int)]
        sum_ = 0.0
        for c in sub:
            sum_ = sum_ + raw(s, c - w, c + w)[1]          # the filters are linear: the mean of the filtered is the filtered mean
        M = sum_ / sub.size
        Mr = trim(M); Mr = Mr - np.median(Mr[:, :Mr.shape[1] // 5], 1, keepdims=True)
        panels = [("raw", [trim(X) - np.median(trim(X), 1, keepdims=True) for X in data], Mr),
                  (f"> {FAST_HZ:.0f} Hz, mains notched", [trim(fast_part(X, fs)) for X in data], trim(fast_part(M, fs)))]
        fig, ax = plt.subplots(2, 6, figsize=(24, 18), sharey=True, layout="constrained")
        for row, (name, Xs, Mean) in zip(ax, panels):
            sc = scale_of(Xs, s, q)
            scm = 2.5 * LANE_UM / max(np.abs(Mean[s["good"]]).max(), 1.0)
            for k, (a, i, c, X) in enumerate(zip(row, idx, cap, Xs)):
                draw(a, tw, X, s, sc, mark=mark)
                a.axvline(0, color=MARK, ls="--", lw=0.7); a.set_xlabel("ms")
                a.set_title(f"{name}: {c + ', ' if c else ''}{times[i] - s['ts'].t[0]:.2f} s" + (f" ({LANE_UM / sc:.0f} µV per lane)" if k == 0 else ""), fontsize=9)
            draw(row[5], tw, Mean, s, scm, mark=mark)
            row[5].axvline(0, color=MARK, ls="--", lw=0.7); row[5].set_xlabel("ms")
            row[5].set_title(f"{name}: mean of {sub.size}, {LANE_UM / scm:.0f} µV per lane", fontsize=9)
            name_lanes(row[0], s)
        fig.suptitle(f"{s['label']}: {what}, n = {times.size}; flagged contacts vermillion; traces cut at ±{CLIP_LANES:.0f} lanes", fontsize=11)
        plt.show()
    _st.keep(locals())


@STEPS.append
def s07_offline_ripples(_st):
    """### Offline ripples"""
    S, gallery, s = _st.S, _st.gallery, _st.s
    for s in S:
        gallery(s, "ripple", 100.0, f"offline ripples on {s['pyr']} (blue)", mark=(s["pyr"],))
    _st.keep(locals())


@STEPS.append
def s08_online_detections(_st):
    """### Online detections

Aligned on the TTL."""
    S, gallery, s = _st.S, _st.gallery, _st.s
    for s in S:
        gallery(s, "online", 100.0, f"online detections, input {s['det']} (blue)", mark=(s["det"],))
    _st.keep(locals())


@STEPS.append
def s09_large_positive_events(_st):
    """### Large positive events"""
    S, gallery, s = _st.S, _st.gallery, _st.s
    for s in S:
        gallery(s, "positive", 150.0, f"positive events on {s['pos_ch']} (blue)", mark=(s["pos_ch"],), q=99.5)
    _st.keep(locals())


@STEPS.append
def s10_spiking_bursts(_st):
    """### Spiking bursts"""
    S, gallery, s = _st.S, _st.gallery, _st.s
    for s in S:
        gallery(s, "burst", 100.0, "spiking bursts")
    _st.keep(locals())


@STEPS.append
def s11_random_times(_st):
    """### Random times

What any ±100 ms of this recording looks like, to read the rest against."""
    S, gallery, s = _st.S, _st.gallery, _st.s
    for s in S:
        gallery(s, "random", 100.0, "random times")
    _st.keep(locals())


@STEPS.append
def s12_what_the_traces_suggest_measured(_st):
    """## 5. What the traces suggest, measured

**Is there a sharp wave under the ripples, and at what depth?** For each contact: the median over events of the 1–40 Hz LFP
within ±10 ms of the ripple peak, relative to −100 to −60 ms; and the 120–200 Hz power (harmonics notched) within ±25 ms in dB
over the same at random times. The median, so that a few very large events cannot set it. Events within 200 ms of a large
positive event are left out. Random times are the control for the first column too.

**What are the large positive events?** Every example shows sharp transients at the same instant on the whole probe, so
their share at moments of movement (accelerometer, robust z > 2) is compared with random times."""
    FLAG, INK, LINE_HZ, S, bp, s = _st.FLAG, _st.INK, _st.LINE_HZ, _st.S, _st.bp, _st.s
    tp = _st.tp
    def profile(s, times):
        fs = s["fs"]; L = bp(s["X"], (1.0, 40.0), fs)
        R = s["X"]
        for k in (2, 3, 4):
            b, a = iirnotch(LINE_HZ * k, 30.0, fs)
            R = filtfilt(b, a, R, axis=-1)
        R = bp(R, (120.0, 200.0), fs) ** 2
        idx = np.searchsorted(s["t"], times)
        idx = idx[(idx > int(0.2 * fs)) & (idx < s["t"].size - int(0.2 * fs))]
        w = int(0.010 * fs); b0, b1 = int(0.100 * fs), int(0.060 * fs); wr = int(0.025 * fs)
        dL = np.array([L[:, i - w:i + w + 1].mean(1) - L[:, i - b0:i - b1].mean(1) for i in idx])
        pw = np.array([R[:, i - wr:i + wr + 1].mean(1) for i in idx])
        return np.median(dL, 0), pw.mean(0), idx.size

    fig, ax = plt.subplots(1, 2 * len(S), figsize=(5 * len(S) * 2 / 2, 7), sharey=True, layout="constrained")
    for r, s in enumerate(S):
        tp = s["E"]["ripple"][0]; tq = s["E"]["positive"][0]
        near = np.array([np.any(np.abs(tq - u) < 0.2) for u in tp])
        d, p, n = profile(s, tp[~near])
        dc, pc, _ = profile(s, s["E"]["random"][0])
        db = 10 * np.log10(p / pc)
        g = s["good"]; z = s["z"]
        a0, a1 = ax[2 * r], ax[2 * r + 1]
        for a, y, yc, lab in ((a0, d, dc, "LFP at the ripple (µV)"), (a1, db, None, "120–200 Hz (dB over random)")):
            a.plot(y[g], z[g], color=INK, marker="o", ms=3, lw=1, label="ripples")
            if yc is not None:
                a.plot(yc[g], z[g], color="0.65", lw=1, label="random times")
            a.scatter(y[~g], z[~g], s=14, facecolors="none", edgecolors=FLAG, zorder=3)
            a.axvline(0, color="0.8", lw=0.8); a.set_xlabel(lab, fontsize=9)
        a0.set_title(f"{s['label']}: {n} ripples on {s['pyr']}", fontsize=10, loc="left")
        if r == 0:
            a0.legend(frameon=False, fontsize=8); a0.set_ylabel("height above tip (µm)")
        gi = np.flatnonzero(g)
        jd, jp = gi[np.argmin(d[gi])], gi[np.argmax(db[gi])]
        half = gi[d[gi] <= d[jd] / 2]
        print(f"{s['label']}: {n} ripples, {near.sum()} left out beside a positive event; most negative {d[jd]:.0f} µV at {z[jd]:.0f} µm "
              f"(random {dc[jd]:+.0f}), half of that from {z[half].min():.0f} to {z[half].max():.0f} µm; most positive {d[gi].max():+.0f} µV at {z[gi[np.argmax(d[gi])]]:.0f} µm; "
              f"ripple power largest {db[jp]:+.1f} dB at {z[jp]:.0f} µm, median contact {np.median(db[gi]):+.1f} dB")

    for s in S:
        tm_, y = detect.motion_signal(s["ts"])
        y = (y - np.median(y)) / (1.4826 * np.median(np.abs(y - np.median(y))))
        at = lambda u: np.interp(u, tm_, y)
        tq, tr = s["E"]["positive"][0], s["E"]["random"][0]
        print(f"{s['label']}: positive events with movement z > 2: {(at(tq) > 2).mean() * 100:.0f} % of {tq.size} ({s['pos_ch']}); random times {(at(tr) > 2).mean() * 100:.0f} %; "
              f"median z {np.median(at(tq)):.1f} vs {np.median(at(tr)):.1f}")
    _st.keep(locals())


@STEPS.append
def s13_any_moment(_st):
    """## 6. Any moment

`show(0, 512.3)` draws recording 0 at that time from its start; `half_ms` sets the width."""
    LANE_UM, S, a, at, draw, h = _st.LANE_UM, _st.S, _st.a, _st.at, _st.draw, _st.h
    name_lanes, r, raw, s, scale_of = _st.name_lanes, _st.r, _st.raw, _st.s, _st.scale_of
    def show(r, at, half_ms=200.0, mark=()):
        s = S[r]; c = s["ts"].t[0] + at; h = half_ms / 1000
        tt, X = raw(s, c - h, c + h)
        sc = scale_of([X], s)
        fig, a = plt.subplots(figsize=(11, 9), layout="constrained")
        draw(a, (tt - c) * 1000, X, s, sc, mark=mark)
        name_lanes(a, s)
        a.set_xlabel("ms"); a.set_title(f"{s['label']} at {at:.2f} s, {LANE_UM / sc:.0f} µV per 25 µm lane", fontsize=10)
        plt.show()
    _st.keep(locals())


def run(cfg: dict, out=None) -> dict:
    return run_steps(STEPS, cfg, out)
