"""U1, 11-02 12:26: theta by depth, and ripples on every contact (was notebooks/theta_swr_20261102.ipynb).

Generated from the notebook: each step below is one of its code cells, kept as it was, with the markdown
before it as the docstring. `_st` carries every variable from step to step (_st.name), and the UPPER_CASE
settings come from the config's [params] (_st._params). `run(cfg, out)` runs every step and saves each figure.

The notebook's introduction:

# U1, 11-02 12:26: theta by depth, and ripples on every contact

The 34-minute recording of 2026-11-02 12:26 (raw branch, Record Node 110: Channel Map only). `where_in_hippocampus.ipynb`
places it where 10-31 13:30 was (theta profile within 10–40 µm), which reads as tip near the fissure, *s. radiatum* below
~425 µm and the presumed *s. pyramidale* at ~500–570 µm above the tip. This notebook looks at that recording alone:

1. **Theta.** High-amplitude theta events, raw on every contact, the same events band-passed 4–10 Hz, their cycle average by
   depth, its CSD (with how far contact gain errors move it), and theta phase and amplitude by depth.
2. **Ripples.** The 150–250 Hz amplitude on every contact over the whole recording, a ripple detection run on **each contact
   separately**, and from the events found: on which contacts they are largest, whether they are local, and every kept event on
   its own (raw, 150–250 Hz and the CSD of its 150–250 Hz signal), whether they come at rest (ripples do) or during theta (they should not), and the online
   Ripple Detector's pulses against them.

Contacts left out: those the project's channel check flags, the coupled group at 575–700 µm and A_CH3 (the capacitive,
poorly connected contacts of the 11-02 impedance test) and the three flagged in most recordings. They are drawn in vermillion.
"""
from __future__ import annotations

from . import common, config  # noqa: F401  (common puts DataAnalyzer on the path)
from .common import plt, State, run_steps  # noqa: F401

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.fft import next_fast_len
from dataanalyzer import io as dio, probe as pr, swr, channels as chq, detect

STEPS = []


@STEPS.append
def s01(_st):
    """(no notes)"""
    INK, FLAG, MARK = _st._params['INK'], _st._params['FLAG'], _st._params['MARK']
    _st.keep(locals())


@STEPS.append
def s02_settings(_st):
    """## 1. Settings"""
    REC = _st._params['REC']
    COUPLED = _st._params['COUPLED']
    CAPACITIVE = _st._params['CAPACITIVE']
    ALWAYS_OUT = _st._params['ALWAYS_OUT']
    FS_TARGET = _st._params['FS_TARGET']
    LANE_UM = _st._params['LANE_UM']

    THETA = _st._params['THETA']                  # finds the high-amplitude theta events
    BAND = _st._params['BAND']                   # the band every theta trace and profile is drawn in
    DELTA = _st._params['DELTA']
    TOP_FRAC = _st._params['TOP_FRAC']
    MIN_CYCLES = _st._params['MIN_CYCLES']                       # ... for at least three cycles
    HALF_MS = _st._params['HALF_MS']
    OUTLIER_MAD = _st._params['OUTLIER_MAD']
    MIN_PLV = _st._params['MIN_PLV']
    CSD_WIN_UM, CSD_GAIN_SD = _st._params['CSD_WIN_UM'], _st._params['CSD_GAIN_SD']

    RIP = _st._params['RIP']                 # ripple band; the 180 and 240 Hz mains harmonics are notched out inside it
    RIP_SMOOTH_MS = _st._params['RIP_SMOOTH_MS']
    Z_PEAK, Z_EDGE = _st._params['Z_PEAK'], _st._params['Z_EDGE']
    RIP_MS = _st._params['RIP_MS']
    MERGE_MS = _st._params['MERGE_MS']
    GLOBAL_Z = _st._params['GLOBAL_Z']                       # rejected when the median over all good contacts is this high at the event peak (probe-wide)
    GROUP_Z = _st._params['GROUP_Z']                        # ... or when the median over the left-out coupled group and A_CH3 is this high (their transients)
    FAR_UM = _st._params['FAR_UM']                       # localization: contacts farther than this from the peak contact must stay under Z_EDGE at the peak,
    LOCAL_Z = _st._params['LOCAL_Z']                        # and the peak contact must exceed the probe-wide median z by this
    TRANS_Z = _st._params['TRANS_Z']                        # rejected when the median |first difference| over the good contacts (robust z) passes this within ±10 ms: a step or clip
    LINE_MAX = _st._params['LINE_MAX']
    SW_BAND = _st._params['SW_BAND']
    TTL_BLANK_MS = _st._params['TTL_BLANK_MS']                   # TTL3/TTL4 test markers leave a ≤1 ms blip: ±5 ms around each is left out of the ripple analysis
    SW_HALF_MS = _st._params['SW_HALF_MS']
    _st.keep(locals())


@STEPS.append
def s03_loading_and_states(_st):
    """## 2. Loading and states

All 32 electrodes decimated to 1250 Hz in one pass, ordered shallow → deep by height above the tip. Theta / delta of the
probe-wide median, smoothed over 2 s, labels the **theta state** (its top fifth) and **rest** (below its median with the
accelerometer near its resting level)."""
    ALWAYS_OUT, CAPACITIVE, COUPLED, DELTA, FS_TARGET, MARK = _st.ALWAYS_OUT, _st.CAPACITIVE, _st.COUPLED, _st.DELTA, _st.FS_TARGET, _st.MARK
    REC, THETA, TTL_BLANK_MS = _st.REC, _st.THETA, _st.TTL_BLANK_MS
    def sos(band, fs, order=3):
        return butter(order, band, btype="band", fs=fs, output="sos")

    def bp(X, band, fs, order=3):
        return sosfiltfilt(sos(band, fs, order), X, axis=-1)

    def smooth(y, n):
        c = np.cumsum(np.r_[0.0, y]); h = n // 2
        i = np.arange(y.size); lo = np.clip(i - h, 0, y.size); hi = np.clip(i + h + 1, 0, y.size)
        return (c[hi] - c[lo]) / (hi - lo)

    def env_of(y):
        n = y.shape[-1]
        return np.abs(hilbert(y, N=next_fast_len(n), axis=-1)[..., :n])

    ts = dio.load(REC["path"], stream=REC["stream"])
    layout = pr.auto_probe(ts.source, len(ts.headstage_channels())).layout(ts.names, ts.channel_info, ts.units)
    by = sorted(layout["contacts"], key=lambda c: -c["y_um"])
    names = [c["name"] for c in by]
    z = np.array([c["y_um"] for c in by], float)
    col = np.array([c["column"] for c in by])
    q = chq.channel_quality(ts, layout)
    auto = q.get("auto") or {}
    bad = sorted(set(auto) | set(COUPLED) | set(CAPACITIVE) | set(ALWAYS_OUT))
    good = ~np.isin(names, bad)
    t, X, fs = swr.decimated(ts, names, FS_TARGET)
    X = np.asarray(X, float)
    gi = np.flatnonzero(good)

    blank = np.zeros(t.size, bool)
    w_ = int(TTL_BLANK_MS / 1000 * fs)
    ttl_on = np.concatenate([np.asarray(l["on"]) for l in ts.ttl if l["line"] in (3, 4) and "Ripple" not in str(l.get("source"))] or [np.array([])])
    for i in np.searchsorted(t, ttl_on):
        blank[max(i - w_, 0):i + w_ + 1] = True

    med = np.median(X[good], 0)
    ratio = smooth(env_of(bp(med, THETA, fs)) ** 2, int(2 * fs)) / smooth(env_of(bp(med, DELTA, fs)) ** 2, int(2 * fs))
    mo = detect.motion_signal(ts)
    motion = np.interp(t, *mo) if mo is not None else np.zeros(t.size)
    mz = (motion - np.median(motion)) / (1.4826 * np.median(np.abs(motion - np.median(motion))) or 1.0)
    theta_state = ratio >= np.quantile(ratio, 1 - 0.2)
    rest = (ratio < np.median(ratio)) & (mz < 1.0)
    print(f"{REC['label']}: {ts.duration:.0f} s, {len(names)} electrodes, {good.sum()} used; left out: "
          + ", ".join(f"{n} ({'; '.join(auto.get(n, ['coupled group' if n in COUPLED else 'capacitive at 1 kHz' if n in CAPACITIVE else 'flagged in most recordings']))})" for n in bad))
    print(f"theta state {theta_state.mean():.0%} of the recording, rest {rest.mean():.0%}; {ttl_on.size} TTL markers, {blank.mean():.1%} of the time blanked for ripples")

    tt = t - t[0]; st = max(1, tt.size // 5000)
    fig, a = plt.subplots(figsize=(13, 2.4), layout="constrained")
    a.plot(tt[::st], ratio[::st], color=MARK, lw=0.7, label="theta / delta")
    a.fill_between(tt[::st], ratio.min(), ratio.max(), where=theta_state[::st], color="C1", alpha=0.15, lw=0, label="theta state")
    a.fill_between(tt[::st], ratio.min(), ratio.max(), where=rest[::st], color="C2", alpha=0.15, lw=0, label="rest")
    a.set_yscale("log"); a.set_xlabel("s from the start"); a.legend(frameon=False, ncol=3, fontsize=8)
    b = a.twinx(); b.plot(tt[::st], mz[::st], color="0.6", lw=0.4); b.set_ylabel("motion (z)", color="0.5")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s04_theta_events(_st):
    """## 3. Theta events

The reference is the good contact with the largest 6–10 Hz amplitude. A theta event is a stretch where its envelope (smoothed
250 ms) is in the top fifth for at least three cycles; cycles are aligned on the reference's troughs, and cycles with an
outlying peak-to-peak on any good contact are dropped."""
    BAND, FLAG, HALF_MS, INK, LANE_UM, MARK = _st.BAND, _st.FLAG, _st.HALF_MS, _st.INK, _st.LANE_UM, _st.MARK
    MIN_CYCLES, OUTLIER_MAD, THETA, TOP_FRAC, X, a = _st.MIN_CYCLES, _st.OUTLIER_MAD, _st.THETA, _st.TOP_FRAC, _st.X, _st.a
    bp, env_of, fs, gi, good, i = _st.bp, _st.env_of, _st.fs, _st.gi, _st.good, _st.i
    names, q, rest, smooth, theta_state, ts = _st.names, _st.q, _st.rest, _st.smooth, _st.theta_state, _st.ts
    z = _st.z
    th = bp(X, THETA, fs)
    amp6 = np.median(env_of(th[gi]), 1)
    ref = int(gi[np.argmax(amp6)])
    env = smooth(env_of(th[ref]), int(0.25 * fs))
    hi = env >= np.quantile(env, 1 - TOP_FRAC)
    d = np.diff(hi.astype(int)); ea = np.flatnonzero(d == 1) + 1; eb = np.flatnonzero(d == -1) + 1
    if hi[0]: ea = np.insert(ea, 0, 0)
    if hi[-1]: eb = np.append(eb, hi.size)
    ok_ = (eb - ea) >= MIN_CYCLES / np.mean(THETA) * fs
    epochs = np.c_[ea[ok_], eb[ok_]]
    y = th[ref]; W = int(HALF_MS / 1000 * fs)
    troughs = np.array([i for i0, i1 in epochs for i in range(max(i0, 1), min(i1, y.size - 1)) if y[i] < y[i - 1] and y[i] <= y[i + 1] and W <= i < y.size - W])
    B4 = bp(X, BAND, fs)
    cyc = np.array([B4[:, i - W:i + W + 1] for i in troughs])
    pp = np.ptp(cyc[:, good], 2); m_ = np.median(pp, 0); s_ = 1.4826 * np.median(np.abs(pp - m_), 0)
    okc = (pp <= m_ + OUTLIER_MAD * s_).all(1)
    troughs, cyc = troughs[okc], cyc[okc]
    mean4 = cyc.mean(0); tm = np.arange(-W, W + 1) / fs * 1000
    freq = fs / np.median(np.diff(troughs)[np.diff(troughs) < fs / 4])
    print(f"reference {names[ref]} ({z[ref]:.0f} µm); {len(epochs)} theta events, {(epochs[:, 1] - epochs[:, 0]).sum() / fs:.0f} s; "
          f"{okc.sum()} of {okc.size} cycles kept; theta at {freq:.1f} Hz; {rest[troughs].mean():.0%} of the cycles fall in 'rest', {theta_state[troughs].mean():.0%} in the theta state")

    def lanes(a, labels=True, zz=z, nn=names, gg=good, every=1):
        a.set_yticks(zz[::every]); a.set_ylim(zz.min() - 3 * LANE_UM, zz.max() + 3 * LANE_UM); a.tick_params(axis="y", length=0)
        if labels:
            a.set_yticklabels([f"{n} · {h:.0f}" for n, h in zip(nn[::every], zz[::every])], fontsize=6)
            for lab, g_ in zip(a.get_yticklabels(), gg[::every]):
                lab.set_color(INK if g_ else FLAG)
        else:
            a.set_yticklabels([])

    def draw(a, tms, Y, sc, mark=(), clip=1.5, lw=0.4, color=None):
        for j, n in enumerate(names):
            c = color or (MARK if n in mark else (INK if good[j] else FLAG))
            a.plot(tms, np.clip(Y[j] * sc, -clip * LANE_UM, clip * LANE_UM) + z[j], color=c, lw=lw)
        a.set_xlim(tms[0], tms[-1])

    def raw(t0, t1):
        i0 = int(np.searchsorted(ts.t, t0)); i1 = i0 + int(round((t1 - t0) * float(ts.fs)))
        Y = ts.block(i0, i1, names).T.astype(float)
        return ts.t[i0:i1], Y - np.median(Y, 1, keepdims=True)

    def typical(Y, q=98.0):
        return LANE_UM / max(np.median(np.percentile(np.abs(Y[good]), q, axis=1)), 1.0)
    _st.keep(locals())


@STEPS.append
def s05_raw_traces_of_theta_events(_st):
    """### Raw traces of theta events

The three longest theta events, one second each around their middle, as recorded at 30 kHz (median removed per contact),
every contact on its lane, one scale per panel. Blue lines are the reference's troughs. Excursions are cut at ±1.5 lanes."""
    LANE_UM, MARK, a, draw, epochs, fs = _st.LANE_UM, _st.MARK, _st.a, _st.draw, _st.epochs, _st.fs
    lanes, names, raw, ref, t, troughs = _st.lanes, _st.names, _st.raw, _st.ref, _st.t, _st.troughs
    typical = _st.typical
    longest = epochs[np.argsort(-(epochs[:, 1] - epochs[:, 0]))[:3]]
    fig, ax = plt.subplots(1, 3, figsize=(20, 10), sharey=True, layout="constrained")
    for a, (i0, i1) in zip(ax, longest):
        c = t[(i0 + i1) // 2]
        tr, Y = raw(c - 0.5, c + 0.5)
        sc = typical(Y)
        for u in t[troughs]:
            if abs(u - c) < 0.5:
                a.axvline((u - c) * 1000, color=MARK, lw=0.5, alpha=0.5)
        draw(a, (tr - c) * 1000, Y, sc, mark=(names[ref],))
        a.set_title(f"theta event at {c - t[0]:.0f} s ({(i1 - i0) / fs:.1f} s long): {LANE_UM / sc:.0f} µV per lane", fontsize=10); a.set_xlabel("ms")
        lanes(a, a is ax[0])
    ax[0].set_ylabel("contact · height above tip (µm)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s06_the_same_events_4_10_hz(_st):
    """### The same events, 4–10 Hz

The same three seconds band-passed 4–10 Hz on every contact (one scale for all three), then the average over every kept cycle,
aligned on the reference trough, as lanes and as a depth map."""
    B4, LANE_UM, MARK, a, ax, c = _st.B4, _st.LANE_UM, _st.MARK, _st.a, _st.ax, _st.c
    draw, fig, fs, good, i0, i1 = _st.draw, _st.fig, _st.fs, _st.good, _st.i0, _st.i1
    lanes, longest, mean4, names, ref, sc = _st.lanes, _st.longest, _st.mean4, _st.names, _st.ref, _st.sc
    tm, troughs, u, z = _st.tm, _st.troughs, _st.u, _st.z
    fig, ax = plt.subplots(1, 3, figsize=(20, 10), sharey=True, layout="constrained")
    segs = [(i0 + i1) // 2 for i0, i1 in longest]
    h = int(0.5 * fs)
    sc = LANE_UM / max(np.median(np.percentile(np.abs(B4[good][:, c - h:c + h]), 98, axis=1)) for c in segs)
    for a, c in zip(ax, segs):
        tms = (np.arange(c - h, c + h) - c) / fs * 1000
        for u in troughs[np.abs(troughs - c) < h]:
            a.axvline((u - c) / fs * 1000, color=MARK, lw=0.5, alpha=0.5)
        draw(a, tms, B4[:, c - h:c + h], sc, mark=(names[ref],), clip=3.0)
        a.set_xlabel("ms"); lanes(a, a is ax[0])
    fig.suptitle(f"4–10 Hz, {LANE_UM / sc:.0f} µV per lane; thin blue lines = reference troughs", fontsize=10)
    plt.show()

    v = np.abs(mean4[good]).max()
    fig, ax = plt.subplots(1, 2, figsize=(14, 9), sharey=True, layout="constrained")
    sc = LANE_UM / np.median(np.abs(mean4[good]).max(1))
    draw(ax[0], tm, mean4, sc, mark=(names[ref],), clip=3.0); ax[0].axvline(0, color=MARK, ls="--", lw=0.7)
    ax[0].set_title(f"mean 4–10 Hz over {len(troughs)} cycles, {LANE_UM / sc:.0f} µV per lane", fontsize=10)
    o = np.argsort(z)
    im = ax[1].pcolormesh(tm, z[o], mean4[o], cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
    ax[1].set_title("the same, as a depth map", fontsize=10)
    for a in ax:
        a.set_xlabel("ms from the reference trough")
    lanes(ax[0]); ax[0].set_ylabel("contact · height above tip (µm)")
    fig.colorbar(im, ax=ax[1], shrink=0.6, label="4–10 Hz LFP (µV)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s07_csd_of_the_theta_events(_st):
    """### CSD of the theta events

The cycle average turned into a CSD by the second derivative along depth: at each height a quadratic, plus a term for the
difference between the two sides of the zigzag, is fitted to the good contacts within ±125 µm, and CSD = −2 × its curvature
(µV/mm², conductivity not applied, **sinks blue**). Heights without good contacts on both sides stay blank. The profile at the
trough (±15 ms) is redrawn 300 times with a random 10 % gain error on every contact: where the grey 5–95 % band crosses zero,
the data do not decide between sink and source. Left vs right side and odd vs even cycles say how far the map can be trusted."""
    CSD_GAIN_SD, CSD_WIN_UM, INK, a, ax, b = _st.CSD_GAIN_SD, _st.CSD_WIN_UM, _st.INK, _st.a, _st.ax, _st.b
    col, cyc, fig, fs, good, i = _st.col, _st.cyc, _st.fig, _st.fs, _st.good, _st.i
    im, mean4, u, v, z = _st.im, _st.mean4, _st.u, _st.v, _st.z
    CGRID = np.arange(0.0, 800.0, 25.0)

    def local_csd(L, zz, side, win=CSD_WIN_UM, use_side=True):
        out = np.full((CGRID.size,) + L.shape[1:], np.nan)
        for i, h_ in enumerate(CGRID):
            m = np.abs(zz - h_) <= win
            if m.sum() < (6 if use_side else 4) or zz[m].min() > h_ - 0.6 * win or zz[m].max() < h_ + 0.6 * win:
                continue
            u = (zz[m] - h_) / 1000
            A = np.c_[np.ones(m.sum()), u, u ** 2]
            if use_side:
                A = np.c_[A, side[m] - 0.5]
            out[i] = -2 * (np.linalg.pinv(A) @ L[m])[2]
        return out

    def corr(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 4 else np.nan

    def csd_with_errors(L, win_ms, odd=None, even=None, n=300, seed=0, tmv=None, win=CSD_WIN_UM):
        zg, side, Lg = z[good], col[good].astype(float), L[good]
        tmv = tm_of(L) if tmv is None else tmv
        C = local_csd(Lg, zg, side, win)
        f = np.abs(tmv) <= win_ms
        prof = C[:, f].mean(1)
        rng = np.random.default_rng(seed)
        boot = np.array([local_csd(Lg * (1 + CSD_GAIN_SD * rng.standard_normal((zg.size, 1))), zg, side, win)[:, f].mean(1) for _ in range(n)])
        lo, hi_ = np.percentile(boot, [5, 95], 0)
        lr = corr(local_csd(Lg[side == 0], zg[side == 0], side[side == 0], win, use_side=False), local_csd(Lg[side == 1], zg[side == 1], side[side == 1], win, use_side=False))
        oe = corr(local_csd(odd[good], zg, side, win), local_csd(even[good], zg, side, win)) if odd is not None else np.nan
        firm = (np.sign(lo) == np.sign(hi_)) & np.isfinite(lo)
        return dict(C=C, prof=prof, lo=lo, hi=hi_, lr=lr, oe=oe, firm=firm, tm=tmv)

    def tm_of(L):
        n = L.shape[1]; return (np.arange(n) - n // 2) / fs * 1000

    def csd_figure(r, title, xlabel, at="CSD at 0"):
        v = np.nanpercentile(np.abs(r["C"]), 99)
        fig, ax = plt.subplots(1, 2, figsize=(13, 7), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
        ax[0].set_facecolor("0.85")
        im = ax[0].pcolormesh(r["tm"], CGRID, np.ma.masked_invalid(r["C"]), cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
        ax[0].axvline(0, color="k", lw=0.5); ax[0].set_xlabel(xlabel); ax[0].set_ylabel("height above tip (µm)")
        ax[0].set_title(f"{title} (left vs right r = {r['lr']:.2f}, odd vs even r = {r['oe']:.2f})", fontsize=10)
        fig.colorbar(im, ax=ax[0], shrink=0.6, label="CSD (µV/mm², sink < 0)")
        ax[1].fill_betweenx(CGRID, r["lo"], r["hi"], color="0.8", lw=0, label="5–95 %, 10 % contact gain error")
        ax[1].plot(r["prof"], CGRID, color=INK, lw=1.4, label="as recorded")
        ax[1].axvline(0, color="0.5", lw=0.8); ax[1].set_xlabel(f"{at} (µV/mm², sink < 0)"); ax[1].legend(frameon=False, fontsize=8)
        plt.show()
        ok = np.isfinite(r["lo"])
        print(f"sign holds under {CSD_GAIN_SD:.0%} gain error at {r['firm'].sum()} of {ok.sum()} heights: sinks {CGRID[r['firm'] & (r['prof'] < 0)].astype(int).tolist()} µm, "
              f"sources {CGRID[r['firm'] & (r['prof'] > 0)].astype(int).tolist()} µm")

    theta_csd = csd_with_errors(mean4, 15.0, odd=cyc[::2].mean(0), even=cyc[1::2].mean(0))
    csd_figure(theta_csd, "CSD of the 4–10 Hz theta cycle", "ms from the reference trough")
    _st.keep(locals())


@STEPS.append
def s08_theta_phase_and_amplitude_by_depth(_st):
    """### Theta phase and amplitude by depth

Over the theta events each contact's 4–10 Hz signal is compared with the reference: the angle of
`⟨z_j z_ref* / |z_j z_ref|⟩` is its phase, its length the phase locking; the band is 5–95 % over resampled events. Phase is
drawn from the deepest locking contact upward. Amplitude is the median 4–10 Hz envelope inside the events."""
    B4, INK, MARK, MIN_PLV, ax, b = _st.B4, _st.INK, _st.MARK, _st.MIN_PLV, _st.ax, _st.b
    c, epochs, good, i, o, ref = _st.c, _st.epochs, _st.good, _st.i, _st.o, _st.ref
    t, z = _st.t, _st.z
    an = hilbert(B4, N=next_fast_len(t.size), axis=-1)[:, :t.size]
    un = an / np.maximum(np.abs(an), 1e-9)
    per = np.array([(un[:, i:j] * np.conj(un[ref, i:j])).mean(1) for i, j in epochs])
    cc = per.mean(0); plv = np.abs(cc)
    sel = np.zeros(t.size, bool)
    for i, j in epochs:
        sel[i:j] = True
    amp4 = np.median(np.abs(an[:, sel]), 1)
    rng = np.random.default_rng(0)
    boot = np.array([per[rng.integers(0, len(per), len(per))].mean(0) for _ in range(300)])
    k = good & (plv >= MIN_PLV)
    o = np.argsort(z); o = o[k[o]]
    def up(c):
        p_ = np.degrees(np.unwrap(np.angle(c[o]))); return p_ - p_[0]
    ph = up(cc); bph = np.array([up(b) for b in boot])
    e = ph[np.argmax(np.abs(ph))]; r_ = ph / e; i_ = int(np.argmax(r_ >= 0.5))
    half = z[o][i_ - 1] + (0.5 - r_[i_ - 1]) / (r_[i_] - r_[i_ - 1]) * (z[o][i_] - z[o][i_ - 1]) if i_ > 0 else z[o][0]
    print(f"phase turns {np.ptp(ph):.0f}° over the probe, half-way at {half:.0f} µm; 4–10 Hz amplitude smallest at {z[good][np.argmin(amp4[good])]:.0f} µm "
          f"({amp4[good].min():.0f} µV), largest at {z[good][np.argmax(amp4[good])]:.0f} µm ({amp4[good].max():.0f} µV); {k.sum()} contacts over PLV {MIN_PLV}")
    fig, ax = plt.subplots(1, 3, figsize=(14, 7), sharey=True, layout="constrained")
    ax[0].plot(amp4[good], z[good], "o-", color=INK, ms=3); ax[0].set_xlabel("4–10 Hz amplitude (µV)")
    ax[1].fill_betweenx(z[o], *np.percentile(bph, [5, 95], 0), color=MARK, alpha=0.25, lw=0)
    ax[1].plot(ph, z[o], "o-", color=MARK, ms=3); ax[1].axhline(half, color="0.5", ls="--", lw=0.7)
    ax[1].set_xlabel("phase from the deepest contact (°)")
    ax[2].plot(plv[good], z[good], "o-", color=INK, ms=3); ax[2].axvline(MIN_PLV, color="0.6", lw=0.7); ax[2].set_xlabel("phase locking to the reference")
    ax[0].set_ylabel("height above tip (µm)")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s09_ripples_150_250_hz_on_every_contact(_st):
    """## 4. Ripples: 150–250 Hz on every contact

Each good contact's signal is band-passed 150–250 Hz with the 180 and 240 Hz mains harmonics notched out (`swr.ripple_band`),
its envelope smoothed over 8 ms and turned into a robust z (median and MAD over rest, outside the TTL blanks). First the
amplitude itself: the median envelope at rest by depth, and how often each contact's envelope is high."""
    CAPACITIVE, COUPLED, INK, MARK, RIP, RIP_SMOOTH_MS = _st.CAPACITIVE, _st.COUPLED, _st.INK, _st.MARK, _st.RIP, _st.RIP_SMOOTH_MS
    X, ax, blank, env_of, fs, gi = _st.X, _st.ax, _st.blank, _st.env_of, _st.fs, _st.gi
    good, j, names, rest, smooth, t = _st.good, _st.j, _st.names, _st.rest, _st.smooth, _st.t
    z = _st.z
    E = np.zeros((len(names), t.size), np.float32)
    GROUP_I = np.flatnonzero(np.isin(names, COUPLED + CAPACITIVE))
    for j in np.r_[gi, GROUP_I]:
        E[j] = smooth(env_of(swr.ripple_band(X[j], fs, *RIP, line_hz=60.0)), int(RIP_SMOOTH_MS / 1000 * fs))
    base = rest & ~blank
    cen = np.median(E[:, base], 1); mad = 1.4826 * np.median(np.abs(E[:, base] - cen[:, None]), 1)
    Zr = np.zeros_like(E)
    Zr[gi] = (E[gi] - cen[gi, None]) / mad[gi, None]
    Zr[:, blank] = 0.0
    zmed = np.median(Zr[gi], 0)
    zgrp = np.median((E[GROUP_I] - cen[GROUP_I, None]) / mad[GROUP_I, None], 0)
    D = np.abs(np.diff(X[gi], axis=1, prepend=X[gi, :1]))
    dc = np.median(D[:, base], 1, keepdims=True); dm = 1.4826 * np.median(np.abs(D[:, base] - dc), 1, keepdims=True)
    dmed = np.median((D - dc) / dm, 0)
    del D
    p99 = np.percentile(E[:, base], 99.5, 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 7), sharey=True, layout="constrained")
    ax[0].plot(cen[good], z[good], "o-", color=INK, ms=3, label="median at rest")
    ax[0].plot(p99[good], z[good], "o-", color=MARK, ms=3, label="99.5th percentile at rest")
    ax[0].set_xlabel("150–250 Hz envelope (µV)"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot((p99 / np.maximum(cen, 1e-9))[good], z[good], "o-", color=INK, ms=3)
    ax[1].set_xlabel("99.5th percentile / median (how bursty)"); ax[0].set_ylabel("height above tip (µm)")
    plt.show()
    print("150–250 Hz at rest, median envelope by depth: largest on " + ", ".join(f"{names[j]} ({z[j]:.0f} µm, {cen[j]:.1f} µV)" for j in gi[np.argsort(-cen[gi])][:3])
          + "; burstiest on " + ", ".join(f"{names[j]} ({z[j]:.0f} µm, {p99[j] / cen[j]:.2f}×)" for j in gi[np.argsort(-(p99 / np.maximum(cen, 1e-9))[gi])][:3]))
    _st.keep(locals())


@STEPS.append
def s10_detection_on_each_contact(_st):
    """### Detection on each contact

On every good contact separately: an event is a stretch where the contact's ripple z stays over `Z_EDGE` and peaks over
`Z_PEAK`; events closer than 30 ms are one, and 15–100 ms are kept. The events of all contacts are then pooled (overlapping
ones are one event) and each pooled event is given to the contact where its z peaks highest. A pooled event is **rejected** when
the median z over all good contacts at its peak is over `GLOBAL_Z` (something on the whole probe — movement, EMG, a transient, not
a local ripple), when the electrodes jump together from one sample to the next (a step or a clip, whose edge rings through the
band-pass: `TRANS_Z`, the median over the good contacts of each contact's |first difference| as a robust z), when it is **not local**
(the peak contact's z is less than `LOCAL_Z` above the probe-wide median, or the contacts more than `FAR_UM` away are not back under
`Z_EDGE` at the peak — a ripple belongs to a layer, an amplitude rise shared by the whole probe does not), when the left-out coupled group (with A_CH3) bursts in the same band during the event (its transients ring
through the band-pass and spread to neighbours), when more than half its excess spectrum sits on a mains harmonic (a burst of hum), or for its duration."""
    FAR_UM, GLOBAL_Z, GROUP_Z, LINE_MAX, LOCAL_Z, MERGE_MS = _st.FAR_UM, _st.GLOBAL_Z, _st.GROUP_Z, _st.LINE_MAX, _st.LOCAL_Z, _st.MERGE_MS
    RIP, RIP_MS, TRANS_Z, X, Z_EDGE, Z_PEAK = _st.RIP, _st.RIP_MS, _st.TRANS_Z, _st.X, _st.Z_EDGE, _st.Z_PEAK
    Zr, a, b, blank, d, dmed = _st.Zr, _st.a, _st.b, _st.blank, _st.d, _st.dmed
    e, fs, gi, i, i0, i1 = _st.e, _st.fs, _st.gi, _st.i, _st.i0, _st.i1
    j, k, names, rest, t, theta_state = _st.j, _st.k, _st.names, _st.rest, _st.t, _st.theta_state
    ts, v, z, zgrp, zmed = _st.ts, _st.v, _st.z, _st.zgrp, _st.zmed
    def runs(m):
        d = np.diff(np.r_[0, m.astype(np.int8), 0]); return np.flatnonzero(d == 1), np.flatnonzero(d == -1)

    def contact_events(zj):
        a, b = runs(zj > Z_EDGE)
        if a.size == 0:
            return np.zeros((0, 2), int)
        keep = np.array([zj[i:j].max() > Z_PEAK for i, j in zip(a, b)])
        a, b = a[keep], b[keep]
        if a.size == 0:
            return np.zeros((0, 2), int)
        gap = int(MERGE_MS / 1000 * fs)
        A, Bb = [a[0]], [b[0]]
        for i, j in zip(a[1:], b[1:]):
            if i - Bb[-1] < gap:
                Bb[-1] = j
            else:
                A.append(i); Bb.append(j)
        return np.c_[A, Bb]

    per_contact = {j: contact_events(Zr[j]) for j in gi}
    dur_ok = lambda ev: ((ev[:, 1] - ev[:, 0]) / fs * 1000 >= RIP_MS[0]) & ((ev[:, 1] - ev[:, 0]) / fs * 1000 <= RIP_MS[1])
    anym = np.zeros(t.size, bool)
    for j, ev in per_contact.items():
        for i0, i1 in ev:
            anym[i0:i1] = True
    pa, pb = runs(anym)
    EV = []
    for i0, i1 in zip(pa, pb):
        sub = Zr[gi, i0:i1]
        jj, kk = np.unravel_index(np.argmax(sub), sub.shape)
        j = int(gi[jj]); kpk = i0 + int(kk)
        dur = (i1 - i0) / fs * 1000
        gz = float(zmed[kpk])
        lf = swr.line_fraction(X[j], kpk, fs, RIP[0], RIP[1], 60.0)
        s0 = max(i0 - int(0.2 * fs), 0)
        yb = swr.ripple_band(X[j, s0:i1 + int(0.2 * fs)], fs, *RIP, line_hz=60.0)[i0 - s0:i1 - s0]
        fz = np.sum(np.diff(np.signbit(yb)) != 0) / 2 / (yb.size / fs)
        far = gi[np.abs(z[gi] - z[j]) > FAR_UM]
        zfar = float(np.median(Zr[far, kpk])) if far.size else np.nan
        zloc = float(Zr[j, kpk] - zmed[kpk])
        tz = float(dmed[max(i0 - int(0.01 * fs), 0):i1 + int(0.01 * fs)].max())
        reason = ("global" if gz > GLOBAL_Z else "transient" if tz > TRANS_Z else "bad_contacts" if zgrp[i0:i1].max() > GROUP_Z else
                  "not_local" if (zloc < LOCAL_Z or not zfar < Z_EDGE) else "line_noise" if lf > LINE_MAX else
                  "duration" if not (RIP_MS[0] <= dur <= RIP_MS[1]) else None)
        EV.append(dict(i0=i0, i1=i1, peak=kpk, ch=j, z=float(Zr[j, kpk]), dur=dur, gz=gz, line=lf, freq=fz, reason=reason,
                       rest=bool(rest[kpk]), theta=bool(theta_state[kpk]), tz=tz, zfar=zfar, zloc=zloc))
    kept = [e for e in EV if e["reason"] is None]
    ctl = np.random.default_rng(2).choice(np.flatnonzero(rest & ~blank)[100:-100], 2000, replace=False)
    ctl_tz = np.array([dmed[i - int(0.03 * fs):i + int(0.03 * fs)].max() for i in ctl])
    cand_tz = np.array([e["tz"] for e in EV if e["reason"] not in ("global",)])
    print(f"step score (max median |Δ| z within the event ±10 ms): random 40 ms of rest median {np.median(ctl_tz):.1f}, 99th percentile {np.percentile(ctl_tz, 99):.1f}; "
          f"non-global candidates median {np.median(cand_tz):.1f}, {np.mean(cand_tz > TRANS_Z):.0%} over TRANS_Z = {TRANS_Z}")
    from collections import Counter
    rej = Counter(e["reason"] for e in EV if e["reason"])
    print(f"{len(EV)} pooled candidates; kept {len(kept)}, rejected " + ", ".join(f"{v} {k}" for k, v in rej.items()))
    rest_min = (rest & ~blank).sum() / fs / 60; th_min = (theta_state & ~blank).sum() / fs / 60
    n_rest = sum(e["rest"] for e in kept); n_th = sum(e["theta"] for e in kept)
    print(f"kept events per minute: {n_rest / rest_min:.2f} at rest ({n_rest} in {rest_min:.1f} min), {n_th / th_min:.2f} in the theta state ({n_th} in {th_min:.1f} min), "
          f"{len(kept) / (ts.duration / 60):.2f} overall")
    if kept:
        print(f"kept events: duration median {np.median([e['dur'] for e in kept]):.0f} ms, zero-crossing frequency median {np.median([e['freq'] for e in kept]):.0f} Hz "
              f"(5–95 %: {np.percentile([e['freq'] for e in kept], 5):.0f}–{np.percentile([e['freq'] for e in kept], 95):.0f}), peak z median {np.median([e['z'] for e in kept]):.1f}")
    print("per contact, events kept on that contact alone (before pooling, duration filter only): "
          + ", ".join(f"{names[j]} {dur_ok(per_contact[j]).sum()}" for j in gi[np.argsort(-z[gi])]))
    _st.keep(locals())


@STEPS.append
def s11_where_are_they_largest(_st):
    """### Where are they largest?

Left: how many kept events peak on each contact. Middle: for all kept events, each contact's 150–250 Hz envelope at the event
peak divided by its own median at rest (median over events): the depth profile of ripple power during the events. Right: the
same for the rejected *global* events, for comparison: a ripple is local, a probe-wide event is flat."""
    E, EV, FLAG, INK, MARK, a = _st.E, _st.EV, _st.FLAG, _st.INK, _st.MARK, _st.a
    ax, cen, e, gi, good, j = _st.ax, _st.cen, _st.e, _st.gi, _st.good, _st.j
    kept, names, z = _st.kept, _st.names, _st.z
    def at_peaks(evs):
        pk = np.array([e["peak"] for e in evs], int)
        return np.median(E[:, pk] / np.maximum(cen[:, None], 1e-9), 1) if pk.size else np.full(len(names), np.nan)

    cnt = np.bincount([e["ch"] for e in kept], minlength=len(names))
    glob = [e for e in EV if e["reason"] == "global"]
    prof_k, prof_g = at_peaks(kept), at_peaks(glob)
    fig, ax = plt.subplots(1, 3, figsize=(14, 7), sharey=True, layout="constrained")
    ax[0].barh(z[good], cnt[good], height=18, color=INK); ax[0].set_xlabel("kept events peaking here")
    ax[1].plot(prof_k[good], z[good], "o-", color=MARK, ms=3); ax[1].set_xlabel(f"envelope at the peak / rest median\n(kept, n = {len(kept)})")
    ax[2].plot(prof_g[good], z[good], "o-", color=FLAG, ms=3); ax[2].set_xlabel(f"the same, rejected as global (n = {len(glob)})")
    ax[0].set_ylabel("height above tip (µm)")
    for a in ax[1:]:
        a.axvline(1, color="0.6", lw=0.7)
    plt.show()
    if kept:
        jmax = int(gi[np.argmax(prof_k[gi])])
        print(f"ripple power during kept events largest on {names[jmax]} ({z[jmax]:.0f} µm): {prof_k[jmax]:.2f}× its rest median; probe median {np.median(prof_k[gi]):.2f}×; "
              f"most events peak on " + ", ".join(f"{names[j]} ({z[j]:.0f} µm, {cnt[j]})" for j in np.argsort(-cnt)[:4] if cnt[j]))
    _st.keep(locals())


@STEPS.append
def s12_are_they_local(_st):
    """### Are they local?

Each contact's ripple z at the event peak against its distance from the peak contact (median and 25–75 % over events), for the
kept events and for those rejected as probe-wide (`global`) or `not_local`. A local event falls off with distance; a synchronous
rise on the whole probe stays flat."""
    EV, FLAG, MARK, Z_EDGE, Zr, a = _st.EV, _st.FLAG, _st.MARK, _st.Z_EDGE, _st.Zr, _st.a
    c, e, gi, kept, z = _st.c, _st.e, _st.gi, _st.kept, _st.z
    DBINS = np.arange(0, 800, 50.0)
    def fall_off(evs):
        rows = []
        for e in evs:
            dd = np.abs(z[gi] - z[e["ch"]]); zz_ = Zr[gi, e["peak"]]
            rows.append([np.median(zz_[(dd >= a) & (dd < a + 50)]) if ((dd >= a) & (dd < a + 50)).any() else np.nan for a in DBINS])
        return np.array(rows)
    fig, a = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for name, evs, c in (("kept", kept, MARK), ("rejected: global", [e for e in EV if e["reason"] == "global"], FLAG),
                         ("rejected: not local", [e for e in EV if e["reason"] == "not_local"], "0.5")):
        if not evs:
            continue
        F = fall_off(evs)
        m, lo, hi_ = np.nanmedian(F, 0), np.nanpercentile(F, 25, 0), np.nanpercentile(F, 75, 0)
        a.fill_between(DBINS + 25, lo, hi_, color=c, alpha=0.15, lw=0); a.plot(DBINS + 25, m, "o-", color=c, ms=3, label=f"{name} (n = {len(evs)})")
        print(f"{name}: {len(evs)} events; median z at the peak contact {np.nanmedian(F[:, 0]):.1f}, 200–250 µm away {np.nanmedian(F[:, 4]):.1f}, ≥ 400 µm away {np.nanmedian(F[:, 8:]):.1f}")
    a.axhline(Z_EDGE, color="0.6", ls="--", lw=0.7); a.set_xlabel("distance from the peak contact (µm)"); a.set_ylabel("ripple z at the event peak")
    a.legend(frameon=False, fontsize=8)
    plt.show()
    _st.keep(locals())


@STEPS.append
def s13_every_kept_event_150_250_hz(_st):
    """### Every kept event, 150–250 Hz

Each of the local events on its own, not averaged (ripples are not phase-locked from one event to the next, so an average of the
band-passed signal would cancel). Per event, read at the full 30 kHz:

- **raw**, ±100 ms, median removed per contact, one scale per event;
- **150–250 Hz** (mains harmonics notched), ±100 ms, at its own scale;
- **CSD of the 150–250 Hz signal**, ±25 ms: at each height a quadratic in depth plus a side term fitted to the good contacts within
  ±`RIP_CSD_WIN_UM` (the ripple field changes over a short distance), CSD = −2 × curvature, µV/mm², **sinks blue**; the band-passed
  traces of the good contacts are drawn over it. Heights without good contacts on both sides stay grey, which takes out 450–475 µm
  and everything from about 525 µm up: the upper half of the presumed layer sits on the left-out coupled group and cannot be measured.

The contact the event peaks on is blue. Each figure is also written to `figures/u1_20261102_ripples/`."""
    CGRID, FAR_UM, INK, LANE_UM, MARK, REC = _st.CGRID, _st.FAR_UM, _st.INK, _st.LANE_UM, _st.MARK, _st.REC
    RIP, Y, ax, c, col, draw = _st.RIP, _st.Y, _st.ax, _st.c, _st.col, _st.draw
    e, fig, gi, good, im, j = _st.e, _st.fig, _st.gi, _st.good, _st.im, _st.j
    kept, lanes, local_csd, names, raw, t = _st.kept, _st.lanes, _st.local_csd, _st.names, _st.raw, _st.t
    tms, tr, ts, typical, v, z = _st.tms, _st.tr, _st.ts, _st.typical, _st.v, _st.z
    import json as _json
    RIP_CSD_WIN_UM = _st._params['RIP_CSD_WIN_UM']
    fs30 = float(ts.fs)
    OUT = _st._params['OUT']
    zg_, sg_ = z[good], col[good].astype(float)
    meta = []
    for n_, e in enumerate(sorted(kept, key=lambda e: t[e["peak"]]), 1):
        c = t[e["peak"]]
        tr, Y = raw(c - 0.1, c + 0.1)
        tms = (tr - c) * 1000
        Rb = np.array([swr.ripple_band(y_, fs30, *RIP, line_hz=60.0) for y_ in Y])
        near = np.abs(tms) <= 25
        C = local_csd(Rb[good][:, near], zg_, sg_, RIP_CSD_WIN_UM)
        fig, ax = plt.subplots(1, 3, figsize=(19, 8.5), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.1]})
        sr = typical(Y)
        draw(ax[0], tms, Y, sr, mark=(names[e["ch"]],), lw=0.35)
        sb = LANE_UM / max(np.percentile(np.abs(Rb[good]), 99.5), 1.0) * 1.2
        draw(ax[1], tms, Rb, sb, mark=(names[e["ch"]],), lw=0.35, clip=2.0)
        ax[0].set_title(f"raw, {LANE_UM / sr:.0f} µV per lane", fontsize=10); ax[1].set_title(f"150–250 Hz, {LANE_UM / sb:.0f} µV per lane", fontsize=10)
        for a_ in ax[:2]:
            a_.axvline(0, color=MARK, ls="--", lw=0.5); a_.set_xlabel("ms from the event peak")
        lanes(ax[0]); lanes(ax[1], False)
        v = np.nanpercentile(np.abs(C), 99) if np.isfinite(C).any() else 1.0
        ax[2].set_facecolor("0.85")
        im = ax[2].pcolormesh(tms[near], CGRID, np.ma.masked_invalid(C), cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
        for j in gi:
            ax[2].plot(tms[near], np.clip(Rb[j, near] * sb * 0.8, -LANE_UM, LANE_UM) + z[j], color=(MARK if j == e["ch"] else INK), lw=0.5)
        ax[2].set_xlim(-25, 25); ax[2].set_ylim(z.min() - 3 * LANE_UM, z.max() + 3 * LANE_UM)
        ax[2].set_xlabel("ms from the event peak"); ax[2].set_ylabel("height above tip (µm)")
        ax[2].set_title("CSD of 150–250 Hz (sink blue), traces over it", fontsize=10)
        fig.colorbar(im, ax=ax[2], shrink=0.6, label="µV/mm²")
        state = "rest" if e["rest"] else "theta state" if e["theta"] else "neither rest nor theta"
        fig.suptitle(f"event {n_} of {len(kept)}: {c - t[0]:.2f} s, peak z {e['z']:.1f} on {names[e['ch']]} ({z[e['ch']]:.0f} µm), {e['dur']:.0f} ms, ~{e['freq']:.0f} Hz, "
                     f"{state}; z {FAR_UM:.0f}+ µm away {e['zfar']:.1f}", fontsize=11)
        fn = OUT / f"event_{n_:02d}.png"
        fig.savefig(fn, dpi=90)
        plt.show()
        meta.append(dict(n=n_, file=fn.name, t_s=round(float(c - t[0]), 3), contact=names[e["ch"]], height_um=float(z[e["ch"]]), z=round(e["z"], 1),
                         dur_ms=round(e["dur"]), freq_hz=round(e["freq"]), state=state, z_far=round(e["zfar"], 2), z_local=round(e["zloc"], 1)))
    (OUT / "events.json").write_text(_json.dumps(dict(recording=REC["label"], band_hz=RIP, events=meta), indent=1))
    print(f"{len(meta)} figures written to {OUT}")
    _st.keep(locals())


@STEPS.append
def s14_against_the_online_ripple_detector(_st):
    """### Against the online Ripple Detector

The Ripple Detector (Record Node 121, its input band-passed 150–250 Hz upstream) wrote a pulse on TTL1 for each detection. Each
pulse is matched to a pooled candidate within ±50 ms."""
    Counter, EV, e, i, k, kept = _st.Counter, _st.EV, _st.e, _st.i, _st.k, _st.kept
    rest, t, theta_state, ts, v = _st.rest, _st.t, _st.theta_state, _st.ts, _st.v
    det = next((np.asarray(l["on"]) for l in ts.ttl if l["line"] == 1 and "Ripple" in str(l.get("source"))), np.array([]))
    print(f"{det.size} online detections ({det.size / (ts.duration / 60):.1f}/min)")
    if det.size:
        pk_t = np.array([t[e["peak"]] for e in EV]); stat = np.array([e["reason"] or "kept" for e in EV])
        near_i = np.searchsorted(pk_t, det)
        hit = []
        for x, i in zip(det, near_i):
            cand = [k_ for k_ in (i - 1, i) if 0 <= k_ < pk_t.size and abs(pk_t[k_] - x) <= 0.05]
            hit.append(stat[cand[0]] if cand else "none")
        hc = Counter(hit)
        di = np.clip(np.searchsorted(t, det), 0, t.size - 1)
        print("matched to: " + ", ".join(f"{v} {k}" for k, v in hc.items()) + f"; {rest[di].mean():.0%} of the pulses at rest, {theta_state[di].mean():.0%} in the theta state")
        if kept:
            kt = np.array([t[e["peak"]] for e in kept])
            print(f"of the {len(kept)} kept offline events, {np.sum(np.min(np.abs(kt[:, None] - det[None, :]), 1) <= 0.05)} have an online pulse within ±50 ms")
    _st.keep(locals())


def run(cfg: dict, out=None) -> dict:
    return run_steps(STEPS, cfg, out)
