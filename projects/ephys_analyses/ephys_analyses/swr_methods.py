"""U1, 11-02 12:26: five ways to detect sharp-wave ripples (was notebooks/swr_methods_20261102.ipynb).

Generated from the notebook: each step below is one of its code cells, kept as it was, with the markdown
before it as the docstring. `_st` carries every variable from step to step (_st.name), and the UPPER_CASE
settings come from the config's [params] (_st._params). `run(cfg, out)` runs every step and saves each figure.

The notebook's introduction:

# U1, 11-02 12:26: five ways to detect sharp-wave ripples

`theta_swr_20261102.ipynb` ran one detector (150–250 Hz on every contact, then strict localization) and kept 13 events in
34 minutes. Here the same recording goes through five detectors from the literature and from this project, each on the continuous
data as recorded: **nothing is anchored to the TTL lines** (neither the online Ripple Detector's pulses nor the TTL3/TTL4 test
markers are used, blanked or compared against); the share of events that happen to fall next to a test marker is only reported.

| | method | signal | criterion |
|---|---|---|---|
| A | **NSS** (Buzsáki lab; FMAToolbox `FindRipples`) | one contact, 120–200 Hz, squared, 8.8 ms boxcar, normalised to mean / SD | peak > 5 SD, edges at 2 SD, 15–100 ms |
| B | **NSS at 150–250 Hz** | the same, in the band this project's other analyses use | the same |
| C | **Consensus trace** (Kay et al. 2016, Frank lab) | 150–250 Hz on the contacts of the presumed layer, squared, **summed across contacts**, Gaussian σ 4 ms, square root, z over the session | > 2 SD for ≥ 15 ms (and a 3 SD version) |
| D | **Laminar** (this project, `swr_laminar`) | every good contact, ripple z minus the probe-wide median z, pooled around the layer it finds | enter 2.5, peak 5, 20–400 ms; probe-wide, mains and movement rejected |
| E | **Sharp wave first** | 1–40 Hz, *s. radiatum* minus *s. pyramidale* (CAR-invariant bipolar) | radiatum more negative by > 3 robust SD for ≥ 20 ms; then: is there a ripple? |

Every method's events are then measured the same way: rate at rest and in the theta state (ripples belong to rest), whether the
ripple-band rise is **local** in depth or shared by the whole probe, overlap with the other methods, and by depth the ripple-band
power and the 1–40 Hz wave at the event peaks.
"""
from __future__ import annotations

from . import common, config  # noqa: F401  (common puts DataAnalyzer on the path)
from .common import plt, State, run_steps  # noqa: F401

from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.ndimage import gaussian_filter1d
from scipy.fft import next_fast_len
from dataanalyzer import io as dio, probe as pr, swr, channels as chq, detect

STEPS = []


@STEPS.append
def s01(_st):
    """(no notes)"""
    INK, FLAG, MARK = _st._params['INK'], _st._params['FLAG'], _st._params['MARK']
    MCOL = _st._params['MCOL']
    _st.keep(locals())


@STEPS.append
def s02_settings_and_loading(_st):
    """## 1. Settings and loading

Left out of every method, as in the other 11-02 notebooks: the contacts the channel check flags, the coupled group at 575–700 µm,
A_CH3 (capacitive at 1 kHz) and the three flagged in most recordings. `LAYER` are the good contacts of the presumed *s. pyramidale*,
`RAD` the good contacts around the sharp-wave minimum found before (275–375 µm)."""
    REC = _st._params['REC']
    COUPLED = _st._params['COUPLED']
    CAPACITIVE = _st._params['CAPACITIVE']
    ALWAYS_OUT = _st._params['ALWAYS_OUT']
    LAYER = _st._params['LAYER']          # 500, 525, 550 µm
    RAD = _st._params['RAD']    # 350, 325, 300, 275 µm
    FS = _st._params['FS']
    RIP = _st._params['RIP']
    SW_BAND = _st._params['SW_BAND']
    MATCH_MS = _st._params['MATCH_MS']                                  # two events are the same when their peaks are this close
    FAR_UM = _st._params['FAR_UM']                                   # locality: z of contacts farther than this from the peak contact

    ts = dio.load(REC["path"], stream=REC["stream"])
    layout = pr.auto_probe(ts.source, len(ts.headstage_channels())).layout(ts.names, ts.channel_info, ts.units)
    by = sorted(layout["contacts"], key=lambda c: -c["y_um"])
    names = [c["name"] for c in by]; z = np.array([c["y_um"] for c in by], float)
    q = chq.channel_quality(ts, layout)
    bad = sorted(set(q.get("auto") or {}) | set(COUPLED) | set(CAPACITIVE) | set(ALWAYS_OUT))
    layout["bad"] = bad
    good = ~np.isin(names, bad); gi = np.flatnonzero(good)
    t, X, fs = swr.decimated(ts, names, FS); X = np.asarray(X, float)
    print(f"{REC['label']}: {ts.duration:.0f} s, {good.sum()} of {len(names)} contacts used; left out: {', '.join(bad)}")
    assert all(n in np.array(names)[good] for n in LAYER + RAD), "a LAYER / RAD contact is flagged"

    def bp(Y, band, fs_, order=3):
        return sosfiltfilt(butter(order, band, btype="band", fs=fs_, output="sos"), Y, axis=-1)

    def env_of(y):
        n = y.shape[-1]; return np.abs(hilbert(y, N=next_fast_len(n), axis=-1)[..., :n])

    def smooth(y, n):
        c = np.cumsum(np.r_[0.0, y]); h = n // 2
        i = np.arange(y.size); lo = np.clip(i - h, 0, y.size); hi = np.clip(i + h + 1, 0, y.size)
        return (c[hi] - c[lo]) / (hi - lo)

    def robust_z(y, sel=None):
        s_ = y if sel is None else y[sel]
        m = np.median(s_); d = 1.4826 * np.median(np.abs(s_ - m)); return (y - m) / (d or 1.0)

    med = np.median(X[good], 0)
    ratio = smooth(env_of(bp(med, (6, 10), fs)) ** 2, int(2 * fs)) / smooth(env_of(bp(med, (1, 4), fs)) ** 2, int(2 * fs))
    mo = detect.motion_signal(ts)
    mz = robust_z(np.interp(t, *mo)) if mo is not None else np.zeros(t.size)
    theta_state = ratio >= np.quantile(ratio, 0.8)
    rest = (ratio < np.median(ratio)) & (mz < 1.0)
    rest_min, th_min = rest.sum() / fs / 60, theta_state.sum() / fs / 60
    ttl_on = np.sort(np.concatenate([np.asarray(l["on"]) for l in ts.ttl if l["line"] in (3, 4) and "Ripple" not in str(l.get("source"))] or [np.array([])]))
    print(f"rest {rest_min:.1f} min, theta state {th_min:.1f} min; {ttl_on.size} TTL3/TTL4 marker edges (not used by any detector)")

    # the common yardstick: 150–250 Hz envelope z on every good contact (median / MAD at rest), and its probe-wide median
    E = np.zeros((len(names), t.size), np.float32)
    for j in gi:
        E[j] = smooth(env_of(swr.ripple_band(X[j], fs, *RIP, line_hz=60.0)), int(0.008 * fs))
    cen = np.median(E[:, rest], 1); madr = 1.4826 * np.median(np.abs(E[:, rest] - cen[:, None]), 1)
    Zr = np.zeros_like(E); Zr[gi] = (E[gi] - cen[gi, None]) / madr[gi, None]
    zmed = np.median(Zr[gi], 0)
    L40 = bp(X, SW_BAND, fs)
    _st.keep(locals())


@STEPS.append
def s03_the_detectors(_st):
    """## 2. The detectors

A, B and D are the project's own implementations (`swr.swr_nss`, `swr.swr_laminar`) run through `detect.run` without saving;
A and B on `A_CH11` (525 µm, where the local events of the other notebook peaked). C and E are written out here."""
    L40, LAYER, RAD, RIP, X, fs = _st.L40, _st.LAYER, _st.RAD, _st.RIP, _st.X, _st.fs
    j, layout, names, rest, robust_z, t = _st.j, _st.layout, _st.names, _st.rest, _st.robust_z, _st.t
    ts = _st.ts
    def as_peaks(events):
        return np.array(sorted(e["peak"] for e in events), float)

    R = {}
    for key, band in (("A", (120.0, 200.0)), ("B", RIP)):
        res = detect.run(ts, "swr_nss", "A_CH11", dict(low_hz=band[0], high_hz=band[1]), save=False, layout=layout)
        R[key] = dict(label=f"NSS {band[0]:.0f}–{band[1]:.0f} Hz on A_CH11", peaks=as_peaks(res["events"]),
                      rejected=Counter(e.get("reason") for e in res.get("rejected", [])))

    res = detect.run(ts, "swr_laminar", "auto", dict(low_hz=RIP[0], high_hz=RIP[1]), save=False, layout=layout)
    R["D"] = dict(label=f"laminar on {res.get('channel')} (layer confidence {res.get('layer_confidence') or float('nan'):.2f})",
                  peaks=as_peaks(res["events"]), rejected=Counter(e.get("reason") for e in res.get("rejected", [])),
                  sw=np.array([e.get("sw_score") or np.nan for e in sorted(res["events"], key=lambda e: e["peak"])]))

    def epochs_over(sig, enter, min_ms, max_ms=None, peak=None, merge_ms=0.0, sign=1):
        """Stretches where sign·sig > enter (optionally peaking over `peak`), min/max duration; returns peak indices."""
        y = sign * sig
        m = y > enter
        d = np.diff(np.r_[0, m.astype(np.int8), 0]); a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if merge_ms and a.size:
            gap = int(merge_ms / 1000 * fs); A_, B_ = [a[0]], [b[0]]
            for i, j in zip(a[1:], b[1:]):
                if i - B_[-1] < gap: B_[-1] = j
                else: A_.append(i); B_.append(j)
            a, b = np.array(A_), np.array(B_)
        dur = (b - a) / fs * 1000
        ok = dur >= min_ms
        if max_ms: ok &= dur <= max_ms
        pk = np.array([i + int(np.argmax(y[i:j])) for i, j in zip(a[ok], b[ok])], int)
        if peak is not None and pk.size:
            pk = pk[y[pk] > peak]
        return pk

    # C: consensus trace (Kay et al. 2016)
    li = [names.index(n) for n in LAYER]
    sq = np.sum(np.array([swr.ripple_band(X[j], fs, *RIP, line_hz=60.0) for j in li]) ** 2, 0)
    cons = np.sqrt(gaussian_filter1d(sq, 0.004 * fs))
    cz = (cons - cons.mean()) / cons.std()
    for key, thr in (("C", 2.0), ("C3", 3.0)):
        pk = epochs_over(cz, thr, 15.0)
        R[key] = dict(label=f"consensus over {', '.join(LAYER)}, > {thr:.0f} SD ≥ 15 ms", peaks=t[pk], rejected=Counter())

    # E: sharp wave first — radiatum minus layer, 1–40 Hz, robust z, negative
    ri = [names.index(n) for n in RAD]
    swsig = L40[ri].mean(0) - L40[li].mean(0)
    swz = robust_z(swsig, rest)
    pk = epochs_over(swz, 3.0, 20.0, max_ms=200.0, sign=-1, merge_ms=30.0)
    R["E"] = dict(label=f"sharp wave: mean({', '.join(RAD)}) − mean(layer), 1–40 Hz, < −3 robust SD ≥ 20 ms", peaks=t[pk], rejected=Counter())
    for k, r in R.items():
        print(f"{k}: {r['label']}: {r['peaks'].size} events" + (f"; rejected " + ", ".join(f"{v} {kk}" for kk, v in r["rejected"].items()) if r["rejected"] else ""))
    _st.keep(locals())


@STEPS.append
def s04_what_each_method_found(_st):
    """## 3. What each method found

Per method: events per minute at rest and in the theta state, and their ratio (a sharp-wave ripple detector should give clearly
more at rest); the share whose ripple-band rise is **local** (at the peak, the contact with the highest 150–250 Hz z stands ≥ 5
above the probe median and contacts more than 200 µm from it are back under z 2, the rule of the other notebook), the share that is
**probe-wide** (probe median z over 3), and the share within 5 ms of a TTL test marker (only reported). The 1–40 Hz wave is the
mean of the radiatum-minus-layer signal within ±20 ms of the peaks, against random rest times (≈ 0)."""
    FAR_UM, MCOL, R, Zr, fs, gi = _st.FAR_UM, _st.MCOL, _st.R, _st.Zr, _st.fs, _st.gi
    j, k, r, rest, rest_min, swsig = _st.j, _st.k, _st.r, _st.rest, _st.rest_min, _st.swsig
    t, th_min, theta_state, ttl_on, z, zmed = _st.t, _st.th_min, _st.theta_state, _st.ttl_on, _st.z, _st.zmed
    def at(peaks_s):
        return np.clip(np.searchsorted(t, peaks_s), 0, t.size - 1)

    def describe(k_, r):
        k = at(r["peaks"])
        if k.size == 0:
            return dict(n=0)
        w = int(0.01 * fs)
        zw = np.array([Zr[gi, max(i - w, 0):i + w].max(1) for i in k])        # each good contact's max z within ±10 ms
        jp = gi[np.argmax(zw, 1)]
        zpk = zw.max(1); zm = zmed[k]
        far = np.array([np.median(zw[n_, np.abs(z[gi] - z[j]) > FAR_UM]) for n_, j in enumerate(jp)])
        local = (zpk - zm >= 5.0) & (far < 2.0)
        glob = zm > 3.0
        near_ttl = np.min(np.abs(r["peaks"][:, None] - ttl_on[None, :]), 1) <= 0.005 if ttl_on.size else np.zeros(k.size, bool)
        swm = np.array([swsig[max(i - int(0.02 * fs), 0):i + int(0.02 * fs)].mean() for i in k])
        r.update(k=k, jp=jp, local=local, glob=glob)
        nr, nt = rest[k].sum(), theta_state[k].sum()
        return dict(n=k.size, rest=nr / rest_min, theta=nt / th_min, ratio=(nr / rest_min) / max(nt / th_min, 1e-9),
                    local=local.mean(), glob=glob.mean(), ttl=near_ttl.mean(), sw=np.median(swm),
                    n_local=int(local.sum()), n_local_rest=int((local & rest[k]).sum()))

    ctl = np.random.default_rng(0).choice(np.flatnonzero(rest)[1000:-1000], 3000, replace=False)
    ctl_sw = np.median([swsig[i - int(0.02 * fs):i + int(0.02 * fs)].mean() for i in ctl])
    D_ = {k: describe(k, r) for k, r in R.items()}
    print(f"{'':3s}{'method':58s}{'n':>6s}{'rest/min':>10s}{'theta/min':>11s}{'rest:theta':>11s}{'local':>8s}{'global':>8s}{'near TTL':>10s}{'SW µV':>8s}{'local, rest':>13s}")
    for k, d in D_.items():
        if d["n"] == 0:
            print(f"{k:3s}{R[k]['label'][:56]:58s}{0:6d}"); continue
        print(f"{k:3s}{R[k]['label'][:56]:58s}{d['n']:6d}{d['rest']:10.2f}{d['theta']:11.2f}{d['ratio']:11.2f}{d['local']:8.0%}{d['glob']:8.0%}{d['ttl']:10.0%}{d['sw']:8.0f}{d['n_local_rest']:13d}")
    print(f"random rest times: radiatum − layer within ±20 ms, median {ctl_sw:.0f} µV")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    ks = [k for k in D_ if D_[k]["n"]]
    x = np.arange(len(ks))
    ax[0].bar(x - 0.2, [D_[k]["rest"] for k in ks], 0.4, color=[MCOL[k] for k in ks], label="rest")
    ax[0].bar(x + 0.2, [D_[k]["theta"] for k in ks], 0.4, color=[MCOL[k] for k in ks], alpha=0.4, label="theta state")
    ax[0].set_ylabel("events / min"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].bar(x, [D_[k]["local"] * 100 for k in ks], 0.6, color=[MCOL[k] for k in ks]); ax[1].set_ylabel("% local in depth")
    ax[2].bar(x, [D_[k]["sw"] for k in ks], 0.6, color=[MCOL[k] for k in ks]); ax[2].axhline(ctl_sw, color="0.5", ls="--", lw=0.8)
    ax[2].set_ylabel("radiatum − layer at the peak (µV)")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(ks)
    plt.show()
    _st.keep(locals())


@STEPS.append
def s05_do_the_methods_find_the_same_events(_st):
    """## 4. Do the methods find the same events?

The share of each method's events (row) that another method (column) also found within ±25 ms."""
    MATCH_MS, R, a, d, fig, j = _st.MATCH_MS, _st.R, _st.a, _st.d, _st.fig, _st.j
    ks = _st.ks
    def overlap(a, b):
        if a.size == 0 or b.size == 0:
            return np.nan
        i = np.searchsorted(b, a); d = np.full(a.size, np.inf)
        for o in (-1, 0):
            jj = np.clip(i + o, 0, b.size - 1); d = np.minimum(d, np.abs(b[jj] - a))
        return np.mean(d <= MATCH_MS / 1000)

    M = np.array([[overlap(R[a]["peaks"], R[b]["peaks"]) for b in ks] for a in ks])
    fig, a = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    im = a.imshow(M * 100, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(ks)):
        for j in range(len(ks)):
            a.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=8, color="w" if M[i, j] > 0.6 else "k")
    a.set_xticks(range(len(ks))); a.set_xticklabels(ks); a.set_yticks(range(len(ks))); a.set_yticklabels(ks)
    a.set_xlabel("also found by"); a.set_ylabel("events of"); fig.colorbar(im, ax=a, label="%")
    plt.show()
    _st.keep(locals())


@STEPS.append
def s06_by_depth(_st):
    """## 5. By depth

For each method, at its event peaks: each contact's 150–250 Hz envelope relative to its rest median (median over events), and the
mean 1–40 Hz LFP within ±20 ms of the peak (each event on its own −250 to −150 ms baseline). A sharp-wave ripple in dorsal CA1 has
its ripple power on one or two neighbouring contacts in *s. pyramidale* and its 1–40 Hz wave negative in *s. radiatum* below."""
    E, FLAG, L40, LAYER, MARK, MCOL = _st.E, _st.FLAG, _st.L40, _st.LAYER, _st.MARK, _st.MCOL
    R, RAD, a, ax, cen, ctl = _st.R, _st.RAD, _st.a, _st.ax, _st.cen, _st.ctl
    fs, good, i, k, ks, names = _st.fs, _st.good, _st.i, _st.k, _st.ks, _st.names
    t, z = _st.t, _st.z
    W = int(0.25 * fs); tw = np.arange(-W, W + 1) / fs * 1000; bl = (tw >= -250) & (tw <= -150); win = np.abs(tw) <= 20
    fig, ax = plt.subplots(1, 2, figsize=(12, 7), sharey=True, layout="constrained")
    for k in ks:
        kk = R[k]["k"]; kk = kk[(kk > W) & (kk < t.size - W)]
        if kk.size < 5:
            continue
        pw = np.median(E[:, kk] / np.maximum(cen[:, None], 1e-9), 1)
        sw_ = np.mean([L40[:, i - W:i + W + 1][:, win].mean(1) - L40[:, i - W:i + W + 1][:, bl].mean(1) for i in kk], 0)
        ax[0].plot(pw[good], z[good], "o-", ms=3, color=MCOL[k], label=f"{k} (n = {kk.size})")
        ax[1].plot(sw_[good], z[good], "o-", ms=3, color=MCOL[k])
    cw = np.mean([L40[:, i - W:i + W + 1][:, win].mean(1) - L40[:, i - W:i + W + 1][:, bl].mean(1) for i in ctl[:500]], 0)
    ax[1].plot(cw[good], z[good], "--", color="0.5", lw=1, label="random rest")
    ax[0].axvline(1, color="0.6", lw=0.7); ax[1].axvline(0, color="0.6", lw=0.7)
    ax[0].set_xlabel("150–250 Hz envelope at the peak / rest median"); ax[1].set_xlabel("1–40 Hz within ±20 ms (µV)")
    ax[0].set_ylabel("height above tip (µm)"); ax[0].legend(frameon=False, fontsize=8); ax[1].legend(frameon=False, fontsize=8)
    for n_ in LAYER + RAD:
        for a in ax:
            a.axhline(z[names.index(n_)], color=(MARK if n_ in LAYER else FLAG), lw=0.3, alpha=0.5)
    plt.show()
    _st.keep(locals())


@STEPS.append
def s07_the_events_every_ripple_method_agrees_on(_st):
    """## 6. The events every ripple method agrees on

Events found by NSS (A or B), the consensus trace (C) and the laminar detector (D) within ±25 ms of each other, and local in
depth by the rule above. These are the candidates that no choice of method makes go away. Each is drawn raw and at 150–250 Hz on
every contact, ±100 ms."""
    FLAG, INK, LAYER, MARK, MATCH_MS, R = _st.FLAG, _st.INK, _st.LAYER, _st.MARK, _st.MATCH_MS, _st.R
    RIP, a, at, ax, good, i = _st.RIP, _st.a, _st.at, _st.ax, _st.good, _st.i
    j, names, rest, t, theta_state, ts = _st.j, _st.names, _st.rest, _st.t, _st.theta_state, _st.ts
    z = _st.z
    def near_any(p_, b):
        return b.size and np.min(np.abs(b - p_)) <= MATCH_MS / 1000

    base_k = "C"
    agree = [p_ for p_, loc in zip(R[base_k]["peaks"], R[base_k]["local"]) if loc and (near_any(p_, R["A"]["peaks"]) or near_any(p_, R["B"]["peaks"])) and near_any(p_, R["D"]["peaks"])]
    print(f"{len(agree)} local events found by NSS, the consensus trace and the laminar detector; "
          f"{sum(rest[at(np.array([p_]))][0] for p_ in agree) if agree else 0} of them at rest")
    LANE = _st._params['LANE']
    def raw(t0, t1):
        i0 = int(np.searchsorted(ts.t, t0)); i1 = i0 + int(round((t1 - t0) * float(ts.fs)))
        Y = ts.block(i0, i1, names).T.astype(float); return ts.t[i0:i1], Y - np.median(Y, 1, keepdims=True)
    def draw(a, tms, Y, sc, mark=(), clip=1.5):
        for j, n in enumerate(names):
            a.plot(tms, np.clip(Y[j] * sc, -clip * LANE, clip * LANE) + z[j], lw=0.35,
                   color=MARK if n in mark else (INK if good[j] else FLAG))
        a.set_xlim(tms[0], tms[-1])
    for p_ in agree[:12]:
        tr, Y = raw(p_ - 0.1, p_ + 0.1); tms = (tr - p_) * 1000
        Rb = np.array([swr.ripple_band(y_, float(ts.fs), *RIP, line_hz=60.0) for y_ in Y])
        fig, ax = plt.subplots(1, 2, figsize=(14, 8), sharey=True, layout="constrained")
        sr = LANE / max(np.median(np.percentile(np.abs(Y[good]), 98, axis=1)), 1.0)
        sb = LANE / max(np.percentile(np.abs(Rb[good]), 99.5), 1.0) * 1.2
        draw(ax[0], tms, Y, sr, mark=LAYER); draw(ax[1], tms, Rb, sb, mark=LAYER, clip=2.0)
        i = at(np.array([p_]))[0]
        ax[0].set_title(f"{p_ - t[0]:.2f} s, {'rest' if rest[i] else 'theta state' if theta_state[i] else 'other'}; raw, {LANE / sr:.0f} µV per lane", fontsize=9)
        ax[1].set_title(f"150–250 Hz, {LANE / sb:.0f} µV per lane (blue = layer contacts)", fontsize=9)
        ax[0].set_yticks(z[::2]); ax[0].set_yticklabels([f"{n} · {h:.0f}" for n, h in zip(names[::2], z[::2])], fontsize=6)
        for a in ax:
            a.axvline(0, color=MARK, ls="--", lw=0.5); a.set_xlabel("ms")
        plt.show()
    _st.keep(locals())


@STEPS.append
def s08_why_is_the_ripple_band_rise_probe_wide(_st):
    """## 7. Why is the ripple-band rise probe-wide?

Most NSS and sharp-wave-first events raise the 150–250 Hz band on the whole probe, not only at the layer. Two explanations predict
different things:

- **Clipping.** A contact whose amplifier saturates goes flat, and the corners of a flat stretch are broadband. Measured as the
  share of events with a flat run (≥ 0.5 ms of identical 30 kHz samples) on any good contact within ±50 ms, against random rest times.
- **Volume conduction of the ripple.** Then the distant contacts carry *the same* oscillation: their 150–250 Hz waveform within
  ±15 ms of the peak correlates with the layer contact's (`A_CH11`). Broadband power from anything else does not. Median r over events
  per contact, against random rest times."""
    FAR_UM, MARK, MCOL, R, RIP, Rb = _st.FAR_UM, _st.MARK, _st.MCOL, _st.R, _st.RIP, _st.Rb
    X, Y, a, at, d, fs = _st.X, _st.Y, _st.a, _st.at, _st.d, _st.fs
    gi, good, i, j, k, names = _st.gi, _st.good, _st.i, _st.j, _st.k, _st.names
    p_, pk, rest, t, ts, z = _st.p_, _st.pk, _st.rest, _st.t, _st.ts, _st.z
    FLAT_MS = _st._params['FLAT_MS']
    fs30 = float(ts.fs); nflat = int(FLAT_MS / 1000 * fs30)
    def has_flat(p_):
        i = int(np.searchsorted(ts.t, p_)); Y = ts.block(max(i - int(0.05 * fs30), 0), i + int(0.05 * fs30), [names[j] for j in gi]).T
        d = np.diff(Y, axis=1) == 0
        for row in d:
            r_ = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
            if r_.size and (r_[1::2] - r_[::2]).max() >= nflat:
                return True
        return False
    jl = names.index("A_CH11")
    Rb11 = None
    def coherence_profile(peaks_s):
        w = int(0.015 * fs); out = []
        for i in at(peaks_s):
            if i - w < 0 or i + w >= t.size: continue
            s0 = max(i - int(0.2 * fs), 0); seg = X[:, s0:i + int(0.2 * fs)]
            Rb = np.array([swr.ripple_band(seg[j], fs, *RIP, line_hz=60.0) if good[j] else np.zeros(seg.shape[1]) for j in range(len(names))])
            c = i - s0; Y = Rb[:, c - w:c + w + 1]
            y0 = Y[jl] - Y[jl].mean()
            out.append([np.corrcoef(y0, Y[j])[0, 1] if good[j] and j != jl else np.nan for j in range(len(names))])
        return np.nanmedian(np.array(out), 0)
    rng = np.random.default_rng(3)
    ctl_s = t[rng.choice(np.flatnonzero(rest)[2000:-2000], 150, replace=False)]
    flat_ctl = np.mean([has_flat(p_) for p_ in ctl_s])
    coh_ctl = coherence_profile(ctl_s)
    fig, a = plt.subplots(figsize=(6, 7), layout="constrained")
    for k in ("A", "B", "D", "E"):
        pk = R[k]["peaks"]
        sub = pk[np.linspace(0, pk.size - 1, min(pk.size, 150)).round().astype(int)] if pk.size else pk
        fl = np.mean([has_flat(p_) for p_ in sub]) if sub.size else np.nan
        coh = coherence_profile(sub)
        a.plot(coh[good], z[good], "o-", ms=3, color=MCOL[k], label=f"{k}")
        far = good & (np.abs(z - z[jl]) > FAR_UM)
        print(f"{k}: {fl:.0%} of {sub.size} events have a flat run ≥ {FLAT_MS} ms on a good contact (random rest {flat_ctl:.0%}); "
              f"150–250 Hz waveform vs A_CH11, median r on contacts > {FAR_UM:.0f} µm away {np.nanmedian(coh[far]):.2f} (random rest {np.nanmedian(coh_ctl[far]):.2f}), "
              f"on its neighbours ±50 µm {np.nanmedian(coh[good & (np.abs(z - z[jl]) <= 50) & (np.arange(len(names)) != jl)]):.2f}")
    a.plot(coh_ctl[good], z[good], "--", color="0.5", label="random rest")
    a.axvline(0, color="0.6", lw=0.7); a.axhline(z[jl], color=MARK, lw=0.4)
    a.set_xlabel("150–250 Hz waveform r with A_CH11 (±15 ms)"); a.set_ylabel("height above tip (µm)"); a.legend(frameon=False, fontsize=8)
    plt.show()
    _st.keep(locals())


@STEPS.append
def s09_who_found_what(_st):
    """## 8. Who found what

The events of A, B, C3 (the consensus trace at 3 SD; at 2 SD it fires 56 times a minute at rest), D and E are pooled; peaks within
±25 ms of each other are one event, and each pooled event remembers which methods found it. Bars: how many events each combination
of methods has (combinations with at least 3), with the share at rest and the share local in depth (the rule of section 3)."""
    INK, MATCH_MS, MCOL, R, at, ax = _st.INK, _st.MATCH_MS, _st.MCOL, _st.R, _st.at, _st.ax
    describe, i, k, p_, rest, theta_state = _st.describe, _st.i, _st.k, _st.p_, _st.rest, _st.theta_state
    x = _st.x
    METH = _st._params['METH']
    allp = sorted((p_, k) for k in METH for p_ in R[k]["peaks"])
    clusters = []
    for p_, k in allp:
        if clusters and p_ - clusters[-1]["t0"] <= MATCH_MS / 1000:
            clusters[-1]["m"].add(k); clusters[-1]["p"].append(p_)
        else:
            clusters.append(dict(t0=p_, m={k}, p=[p_]))
    for c in clusters:
        c["t"] = float(np.median(c["p"])); c["key"] = "+".join(k for k in METH if k in c["m"])
    ck = at(np.array([c["t"] for c in clusters]))
    cl_info = describe("all", dict(peaks=np.array([c["t"] for c in clusters])))
    tmp = dict(peaks=np.array([c["t"] for c in clusters])); describe("all", tmp)
    for c, loc, i in zip(clusters, tmp["local"], ck):
        c["local"], c["rest"], c["theta"], c["i"] = bool(loc), bool(rest[i]), bool(theta_state[i]), int(i)
    combo = Counter(c["key"] for c in clusters)
    rows = [(k, n) for k, n in combo.most_common() if n >= 3]
    print(f"{len(clusters)} pooled events from {sum(R[k]['peaks'].size for k in METH)} detections")
    print(f"{'found by':16s}{'n':>6s}{'at rest':>9s}{'in theta':>10s}{'local':>8s}")
    for k, n in rows:
        cs = [c for c in clusters if c["key"] == k]
        print(f"{k:16s}{n:6d}{np.mean([c['rest'] for c in cs]):9.0%}{np.mean([c['theta'] for c in cs]):10.0%}{np.mean([c['local'] for c in cs]):8.0%}")
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [2, 1]})
    x = np.arange(len(rows))
    ax[0].bar(x, [n for _, n in rows], color=INK)
    for xi, (k, n) in zip(x, rows):
        cs = [c for c in clusters if c["key"] == k]
        ax[0].text(xi, n, f"{np.mean([c['rest'] for c in cs]):.0%} rest\n{np.mean([c['local'] for c in cs]):.0%} local", ha="center", va="bottom", fontsize=6.5)
        for yi, m in enumerate(METH):
            ax[1].plot(xi, yi, "o", ms=7, color=MCOL[m] if m in k.split("+") else "0.88")
    ax[0].set_ylabel("events"); ax[0].set_yscale("log")
    ax[1].set_yticks(range(len(METH))); ax[1].set_yticklabels(METH); ax[1].set_ylim(-0.6, len(METH) - 0.4); ax[1].invert_yaxis()
    ax[1].set_xticks(x); ax[1].set_xticklabels([])
    plt.show()
    _st.keep(locals())


@STEPS.append
def s10_a_sample_of_each_group(_st):
    """## 9. A sample of each group

Four events drawn at random (fixed seed) from each group: found by **all ripple methods** (A or B, C3 and D), by **NSS only**,
by the **consensus trace only**, by the **laminar detector only**, by **sharp wave first only**, and by the **sharp wave and the
laminar detector** together. Per event, ±100 ms:

1. **raw** on every contact (median removed, one scale per event; vermillion = left out);
2. **LFP heat map**: 1–300 Hz by depth, left-out contacts grey;
3. **CSD heat map** of the 1–40 Hz LFP (quadratic in depth plus a side term within ±125 µm, −2 × curvature, sinks blue; heights
   without good contacts on both sides grey);
4. **profiles at the peak** (±10 ms): the CSD of panel 3, and each contact's 150–250 Hz envelope over its rest median.

Each figure is also written to `figures/u1_20261102_swr_methods/`."""
    E, INK, L40, LANE, MARK, MCOL = _st.E, _st.INK, _st.L40, _st.LANE, _st.MARK, _st.MCOL
    X, Y, a, ax, bp, by = _st.X, _st.Y, _st.a, _st.ax, _st.bp, _st.by
    c, cen, clusters, combo, draw, fig = _st.c, _st.cen, _st.clusters, _st.combo, _st.draw, _st.fig
    fs, good, i, im, k, m = _st.fs, _st.good, _st.i, _st.im, _st.k, _st.m
    n, n_, names, p_, pk, raw = _st.n, _st.n_, _st.names, _st.p_, _st.pk, _st.raw
    sr, t, tms, tr, win, z = _st.sr, _st.t, _st.tms, _st.tr, _st.win, _st.z
    col = np.array([c["column"] for c in by])
    CGRID = np.arange(0.0, 800.0, 25.0)
    def local_csd(L, zz, side, win=125.0):
        out = np.full((CGRID.size,) + L.shape[1:], np.nan)
        for i, h_ in enumerate(CGRID):
            m = np.abs(zz - h_) <= win
            if m.sum() < 6 or zz[m].min() > h_ - 0.6 * win or zz[m].max() < h_ + 0.6 * win:
                continue
            u = (zz[m] - h_) / 1000
            A = np.c_[np.ones(m.sum()), u, u ** 2, side[m] - 0.5]
            out[i] = -2 * (np.linalg.pinv(A) @ L[m])[2]
        return out

    L300 = bp(X, (1.0, 300.0), fs)
    GROUPS = [("all ripple methods", lambda m: ("A" in m or "B" in m) and "C3" in m and "D" in m),
              ("NSS only", lambda m: m <= {"A", "B"}),
              ("consensus only", lambda m: m == {"C3"}),
              ("laminar only", lambda m: m == {"D"}),
              ("sharp wave first only", lambda m: m == {"E"}),
              ("sharp wave + laminar", lambda m: {"D", "E"} <= m)]
    OUT = _st._params['OUT']
    rng_s = np.random.default_rng(7)
    H = int(0.1 * fs); th_ = np.arange(-H, H + 1) / fs * 1000; o = np.argsort(z)
    sample_meta = []
    for gname, rule in GROUPS:
        pool_ = [c for c in clusters if rule(c["m"]) and H < c["i"] < t.size - H]
        pick = [pool_[i] for i in sorted(rng_s.choice(len(pool_), min(4, len(pool_)), replace=False))] if pool_ else []
        print(f"{gname}: {len(pool_)} events, drawing {len(pick)}")
        for n_, c in enumerate(pick, 1):
            i = c["i"]; p_ = t[i]
            tr, Y = raw(p_ - 0.1, p_ + 0.1); tms = (tr - p_) * 1000
            Lw = L300[:, i - H:i + H + 1]; Ls = L40[:, i - H:i + H + 1]
            C = local_csd(Ls[good], z[good], col[good].astype(float))
            pk = np.abs(th_) <= 10
            cprof = C[:, pk].mean(1)
            rprof = E[:, max(i - int(0.01 * fs), 0):i + int(0.01 * fs)].max(1) / np.maximum(cen, 1e-9)
            fig, ax = plt.subplots(1, 4, figsize=(20, 8), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1, 1, 0.6]})
            sr = LANE / max(np.median(np.percentile(np.abs(Y[good]), 98, axis=1)), 1.0)
            draw(ax[0], tms, Y, sr); ax[0].axvline(0, color=MARK, ls="--", lw=0.5)
            ax[0].set_yticks(z[::2]); ax[0].set_yticklabels([f"{n} · {h:.0f}" for n, h in zip(names[::2], z[::2])], fontsize=6)
            ax[0].set_title(f"raw, {LANE / sr:.0f} µV per lane", fontsize=10)
            v = np.percentile(np.abs(Lw[good]), 99)
            ax[1].set_facecolor("0.85")
            im = ax[1].pcolormesh(th_, z[o], np.where(good[o, None], Lw[o], np.nan), cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
            fig.colorbar(im, ax=ax[1], shrink=0.5, label="1–300 Hz LFP (µV)"); ax[1].set_title("LFP, 1–300 Hz", fontsize=10)
            vc = np.nanpercentile(np.abs(C), 99) if np.isfinite(C).any() else 1.0
            ax[2].set_facecolor("0.85")
            im = ax[2].pcolormesh(th_, CGRID, np.ma.masked_invalid(C), cmap="RdBu_r", vmin=-vc, vmax=vc, shading="nearest")
            fig.colorbar(im, ax=ax[2], shrink=0.5, label="CSD (µV/mm², sink < 0)"); ax[2].set_title("CSD of 1–40 Hz", fontsize=10)
            for a in ax[1:3]:
                a.axvline(0, color="k", lw=0.4); a.set_ylim(z.min() - 30, z.max() + 30); a.set_xlabel("ms from the peak")
            ax[0].set_xlabel("ms from the peak")
            b = ax[3]; b.plot(cprof, CGRID, color=INK, lw=1.4, label="CSD at the peak")
            b.axvline(0, color="0.6", lw=0.7); b.set_xlabel("CSD ±10 ms (µV/mm²)", fontsize=9); b.set_ylim(z.min() - 30, z.max() + 30)
            b2 = b.twiny(); b2.plot(rprof[good], z[good], "o-", ms=3, color=MCOL["D"], lw=1)
            b2.set_xlabel("150–250 Hz / rest median", color=MCOL["D"], fontsize=9); b2.tick_params(axis="x", colors=MCOL["D"])
            state = "rest" if c["rest"] else "theta state" if c["theta"] else "other state"
            fig.suptitle(f"{gname} · {n_}: {p_ - t[0]:.2f} s, found by {c['key']}, {state}, {'local' if c['local'] else 'not local'} in depth", fontsize=11)
            fn = OUT / f"{gname.replace(' ', '_').replace('+', 'and')}_{n_}.png"
            fig.savefig(fn, dpi=85); plt.show()
            sample_meta.append(dict(group=gname, n=n_, file=fn.name, t_s=round(float(p_ - t[0]), 2), found_by=c["key"], state=state, local=c["local"]))
    import json as _json
    (OUT / "samples.json").write_text(_json.dumps(dict(groups={k: n for k, n in combo.items()}, samples=sample_meta), indent=1))
    _st.keep(locals())


def run(cfg: dict, out=None) -> dict:
    return run_steps(STEPS, cfg, out)
