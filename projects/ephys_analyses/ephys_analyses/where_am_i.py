"""Where am I? Depth in the hippocampus from theta and sharp-wave-ripple profiles (was notebooks/where_am_i.ipynb).

Generated from the notebook: each step below is one of its code cells, kept as it was, with the markdown
before it as the docstring. `_st` carries every variable from step to step (_st.name), and the UPPER_CASE
settings come from the config's [params] (_st._params). `run(cfg, out)` runs every step and saves each figure.

The notebook's introduction:

# Where am I? Depth in the hippocampus from theta and sharp-wave-ripple profiles

A linear probe crossing dorsal CA1 sees the same events differently at every depth, and a few of those
differences are anatomical landmarks. This notebook measures each one along the probe and says which it finds:

| landmark | what it looks like on the probe | where it is |
|---|---|---|
| **ripple layer** | 120–250 Hz power during rest peaks on one or two neighbouring contacts | *stratum pyramidale* |
| **sharp-wave reversal** | the 1–40 Hz deflection at each ripple is positive above, negative below | just below *s. pyramidale* |
| **sharp-wave sink** | the strongest CSD sink at ripple time | *s. radiatum* (Schaffer collateral input) |
| **theta phase reversal** | theta phase turns by up to ~180° between neighbouring contacts | from *s. pyramidale* through *s. radiatum* |
| **theta amplitude maximum / theta sink** | the largest theta, with a strong CSD sink on the theta cycle | around the hippocampal fissure / *s. lacunosum-moleculare* |

Distances between them depend on species and position along the hippocampus (in rat dorsal CA1 the fissure lies
roughly 400–500 µm below *s. pyramidale*, in mouse roughly 250–350 µm), so the notebook reports each landmark's height
above the probe tip and leaves the anatomy to you. When the probe is moved between recordings, section 6 measures by how
much from depth profiles of the tissue (where the spikes are), which also lets landmarks found in one recording be
carried to the other. Section 8 asks whether a probe without CA1 landmarks is above CA1 (cortex) or below it (dentate).

Two things decide whether these landmarks can be seen at all:

- **A shared signal.** Everything is recorded against one reference. A rhythm that every contact shows at nearly the
  same amplitude and phase is either carried by the reference itself (a screw over the hippocampus picks up theta) or a
  real field that changes little over the probe — volume-conducted from a generator some distance away, as hippocampal
  theta is in the cortex above it. With the reference on the **cerebellum** (these recordings), which carries little
  theta, it is the second: the probe sits in a smooth field, and that alone says no theta generator is on the probe. Section 3 measures how much of each band is shared, and the profiles are drawn both
  as recorded and with the probe-wide median removed. The **CSD** (second difference across depth) does not depend on
  the reference at all.
- **The probe geometry.** The A1x32-Poly2 has two staggered columns 43 µm apart; contacts alternate between them every
  25 µm. A CSD over the 25 µm sequence mixes the columns, so it is also computed within each column (50 µm spacing).
"""
from __future__ import annotations

from . import common, config  # noqa: F401  (common puts DataAnalyzer on the path)
from .common import plt, State, run_steps  # noqa: F401

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, welch
from dataanalyzer import io as dio, probe as pr, csd as csdmod, swr, channels as chq, detect

STEPS = []


@STEPS.append
def s01_recordings_and_settings(_st):
    """## 1. Recordings and settings

Each recording is read on a broadband stream **without re-referencing**, so that what is shared between contacts is the
same in every recording: Record Node 110 where it has only the Channel Map (10-28 10:32, 10:59, 14:17); where node 110
applies a Common Average Reference (10-28 14:30 and 10-29 until 14:56), the raw branch, Record Node 131, instead (its contacts are in
headstage order; the probe layout puts each one at its depth by name). From 10-29 15:07 node 110 has the Channel Map only again and is used;
the other branch (Record Node 121) is band-passed 150–250 Hz for the online Ripple Detector and carries no LFP.

**Drive history** (from the user): 10:32 and 10:59, then a recording not transferred here, then **1.25 turns deeper**
(≈ 352 µm at ≈ 282 µm per turn), then 14:17 and 14:30 with no movement between them; **no drive move overnight** to 10-29,
but the tissue may have rebounded, which sinks the probe deeper relative to the tissue by an unknown amount (the units
that would measure it are mostly gone by 08:36); 08:36 → 09:09 half a turn deeper (≈ 141 µm). Further lowering on the afternoon of 10-29
(14:21 → 15:18, six recordings), during which spikes came back; those moves are not yet in `KNOWN_MOVES` and are
estimated from the spiking in section 6. No drive move from 10-29 15:18 to 10-30 08:19, but the tissue had the night to
settle, so a shift measured between them is the tissue moving along the probe. These are in `KNOWN_MOVES` and are the depth record; the estimates from the
data in section 6 are checked against them.
The probe comes from a `probe.json` / `probe.csv` beside the recording, else the A1x32-Poly2 is **assumed**. Contacts
are flagged bad by the project's channel check (noise or amplitude unlike their neighbours, or uncorrelated with
them); add your own to `MANUAL_BAD`. Bad contacts are replaced by the interpolation of their good neighbours before
any profile or CSD. `EXCLUDE_TTL` lists TTL lines whose pulses should be cut out, `EXCLUDE_MS` either side (none here:
the TTL3/TTL4 pulses in these recordings are test markers that leave no trace on the electrodes)."""
    BASE = _st._params['BASE']
    RECORDINGS = _st._params['RECORDINGS']
    MANUAL_BAD = []                      # e.g. ["A_CH21"]
    EXCLUDE_TTL = _st._params.get('EXCLUDE_TTL', [])   # TTL lines whose pulses are left out, e.g. [2] for the stimulus
    EXCLUDE_MS = _st._params['EXCLUDE_MS']
    FS_TARGET = _st._params['FS_TARGET']                   # every analysis below runs on the signals decimated to this rate

    THETA = _st._params['THETA']
    DELTA = _st._params['DELTA']
    THETA_TOP = _st._params['THETA_TOP']                     # the top fifth of theta / delta = theta state
    RIPPLE = _st._params['RIPPLE']
    SHARP = _st._params['SHARP']
    NSS_HIGH, NSS_LOW = _st._params['NSS_HIGH'], _st._params['NSS_LOW']         # ripple detection: peak and edge thresholds (SD of the normalised squared signal)
    RIP_MS = _st._params['RIP_MS']
    MIN_EVENTS = _st._params['MIN_EVENTS']                      # fewer candidate ripples than this: no sharp-wave profile is drawn
    _st.keep(locals())


@STEPS.append
def s02_loading(_st):
    """## 2. Loading

All electrodes are low-passed and decimated to `FS_TARGET` in one pass (the project's `swr.decimated`), ordered
shallow → deep. Time is split into **theta state** (theta / delta in the top `THETA_TOP`), **rest** (theta / delta below
its median and the accelerometer near its resting level) and the rest of the recording; TTL windows are left out of
all three."""
    EXCLUDE_MS, EXCLUDE_TTL, FS_TARGET, MANUAL_BAD, RECORDINGS = _st.EXCLUDE_MS, _st.EXCLUDE_TTL, _st.FS_TARGET, _st.MANUAL_BAD, _st.RECORDINGS
    def sos(band, fs, order=3):
        return butter(order, band, btype="band", fs=fs, output="sos")

    def bp(X, band, fs):
        return sosfiltfilt(sos(band, fs), X, axis=-1)

    def smooth(y, n):
        return np.convolve(y, np.ones(n) / n, "same")

    def rec_color(k):
        """Recordings coloured in time order."""
        return plt.cm.viridis(k / max(len(S) - 1, 1) * 0.9)

    def panels(w, h, n=None, per_row=6):
        """One panel per recording, wrapped into rows of `per_row`; unused axes hidden."""
        n = n or len(S)
        nc = min(n, per_row); nr = -(-n // nc)
        fig, ax = plt.subplots(nr, nc, figsize=(w * nc, h * nr), sharey=True, layout="constrained", squeeze=False)
        for a in ax.flat[n:]:
            a.set_visible(False)
        return fig, ax

    def load(rec):
        ts = dio.load(rec["path"], stream=rec["stream"])
        probe = pr.auto_probe(ts.source, len(ts.headstage_channels()))
        layout = probe.layout(ts.names, ts.channel_info, ts.units)
        axis = csdmod.depth_axis(layout, ts.headstage_channels())
        names = axis["names"]
        by = {c["name"]: c for c in layout["contacts"]}
        q = chq.channel_quality(ts, layout)
        auto = q.get("auto") or {}
        bad = sorted(set(auto) | set(MANUAL_BAD))
        t, X, fs = swr.decimated(ts, names, FS_TARGET)
        X = chq.interpolate_bad(X.astype(np.float64), names, bad)
        keep = np.ones(t.size, bool)
        for line in EXCLUDE_TTL:
            for l in ts.ttl:
                if l["line"] == line and (l["stream"] or ts.stream) == ts.stream:
                    for i in np.searchsorted(t, l["on"]):
                        keep[max(i - int(EXCLUDE_MS / 1000 * fs), 0):i + int(EXCLUDE_MS / 1000 * fs)] = False
        mo = detect.motion_signal(ts)
        motion = np.interp(t, *mo) if mo is not None else np.zeros(t.size)
        mz = (motion - np.median(motion)) / (1.4826 * np.median(np.abs(motion - np.median(motion))) or 1.0)
        return dict(rec, ts=ts, probe=probe, names=names, depth=np.array(axis["depth_um"], float),
                    x=np.array([by[n]["x_um"] for n in names]), spacing=axis["spacing_um"], bad=bad, bad_why=auto,
                    t=t, X=X, fs=fs, keep=keep, motion_z=mz)

    S = [load(r) for r in RECORDINGS]
    for s in S:
        print(f"{s['label']}: {s['path'].parent.name} / {s['path'].name}  {s['ts'].duration:.0f} s, {len(s['names'])} electrodes on {s['probe'].name}"
              f"{' (ASSUMED)' if 'ASSUMED' in (s['probe'].notes or '') else ''}, {s['depth'].max():.0f}–{s['depth'].min():.0f} µm above the tip; "
              f"bad: {', '.join(f'{n} ({'; '.join(s['bad_why'].get(n, ['manual']))})' for n in s['bad']) or 'none'}"
              + (f"; {(~s['keep']).mean() * 100:.0f} % left out around TTL{EXCLUDE_TTL}" if EXCLUDE_TTL else ""))
    _st.keep(locals())


@STEPS.append
def s03_states(_st):
    """### States

Theta / delta on the probe-wide median (a whole-probe signal is the right one to ask *what state was the animal in*),
smoothed over 2 s, with the accelerometer beside it."""
    DELTA, S, THETA, THETA_TOP, bp, s = _st.DELTA, _st.S, _st.THETA, _st.THETA_TOP, _st.bp, _st.s
    smooth = _st.smooth
    for s in S:
        fs, X = s["fs"], s["X"]
        med = np.median(X, 0)
        th, de = bp(med, THETA, fs), bp(med, DELTA, fs)
        w = int(2 * fs)
        ratio = smooth(np.abs(hilbert(th)) ** 2, w) / smooth(np.abs(hilbert(de)) ** 2, w)
        s["ratio"] = ratio
        s["theta_state"] = (ratio >= np.quantile(ratio[s["keep"]], 1 - THETA_TOP)) & s["keep"]
        s["rest"] = (ratio < np.median(ratio[s["keep"]])) & (s["motion_z"] < 1.0) & s["keep"]
        print(f"{s['label']}: theta state {s['theta_state'].mean() * 100:.0f} % of the recording, rest {s['rest'].mean() * 100:.0f} %")

    fig, ax = plt.subplots(len(S), 1, figsize=(13, 2.0 * len(S)), layout="constrained", squeeze=False)
    for a, s in zip(ax[:, 0], S):
        tt = s["t"] - s["t"][0]
        step = max(1, tt.size // 4000)
        a.plot(tt[::step], s["ratio"][::step], color="C0", lw=0.8, label="theta / delta")
        a.fill_between(tt[::step], 0, s["ratio"].max(), where=s["theta_state"][::step], color="C1", alpha=0.15, lw=0, label="theta state")
        a.fill_between(tt[::step], 0, s["ratio"].max(), where=s["rest"][::step], color="C2", alpha=0.15, lw=0, label="rest")
        a.set_yscale("log"); a.set_ylabel("theta / delta")
        b = a.twinx(); b.plot(tt[::step], s["motion_z"][::step], color="0.5", lw=0.5); b.set_ylabel("motion (z)", color="0.5")
        a.set_title(s["label"], loc="left", fontsize=10)
    ax[0, 0].legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
    ax[-1, 0].set_xlabel("time from the start of the recording (s)")
    _st.keep(locals())


@STEPS.append
def s04_raw_traces(_st):
    """### Raw traces

Every contact by depth, as recorded at the full rate (bad contacts grey), over 2 s of the strongest theta and 2 s of
rest — and the same stretches with the probe-wide median removed, which is what is left for depth to explain. One
scale for all lanes (the bar)."""
    S, a, ax, s, sos, step = _st.S, _st.a, _st.ax, _st.s, _st.sos, _st.step
    tt = _st.tt
    def raw_lanes(a, s, t0, dur, remove_median=False, gap_uv=None, band=None, color="0.15"):
        ts = s["ts"]
        i0 = int(np.searchsorted(ts.t, t0)); i1 = i0 + int(dur * ts.fs)
        Y = ts.block(i0, i1, s["names"]).T.astype(float)
        Y = chq.interpolate_bad(Y, s["names"], s["bad"])
        if band is not None:
            Y = sosfiltfilt(sos(band, ts.fs), Y, axis=-1)
        if remove_median:
            Y = Y - np.median(Y, 0)
        Y = Y - Y.mean(1, keepdims=True)
        gap = gap_uv or np.median(np.ptp(Y, 1)) * 0.7 or 1.0
        tt = (ts.t[i0:i1] - ts.t[i0]) * 1000.0 if dur < 1 else ts.t[i0:i1] - ts.t[i0]
        step = max(1, Y.shape[1] // 4000)
        for j, n in enumerate(s["names"]):
            a.plot(tt[::step], Y[j, ::step] / gap * 25 + s["depth"][j], color="0.65" if n in s["bad"] else color, lw=0.5)
        a.plot([tt[0], tt[0]], [s["depth"].max() + 20, s["depth"].max() + 45], color="C3", lw=2)
        a.text(tt[0], s["depth"].max() + 50, f"{gap:.0f} µV", color="C3", fontsize=7)
        a.set_ylim(s["depth"].min() - 30, s["depth"].max() + 70)
        return gap

    def pick_window(s, mask, dur):
        """Start (s) of the dur-second stretch most inside `mask`, preferring the highest theta / delta for the theta state."""
        n = int(dur * s["fs"])
        score = np.convolve(mask.astype(float), np.ones(n), "valid")
        if mask is s["theta_state"]:
            score = score + np.convolve(np.log(s["ratio"]), np.ones(n), "valid") / n
        i = int(np.argmax(score))
        return s["t"][i]

    for s in S:
        fig, ax = plt.subplots(1, 4, figsize=(16, 7), sharey=True, layout="constrained")
        for k, (mask, name) in enumerate(((s["theta_state"], "theta state"), (s["rest"], "rest"))):
            t0 = pick_window(s, mask, 2.0)
            g = raw_lanes(ax[2 * k], s, t0, 2.0)
            raw_lanes(ax[2 * k + 1], s, t0, 2.0, remove_median=True, gap_uv=g / 3)
            ax[2 * k].set_title(f"{s['label']} {name} at {t0 - s['t'][0]:.1f} s: as recorded", fontsize=9)
            ax[2 * k + 1].set_title(f"median removed (scale × 3)", fontsize=9)
        for a in ax:
            a.set_xlabel("s")
        ax[0].set_ylabel("height above tip (µm)")
    _st.keep(locals())


@STEPS.append
def s05_what_every_contact_shares(_st):
    """## 3. What every contact shares

For each band: how much of a contact's signal is the probe-wide median (its correlation with the median, squared, is
the shared fraction of its variance), and the amplitude of what is left. A band that is ~100 % shared carries no
depth information as recorded; only the CSD and the median-removed profiles can show its layers. With a quiet (cerebellar)
reference, a ~100 % shared band is a real field that is nearly uniform over the probe: volume-conducted from a source
away from it, so its **absolute** amplitude, and how that changes as the probe is lowered, is itself a clue to the
distance from the source."""
    S, bp, name, s = _st.S, _st.bp, _st.name, _st.s
    BANDS = _st._params['BANDS']
    for s in S:
        print(f"\n{s['label']}")
        print(f"  {'band':12s} {'median amp µV':>14s} {'shared %':>18s} {'residual amp µV':>18s}")
        for name, band in BANDS.items():
            Y = bp(s["X"][:, s["keep"]][:, ::2], band, s["fs"] / 2) if band[1] < s["fs"] / 4 else bp(s["X"][:, s["keep"]], band, s["fs"])
            m = np.median(Y, 0)
            r2 = np.array([np.corrcoef(y, m)[0, 1] ** 2 for y in Y])
            res = Y - m
            print(f"  {name:12s} {np.median(np.abs(hilbert(m))):14.1f} {np.median(r2) * 100:9.0f} [{r2.min() * 100:3.0f}–{r2.max() * 100:3.0f}] "
                  f"{np.median(res.std(1)):18.1f}")
    _st.keep(locals())


@STEPS.append
def s06_power_by_depth(_st):
    """### Power by depth

Welch spectra of every contact over the recording (TTL windows out), as a depth × frequency map — as recorded (left)
and with the probe-wide median removed (right), each row divided by the median row so the laminar differences stand
out (log scale: 0 = the probe's typical power at that frequency)."""
    S, Y, a, ax, fig, s = _st.S, _st.Y, _st.a, _st.ax, _st.fig, _st.s
    nr = -(-len(S) // 2)
    fig, ax = plt.subplots(nr, 4, figsize=(24, 4.0 * nr), layout="constrained", squeeze=False)
    for a in ax.flat[2 * len(S):]:
        a.set_visible(False)
    for i, s in enumerate(S):
        Xk = s["X"][:, s["keep"]]
        r_, c_ = divmod(i, 2)
        for j, (title, Y) in enumerate((("as recorded", Xk), ("median removed", Xk - np.median(Xk, 0)))):
            f, P = welch(Y, fs=s["fs"], nperseg=2048, axis=-1)
            sel = (f >= 1) & (f <= 300)
            rel = np.log10(P[:, sel] / np.median(P[:, sel], 0))
            a = ax[r_, 2 * c_ + j]
            im = a.pcolormesh(f[sel], s["depth"], rel, cmap="RdBu_r", vmin=-0.6, vmax=0.6, shading="nearest")
            a.set_xscale("log"); a.set_xlabel("frequency (Hz)"); a.set_ylabel("height above tip (µm)")
            for n in s["bad"]:
                a.axhline(s["depth"][s["names"].index(n)], color="k", lw=0.5, ls=":")
            a.set_title(f"{s['label']}: {title}", fontsize=10)
        fig.colorbar(im, ax=ax[r_, 2 * c_:2 * c_ + 2], label="log10 power / probe median", shrink=0.8)
    _st.keep(locals())


@STEPS.append
def s07_theta(_st):
    """## 4. Theta

During the theta state only. **Amplitude and phase by depth** against the contact with the largest theta (phase-locking
value beside it: 1 = a fixed relation), as recorded and with the median removed. A reversal shows as an amplitude
minimum with a large phase step across it."""
    S, THETA, Y, ax, bp, fig = _st.S, _st.THETA, _st.Y, _st.ax, _st.bp, _st.fig
    k, rec_color, s, th = _st.k, _st.rec_color, _st.s, _st.th
    def theta_profile(s, Y):
        th = bp(Y, THETA, s["fs"])
        an = hilbert(th, axis=-1)[:, s["theta_state"]]
        amp = np.median(np.abs(an), 1)
        ref = int(np.argmax(amp))
        z = np.mean(an / np.abs(an) * np.conj(an[ref] / np.abs(an[ref])), 1)
        return amp, np.degrees(np.angle(z)), np.abs(z), ref

    for s in S:
        s["th_rec"] = theta_profile(s, s["X"])
        s["th_res"] = theta_profile(s, s["X"] - np.median(s["X"], 0))

    fig, ax = plt.subplots(1, 3, figsize=(14, 5.5), sharey=True, layout="constrained")
    for k, s in enumerate(S):
        for prof, ls, tag in ((s["th_rec"], "-", "as recorded"), (s["th_res"], "--", "median removed")):
            amp, phase, plv, ref = prof
            ax[0].plot(amp, s["depth"], ls, color=rec_color(k), marker=".", label=f"{s['label']} {tag}")
            ax[1].plot(phase, s["depth"], ls, color=rec_color(k), marker=".")
            ax[2].plot(plv, s["depth"], ls, color=rec_color(k), marker=".")
    ax[0].set_xlabel("theta amplitude (µV, median)"); ax[1].set_xlabel("phase vs largest-theta contact (°)"); ax[2].set_xlabel("phase-locking value")
    ax[0].set_ylabel("height above tip (µm)"); ax[1].set_xlim(-180, 180); ax[2].set_xlim(0, 1.02)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("theta by depth (theta state)")
    _st.keep(locals())


@STEPS.append
def s08_theta_cycle_csd(_st):
    """### Theta-cycle CSD

The 1–40 Hz signal of every contact averaged on the troughs of the probe-wide median theta (theta state only), and its
CSD: over the 25 µm sequence (both columns, 3-point smoothing) and within each column (50 µm). Sinks are negative (blue
here: red = source). A layered generator shows as bands of sink and source that keep their depth over the cycle; noise
shows as a checkerboard that changes sign from contact to contact."""
    S, SHARP, THETA, a, ax, band = _st.S, _st.SHARP, _st.THETA, _st.a, _st.ax, _st.band
    bp, fig, fs, i, im, j = _st.bp, _st.fig, _st.fs, _st.i, _st.im, _st.j
    med, n, s, title, w = _st.med, _st.n, _st.s, _st.title, _st.w
    def trough_average(s, band=SHARP, half_ms=200, max_cycles=1500):
        fs = s["fs"]
        med = bp(np.median(s["X"], 0), THETA, fs)
        ph = np.angle(hilbert(med))
        tr = np.flatnonzero((ph[:-1] > 2.5) & (ph[1:] < -2.5))
        w = int(half_ms / 1000 * fs)
        tr = tr[s["theta_state"][tr] & (tr > w + 400) & (tr < ph.size - w - 400)]
        tr = tr[:: max(1, tr.size // max_cycles)]
        L = np.mean([bp(s["X"][:, i - w - 400:i + w + 401], band, fs)[:, 400:-400] for i in tr], 0)
        return np.arange(-w, w + 1) / fs * 1000.0, L, tr.size

    def column_csd(s, L):
        """CSD within each column (50 µm), put back on the full depth order; edges of each column are left at NaN."""
        C = np.full_like(L, np.nan)
        for xv in np.unique(s["x"]):
            idx = np.flatnonzero(s["x"] == xv)                  # shallow -> deep within the column
            sp = float(np.median(np.abs(np.diff(s["depth"][idx]))))
            C[idx] = csdmod.csd(L[idx], sp, smooth=False)
            C[idx[[0, -1]]] = np.nan
        return C

    def csd_panels(s, tm, L, what, vlim=None):
        C1 = csdmod.csd(L, s["spacing"], smooth=True)
        C2 = column_csd(s, L)
        fig, ax = plt.subplots(1, 3, figsize=(14, 5), sharey=True, layout="constrained")
        gap = np.median(np.ptp(L, 1)) * 0.6 or 1.0
        for j, n in enumerate(s["names"]):
            ax[0].plot(tm, L[j] / gap * 25 + s["depth"][j], color="0.2" if n not in s["bad"] else "0.7", lw=0.8)
        ax[0].set_title(f"{s['label']}: {what} average LFP ({SHARP[0]:g}–{SHARP[1]:g} Hz)", fontsize=10)
        for a, C, title in ((ax[1], C1, "CSD, 25 µm sequence"), (ax[2], C2, "CSD within each column (50 µm)")):
            v = vlim or np.nanpercentile(np.abs(C), 98) or 1.0
            im = a.pcolormesh(tm, s["depth"], C, cmap="RdBu", vmin=-v, vmax=v, shading="nearest")
            a.set_title(title, fontsize=10); a.set_xlabel("ms")
            fig.colorbar(im, ax=a, label="µV/mm² (sink < 0)", shrink=0.8)
        ax[0].set_ylabel("height above tip (µm)"); ax[0].set_xlabel("ms")
        for a in ax:
            a.axvline(0, color="k", lw=0.6)
        return C1, C2

    for s in S:
        tm, L, n = trough_average(s)
        s["theta_avg"] = (tm, L, n)
        C1, C2 = csd_panels(s, tm, L, f"theta-trough ({n} cycles)")
        zero = np.argmin(np.abs(tm))
        alt = np.corrcoef(C1[:-1].ravel(), C1[1:].ravel())[0, 1]
        print(f"{s['label']}: neighbouring rows of the 25 µm CSD correlate at r = {alt:+.2f} "
              f"({'layered' if alt > 0.3 else 'checkerboard-like: mostly noise'}); trough LFP peak-to-peak "
              f"{np.ptp(L, 1).min():.0f}–{np.ptp(L, 1).max():.0f} µV (shallowest {np.ptp(L[0]):.0f}, deepest {np.ptp(L[-1]):.0f})")
    _st.keep(locals())


@STEPS.append
def s09_sharp_wave_ripples(_st):
    """## 5. Sharp-wave ripples

During rest only. First the **ripple-band power by depth** with the median removed (a shared ripple-band signal is noise
or artefact, not a ripple layer). Then candidate ripples on the contact with the most residual ripple power, by the
standard method (120–250 Hz, squared, 8.8 ms smoothing, normalised over rest; peak over `NSS_HIGH` SD, edges at
`NSS_LOW`, 15–100 ms), counting only events that the median-removed signal carries too. If there are at least
`MIN_EVENTS`, the sharp wave is averaged on their peaks by depth, with its CSD."""
    NSS_HIGH, NSS_LOW, RIPPLE, RIP_MS, S, X = _st.NSS_HIGH, _st.NSS_LOW, _st.RIPPLE, _st.RIP_MS, _st.S, _st.X
    a, amp, ax, b, bp, fs = _st.a, _st.amp, _st.ax, _st.b, _st.bp, _st.fs
    j, k, rec_color, s, smooth = _st.j, _st.k, _st.rec_color, _st.s, _st.smooth
    def ripples(s):
        fs, X = s["fs"], s["X"]
        R = bp(X, RIPPLE, fs)
        Rr = R - np.median(R, 0)
        amp = np.median(np.abs(hilbert(Rr, axis=-1))[:, s["rest"]], 1)
        j = int(np.argmax(amp))
        sq = smooth(Rr[j] ** 2, max(1, int(round(0.0088 * fs))))
        mu, sd = sq[s["rest"]].mean(), sq[s["rest"]].std()
        z = (sq - mu) / sd
        above = z > NSS_LOW
        edges = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
        ev = []
        for a, b in zip(edges[::2], edges[1::2]):
            dur = (b - a) / fs * 1000
            if not (RIP_MS[0] <= dur <= RIP_MS[1]) or z[a:b].max() < NSS_HIGH or not s["rest"][a:b].all():
                continue
            ev.append(a + int(np.argmax(z[a:b])))
        s.update(rip_amp=amp, rip_ch=j, rip_events=np.array(ev, int))
        minutes = s["rest"].sum() / fs / 60
        contrast = amp.max() / np.median(amp)
        print(f"{s['label']}: residual ripple power largest on {s['names'][j]} ({s['depth'][j]:.0f} µm), "
              f"{contrast:.2f}× the probe median; {len(ev)} candidate ripples in {minutes:.1f} min of rest "
              f"({len(ev) / max(minutes, 1e-9):.1f}/min)")

    for s in S:
        ripples(s)

    fig, ax = plt.subplots(1, 1, figsize=(5, 6), layout="constrained")
    for k, s in enumerate(S):
        ax.plot(s["rip_amp"], s["depth"], color=rec_color(k), marker=".", label=s["label"])
    ax.set_xlabel(f"ripple band {RIPPLE[0]:g}–{RIPPLE[1]:g} Hz, median removed (µV)"); ax.set_ylabel("height above tip (µm)")
    ax.legend(frameon=False); ax.set_title("ripple-band amplitude by depth (rest)", fontsize=10)
    _st.keep(locals())


@STEPS.append
def s10_the_strongest_candidate_ripples_raw(_st):
    """### The strongest candidate ripples, raw

The four candidates with the largest normalised squared signal: every contact as recorded (±150 ms, full rate), the
same with the median removed, and the ripple band on the detection contact. A real ripple is a burst of 120–250 Hz
oscillation over a few cycles, largest on a few neighbouring contacts, usually riding on a sharp wave; a shared
artefact is the same on every contact and disappears when the median is removed."""
    RIPPLE, S, ax, bp, g, i = _st.RIPPLE, _st.S, _st.ax, _st.bp, _st.g, _st.i
    raw_lanes, s, smooth, sos, t0 = _st.raw_lanes, _st.s, _st.smooth, _st.sos, _st.t0
    for s in S:
        ev = s["rip_events"]
        if not ev.size:
            print(f"{s['label']}: no candidate ripples"); continue
        R = bp(s["X"][s["rip_ch"]] - np.median(s["X"], 0), RIPPLE, s["fs"])
        sq = smooth(R ** 2, max(1, int(round(0.0088 * s["fs"]))))
        top = ev[np.argsort(sq[ev])[::-1][:4]]
        fig, ax = plt.subplots(3, len(top), figsize=(4 * len(top), 11), layout="constrained", squeeze=False,
                               gridspec_kw={"height_ratios": [3, 3, 1]})
        for c, i in enumerate(top):
            t0 = s["t"][i] - 0.15
            g = raw_lanes(ax[0, c], s, t0, 0.3)
            raw_lanes(ax[1, c], s, t0, 0.3, remove_median=True, gap_uv=g / 3)
            ts = s["ts"]; i0 = int(np.searchsorted(ts.t, t0)); i1 = i0 + int(0.3 * ts.fs)
            blk = ts.block(i0, i1, s["names"]).T.astype(float)
            y = blk[s["rip_ch"]] - np.median(blk, 0)
            ax[2, c].plot((ts.t[i0:i1] - ts.t[i0]) * 1000, sosfiltfilt(sos(RIPPLE, ts.fs), y), color="C1", lw=0.7)
            ax[0, c].set_title(f"{s['label']} at {s['t'][i] - s['t'][0]:.2f} s", fontsize=9)
            ax[2, c].set_xlabel("ms"); ax[2, c].set_ylabel(f"{s['names'][s['rip_ch']]} ripple band (µV)", fontsize=8)
        ax[0, 0].set_ylabel("as recorded: height above tip (µm)"); ax[1, 0].set_ylabel("median removed (scale × 3)")
    _st.keep(locals())


@STEPS.append
def s11(_st):
    """(no notes)"""
    L, MIN_EVENTS, S, SHARP, bp, csd_panels = _st.L, _st.MIN_EVENTS, _st.S, _st.SHARP, _st.bp, _st.csd_panels
    ev, fs, i, s, tm, w = _st.ev, _st.fs, _st.i, _st.s, _st.tm, _st.w
    for s in S:
        ev = s["rip_events"]
        if ev.size < MIN_EVENTS:
            print(f"{s['label']}: {ev.size} candidate ripples, fewer than MIN_EVENTS = {MIN_EVENTS}: no sharp-wave profile")
            s["sw"] = None
            continue
        fs, w = s["fs"], int(0.2 * s["fs"])
        ev = ev[(ev > w + 400) & (ev < s["t"].size - w - 401)]
        L = np.mean([bp(s["X"][:, i - w - 400:i + w + 401], SHARP, fs)[:, 400:-400] for i in ev], 0)
        tm = np.arange(-w, w + 1) / fs * 1000.0
        s["sw"] = (tm, L, ev.size)
        csd_panels(s, tm, L, f"ripple-peak ({ev.size} events)")
    _st.keep(locals())


@STEPS.append
def s12_how_far_did_the_probe_move_between_recor(_st):
    """## 6. How far did the probe move between recordings?

The probe was moved between the recordings, so the same tissue now sits on different contacts. To measure by how much,
the notebook needs depth profiles of the **tissue**, not of the contacts: anything set by the electrode itself (its
impedance sets its noise, and its high-frequency and ripple-band power with it) moves with the probe and always
matches best at no shift. The profiles used here:

- **spiking**: the rate of negative crossings of the 300–3000 Hz signal (shared part removed) below 4.5 × the contact's
  **own** noise level, so a quieter or noisier electrode does not change its count; crossings that `ARTEFACT_N` or more
  contacts share within ±0.5 ms are dropped (artefacts), and each contact's rate is the median over the stretches, so a
  burst of noise in one stretch cannot set the profile; cell layers and their surroundings stand out, and that pattern
  belongs to the tissue;
- **band power** (log, shared part removed) for delta, theta, beta, gamma and ripple — some tissue, some electrode.

For every shift from −`MAX_SHIFT_UM` to +`MAX_SHIFT_UM` in 5 µm steps (profiles interpolated between contacts, bad
contacts left out) the two recordings' profiles are correlated over the depths they share. **Positive shift = the
tissue appears that much closer to the tip in the later recording, i.e. the probe was pulled up (or the brain moved
down) by that much**; negative = the probe went deeper. Each recording is cut into `N_SEG` stretches of `SEG_S` seconds;
repeating the spiking estimate on every pair of stretches gives the spread of the answer.

**Checked against the known moves** (`KNOWN_MOVES`). For 10-29 08:36 → 09:09 (half a turn, ≈ 141 µm) every LFP-derived
depth profile tried — band power, each contact's spectral shape with its own level
removed, the correlation with the neighbouring contacts, the shared fraction — matched best at **no shift** for that
pair (r ≈ 0.85–0.97): in these recordings they follow the electrodes, not the tissue, so only the spiking profile is
used for the answer. Spiking needs units, and an estimate is reported as measurable only when both recordings have
units (≥ 0.5 crossings/s) on at least `MIN_UNIT_CONTACTS` good contacts.

Every **consecutive** pair is compared, and every recording against the **first**: the direct estimates should agree with
the consecutive steps added up. A shift beyond `MAX_SHIFT_UM` cannot be measured (too little of the probe would overlap),
and a best shift at the edge of the range says so."""
    BANDS, FS_TARGET, P, S, Y, a = _st.BANDS, _st.FS_TARGET, _st.P, _st.S, _st.Y, _st.a
    b, band, c, f, fs, i = _st.b, _st.band, _st.c, _st.f, _st.fs, _st.i
    k, m, n, s, step, ts = _st.k, _st.m, _st.n, _st.s, _st.step, _st.ts
    w = _st.w
    KNOWN_MOVES = _st._params['KNOWN_MOVES']
    MIN_UNIT_CONTACTS = _st._params['MIN_UNIT_CONTACTS']                # a spiking estimate needs units on at least this many good contacts in both recordings
    MAX_SHIFT_UM = _st._params['MAX_SHIFT_UM']                 # with 350 µm of overlap required, the largest shift the 775 µm probe can measure
    SEG_S, N_SEG = _st._params['SEG_S'], _st._params['N_SEG']
    SPIKE_BAND = _st._params['SPIKE_BAND']
    SPIKE_SD = _st._params['SPIKE_SD']
    ARTEFACT_N = _st._params['ARTEFACT_N']                       # crossings shared by this many contacts within ±0.5 ms are dropped as artefacts

    def tissue_profiles(s):
        ts, fs = s["ts"], float(s["ts"].fs)
        hp = butter(3, SPIKE_BAND, btype="band", fs=fs, output="sos")
        seg = int(SEG_S * fs)
        starts = np.linspace(int(5 * fs), ts.n - seg - int(5 * fs), N_SEG).astype(int)
        rates, spec = [], []
        for a in starts:
            Y = ts.block(a, a + seg, s["names"]).T.astype(float)
            H = sosfiltfilt(hp, Y, axis=-1)
            H = H - np.median(H, 0)
            noise = np.median(np.abs(H), 1, keepdims=True) / 0.6745
            below = H < -SPIKE_SD * noise
            on = below[:, 1:] & ~below[:, :-1]
            # a crossing that many contacts share within ±0.5 ms is an artefact (movement, connector), not a spike
            w = int(round(0.0005 * fs))
            c = np.cumsum(np.r_[np.zeros((1, on.shape[0])), on.T], axis=0)      # running count per contact
            near = (c[np.minimum(np.arange(on.shape[1]) + w + 1, on.shape[1])] - c[np.maximum(np.arange(on.shape[1]) - w, 0)]).T > 0
            shared = near.sum(0) >= ARTEFACT_N
            rates.append(np.sum(on & ~shared, 1) / SEG_S)
            step = int(fs // FS_TARGET)
            Yd = sosfiltfilt(butter(4, FS_TARGET / 2.5, fs=fs, output="sos"), Y, axis=-1)[:, ::step]
            f, P = welch(Yd - np.median(Yd, 0), fs=fs / step, nperseg=1024, axis=-1)
            spec.append(P)
        rates = np.array(rates)                               # (segments, contacts)
        s["artefact_stretches"] = int(np.sum(np.median(rates, 1) > 10 * np.median(rates)))
        P = np.mean(spec, 0)
        band = lambda b: np.log10(P[:, (f >= b[0]) & (f < b[1])].mean(1))
        feats = {"spiking": np.log10(np.median(rates, 0) + 0.1)}      # median over stretches: one bad stretch cannot dominate
        feats.update({k: band(v) for k, v in BANDS.items()})
        return feats, rates

    def shift_curve(da, xa, ba, db, xb, bb, shifts):
        """Correlation of profile b against profile a moved by each shift (µm toward the tip), over the shared depths."""
        ga, gb = ~ba, ~bb
        grid = np.arange(0.0, max(da.max(), db.max()) + 1, 5.0)
        fa = np.interp(grid, da[ga][::-1], xa[ga][::-1], left=np.nan, right=np.nan)
        fb = np.interp(grid, db[gb][::-1], xb[gb][::-1], left=np.nan, right=np.nan)
        out = []
        for sh in shifts:
            k = int(round(sh / 5.0))
            a_, b_ = (fa[k:], fb[:fb.size - k]) if k >= 0 else (fa[:k], fb[-k:])
            ok = np.isfinite(a_) & np.isfinite(b_)
            out.append(np.corrcoef(a_[ok], b_[ok])[0, 1] if ok.sum() * 5.0 >= 350.0 else np.nan)
        return np.array(out)

    for s in S:
        s["tissue"], s["seg_rates"] = tissue_profiles(s)
        r = np.round(10 ** s["tissue"]["spiking"] - 0.1).astype(int)
        print(f"{s['label']}: spiking (crossings/s) by depth, shallow → deep (x = bad contact):",
              " ".join("x" if n in s["bad"] else str(v) for n, v in zip(s["names"], r)))

    shifts = np.arange(-MAX_SHIFT_UM, MAX_SHIFT_UM + 1, 5.0)
    pairs = [(S[i], S[i + 1]) for i in range(len(S) - 1)]
    moves = []
    for a, b in pairs:
        ba, bb = np.isin(a["names"], a["bad"]), np.isin(b["names"], b["bad"])
        curves = {k: shift_curve(a["depth"], a["tissue"][k], ba, b["depth"], b["tissue"][k], bb, shifts) for k in a["tissue"]}
        boot = []
        for ra in a["seg_rates"]:
            for rb in b["seg_rates"]:
                c = shift_curve(a["depth"], np.log10(ra + 0.1), ba, b["depth"], np.log10(rb + 0.1), bb, shifts)
                if np.isfinite(c).any():
                    boot.append(shifts[np.nanargmax(c)])
        boot = np.array(boot)
        best = shifts[int(np.nanargmax(curves["spiking"]))]
        moves.append(dict(a=a, b=b, curves=curves, boot=boot, best=best, r=np.nanmax(curves["spiking"]),
                          r0=curves["spiking"][shifts == 0][0], edge=abs(best) >= MAX_SHIFT_UM - 5))
        print(f"\n{a['label']} → {b['label']}: best shift per profile (µm toward the tip in {b['label']}; r at best, r at no shift)")
        for k, c in curves.items():
            i = int(np.nanargmax(c))
            print(f"  {k:12s} {shifts[i]:+6.0f} µm   r = {c[i]:.2f}   (r at 0: {c[shifts == 0][0]:.2f})")
        print(f"  spiking, every pair of {SEG_S:g} s stretches: median {np.median(boot):+.0f} µm, "
              f"5–95 % {np.percentile(boot, 5):+.0f} to {np.percentile(boot, 95):+.0f} µm (n = {boot.size})"
              + ("   ** at the edge of the measurable range **" if moves[-1]["edge"] else ""))

    def unit_contacts(s):
        return int(((10 ** s["tissue"]["spiking"] - 0.1 >= 0.5) & ~np.isin(s["names"], s["bad"])).sum())

    print("\nSummary (spiking; negative = the probe went deeper):")
    for m in moves:
        na, nb = unit_contacts(m["a"]), unit_contacts(m["b"])
        ok = na >= MIN_UNIT_CONTACTS and nb >= MIN_UNIT_CONTACTS and not m["edge"]
        known = KNOWN_MOVES.get((m["a"]["label"], m["b"]["label"]))
        m["measurable"] = ok
        m["known"] = known
        agree = "" if known is None or not ok else ("   ✓ within 75 µm of the known move" if abs(m["best"] - known) <= 75 else "   ✗ disagrees with the known move")
        print(f"  {m['a']['label']} → {m['b']['label']}: "
              + (f"{m['best']:+5.0f} µm (r = {m['r']:.2f}, at 0: {m['r0']:.2f}; stretches "
                 f"{np.percentile(m['boot'], 5):+.0f} to {np.percentile(m['boot'], 95):+.0f})" if ok else
                 f"not measurable (units on {na} and {nb} good contacts; best match {m['best']:+.0f} µm, r = {m['r']:.2f})")
              + (f"   known: {known:+.0f} µm" if known is not None else "") + agree)
    _st.keep(locals())


@STEPS.append
def s13_the_match(_st):
    """### The match

Left: the correlation against shift for every profile (the spiking curve thick). Middle: the spiking profiles of the
two recordings by depth, the later one also drawn moved by the best spiking shift. Right: the spread of the spiking
estimate over pairs of stretches."""
    MAX_SHIFT_UM, a, ax, b, best, c = _st.MAX_SHIFT_UM, _st.a, _st.ax, _st.b, _st.best, _st.c
    k, m, moves, ra, rb, shifts = _st.k, _st.m, _st.moves, _st.ra, _st.rb, _st.shifts
    for m in moves:
        a, b, best = m["a"], m["b"], m["best"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained", gridspec_kw={"width_ratios": [2, 1.2, 1]})
        for k, c in m["curves"].items():
            ax[0].plot(shifts, c, lw=2.5 if k == "spiking" else 1, label=k, color="k" if k == "spiking" else None)
        ax[0].axvline(0, color="0.6", lw=0.8); ax[0].axvline(best, color="C3", ls="--", lw=1)
        ax[0].set_xlabel(f"shift (µm; + = tissue closer to the tip in {b['label']})"); ax[0].set_ylabel("correlation of the profiles")
        ax[0].legend(frameon=False, fontsize=8, ncol=2); ax[0].set_title(f"{a['label']} → {b['label']}", fontsize=10)
        ra, rb = 10 ** a["tissue"]["spiking"] - 0.1, 10 ** b["tissue"]["spiking"] - 0.1
        ax[1].plot(ra, a["depth"], "o-", ms=3, color="C0", label=a["label"])
        ax[1].plot(rb, b["depth"], "o-", ms=3, color="C1", label=b["label"])
        ax[1].plot(rb, b["depth"] + best, "o--", ms=3, color="C1", alpha=0.5, label=f"{b['label']} moved {best:+.0f} µm (best)")
        if m.get("known") is not None and m["known"] != best:
            ax[1].plot(rb, b["depth"] + m["known"], "s:", ms=3, color="C2", alpha=0.7, label=f"{b['label']} moved {m['known']:+.0f} µm (drive)")
        ax[1].set_xlabel("spiking (crossings / s)"); ax[1].set_ylabel("height above tip (µm)"); ax[1].legend(frameon=False, fontsize=8)
        ax[2].hist(m["boot"], bins=np.arange(-MAX_SHIFT_UM, MAX_SHIFT_UM + 25, 25), color="C3", edgecolor="white")
        ax[2].set_xlabel("best spiking shift per pair of stretches (µm)"); ax[2].set_ylabel("pairs")
    _st.keep(locals())


@STEPS.append
def s14_the_spiking_band_raw(_st):
    """### The spiking band, raw

300–3000 Hz on every contact (shared part removed), 0.5 s from the middle of each recording, one scale: where the
spikes are is what the shift estimate follows."""
    S, SPIKE_BAND, a, ax, panels, raw_lanes = _st.S, _st.SPIKE_BAND, _st.a, _st.ax, _st.panels, _st.raw_lanes
    s, t0, ts = _st.s, _st.t0, _st.ts
    fig, ax = panels(4.5, 8)
    for a, s in zip(ax.flat, S):
        ts = s["ts"]
        t0 = ts.t[ts.n // 2]
        raw_lanes(a, s, t0, 0.5, remove_median=True, gap_uv=60.0, band=SPIKE_BAND)
        a.set_title(f"{s['label']}: {SPIKE_BAND[0]:g}–{SPIKE_BAND[1]:g} Hz at {t0 - ts.t[0]:.0f} s", fontsize=10); a.set_xlabel("ms")
    [a.set_ylabel("height above tip (µm)") for a in ax[:, 0]]
    _st.keep(locals())


@STEPS.append
def s15_the_units_at_the_tip(_st):
    """### The units at the tip

Spiking on the four deepest contacts in every recording, and the average spike on the tip contact (threshold crossings
below 4.5 × its noise, artefacts dropped as above) with what the same spikes look like on the contacts above it: a cell
at or below the tip shows on the tip contact only."""
    ARTEFACT_N, S, SPIKE_BAND, SPIKE_SD, a, ax = _st.ARTEFACT_N, _st.S, _st.SPIKE_BAND, _st.SPIKE_SD, _st.a, _st.ax
    b, fs, i, j, k, rec_color = _st.b, _st.fs, _st.i, _st.j, _st.k, _st.rec_color
    s, tm, ts, y = _st.s, _st.tm, _st.ts, _st.y
    TIP_N = _st._params['TIP_N']
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), layout="constrained", gridspec_kw={"width_ratios": [1, 1.4]})
    xs = np.arange(len(S))
    for k in range(TIP_N):
        j = -1 - k
        ax[0].bar(xs + k * 0.2 - 0.3, [10 ** s["tissue"]["spiking"][j] - 0.1 for s in S], width=0.2,
                  label=f"{S[0]['names'][j]} ({S[0]['depth'][j]:.0f} µm)")
    ax[0].set_xticks(xs, [s["label"] for s in S], rotation=30, fontsize=8); ax[0].set_ylabel("crossings / s")
    ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("spiking on the deepest contacts", fontsize=10)
    for k, s in enumerate(S):
        ts, fs = s["ts"], float(s["ts"].fs)
        hp = butter(3, SPIKE_BAND, btype="band", fs=fs, output="sos")
        w0, w1 = int(0.6e-3 * fs), int(1.2e-3 * fs)
        waves = []
        for a in np.linspace(int(5 * fs), ts.n - int(25 * fs), 6).astype(int):
            H = sosfiltfilt(hp, ts.block(a, a + int(20 * fs), s["names"]).T.astype(float), axis=-1)
            H = H - np.median(H, 0)
            nz = np.median(np.abs(H), 1) / 0.6745
            y = H[-1]; b = y < -SPIKE_SD * nz[-1]
            for i in np.flatnonzero(b[1:] & ~b[:-1])[:300] + 1:
                pk = i + int(np.argmin(y[i:i + int(0.5e-3 * fs)]))
                if w0 <= pk < y.size - w1 and (H[:, max(pk - 15, 0):pk + 15].min(1) < -SPIKE_SD * nz).sum() < ARTEFACT_N:
                    waves.append(H[-TIP_N:, pk - w0:pk + w1])
        if waves:
            mw = np.mean(waves, 0)
            tm = np.arange(-w0, w1) / fs * 1000
            ax[1].plot(tm + k * 2.2, mw[-1], color=rec_color(k), lw=1.5, label=f"{s['label']} ({len(waves)} spikes)")
            ax[1].plot(tm + k * 2.2, mw[-2], color=rec_color(k), lw=0.8, ls="--")
    ax[1].set_xticks([]); ax[1].set_ylabel("µV")
    ax[1].set_title("average tip spike (solid) and the same spikes 25 µm above (dashed), one recording after another", fontsize=10)
    ax[1].legend(frameon=False, fontsize=7, ncol=3)
    _st.keep(locals())


@STEPS.append
def s16_landmarks(_st):
    """## 7. Landmarks

Each landmark that the data support, as height above the probe tip, with the evidence for it. A landmark is reported
only when it passes its test (stated beside it); "not found" means the probe's span shows no such feature."""
    C1, L, MIN_EVENTS, S, amp, column_csd = _st.C1, _st.L, _st.MIN_EVENTS, _st.S, _st.amp, _st.column_csd
    j, k, name, ok, phase, plv = _st.j, _st.k, _st.name, _st.ok, _st.phase, _st.plv
    s, tm = _st.s, _st.tm
    def landmarks(s):
        out = []
        amp, phase, plv, ref = s["th_rec"]
        steps = np.abs(np.angle(np.exp(1j * np.radians(np.diff(phase)))))
        ok = (plv[:-1] > 0.8) & (plv[1:] > 0.8)
        if (steps * ok).max() > np.radians(90):
            k = int(np.argmax(steps * ok))
            out.append(("theta phase reversal", (s["depth"][k] + s["depth"][k + 1]) / 2,
                        f"{np.degrees(steps[k]):.0f}° step between {s['names'][k]} and {s['names'][k + 1]}"))
        else:
            out.append(("theta phase reversal", None, f"not found: largest step {np.degrees(steps.max()):.0f}° "
                        f"(phase spread {np.ptp(phase):.0f}° over the probe)"))
        tr = np.polyfit(s["depth"], amp, 1)[0] * 100 / np.median(amp) * 100
        out.append(("theta amplitude", float(s["depth"][int(np.argmax(amp))]),
                    f"largest here; changes by {tr:+.1f} % per 100 µm going up the probe (as recorded)"))
        contrast = s["rip_amp"].max() / np.median(s["rip_amp"])
        j = s["rip_ch"]
        if contrast >= 1.5 and s["rip_events"].size >= MIN_EVENTS:
            out.append(("ripple layer (s. pyramidale)", float(s["depth"][j]), f"{contrast:.1f}× the median ripple power, {s['rip_events'].size} events"))
        else:
            out.append(("ripple layer (s. pyramidale)", None, f"not found: ripple power at most {contrast:.2f}× the probe median, "
                        f"{s['rip_events'].size} candidate ripples"))
        if s.get("sw"):
            tm, L, n = s["sw"]
            at = L[:, np.argmin(np.abs(tm))]
            sgn = np.flatnonzero(np.diff(np.sign(at)) != 0)
            out.append(("sharp-wave reversal", float(s["depth"][sgn[0]]) if sgn.size else None,
                        "polarity changes here" if sgn.size else "no polarity change at the ripple peak"))
            C1 = csdmod.csd(L, s["spacing"], smooth=True)
            layered = np.corrcoef(C1[:-1].ravel(), C1[1:].ravel())[0, 1]
            C = column_csd(s, L)[:, np.argmin(np.abs(tm))]
            k = int(np.nanargmin(C))
            if layered > 0.3:
                out.append(("sharp-wave sink (s. radiatum)", float(s["depth"][k]), f"strongest sink, {C[k]:.0f} µV/mm²"))
            else:
                out.append(("sharp-wave sink (s. radiatum)", None, f"not found: the ripple-time CSD is checkerboard-like "
                            f"(neighbouring rows r = {layered:+.2f}), so its strongest sink is noise"))
        return out

    for s in S:
        s["landmarks"] = landmarks(s)
        print(f"\n{s['label']} ({s['path'].parent.name})")
        for name, d, why in s["landmarks"]:
            print(f"  {name:32s} {('%5.0f µm' % d) if d is not None else '     —  '}   {why}")
    _st.keep(locals())


@STEPS.append
def s17_on_the_probe(_st):
    """### On the probe

The probe drawn to scale with each recording's landmarks; bad contacts hollow."""
    S, a, ax, d, k, n = _st.S, _st.a, _st.ax, _st.d, _st.k, _st.n
    name, panels, s = _st.name, _st.panels, _st.s
    fig, ax = panels(3.2, 7)
    for a, s in zip(ax.flat, S):
        good = np.array([n not in s["bad"] for n in s["names"]])
        a.scatter(s["x"][good], s["depth"][good], s=30, color="0.3", marker="s")
        a.scatter(s["x"][~good], s["depth"][~good], s=30, facecolors="none", edgecolors="C3", marker="s")
        for k, (name, d, why) in enumerate(s["landmarks"]):
            if d is not None:
                a.axhline(d, color=f"C{k}", lw=1.5)
                a.text(60, d, name, color=f"C{k}", fontsize=8, va="bottom")
        a.set_xlim(-20, 200); a.set_xticks([]); a.set_title(s["label"], fontsize=10)
    [a.set_ylabel("height above tip (µm)") for a in ax[:, 0]]
    _st.keep(locals())


@STEPS.append
def s18_cortex_above_or_dentate_below(_st):
    """## 8. Cortex above, or dentate below?

When no CA1 landmark is on the probe, it is either above CA1 (neocortex, white matter, alveus) or below it (past the
fissure, in the dentate gyrus). Each region has signatures of its own:

| | cortex above | dentate below |
|---|---|---|
| units | in layers 2/3 and 5 (6), none in layer 1; a unit-free white-matter band above the hippocampus | sparse granule cells; hilar units |
| **Down states** | during rest and sleep the units of every layer fall silent together; the slow LFP flips polarity between superficial and deep layers | no cortical Down states; hippocampal units do not follow them as tightly |
| spindles (10–16 Hz) | during NREM sleep, largest in deep layers | weak |
| **dentate spikes** | none | large (0.5–3 mV), brief (< 30 ms) **positive** spikes during rest, largest in the hilus; their CSD has a sink in the outer molecular layer |
| gamma (30–80 Hz) during theta | modest | the strongest in the hippocampus, in the molecular layer and hilus |
| theta amplitude | grows toward the hippocampus (toward the tip, coming from above) | largest at the fissure, falls going deeper (falls toward the tip) |

This section measures each of these. Spiking is read at the full rate over the whole recording: the 300–3000 Hz
signal (shared part removed), rectified and averaged into 1 ms bins, per contact (`mua`)."""
    H, S, SPIKE_BAND, a, b, fs = _st.H, _st.S, _st.SPIKE_BAND, _st.a, _st.b, _st.fs
    hp, k, m, mask, s, step = _st.hp, _st.k, _st.m, _st.mask, _st.s, _st.step
    ts, tt, y = _st.ts, _st.tt, _st.y
    MUA_BIN_MS = _st._params['MUA_BIN_MS']
    MUA_SMOOTH_MS = _st._params['MUA_SMOOTH_MS']
    DOWN_MS = _st._params['DOWN_MS']             # a Down state lasts this long
    DOWN_Q = _st._params['DOWN_Q']                        # pooled spiking below this quantile of rest = candidate Down state
    SPINDLE = _st._params['SPINDLE']
    GAMMA = _st._params['GAMMA']
    DS_BAND, DS_FACTOR, DS_REFRACT_MS, DS_MAX_MS = _st._params['DS_BAND'], _st._params['DS_FACTOR'], _st._params['DS_REFRACT_MS'], _st._params['DS_MAX_MS']
    DS_MIN_UV = _st._params['DS_MIN_UV']                    # dentate spikes are hundreds of µV to a few mV; smaller peaks are not counted as them
    from dataanalyzer import dentate as dg

    def mua_trace(s, chunk_s=30.0):
        ts, fs = s["ts"], float(s["ts"].fs)
        hp = butter(3, SPIKE_BAND, btype="band", fs=fs, output="sos")
        b = int(round(MUA_BIN_MS / 1000 * fs))
        step, pad = int(chunk_s * fs) // b * b, int(0.05 * fs) // b * b
        rows, tt = [], []
        for lo in range(0, ts.n - b, step):
            a, z = max(lo - pad, 0), min(lo + step + pad, ts.n)
            H = sosfiltfilt(hp, ts.block(a, z, s["names"]).T.astype(float), axis=-1)
            H = np.abs(H - np.median(H, 0))[:, lo - a:lo - a + min(step, ts.n - lo)]
            m = H.shape[1] // b
            rows.append(H[:, :m * b].reshape(len(s["names"]), m, b).mean(2))
            tt.append(ts.t[lo:lo + m * b:b])
        M = np.hstack(rows)
        k = max(1, int(MUA_SMOOTH_MS / MUA_BIN_MS))
        M = np.apply_along_axis(lambda y: np.convolve(y, np.ones(k) / k, "same"), 1, M)
        return np.concatenate(tt), M

    def runs(mask):
        e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
        return e[::2], e[1::2]

    for s in S:
        tm_, M = mua_trace(s)
        good = ~np.isin(s["names"], s["bad"])
        Z = (M - np.median(M, 1, keepdims=True)) / (1.4826 * np.median(np.abs(M - np.median(M, 1, keepdims=True)), 1, keepdims=True))
        rest = np.interp(tm_, s["t"], s["rest"].astype(float)) > 0.5
        s.update(mua_t=tm_, mua=M, mua_z=Z, mua_rest=rest)
        print(f"{s['label']}: spiking traced on {M.shape[0]} contacts at {1000 / MUA_BIN_MS:g} Hz, {rest.mean() * 100:.0f} % rest")
    _st.keep(locals())


@STEPS.append
def s19_units_by_depth_and_a_white_matter_gap(_st):
    """### Units by depth and a white-matter gap

The spiking rate from section 6 by depth. A **gap** is a run of at least four good contacts (≥ 100 µm) with no units
(< 0.5 crossings/s) with active contacts **above and below** it: cortex over white matter over hippocampus. A unit-free
run that reaches the tip is reported separately — it could be white matter, or simply quiet tissue."""
    S, a, ax, b, d, g = _st.S, _st.a, _st.ax, _st.b, _st.d, _st.g
    good, panels, r, runs, s, top = _st.good, _st.panels, _st.r, _st.runs, _st.s, _st.top
    def gaps(s):
        good = ~np.isin(s["names"], s["bad"])
        r = np.where(good, 10 ** s["tissue"]["spiking"] - 0.1, 0.0)        # bad contacts never count as units
        quiet = (r < 0.5) | ~good
        out, open_end = [], None
        for a, b in zip(*runs(quiet)):
            if b - a >= 4 and good[a:b].sum() >= 3 and (r[:a] >= 0.5).any():
                if (r[b:] >= 0.5).any():
                    out.append((s["depth"][a], s["depth"][b - 1]))
                elif b == len(r):
                    open_end = (s["depth"][a], s["depth"][b - 1])
        return r, out, open_end

    fig, ax = panels(4, 6)
    for a, s in zip(ax.flat, S):
        r, g, open_end = gaps(s)
        s["wm_gaps"], s["quiet_to_tip"] = g, open_end
        a.barh(s["depth"], r, height=20, color=np.where(np.isin(s["names"], s["bad"]), "0.8", "C0"))
        for top, bot in g:
            a.axhspan(bot - 12, top + 12, color="C2", alpha=0.15)
        a.set_xlabel("spiking (crossings / s)"); a.set_title(s["label"], fontsize=10)
        print(f"{s['label']}: active contacts (≥ 0.5/s) at " + (", ".join(f"{d:.0f}" for d in s["depth"][r >= 0.5]) or "none")
              + " µm; unit-free gaps with units above and below: " + (", ".join(f"{t:.0f}–{b:.0f} µm" for t, b in g) or "none")
              + (f"; unit-free from {open_end[0]:.0f} µm down to the tip" if open_end else ""))
    [a.set_ylabel("height above tip (µm)") for a in ax[:, 0]]
    _st.keep(locals())


@STEPS.append
def s20_down_states(_st):
    """### Down states

During rest, a **Down state** is a 50–1000 ms stretch when the pooled spiking of all good contacts (mean robust z)
drops below its `DOWN_Q` quantile. Then, per contact, its spiking inside the Down states against the 200 ms either side
— computed against Down states found **without that contact** (pooled over the others), so a contact cannot make its own
Down states. Cortex: every unit-carrying contact falls to a small fraction during Down states (ratio ≪ 1, together).
A probe with no cortex shows few such events and ratios near 1."""
    DOWN_MS, DOWN_Q, MUA_BIN_MS, S, Z, a = _st.DOWN_MS, _st.DOWN_Q, _st.MUA_BIN_MS, _st.S, _st.Z, _st.a
    b, good, j, ratio, runs, s = _st.b, _st.good, _st.j, _st.ratio, _st.runs, _st.s
    y = _st.y
    def down_states(s, Z, exclude=None):
        good = ~np.isin(s["names"], s["bad"])
        if exclude is not None:
            good = good.copy(); good[exclude] = False
        pooled = Z[good].mean(0)
        thr = np.quantile(pooled[s["mua_rest"]], DOWN_Q)
        lo = (pooled < thr) & s["mua_rest"]
        a, b = runs(lo)
        dur = (b - a) * MUA_BIN_MS
        keep = (dur >= DOWN_MS[0]) & (dur <= DOWN_MS[1])
        return a[keep], b[keep], pooled

    for s in S:
        a, b, pooled = down_states(s, s["mua_z"])
        s["down"] = (a, b)
        minutes = s["mua_rest"].sum() * MUA_BIN_MS / 60000
        flank = int(200 / MUA_BIN_MS)
        ratio = np.full(len(s["names"]), np.nan)
        for j in range(len(s["names"])):
            if s["names"][j] in s["bad"]:
                continue
            aj, bj, _ = down_states(s, s["mua_z"], exclude=j)
            inside = np.concatenate([s["mua"][j, x:y] for x, y in zip(aj, bj)]) if aj.size else np.array([np.nan])
            around = np.concatenate([np.r_[s["mua"][j, max(x - flank, 0):x], s["mua"][j, y:y + flank]] for x, y in zip(aj, bj)]) if aj.size else np.array([np.nan])
            ratio[j] = np.mean(inside) / np.mean(around) if aj.size else np.nan
        s["down_ratio"] = ratio
        print(f"{s['label']}: {a.size} Down states in {minutes:.1f} min of rest ({a.size / max(minutes, 1e-9):.1f}/min), "
              f"median {np.median((b - a) * MUA_BIN_MS) if a.size else float('nan'):.0f} ms; spiking inside / around them by depth "
              f"(1 = no Down states; — = bad contact or no Down states without it):\n   " + " ".join(f"{x:.2f}" if np.isfinite(x) else "  — " for x in ratio))
    _st.keep(locals())


@STEPS.append
def s21_down_states_raw(_st):
    """### Down states, raw

3 s of rest around the deepest Down states: the 300–3000 Hz band on every contact (shared part removed) with the
detected Down states shaded."""
    S, SPIKE_BAND, a, ax, b, i = _st.S, _st.SPIKE_BAND, _st.a, _st.ax, _st.b, _st.i
    raw_lanes, s, t0, y = _st.raw_lanes, _st.s, _st.t0, _st.y
    for s in S:
        a, b = s["down"]
        if not a.size:
            print(f"{s['label']}: no Down states"); continue
        depth_of = [s["mua_z"][~np.isin(s["names"], s["bad"])][:, x:y].mean() for x, y in zip(a, b)]
        i = a[int(np.argmin(depth_of))]
        t0 = s["mua_t"][i] - 1.5
        fig, ax = plt.subplots(1, 1, figsize=(14, 7), layout="constrained")
        raw_lanes(ax, s, t0, 3.0, remove_median=True, gap_uv=60.0, band=SPIKE_BAND)
        for x, y in zip(a, b):
            if t0 <= s["mua_t"][x] <= t0 + 3:
                ax.axvspan(s["mua_t"][x] - t0, s["mua_t"][min(y, s["mua_t"].size - 1)] - t0, color="C2", alpha=0.2)
        ax.set_title(f"{s['label']}: {SPIKE_BAND[0]:g}–{SPIKE_BAND[1]:g} Hz around the deepest Down state (green = detected Down states)", fontsize=10)
        ax.set_xlabel("s"); ax.set_ylabel("height above tip (µm)")
    _st.keep(locals())


@STEPS.append
def s22_the_slow_wave_at_the_down_up_transition(_st):
    """### The slow wave at the Down → Up transition

The 0.5–20 Hz LFP of every contact (shared part removed) and its CSD averaged on the ends of the Down states (Up
onsets), ±500 ms. In cortex the slow wave flips polarity between superficial and deep layers and the CSD shows the
deep-layer sink at the Up onset; with no cortex on the probe the average is flat."""
    L, MIN_EVENTS, S, a, b, csd_panels = _st.L, _st.MIN_EVENTS, _st.S, _st.a, _st.b, _st.csd_panels
    fs, i, s, sos, tm, w = _st.fs, _st.i, _st.s, _st.sos, _st.tm, _st.w
    for s in S:
        a, b = s["down"]
        if a.size < MIN_EVENTS:
            print(f"{s['label']}: {a.size} Down states, fewer than MIN_EVENTS = {MIN_EVENTS}: no slow-wave profile"); continue
        fs, w = s["fs"], int(0.5 * s["fs"])
        up = np.searchsorted(s["t"], s["mua_t"][np.minimum(b, s["mua_t"].size - 1)])
        up = up[(up > w + 800) & (up < s["t"].size - w - 801)]
        Xr = s["X"] - np.median(s["X"], 0)
        L = np.mean([sosfiltfilt(sos((0.5, 20.0), fs, order=2), Xr[:, i - w - 800:i + w + 801], axis=-1)[:, 800:-800] for i in up], 0)
        tm = np.arange(-w, w + 1) / fs * 1000
        csd_panels(s, tm, L, f"Up-onset ({up.size} Down states), median removed")
        mid = L[:, np.argmin(np.abs(tm + 100))]          # 100 ms before the Up onset = inside the Down state
        flips = np.flatnonzero(np.diff(np.sign(mid)) != 0)
        s["slow_flip"] = (mid, flips)
    _st.keep(locals())


@STEPS.append
def s23_spindles_and_gamma_by_depth(_st):
    """### Spindles and gamma by depth

Spindle-band (10–16 Hz) amplitude during rest and gamma (30–80 Hz) amplitude during theta, shared part removed, each
relative to its probe median. Spindles largest in a deep cortical band point to cortex; gamma rising strongly toward
the tip during theta points to the dentate molecular layer and hilus."""
    GAMMA, S, SPINDLE, Xr, a, amp = _st.GAMMA, _st.S, _st.SPINDLE, _st.Xr, _st.a, _st.amp
    ax, band, bp, k, name, rec_color = _st.ax, _st.band, _st.bp, _st.k, _st.name, _st.rec_color
    s = _st.s
    fig, ax = plt.subplots(1, 2, figsize=(10, 6), sharey=True, layout="constrained")
    for k, s in enumerate(S):
        Xr = s["X"] - np.median(s["X"], 0)
        for a, band, state, name in ((ax[0], SPINDLE, s["rest"], "spindle band, rest"), (ax[1], GAMMA, s["theta_state"], "gamma, theta state")):
            amp = np.median(np.abs(hilbert(bp(Xr, band, s["fs"]), axis=-1))[:, state], 1)
            a.plot(amp / np.median(amp), s["depth"], marker=".", color=rec_color(k), label=s["label"])
            a.set_title(f"{name} ({band[0]:g}–{band[1]:g} Hz)", fontsize=10); a.axvline(1, color="0.6", lw=0.8)
            s["spindle_prof" if band == SPINDLE else "gamma_prof"] = amp / np.median(amp)
    ax[0].set_xlabel("amplitude / probe median"); ax[1].set_xlabel("amplitude / probe median"); ax[0].set_ylabel("height above tip (µm)")
    ax[0].legend(frameon=False)
    _st.keep(locals())


@STEPS.append
def s24_dentate_spikes(_st):
    """### Dentate spikes

During rest, peaks of the 1–200 Hz LFP (shared part removed) over `DS_FACTOR` × its median absolute amplitude, at
least 50 ms apart and at most `DS_MAX_MS` wide, on every contact — positive (dentate spikes) and, as a control,
negative. Real dentate spikes outnumber the negative peaks several-fold on the contacts in the hilus and are large; noise
gives similar numbers either way. If a contact has a clear positive excess, its events are averaged by depth with their
CSD."""
    DS_BAND, DS_FACTOR, DS_MAX_MS, DS_MIN_UV, DS_REFRACT_MS, L = _st.DS_BAND, _st.DS_FACTOR, _st.DS_MAX_MS, _st.DS_MIN_UV, _st.DS_REFRACT_MS, _st.L
    MIN_EVENTS, S, Xr, Y, a, amp = _st.MIN_EVENTS, _st.S, _st.Xr, _st.Y, _st.a, _st.amp
    ax, csd_panels, dg, ev, fs, i = _st.ax, _st.csd_panels, _st.dg, _st.ev, _st.fs, _st.i
    j, minutes, panels, s, sos, w = _st.j, _st.minutes, _st.panels, _st.s, _st.sos, _st.w
    x, y = _st.x, _st.y
    for s in S:
        fs = s["fs"]
        Y = sosfiltfilt(sos(DS_BAND, fs, order=4), s["X"] - np.median(s["X"], 0), axis=-1)
        minutes = s["rest"].sum() / fs / 60
        pos, neg, amp = [], [], []
        for j, y in enumerate(Y):
            thr = dg.threshold_of(y, DS_FACTOR)
            out = []
            for sign in (1, -1):
                ev = [e for e in dg.peaks_above(y, s["t"], thr, DS_REFRACT_MS, sign)
                      if e["duration"] * 1000 <= DS_MAX_MS and s["rest"][min(np.searchsorted(s["t"], e["peak"]), s["t"].size - 1)]]
                out.append(ev)
            pos.append(out[0]); neg.append(out[1])
            amp.append(np.median([e["amp_uV"] for e in out[0]]) if out[0] else 0.0)
        npos = np.array([len(e) for e in pos]) / max(minutes, 1e-9)
        nneg = np.array([len(e) for e in neg]) / max(minutes, 1e-9)
        s["ds"] = dict(pos=pos, npos=npos, nneg=nneg, amp=np.array(amp))
        print(f"{s['label']}: positive / negative peaks per minute of rest by depth (shallow → deep):")
        print("   +", " ".join(f"{x:4.1f}" for x in npos)); print("   −", " ".join(f"{x:4.1f}" for x in nneg))
        j = int(np.argmax(npos - nneg))
        excess = npos[j] / max(nneg[j], 0.1)
        print(f"   largest positive excess on {s['names'][j]} ({s['depth'][j]:.0f} µm): {npos[j]:.1f} vs {nneg[j]:.1f}/min "
              f"({excess:.1f}×), median amplitude {s['ds']['amp'][j]:.0f} µV")
        s["ds"].update(best=j, excess=excess)

    fig, ax = panels(4, 6)
    for a, s in zip(ax.flat, S):
        a.plot(s["ds"]["npos"], s["depth"], "o-", ms=3, color="C3", label="positive peaks")
        a.plot(s["ds"]["nneg"], s["depth"], "o-", ms=3, color="C0", label="negative peaks (control)")
        a.set_xlabel("per minute of rest"); a.set_title(s["label"], fontsize=10)
    [a.set_ylabel("height above tip (µm)") for a in ax[:, 0]]; ax[0, 0].legend(frameon=False, fontsize=8)

    for s in S:
        j, ev = s["ds"]["best"], s["ds"]["pos"][s["ds"]["best"]]
        if s["ds"]["excess"] < 2.0 or len(ev) < MIN_EVENTS or s["ds"]["amp"][j] < DS_MIN_UV:
            print(f"{s['label']}: no clear dentate spikes ({len(ev)} positive peaks on the best contact, {s['ds']['excess']:.1f}× the negative control, "
                  f"median {s['ds']['amp'][j]:.0f} µV)")
            continue
        fs, w = s["fs"], int(0.1 * s["fs"])
        idx = np.searchsorted(s["t"], [e["peak"] for e in ev]); idx = idx[(idx > w + 400) & (idx < s["t"].size - w - 401)]
        Xr = s["X"] - np.median(s["X"], 0)
        L = np.mean([sosfiltfilt(sos(DS_BAND, fs, order=4), Xr[:, i - w - 400:i + w + 401], axis=-1)[:, 400:-400] for i in idx], 0)
        csd_panels(s, np.arange(-w, w + 1) / fs * 1000, L, f"dentate-spike ({idx.size} events on {s['names'][j]})")
    _st.keep(locals())


@STEPS.append
def s25_verdict(_st):
    """### Verdict

Each test with its outcome; the side with more of its signatures present is where the probe most likely is."""
    DS_MIN_UV, MIN_EVENTS, MUA_BIN_MS, S, a, amp = _st.DS_MIN_UV, _st.MIN_EVENTS, _st.MUA_BIN_MS, _st.S, _st.a, _st.amp
    d, k, minutes, name, ok, r = _st.d, _st.k, _st.minutes, _st.name, _st.ok, _st.r
    s = _st.s
    for s in S:
        amp = s["th_rec"][0]
        trend = np.polyfit(s["depth"], amp, 1)[0] * 100 / np.median(amp) * 100
        a, b = s["down"]
        minutes = s["mua_rest"].sum() * MUA_BIN_MS / 60000
        act = (10 ** s["tissue"]["spiking"] - 0.1 >= 0.5) & ~np.isin(s["names"], s["bad"])
        dr = s["down_ratio"][act & np.isfinite(s["down_ratio"])]
        flip = s.get("slow_flip")
        cortex = [
            ("units", f"on {act.sum()} contacts ({', '.join(f'{d:.0f}' for d in s['depth'][act])} µm)", act.sum() > 0),
            ("white-matter gap", (", ".join(f"{t:.0f}–{b_:.0f} µm" for t, b_ in s["wm_gaps"]) or "none")
             + (f" (unit-free from {s['quiet_to_tip'][0]:.0f} µm to the tip: inconclusive)" if s.get("quiet_to_tip") else ""), bool(s["wm_gaps"])),
            ("Down states", f"{a.size / max(minutes, 1e-9):.1f}/min; unit contacts keep {np.median(dr) * 100 if dr.size else float('nan'):.0f} % of their spiking inside them",
             dr.size > 0 and np.median(dr) < 0.5 and a.size >= MIN_EVENTS),
            ("slow-wave polarity flip", (f"at {', '.join(f'{s['depth'][k]:.0f}' for k in flip[1][:3])} µm" if flip and flip[1].size else "none")
             if flip else "not measured (too few Down states)", bool(flip and flip[1].size and a.size >= MIN_EVENTS)),
            ("spindles among the units", f"largest at {s['depth'][int(np.argmax(s['spindle_prof']))]:.0f} µm ({s['spindle_prof'].max():.2f}× median)",
             s["spindle_prof"].max() > 1.5 and act.any() and s["depth"][act].min() - 100 <= s["depth"][int(np.argmax(s["spindle_prof"]))] <= s["depth"][act].max() + 100),
            ("theta grows toward the tip", f"{-trend:+.1f} % per 100 µm toward the tip (needs ≥ +3 %)", -trend >= 3.0),
        ]
        dent = [
            ("dentate spikes", f"best {s['ds']['excess']:.1f}× the negative control on {s['names'][s['ds']['best']]}, {s['ds']['npos'][s['ds']['best']]:.1f}/min, "
                               f"median {s['ds']['amp'][s['ds']['best']]:.0f} µV (needs ≥ 2× and ≥ {DS_MIN_UV:.0f} µV)",
             s["ds"]["excess"] >= 2.0 and len(s["ds"]["pos"][s["ds"]["best"]]) >= MIN_EVENTS and s["ds"]["amp"][s["ds"]["best"]] >= DS_MIN_UV),
            ("strong gamma toward the tip", f"deepest quarter {np.median(s['gamma_prof'][-8:]):.2f}× vs top quarter {np.median(s['gamma_prof'][:8]):.2f}× the median",
             np.median(s["gamma_prof"][-8:]) > 1.3 * np.median(s["gamma_prof"][:8])),
            ("theta falls toward the tip", f"{-trend:+.1f} % per 100 µm toward the tip (needs ≤ −3 %)", -trend <= -3.0),
        ]
        print(f"\n{s['label']} ({s['path'].parent.name})")
        for side, rows in (("cortex above", cortex), ("dentate below", dent)):
            print(f"  {side}: {sum(r[2] for r in rows)} of {len(rows)} signatures present")
            for name, val, ok in rows:
                print(f"    [{'x' if ok else ' '}] {name:28s} {val}")
    _st.keep(locals())


def run(cfg: dict, out=None) -> dict:
    return run_steps(STEPS, cfg, out)
