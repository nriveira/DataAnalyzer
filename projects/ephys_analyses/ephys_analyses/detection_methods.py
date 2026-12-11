"""Detection methods from the raw data (was notebooks/detection_methods.ipynb).

The three published detectors the viewer runs, written out again from scratch (plain numpy and scipy, nothing from
DataAnalyzer but the loader), so a result seen in the viewer can be checked against an independent implementation:

| | method |
|---|---|
| Ripples | LFP at 1250 Hz, 120–200 Hz (Butterworth order 3), squared, smoothed (8.8 ms boxcar, as FindRipples), normalised to its own mean and SD (NSS). Peak over 5 SD, start and end at 2 SD, 15–100 ms. |
| Dentate spikes | LFP 1–200 Hz (Butterworth order 4), peaks over 6 × the median absolute amplitude, events ≥ 50 ms apart. |
| High theta | 5–12 Hz power from a multitaper spectrogram (4 s window, 2 s step) on a reference channel, smoothed, bins above the 90th percentile of the session. |

Then each is compared, event by event, with the result the viewer saved (`<recording>/dataanalyzer/[<stream>/]events/`).
Config keys: `recording`, `stream`, `target_hz`, `tol_ms`, and optional `ripple_channel`, `dentate_channel`,
`theta_channel` (empty = the method's own `auto` rule).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, windows

from . import common, config
from .common import plt

from dataanalyzer import io as dio  # noqa: E402

DEFAULTS = dict(recording="", stream="", target_hz=1250.0, tol_ms=25.0, ripple_channel="", dentate_channel="", theta_channel="")


def params(cfg):
    return common.params(cfg, DEFAULTS)


def open_recording(p):
    ts = dio.load(config.data(p.recording), stream=p.stream or None)
    print(Path(ts.source).parts[-4] if len(Path(ts.source).parts) > 3 else ts.source, "|", ts.stream, "|",
          f"{ts.duration:.0f} s", "|", ts.n_channels, "channels", "|", f"{ts.fs:g} Hz")
    return ts


def load_channel(ts, name, rate_hz=1250.0, t0=None, t1=None):
    """One channel in µV, anti-aliased and decimated to about rate_hz. Returns (t, y, fs)."""
    fs = float(ts.fs)
    step = max(1, int(fs // rate_hz))
    lo = 0 if t0 is None else int(np.searchsorted(ts.t, t0))
    hi = ts.n if t1 is None else int(np.searchsorted(ts.t, t1))
    y = ts.block(lo, hi, [name])[:, 0].astype(float)
    if step > 1:
        sos = butter(4, (rate_hz / 2.5), btype="low", fs=fs, output="sos")
        y = sosfiltfilt(sos, y)[::step]
    return ts.t[lo:hi:step], y, fs / step


def bandpass(y, fs, low, high, order=4):
    """Zero-phase Butterworth band-pass."""
    return sosfiltfilt(butter(order, [low, high], btype="band", fs=fs, output="sos"), y)


def load_all(ts, p):
    """Every electrode decimated to target_hz: (t, {name: y}, fs)."""
    X, t_all, fs_d = {}, None, None
    for name in ts.headstage_channels():
        t_all, X[name], fs_d = load_channel(ts, name, p.target_hz)
    return t_all, X, fs_d


# ------------------------------------------------------------------ 1. ripples

def nss(y, fs, low=120.0, high=200.0, order=3, smooth_ms=8.8):
    """The normalised squared signal, and the mean / SD it was normalised with."""
    sq = bandpass(y, fs, low, high, order) ** 2
    win = int(round(smooth_ms / 1000 * fs))
    if win > 1:                                     # boxcar, via a cumulative sum
        c = np.concatenate([[0.0], np.cumsum(sq)])
        half = win // 2
        idx = np.arange(sq.size)
        a = np.clip(idx - half, 0, sq.size)
        b = np.clip(idx - half + win, 0, sq.size)
        sq = (c[b] - c[a]) / np.maximum(b - a, 1)
    mean, sd = sq.mean(), sq.std()
    return (sq - mean) / sd, mean, sd


def find_ripples(t, z, high_sd=5.0, low_sd=2.0, min_ms=15.0, max_ms=100.0, merge_ms=30.0):
    """Runs over low_sd that peak over high_sd, merged if close, then the duration limits."""
    above = z > low_sd
    edges = np.diff(above.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    ends = np.flatnonzero(edges == -1) + 1
    if above[0]:
        starts = np.insert(starts, 0, 0)
    if above[-1]:
        ends = np.append(ends, above.size)
    runs = []
    for a, b in zip(starts, ends):
        if runs and t[a] - t[runs[-1][1] - 1] < merge_ms / 1000:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    kept, rejected = [], []
    for a, b in runs:
        k = a + int(np.argmax(z[a:b]))
        if z[k] < high_sd:
            continue
        e = dict(start=t[a], end=t[b - 1], peak=t[k], score=z[k], duration=t[b - 1] - t[a])
        (kept if min_ms / 1000 <= e["duration"] <= max_ms / 1000 else rejected).append(e)
    return kept, rejected


def ripples(ts, t_all, X, fs_d, p) -> dict:
    """On the contact whose ripple band carries the most power (unless ripple_channel is set)."""
    power = {n: bandpass(y, fs_d, 120, 200, 3).std() for n, y in X.items()}
    ch = p.ripple_channel or max(power, key=power.get)
    print("ripple channel:", ch, f"({power[ch]:.1f} µV in band)")
    z, _, _ = nss(X[ch], fs_d)
    kept, too_long = find_ripples(t_all, z)
    print(f"{len(kept)} ripples, {len(too_long)} rejected on duration — {len(kept) / ts.duration * 60:.1f} per minute")
    return dict(channel=ch, z=z, events=kept, rejected=too_long)


def fig_ripples(t_all, X, fs_d, rip):
    figs = []
    ev, ch, z = rip["events"], rip["channel"], rip["z"]
    if ev:
        e = max(ev, key=lambda e: e["score"])
        k = (t_all > e["peak"] - 0.15) & (t_all < e["peak"] + 0.15)
        fig, ax = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
        ax[0].plot(t_all[k], X[ch][k], lw=0.6, color="0.4"); ax[0].set_ylabel("µV, raw")
        ax[1].plot(t_all[k], bandpass(X[ch], fs_d, 120, 200, 3)[k], lw=0.8); ax[1].set_ylabel("120–200 Hz")
        ax[2].plot(t_all[k], z[k], lw=1); ax[2].axhline(5, ls="--", c="C3"); ax[2].axhline(2, ls=":", c="C3")
        ax[2].set_ylabel("NSS (SD)"); ax[2].set_xlabel("s")
        for a in ax:
            a.axvspan(e["start"], e["end"], color="C1", alpha=0.15)
        fig.suptitle(f"largest ripple: {e['peak']:.3f} s, {e['score']:.1f} SD, {e['duration'] * 1000:.0f} ms")
        fig.tight_layout()
        figs.append(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].hist([e["duration"] * 1000 for e in ev], bins=20); ax[0].set_xlabel("duration (ms)")
    ax[1].hist([e["score"] for e in ev], bins=20); ax[1].set_xlabel("peak NSS (SD)")
    fig.tight_layout()
    figs.append(fig)
    return figs


# ------------------------------------------------------------------ 2. dentate spikes

def dentate_spikes(t, y, fs, low=1.0, high=200.0, order=4, factor=6.0, refractory_ms=50.0, sign=1):
    """Positive peaks of the 1–200 Hz LFP over factor × its median absolute amplitude; the largest of a close group wins."""
    filt = bandpass(y, fs, low, high, order)
    threshold = factor * np.median(np.abs(filt))
    v = sign * filt
    above = v > threshold
    if not above.any():
        return [], threshold, filt
    edges = np.diff(above.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    ends = np.flatnonzero(edges == -1) + 1
    if above[0]:
        starts = np.insert(starts, 0, 0)
    if above[-1]:
        ends = np.append(ends, above.size)
    cand = []
    for a, b in zip(starts, ends):
        k = a + int(np.argmax(v[a:b]))
        half = v[k] / 2
        lo, hi = k, k
        while lo > 0 and v[lo - 1] > half:
            lo -= 1
        while hi < v.size - 1 and v[hi + 1] > half:
            hi += 1
        cand.append(dict(peak=t[k], start=t[lo], end=t[hi], amp_uV=v[k], score=v[k] / threshold))
    cand.sort(key=lambda e: -e["score"])
    kept = []
    for e in cand:
        if all(abs(e["peak"] - o["peak"]) >= refractory_ms / 1000 for o in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e["peak"]), threshold, filt


def dentate(ts, t_all, X, fs_d, p) -> dict:
    """On the contact with the largest positive peaks (unless dentate_channel is set)."""
    best = None
    names = [p.dentate_channel] if p.dentate_channel else list(X)
    for name in names:
        ev, thr, _ = dentate_spikes(t_all, X[name], fs_d)
        if ev and (best is None or np.mean([e["amp_uV"] for e in ev]) > best[1]):
            best = (name, float(np.mean([e["amp_uV"] for e in ev])), ev, thr)
    if best:
        ch, _, ev, thr = best
        print(f"{len(ev)} dentate spikes on {ch}, threshold {thr:.0f} µV ({len(ev) / ts.duration * 60:.1f} per minute)")
    else:
        ch, ev, thr = names[0], [], 0.0
        print("no events over threshold on any contact")
    return dict(channel=ch, events=ev, threshold=thr)


def fig_dentate(t_all, X, fs_d, ds):
    """The depth profile (mean amplitude of the events on every contact) and the largest event."""
    ev = ds["events"]
    if not ev:
        return None
    names = list(X)
    idx = np.searchsorted(t_all, [e["peak"] for e in ev])
    prof = np.array([[bandpass(X[n], fs_d, 1, 200, 4)[i] for i in idx] for n in names]).mean(axis=1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(prof, np.arange(len(names)), "o-")
    ax[0].axvline(0, c="0.7"); ax[0].invert_yaxis()
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=6)
    ax[0].set_xlabel("mean amplitude at the event (µV)"); ax[0].set_title("depth profile")
    e = max(ev, key=lambda e: e["amp_uV"])
    k = (t_all > e["peak"] - 0.1) & (t_all < e["peak"] + 0.1)
    for n in names[::4]:
        ax[1].plot(t_all[k], bandpass(X[n], fs_d, 1, 200, 4)[k], lw=0.8, label=n)
    ax[1].axvline(e["peak"], c="0.7", ls="--"); ax[1].legend(fontsize=6); ax[1].set_xlabel("s")
    ax[1].set_title(f"largest event, {e['amp_uV']:.0f} µV")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 3. high theta

def multitaper(y, fs, win_s=4.0, step_s=2.0, nw=3.0):
    """(bin centres, frequencies, power): Slepian tapers averaged, one spectrum per window."""
    n, step = int(round(win_s * fs)), int(round(step_s * fs))
    tapers = windows.dpss(n, nw, int(2 * nw - 1))
    starts = np.arange(0, y.size - n + 1, step)
    f = np.fft.rfftfreq(n, 1 / fs)
    out = np.empty((starts.size, f.size))
    for i, s in enumerate(starts):
        seg = y[s:s + n] - y[s:s + n].mean()
        out[i] = (np.abs(np.fft.rfft(tapers * seg, axis=-1)) ** 2).mean(axis=0) * (2 / fs)
    return (starts + n / 2) / fs, f, out


def high_theta(t, y, fs, low=5.0, high=12.0, win_s=4.0, step_s=2.0, smooth_s=4.0, pct=90.0):
    tc, f, spec = multitaper(y, fs, win_s, step_s)
    band = (f >= low) & (f <= high)
    pw = np.trapezoid(spec[:, band], f[band], axis=1)
    n = int(round(smooth_s / step_s))
    if n > 1:
        pw = np.convolve(pw, np.ones(n) / n, mode="same")
    threshold = np.percentile(pw, pct)
    tc = tc + float(t[0])
    epochs, half = [], step_s / 2
    for i in np.flatnonzero(pw > threshold):
        if epochs and tc[i] - epochs[-1]["end"] <= half * 2 + 1e-9:
            epochs[-1]["end"] = tc[i] + half
        else:
            epochs.append(dict(start=tc[i] - half, end=tc[i] + half))
    return epochs, tc, pw, threshold


def theta(ts, t_all, X, fs_d, p) -> dict:
    """On the contact with the most theta (median |5–12 Hz|), unless theta_channel is set."""
    power = {n: np.median(np.abs(bandpass(y, fs_d, 5, 12))) for n, y in X.items()}
    ch = p.theta_channel or max(power, key=power.get)
    epochs, tc, tp, thr = high_theta(t_all, X[ch], fs_d)
    covered = sum(e["end"] - e["start"] for e in epochs)
    print(f"reference {ch}: {len(epochs)} high-theta epochs, {covered:.0f} s ({covered / ts.duration * 100:.0f} % of the session)")
    return dict(channel=ch, events=epochs, tc=tc, power=tp, threshold=thr)


def fig_theta(th):
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(th["tc"], th["power"], lw=0.8)
    ax.axhline(th["threshold"], ls="--", c="C3", label="90th percentile")
    for e in th["events"]:
        ax.axvspan(e["start"], e["end"], color="C1", alpha=0.25)
    ax.set_xlabel("s"); ax.set_ylabel("5–12 Hz power"); ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 4. against what the viewer saved

def saved(ts, name):
    d = Path(ts.source) / "dataanalyzer"
    if ts.results_subdir:
        d = d / ts.results_subdir
    path = d / "events" / f"{name}.json"
    if not path.exists():
        print(f"no saved {name} — run it in the viewer first ({path})")
        return None
    return json.loads(path.read_text())


def agree(mine, theirs, tol_ms=25.0, label="") -> dict | None:
    a = np.array(sorted(e["peak"] for e in mine))
    b = np.array(sorted(e["peak"] for e in theirs))
    if not a.size or not b.size:
        print(f"{label}: {a.size} here, {b.size} saved — nothing to compare")
        return None
    near = lambda x, pool: np.min(np.abs(pool - x)) if pool.size else np.inf  # noqa: E731
    matched = sum(near(x, b) <= tol_ms / 1000 for x in a)
    print(f"{label}: {a.size} here, {b.size} saved, {matched} within {tol_ms:g} ms "
          f"({matched / a.size * 100:.0f} % of mine, {matched / b.size * 100:.0f} % of theirs)")
    extra = [round(float(x), 3) for x in a if near(x, b) > tol_ms / 1000][:10]
    missing = [round(float(x), 3) for x in b if near(x, a) > tol_ms / 1000][:10]
    if extra:
        print("   only here :", extra)
    if missing:
        print("   only saved:", missing)
    return dict(here=int(a.size), saved=int(b.size), matched=int(matched))


def against_app(ts, rip, ds, th, p) -> dict:
    out = {}
    r = saved(ts, "swr_nss")
    if r:
        out["ripples"] = agree(rip["events"], r["events"], p.tol_ms, f"ripples (saved on {r['channel']}, mine on {rip['channel']})")
    r = saved(ts, "dentate_spikes")
    if r:
        out["dentate"] = agree(ds["events"], r["events"], p.tol_ms, f"dentate spikes (saved on {r['channel']}, mine on {ds['channel']})")
    r = saved(ts, "theta_mt")
    if r:
        mine_s = sum(e["end"] - e["start"] for e in th["events"])
        theirs_s = sum(e["end"] - e["start"] for e in r["events"])
        print(f"high theta: {len(th['events'])} epochs / {mine_s:.0f} s here, "
              f"{len(r['events'])} / {theirs_s:.0f} s saved (on {r['channel']}, mine on {th['channel']})")
        out["theta"] = dict(here_s=mine_s, saved_s=theirs_s)
    return out


def run(cfg: dict, out: Path | None = None) -> dict:
    p = params(cfg)
    save = common.Saver(out)
    ts = open_recording(p)
    t_all, X, fs_d = load_all(ts, p)
    rip = ripples(ts, t_all, X, fs_d, p)
    for i, f in enumerate(fig_ripples(t_all, X, fs_d, rip)):
        save.fig(f, f"ripples_{i}")
    ds = dentate(ts, t_all, X, fs_d, p)
    save.fig(fig_dentate(t_all, X, fs_d, ds), "dentate")
    th = theta(ts, t_all, X, fs_d, p)
    save.fig(fig_theta(th), "theta")
    save.summary.update(ripples=dict(channel=rip["channel"], n=len(rip["events"])),
                        dentate=dict(channel=ds["channel"], n=len(ds["events"])),
                        theta=dict(channel=th["channel"], n=len(th["events"])),
                        against_app=against_app(ts, rip, ds, th, p))
    save.write()
    return save.summary
