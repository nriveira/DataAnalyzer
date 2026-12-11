"""Offline sharp-wave ripple detectors on the decimated whole-session signal.

Every detector returns a list of events ``{"start", "peak", "end"}`` in seconds (plus its own score
fields) and works on ``X`` (contacts × samples, shallow → deep, µV) at ``fs`` with time axis ``t``.

- ``nss``: the standard method (Buzsáki lab; FMAToolbox ``FindRipples``): one contact band-passed,
  squared, 8.8 ms boxcar, normalised to its mean and SD; peak > 5 SD, edges at 2 SD, 15–100 ms.
- ``consensus``: Kay et al. 2016: the band-passed signals of several contacts squared and summed,
  Gaussian σ 4 ms, square root, z over the session; above a threshold for ≥ 15 ms.
- ``laminar``: DataAnalyzer's ``swr_laminar``: per-contact ripple envelope as a robust z, minus the
  probe-wide median (removes what the whole probe shares), pooled around the ripple layer;
  probe-wide events and mains bursts rejected.
- ``sharp_wave_first``: the 1–40 Hz difference *s. radiatum* minus *s. pyramidale*; a sharp wave
  is the radiatum going negative by more than 3 robust SD for ≥ 20 ms.

``locality`` measures, for any set of events, whether the ripple-band rise is confined in depth.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .signal import bandpass, envelope, ripple_band, robust_z, smooth

NSS_SMOOTH_MS = 8.8


def artefact_mask(X: np.ndarray, rows, fs: float, factor: float = 10.0, pad_s: float = 0.5) -> np.ndarray:
    """True where the recording is unusable: samples where the median over ``rows`` of each contact's
    deviation from its median, in robust SDs (MAD × 1.4826), exceeds ``factor``, padded by ``pad_s``.
    A transient shared by most contacts (movement, connector) passes it; ripples, sharp waves and theta
    stay far below (session maxima 5–6 in the 2026-11-04 recordings). Short stimulus artefacts are
    filled before this and do not count."""
    Y = X[rows].astype(float)
    med = np.median(Y, 1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(Y - med), 1, keepdims=True)
    mad[mad == 0] = 1.0
    bad = np.median(np.abs(Y - med) / mad, 0) > factor
    if bad.any():
        bad = np.convolve(bad.astype(float), np.ones(2 * int(pad_s * fs) + 1), "same") > 0
    return bad


def contact_mask(x: np.ndarray, fs: float, factor: float = 20.0, pad_s: float = 0.5) -> np.ndarray:
    """True where one contact is unusable on its own: |x − median| over factor robust SDs, padded by pad_s.
    A single-contact detector normalised over the session (NSS squares the signal before normalising)
    is wrecked by one such transient; sharp waves stay under ~10 robust SDs."""
    x = np.asarray(x, float)
    m = np.median(x); d = 1.4826 * np.median(np.abs(x - m)) or 1.0
    bad = np.abs(x - m) / d > factor
    if bad.any():
        bad = np.convolve(bad.astype(float), np.ones(2 * int(pad_s * fs) + 1), "same") > 0
    return bad


def epochs(z: np.ndarray, t: np.ndarray, enter: float, peak: float, min_ms: float, max_ms: float = 0.0,
           merge_ms: float = 0.0, merge_first: bool = True) -> tuple[list[dict], list[dict]]:
    """(kept, rejected): runs of z > enter, merged across gaps < merge_ms, whose maximum passes ``peak``;
    those outside min/max duration are rejected with reason ``duration``."""
    above = z > enter
    if not above.any():
        return [], []
    d = np.diff(np.r_[0, above.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs: list[list[int]] = []
    for a, b in zip(starts, ends):
        if runs and merge_ms and t[a] - t[runs[-1][1] - 1] < merge_ms / 1000:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    kept, rej = [], []
    for a, b in runs:
        k = a + int(np.argmax(z[a:b]))
        if z[k] < peak:
            continue
        dur = (t[b - 1] - t[a]) * 1000
        e = dict(start=float(t[a]), end=float(t[b - 1]), peak=float(t[k]), score=float(z[k]), duration_ms=float(dur))
        if dur < min_ms or (max_ms and dur > max_ms):
            rej.append({**e, "reason": "duration"})
        else:
            kept.append(e)
    return kept, rej


def nss_signal(x: np.ndarray, fs: float, low: float = 120.0, high: float = 200.0, order: int = 3,
               smooth_ms: float = NSS_SMOOTH_MS, sel: np.ndarray | None = None) -> np.ndarray:
    """Normalised squared signal; mean and SD over ``sel`` (default: every sample, as published)."""
    sq = bandpass(np.asarray(x, float), fs, low, high, order=order) ** 2
    sq = smooth(sq, int(round(smooth_ms / 1000 * fs)))
    ref = sq if sel is None else sq[sel]
    return (sq - ref.mean()) / (ref.std() or 1.0)


def nss(x: np.ndarray, t: np.ndarray, fs: float, low: float = 120.0, high: float = 200.0, high_sd: float = 5.0,
        low_sd: float = 2.0, min_ms: float = 15.0, max_ms: float = 100.0, merge_ms: float = 30.0, sel: np.ndarray | None = None):
    return epochs(nss_signal(x, fs, low, high, sel=sel), t, low_sd, high_sd, min_ms, max_ms, merge_ms)


def consensus(X: np.ndarray, t: np.ndarray, fs: float, rows: list[int], low: float = 150.0, high: float = 250.0,
              sd: float = 3.0, min_ms: float = 15.0, sigma_ms: float = 4.0, sel: np.ndarray | None = None):
    sq = np.sum(ripple_band(X[rows], fs, low, high) ** 2, 0)
    c = np.sqrt(gaussian_filter1d(sq, sigma_ms / 1000 * fs))
    ref = c if sel is None else c[sel]
    cz = (c - ref.mean()) / ref.std()
    return epochs(cz, t, sd, sd, min_ms)


def ripple_z(X: np.ndarray, fs: float, rows, low: float = 150.0, high: float = 250.0, smooth_ms: float = 8.0,
             sel: np.ndarray | None = None) -> np.ndarray:
    """Robust-z ripple envelope (median / MAD over ``sel``, default all samples) for each row; other rows 0."""
    Z = np.zeros(X.shape, np.float32)
    for j in rows:
        e = smooth(envelope(ripple_band(X[j], fs, low, high)), int(round(smooth_ms / 1000 * fs)))
        Z[j] = robust_z(e, sel)
    return Z


def line_fraction(x: np.ndarray, k: int, fs: float, low: float, high: float, line_hz: float = 60.0,
                  half_s: float = 0.2, half_hz: float = 6.0) -> float:
    """Share of an event's *excess* ripple-band power (±half_s around sample k against the two flanking
    windows) within half_hz of a mains harmonic: near 1 for a burst of hum, low for a ripple."""
    def spec(y):
        y = np.asarray(y, float)
        if y.size < 8:
            return np.fft.rfftfreq(1 << 14, 1 / fs), np.zeros((1 << 14) // 2 + 1)
        y = (y - y.mean()) * np.hanning(y.size)
        return np.fft.rfftfreq(1 << 14, 1 / fs), np.abs(np.fft.rfft(y, n=1 << 14)) ** 2 / y.size
    h = int(round(half_s * fs))
    f, ev = spec(x[max(k - h, 0):k + h + 1])
    flanks = [x[max(k - 3 * h, 0):max(k - h, 0)], x[k + h + 1:k + 3 * h + 1]]
    base = [spec(s)[1] for s in flanks if s.size >= h]
    excess = np.clip(ev - (np.mean(base, 0) if base else 0.0), 0, None)
    band = (f >= low) & (f <= high)
    n = np.round(f / line_hz)
    near = band & (n >= 1) & (np.abs(f - n * line_hz) <= half_hz)
    tot = excess[band].sum()
    return float(excess[near].sum() / tot) if tot > 0 else 0.0


def laminar(X: np.ndarray, t: np.ndarray, fs: float, z_um: np.ndarray, good: np.ndarray, low: float = 150.0,
            high: float = 250.0, channel: int | None = None, pool_um: float = 50.0, z_enter: float = 2.5,
            z_peak: float = 5.0, min_ms: float = 20.0, max_ms: float = 400.0, merge_ms: float = 15.0,
            global_z: float = 4.0, line_max: float = 0.5, sw_near_um: float = 75.0, sw_far_um: float = 300.0,
            sw_win_ms: float = 40.0, sel: np.ndarray | None = None):
    """(kept, rejected, info). Ripple layer = centre of the neighbour-supported depth profile of the local
    envelope's upper tail (or ``channel``); candidates on the local z pooled within ``pool_um`` of it."""
    gi = np.flatnonzero(good)
    zg = z_um[gi]
    Z = ripple_z(X, fs, gi, low, high, sel=sel)[gi]
    zmed = np.median(Z, 0)
    k = max(10, int(Z.shape[1] * 0.005))
    local_all = Z - zmed
    profile = np.array([np.mean(np.partition(local_all[j], -k)[-k:]) for j in range(len(gi))])
    supported = np.array([np.median(profile[np.abs(zg - d) <= 50.0 + 1e-9]) for d in zg])
    med = np.median(supported); mad = 1.4826 * np.median(np.abs(supported - med)) or 1e-9
    confidence = float((supported.max() - med) / mad)
    if channel is not None and channel in gi:
        i = int(np.flatnonzero(gi == channel)[0])
    else:
        kk = int(np.argmax(supported))
        w = np.clip(supported - med, 0, None) * (np.abs(zg - zg[kk]) <= 100.0 + 1e-9)
        i = kk if w.sum() <= 0 else int(np.argmin(np.abs(zg - (w * zg).sum() / w.sum())))
    pool = np.flatnonzero(np.abs(zg - zg[i]) <= pool_um + 1e-9)
    local = robust_z(np.mean(Z[pool] - zmed, 0), sel)
    deep = gi[(zg <= zg[i] - sw_near_um) & (zg >= zg[i] - sw_far_um)]
    shallow = gi[(zg >= zg[i] + sw_near_um) & (zg <= zg[i] + sw_far_um)]
    swz = None
    if deep.size and shallow.size:
        swz = robust_z(-bandpass(X[deep].mean(0) - X[shallow].mean(0), fs, 2.0, 40.0), sel)
    kept, rej = epochs(local, t, z_enter, z_peak, min_ms, max_ms, merge_ms)
    w = int(round(sw_win_ms / 1000 * fs))
    out = []
    for e in kept:
        a, b = np.searchsorted(t, [e["start"], e["end"]])
        kp = int(np.searchsorted(t, e["peak"]))
        e["global_score"] = float(zmed[a:b + 1].max())
        e["sw_score"] = float(swz[max(kp - w, 0):kp + w + 1].max()) if swz is not None else float("nan")
        e["line_frac"] = line_fraction(X[gi[i]], kp, fs, low, high)
        if e["global_score"] > global_z:
            rej.append({**e, "reason": "global"})
        elif e["line_frac"] > line_max:
            rej.append({**e, "reason": "line_noise"})
        else:
            out.append(e)
    info = dict(channel=int(gi[i]), confidence=confidence, profile=profile, supported=supported, rows=gi,
                sw_deep=deep, sw_shallow=shallow)
    return out, rej, info


def sharp_wave_first(X: np.ndarray, t: np.ndarray, fs: float, radiatum: list[int], layer: list[int],
                     sel: np.ndarray | None = None, sd: float = 3.0, min_ms: float = 20.0, max_ms: float = 200.0,
                     merge_ms: float = 30.0):
    """Radiatum minus layer, 1–40 Hz, as a robust z over ``sel`` (rest), sign flipped so a sharp wave is positive."""
    sw = bandpass(X[radiatum].mean(0) - X[layer].mean(0), fs, 1.0, 40.0)
    return epochs(-robust_z(sw, sel), t, sd, sd, min_ms, max_ms, merge_ms)


def locality(Zr: np.ndarray, rows: np.ndarray, z_um: np.ndarray, peaks_i: np.ndarray, fs: float,
             far_um: float = 200.0, win_ms: float = 10.0, local_min: float = 5.0, far_max: float = 2.0) -> dict:
    """For each event peak (sample index): the contact and instant with the highest ripple z within ±win_ms,
    how far it stands above the probe-wide median at that instant, and the median z of the contacts more
    than far_um from it at the same instant. An event is *local* when it stands ≥ local_min above the
    median and the far contacts are under far_max."""
    w = int(round(win_ms / 1000 * fs))
    zmed = np.median(Zr[rows], 0)
    out = dict(contact=[], z=[], z_local=[], z_far=[], local=[], global_=[])
    for i in np.asarray(peaks_i, int):
        a = max(i - w, 0)
        seg = Zr[rows, a:i + w + 1]
        j, k = np.unravel_index(int(np.argmax(seg)), seg.shape)
        k += a
        far = np.abs(z_um[rows] - z_um[rows[j]]) > far_um
        # far contacts read at the same instant: a maximum over the window would reach z ≈ 2 on noise alone
        zf = float(np.median(Zr[rows[far], k])) if far.any() else np.nan
        zl = float(Zr[rows[j], k] - zmed[k])
        zw = Zr[rows, k]
        out["contact"].append(int(rows[j])); out["z"].append(float(zw[j])); out["z_local"].append(zl); out["z_far"].append(zf)
        out["local"].append(bool(zl >= local_min and zf < far_max)); out["global_"].append(bool(zmed[i] > 3.0))
    return {k: np.array(v) for k, v in out.items()}
