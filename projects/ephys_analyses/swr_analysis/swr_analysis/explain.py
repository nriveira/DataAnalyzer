"""A figure that explains the detectors: each algorithm's steps and parameters (read from the code's defaults and
the analysis configuration, so the figure cannot drift from what was run) beside its detection signal around one
example ripple."""
from __future__ import annotations

import inspect

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from . import detectors as det
from .compare import pool
from .session import Session
from .signal import bandpass, envelope, ripple_band, robust_z, smooth


def _defaults(fn) -> dict:
    return {k: v.default for k, v in inspect.signature(fn).parameters.items() if v.default is not inspect.Parameter.empty}


def algorithm_steps(s: Session) -> dict[str, dict]:
    """Per detector: a title, the steps with their parameters, and the thresholds drawn on its signal."""
    c = s.cfg["detection"]
    nss, lam, sw, con = _defaults(det.nss), _defaults(det.laminar), _defaults(det.sharp_wave_first), _defaults(det.consensus)
    con_sd = float(c.get("consensus_sd", con["sd"]))
    oc = c["online_contact"]
    layer = ", ".join(c["layer"]); rad = ", ".join(c["radiatum"])
    rd = s.online.detector_params
    steps = {
        "A": dict(title="A · NSS 120–200 Hz (Buzsáki lab / FMAToolbox FindRipples)", steps=[
            f"one contact: {oc} (the online detector's input)",
            f"band-pass {nss['low']:.0f}–{nss['high']:.0f} Hz, Butterworth order 3, zero phase",
            f"square, smooth with a {det.NSS_SMOOTH_MS} ms boxcar",
            "normalise to mean and SD over usable time → NSS",
            f"peak > {nss['high_sd']:.0f} SD; edges where it falls to {nss['low_sd']:.0f} SD",
            f"merge gaps < {nss['merge_ms']:.0f} ms; keep {nss['min_ms']:.0f}–{nss['max_ms']:.0f} ms"],
            thresholds=[(nss["high_sd"], "peak"), (nss["low_sd"], "edges")], ylabel="NSS (SD)"),
        "B": dict(title="B · NSS 150–250 Hz (the same in the online detector's band)", steps=[
            f"one contact: {oc}", "band-pass 150–250 Hz, Butterworth order 3, zero phase",
            f"square, smooth with a {det.NSS_SMOOTH_MS} ms boxcar", "normalise to mean and SD over usable time → NSS",
            f"peak > {nss['high_sd']:.0f} SD; edges at {nss['low_sd']:.0f} SD",
            f"merge gaps < {nss['merge_ms']:.0f} ms; keep {nss['min_ms']:.0f}–{nss['max_ms']:.0f} ms"],
            thresholds=[(nss["high_sd"], "peak"), (nss["low_sd"], "edges")], ylabel="NSS (SD)"),
        "C": dict(title="C · consensus trace (Kay et al. 2016)", steps=[
            f"layer contacts: {layer}", f"each band-passed {con['low']:.0f}–{con['high']:.0f} Hz (mains harmonics notched)",
            "square and sum across contacts", f"Gaussian smoothing σ {con['sigma_ms']:.0f} ms, square root",
            "z over usable time (mean, SD)", f"above {con_sd:.0f} SD for ≥ {con['min_ms']:.0f} ms"],
            thresholds=[(con_sd, "threshold")], ylabel="consensus z"),
        "D": dict(title="D · laminar (this project; ripple localised in depth)", steps=[
            "every good contact: 150–250 Hz envelope (harmonics notched), 8 ms smoothing, robust z",
            "local z = contact z − probe-wide median z (cancels what the whole probe shares)",
            f"ripple layer = centre of the neighbour-supported profile; pool contacts within {lam['pool_um']:.0f} µm",
            f"enter {lam['z_enter']} robust SD, peak > {lam['z_peak']:.0f}; {lam['min_ms']:.0f}–{lam['max_ms']:.0f} ms; merge < {lam['merge_ms']:.0f} ms",
            f"reject: probe-wide median z > {lam['global_z']:.0f} (global), > {lam['line_max']:.0%} of excess power at mains harmonics",
            f"sharp-wave score stored: 2–40 Hz, contacts {lam['sw_near_um']:.0f}–{lam['sw_far_um']:.0f} µm below minus above"],
            thresholds=[(lam["z_peak"], "peak"), (lam["z_enter"], "enter")], ylabel="local ripple z"),
        "E": dict(title="E · sharp wave first", steps=[
            f"radiatum ({rad}) mean minus layer ({layer}) mean", "band-pass 1–40 Hz",
            "robust z over rest (median, MAD), sign flipped: a sharp wave is positive",
            f"above {sw['sd']:.0f} robust SD for {sw['min_ms']:.0f}–{sw['max_ms']:.0f} ms; merge < {sw['merge_ms']:.0f} ms",
            "no ripple criterion"], thresholds=[(sw["sd"], "threshold")], ylabel="sharp-wave z"),
        "online": dict(title="online · Open Ephys Ripple Detector (settings.xml of this session)", steps=[
            f"input channel {rd.get('ripple_input', '?')} = {oc}, after a 150–250 Hz band-pass in the GUI",
            f"RMS over {float(rd.get('rms_samples', 0)):.0f} samples ({float(rd.get('rms_samples', 0)) / 30:.1f} ms at 30 kHz), smoothed {rd.get('smooth_ms', '?')} ms",
            f"threshold {rd.get('ripple_std', '?')} SD of the RMS"
            + (f" (adaptive baseline, τ {rd.get('adapt_tau', '?')} s)" if rd.get("baseline") == "1" else ""),
            f"above threshold for {rd.get('time_thresh', '?')} ms → TTL; off at {rd.get('ripple_std_off', '?')} SD",
            f"refractory {rd.get('refr_time', '?')} ms after a detection; stimulation lockout {rd.get('pulse_lockout', '?')} ms",
            "drawn: our 150–250 Hz envelope of the same contact (not the plug-in's own signal)"],
            thresholds=[], ylabel="150–250 Hz envelope (µV)"),
    }
    return steps


def detection_signals(s: Session) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Each detector's detection signal over the whole session, rebuilt with the same steps as detectors.py."""
    c = s.cfg["detection"]
    X, t, fs = s.X.astype(float), s.t, s.fs
    oc = s.lay.index(c["online_contact"])
    layer, rad = s.rows(c["layer"]), s.rows(c["radiatum"])
    ok = ~s.artefact
    sig = {"A": det.nss_signal(X[oc], fs, 120, 200, sel=ok), "B": det.nss_signal(X[oc], fs, 150, 250, sel=ok)}
    sq = np.sum(ripple_band(X[layer], fs, 150, 250) ** 2, 0)
    from scipy.ndimage import gaussian_filter1d
    cc = np.sqrt(gaussian_filter1d(sq, 0.004 * fs)); sig["C"] = (cc - cc[ok].mean()) / cc[ok].std()
    gi = s.gi
    Z = det.ripple_z(X, fs, gi, sel=ok)[gi]; zmed = np.median(Z, 0)
    zg = s.lay.z[gi]; i = int(np.flatnonzero(gi == s.laminar_info["channel"])[0])
    pool_ = np.flatnonzero(np.abs(zg - zg[i]) <= _defaults(det.laminar)["pool_um"] + 1e-9)
    sig["D"] = robust_z(np.mean(Z[pool_] - zmed, 0), ok)
    sig["E"] = -robust_z(bandpass(X[rad].mean(0) - X[layer].mean(0), fs, 1.0, 40.0), s.rest)
    sig["online"] = smooth(envelope(ripple_band(X[oc], fs, 150, 250)), int(0.008 * fs))
    return t, sig


def pick_example(s: Session, seed: int = 0) -> float:
    """An event every ripple method (A–D) and the online detector found, at rest if possible."""
    cl = [c for c in pool({m: s.offline[m] for m in "ABCDE"}, s.online.detections)
          if {"A", "B", "C", "online"} <= c["methods"]]
    if not cl:
        cl = [c for c in pool(s.offline, s.online.detections) if len(c["methods"]) >= 3]
    rest = [c for c in cl if s.rest[s.at(c["t"])]] or cl
    best = sorted(rest, key=lambda c: -len(c["methods"]))[:10]
    return float(best[np.random.default_rng(seed).integers(len(best))]["t"])


def fig_algorithms(s: Session, t0: float | None = None, half_ms: float = 150.0):
    """One row per detector: its steps and parameters (left) and its detection signal around one example ripple
    (right) with its thresholds and the event it found shaded; the online detection is the dashed line."""
    steps = algorithm_steps(s)
    t, sig = detection_signals(s)
    t0 = pick_example(s) if t0 is None else t0
    i0, i1 = np.searchsorted(t, [t0 - half_ms / 1000, t0 + half_ms / 1000])
    tm = (t[i0:i1] - t0) * 1000
    det_t = s.online.detections[np.abs(s.online.detections - t0) < half_ms / 1000]
    keys = list(steps)
    found = [k for k in "ABCDE" if any(e["start"] - 0.02 <= t0 <= e["end"] + 0.02 for e in s.offline.get(k, []))]
    found += ["online"] if det_t.size else []
    fig = plt.figure(figsize=(17, 2.55 * len(keys)), layout="constrained")
    gs = fig.add_gridspec(len(keys), 2, width_ratios=[1.55, 1])
    colors = {"A": "#0072B2", "B": "#56B4E9", "C": "#009E73", "D": "#E69F00", "E": "#CC79A7", "online": "#333333"}
    for r, k in enumerate(keys):
        st = steps[k]
        a = fig.add_subplot(gs[r, 0]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.text(0.0, 0.97, st["title"], fontsize=10, fontweight="bold", va="top", color=colors[k])
        n = len(st["steps"]); w = 1.0 / n
        for j, txt in enumerate(st["steps"]):
            x = j * w
            box = FancyBboxPatch((x + 0.006, 0.08), w - 0.03, 0.66, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#f4f6f8", ec=colors[k], lw=1.0)
            a.add_patch(box)
            a.text(x + w / 2 - 0.009, 0.41, _wrap(txt, 22), ha="center", va="center", fontsize=8.6)
            if j < n - 1:
                a.annotate("", xy=(x + w + 0.004, 0.41), xytext=(x + w - 0.026, 0.41), arrowprops=dict(arrowstyle="->", color="0.4", lw=1))
        b = fig.add_subplot(gs[r, 1])
        y = sig[k][i0:i1]
        b.plot(tm, y, color=colors[k], lw=1.1)
        for th, lab in st["thresholds"]:
            b.axhline(th, color="0.35", lw=0.8, ls=":"); b.text(tm[-1], th, f" {lab} {th:g}", fontsize=7, va="center")
        if k in s.offline:
            for e in s.offline[k]:
                if e["end"] > t[i0] and e["start"] < t[i1 - 1]:
                    b.axvspan((e["start"] - t0) * 1000, (e["end"] - t0) * 1000, color=colors[k], alpha=0.15, lw=0)
        for d in det_t:
            b.axvline((d - t0) * 1000, color="k", ls="--", lw=0.8)
        b.set_ylabel(st["ylabel"], fontsize=8); b.tick_params(labelsize=7)
        if r == len(keys) - 1:
            b.set_xlabel("ms from the example ripple")
        else:
            b.set_xticklabels([])
    fig.suptitle(f"The detectors, their parameters, and each one's detection signal around one ripple "
                 f"({s.label}, {t0 - s.t[0]:.2f} s; found by {', '.join(found)}).\n"
                 f"Shaded: the event the method kept; dashed: the online detection; dotted: thresholds. "
                 f"Parameters are read from the code defaults and config.toml.", fontsize=10)
    return fig


def _wrap(txt: str, n: int) -> str:
    out, line = [], ""
    for w in txt.split():
        if len(line) + len(w) + 1 > n and line:
            out.append(line); line = w
        else:
            line = (line + " " + w).strip()
    out.append(line)
    return "\n".join(out)
