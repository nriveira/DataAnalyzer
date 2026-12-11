"""Raw LFP around each stimulation, per channel.

Cuts every headstage channel out from PRE_MS before to POST_MS after each stimulus, unfiltered,
and draws (1) every channel's trials with their mean, (2) the mean of every channel stacked by
depth beside it as a heat map, and (3) every channel's trials as a trial × time image, so
differences between channels and between trials can be seen.

Stimulus times come from a TTL line when the recording has one (``--ttl-line``), otherwise from
the stimulus artefact itself (``dataanalyzer.stim.stim_artifacts``: a fast edge on at least half
of the electrodes at the same sample). In 20261102StimTesting the TTL files are empty in every
recording, so the artefact is the only marker; t = 0 is the artefact onset (first sample over
threshold), which is when the stimulus reached the tissue.

The stimuli are detected on Record Node TIMES_NODE (102: Channel Map + common average reference,
where the artefact stands out cleanly) and those times are used on whichever node is plotted; all
nodes of a session share the acquisition clock. Node 112 (from 14:11 on) is the raw headstage data.

Each trial is baseline-corrected by subtracting its mean over the PRE_MS before the stimulus
(``--no-baseline`` turns that off). ``--lowpass 300`` adds a zero-phase Butterworth low-pass
(order 4), after bridging the artefact with a straight line (``--blank-ms``); without it nothing
else is done to the samples.

    python projects/stim_response/stim_response.py                       # first recording of 20261102StimTesting
    python projects/stim_response/stim_response.py <session folder> --node 112
    python projects/stim_response/stim_response.py --index 3 --pre-ms 50 --post-ms 500
    python projects/stim_response/stim_response.py --index 1 --node 112 --lowpass 300

Chance level: the same number of trials is cut at random times (away from any stimulus) N_RANDOM
times; the 95 % range of those means is drawn behind each channel's mean, and control.csv says per
channel how many of them are quieter than the real mean after the artefact.

CSD: the Poly2's contacts zigzag between two columns 43 µm apart, so each column is used on its own
as a linear track of 16 sites 50 µm apart (csd_col0.png = x 0 µm, tip column; csd_col1.png = x 43 µm),
second spatial derivative of the mean with Vaknin edges (``dataanalyzer.csd.csd``), sinks negative,
µV/mm² without conductivity. The two columns are independent estimates of the same profile.

Output: projects/stim_response/output/<session>/node<N>/ (PNG figures, stim_times.csv, control.csv,
epochs.npz, csd.npz).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))      # repo root, for dataanalyzer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataanalyzer import analysis, channels, io, probe, stim
from dataanalyzer import csd as csd_mod

DATA_DIR = Path("/Volumes/Extreme/RippleDetection/U1/20261102StimTesting")
PRE_MS, POST_MS = 50.0, 500.0
ARTEFACT_MS = 2.0       # samples this close after t = 0 are left out of the y-range (the artefact itself)

# stim_artifacts defaults, as in the viewer's Detect events box
STIM_PARAMS = dict(threshold_sd=6.0, min_channels=0.5, score_min=10.0, merge_ms=20.0, max_ms=100.0,
                   refractory_ms=0.0, train_gap_ms=0.0, reference="median")

TRIAL_INK = "#9aa3ad"
MEAN_INK = "#1f5fa8"
BAND_INK = "#f2b880"
N_RANDOM = 40           # sets of random-time trials for the chance level of the mean
FILTER_PAD_MS = 500.0   # extra data either side of a trial before filtering (a 3 Hz wide notch rings ~0.1 s)
BLANK_MS = 1.0          # artefact bridged by a straight line before filtering (it is ~0.4 ms)
NOTCH_MAX_HZ = 300.0    # notch the mains frequency and its harmonics up to here
NOTCH_WIDTH_HZ = 3.0    # -3 dB width of each notch
TIMES_NODE = 102        # Record Node the stimulus times are detected on (Channel Map + CAR: no mains common mode)


def sessions(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def stim_times(ts, ttl_line: int | None) -> tuple[np.ndarray, str]:
    """Stimulus onsets in seconds on the recording's clock, and where they came from."""
    if ttl_line is not None:
        for d in ts.ttl:
            if d.get("line") == ttl_line and len(d.get("on", [])):
                return np.asarray(d["on"], float), f"TTL{ttl_line} rising edges"
        raise SystemExit(f"TTL{ttl_line} has no pulses in this recording")
    if any(len(d.get("on", [])) for d in ts.ttl):
        lines = sorted({d.get("line") for d in ts.ttl if len(d.get("on", []))})
        print(f"note: TTL lines {lines} have pulses; pass --ttl-line to align on one of them")
    events = stim.stim_artifacts(ts, "auto", **STIM_PARAMS)[0]
    return np.array([e["start"] for e in events]), "stimulus artefact onset (no TTL)"


def depth_order(ts, rec_dir: Path) -> tuple[list[str], dict[str, float] | None]:
    """Headstage channels from the top of the probe to the tip, with their height above the tip.
    On a Channel-Mapped node this is the recorded order; on an unmapped node it is not."""
    names = ts.headstage_channels()
    pr = probe.auto_probe(rec_dir, len(names))
    if pr is None:
        return names, None
    lay = pr.layout(ts.names, ts.channel_info, ts.units)
    y = {c["name"]: c["y_um"] for c in lay["contacts"]}
    if len(y) != len(names):
        return names, None
    return sorted(names, key=lambda n: -y[n]), y


def filter_trial(y, fs, n_onset, lowpass_hz, notch_hz, blank_ms):
    """Zero-phase filtering of one padded trial (samples × channels): mains notches at notch_hz and
    its harmonics up to NOTCH_MAX_HZ, then the low-pass. The artefact (from 0.2 ms before the onset
    at sample n_onset to blank_ms after) is first replaced by a straight line, so neither filter
    spreads a ~1 mV, 0.4 ms spike over the time either side of t = 0 (a notch would ring at 60 Hz)."""
    y = y.copy()
    if blank_ms > 0:
        a, b = n_onset - int(round(0.2e-3 * fs)), n_onset + int(round(blank_ms * 1e-3 * fs))
        w = np.linspace(0, 1, b - a + 1)[1:-1, None]
        y[a + 1:b] = y[a] * (1 - w) + y[b] * w
    if notch_hz:
        y = analysis.remove_line(y.T, fs, notch_hz, 0.0, NOTCH_MAX_HZ, NOTCH_WIDTH_HZ).T
    if lowpass_hz:
        y = analysis.bandpass(y.T, fs, None, lowpass_hz).T
    return y


def epochs(ts, onsets: np.ndarray, names: list[str], pre_ms: float, post_ms: float, baseline: bool,
           lowpass_hz: float = 0.0, blank_ms: float = BLANK_MS, notch_hz: float = 0.0):
    """trials × samples × channels in µV, the time axis in ms, and the onsets kept (whole window
    inside the recording). When filtering, each trial is cut FILTER_PAD_MS wider, blanked over the
    artefact, filtered and trimmed, so the filter's edges fall outside the window."""
    fs = float(ts.fs)
    n_pre, n_post = int(round(pre_ms * fs / 1e3)), int(round(post_ms * fs / 1e3))
    n_pad = int(round(FILTER_PAD_MS * fs / 1e3)) if (lowpass_hz or notch_hz) else 0
    idx = np.searchsorted(ts.t, onsets)
    keep = (idx - n_pre - n_pad >= 0) & (idx + n_post + n_pad < len(ts.t))
    trials = []
    for i in idx[keep]:
        y = np.asarray(ts.block(i - n_pre - n_pad, i + n_post + n_pad, names), float)
        if lowpass_hz or notch_hz:
            y = filter_trial(y, fs, n_pre + n_pad, lowpass_hz, notch_hz, blank_ms)[n_pad:len(y) - n_pad]
        trials.append(y)
    out = np.stack(trials)
    if baseline:
        out -= out[:, :n_pre].mean(axis=1, keepdims=True)
    t_ms = (np.arange(-n_pre, n_post)) / fs * 1e3
    return out, t_ms, onsets[keep]


def null_means(ts, onsets, names, pre_ms, post_ms, baseline, n_sets, seed=1, lowpass_hz=0.0, blank_ms=BLANK_MS,
               notch_hz=0.0):
    """Means of the same number of trials cut at random times, n_sets × samples × channels.
    Random windows that overlap a stimulus window are redrawn. This is what the mean looks
    like when nothing is locked to t = 0: ongoing activity averaged over that many trials."""
    rng = np.random.default_rng(seed)
    lo, hi = ts.t[0] + (pre_ms + FILTER_PAD_MS) / 1e3, ts.t[-1] - (post_ms + FILTER_PAD_MS) / 1e3
    span = (pre_ms + post_ms) / 1e3
    out = []
    for _ in range(n_sets):
        t = []
        while len(t) < len(onsets):
            c = rng.uniform(lo, hi)
            if np.all(np.abs(onsets - c) > span):
                t.append(c)
        Y, _, _ = epochs(ts, np.sort(t), names, pre_ms, post_ms, baseline, lowpass_hz, blank_ms, notch_hz)
        out.append(Y.mean(0).astype(np.float32))
    return np.stack(out)


def control_table(M, N, t_ms, names, y, path):
    """Per channel: RMS of the stimulus-locked mean after the artefact against the random-time
    means; `percentile` = share of random means with a smaller RMS."""
    w = t_ms > ARTEFACT_MS
    real = np.sqrt((M[w] ** 2).mean(0))
    null = np.sqrt((N[:, w] ** 2).mean(1))
    pct = (null < real).mean(0) * 100
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["channel", "height_um", "rms_mean_uV", "rms_random_median_uV", "percentile"])
        for k, n in enumerate(names):
            wr.writerow([n, y[n] if y else "", f"{real[k]:.2f}", f"{np.median(null[:, k]):.2f}", f"{pct[k]:.0f}"])
    return pct


def label(name: str, y: dict | None) -> str:
    return f"{name} · {y[name]:.0f} µm" if y else name


def fig_channels(X, t_ms, names, y, title, path, N=None, pct=None):
    """One panel per channel (depth order, top left = top of the probe): trials and their mean,
    with the 2.5–97.5 % range of random-time means when N is given."""
    n = len(names)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    after = t_ms > ARTEFACT_MS
    lim = np.percentile(np.abs(X[:, after]), 99.5) * 1.1
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 1.6 * nrow), sharex=True, sharey=True)
    for k, ax in enumerate(axes.T.ravel()):        # fill columns first so depth runs down each column
        if k >= n:
            ax.axis("off")
            continue
        ax.plot(t_ms, X[:, :, k].T, color=TRIAL_INK, lw=0.4, alpha=0.5)
        if N is not None:
            lo, hi = np.percentile(N[:, :, k], [2.5, 97.5], axis=0)
            ax.fill_between(t_ms, lo, hi, color=BAND_INK, alpha=0.6, lw=0)
        ax.plot(t_ms, X[:, :, k].mean(0), color=MEAN_INK, lw=1.2)
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.axhline(0, color="k", lw=0.3, alpha=0.4)
        tag = f"  (rms pct {pct[k]:.0f})" if pct is not None else ""
        ax.text(0.99, 0.95, label(names[k], y) + tag, transform=ax.transAxes, ha="right", va="top", fontsize=7)
        ax.set_ylim(-lim, lim)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("ms from stimulus", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("µV", fontsize=8)
    band = (f"; orange = 95 % range of the mean of {X.shape[0]} trials at random times ({N.shape[0]} sets), "
            f"rms pct = share of those quieter than the real mean after {ARTEFACT_MS:g} ms") if N is not None else ""
    fig.suptitle(title + f"\ngrey = single trials (n = {X.shape[0]}), blue = mean{band}\n"
                 f"y clipped at ±{lim:.0f} µV (the artefact in the first {ARTEFACT_MS:g} ms goes beyond)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_depth(X, t_ms, names, y, title, path):
    """Mean response of every channel: stacked traces (left) and the same as a heat map (right)."""
    M = X.mean(0)                                        # samples × channels
    after = t_ms > ARTEFACT_MS
    span = np.percentile(np.ptp(M[after], axis=0), 75)
    lim = np.percentile(np.abs(M[after]), 99.5)
    n = len(names)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, max(6, 0.28 * n)), gridspec_kw=dict(width_ratios=[1, 1.1]))
    for k in range(n):
        off = -k * span
        a1.plot(t_ms, np.clip(M[:, k], -1.5 * span, 1.5 * span) + off, color=MEAN_INK, lw=0.9)
    a1.set_yticks([-k * span for k in range(n)], [label(nm, y) for nm in names], fontsize=7)
    a1.axvline(0, color="k", lw=0.6, ls=":")
    a1.set_xlabel("ms from stimulus")
    a1.set_xlim(t_ms[0], t_ms[-1])
    a1.set_title(f"mean per channel, top of probe first (lane spacing {span:.0f} µV)", fontsize=9)
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)
    im = a2.imshow(M.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                   extent=[t_ms[0], t_ms[-1], n - 0.5, -0.5])
    a2.set_yticks(range(n), [label(nm, y) for nm in names], fontsize=7)
    a2.axvline(0, color="k", lw=0.6, ls=":")
    a2.set_xlabel("ms from stimulus")
    a2.set_title("mean per channel (µV), colour clipped at the artefact-free 99.5th percentile", fontsize=9)
    fig.colorbar(im, ax=a2, fraction=0.04, label="µV")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def probe_columns(rec_dir: Path, ts, names: list[str]) -> list[dict]:
    """The probe's columns, each a list of channel names from the top down with their heights.
    On the A1x32-Poly2 these are two linear tracks of 16 sites, 50 µm apart, 25 µm offset."""
    pr = probe.auto_probe(rec_dir, len(names))
    if pr is None:
        return []
    lay = pr.layout(ts.names, ts.channel_info, ts.units)
    cols = {}
    for c in lay["contacts"]:
        cols.setdefault((c["shank"], c["x_um"]), []).append(c)
    out = []
    for (shank, x), cs in sorted(cols.items()):
        cs = sorted(cs, key=lambda c: -c["y_um"])
        ys = np.array([c["y_um"] for c in cs])
        out.append({"x_um": x, "shank": shank, "names": [c["name"] for c in cs], "y_um": ys,
                    "spacing_um": float(np.median(-np.diff(ys)))})
    return out


def fig_csd(X, t_ms, names, y, col, title, path, bad=(), smooth=True):
    """Left: every channel's mean on a shared depth axis, the column's contacts dark. Right: the
    CSD of that column's 16 contacts (second spatial derivative, Vaknin edges). CSD is unchanged
    by anything common to all contacts, so it is the same on the referenced and the raw node."""
    M = X.mean(0)
    after = t_ms > ARTEFACT_MS
    k = [names.index(n) for n in col["names"]]
    phi = channels.interpolate_bad(M[:, k].T, col["names"], [b for b in bad if b in col["names"]])
    C = csd_mod.csd(phi, col["spacing_um"], smooth=smooth)          # sites (top first) × samples, µV/mm², sinks < 0
    lim = np.percentile(np.abs(C[:, after]), 99.5)
    ys, h = col["y_um"], col["spacing_um"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 9), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.1]))
    span = np.percentile(np.ptp(M[after], axis=0), 75)
    gain = 22.0 / span                                     # µm of lane per µV: a typical trace fills ~one lane
    in_col = set(col["names"])
    for j, n in enumerate(names):
        used = n in in_col
        a1.plot(t_ms, np.clip(M[:, j], -1.5 * span, 1.5 * span) * gain + y[n],
                color=MEAN_INK if used else "#b8c0c8", lw=1.0 if used else 0.7, zorder=2 if used else 1)
    a1.set_yticks(ys, [label(n, y) + (" (interp.)" if n in bad else "") for n in col["names"]], fontsize=7)
    a1.axvline(0, color="k", lw=0.6, ls=":")
    a1.set_xlim(t_ms[0], t_ms[-1])
    a1.set_xlabel("ms from stimulus")
    a1.set_title(f"mean per channel, all 32\ndark = the {len(ys)} contacts of this column; "
                 f"{span:.0f} µV ≈ one 25 µm lane", fontsize=9)
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)
    im = a2.imshow(C, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                   extent=[t_ms[0], t_ms[-1], ys[-1] - h / 2, ys[0] + h / 2], origin="upper")
    for e in (ys[0], ys[-1]):
        a2.axhline(e, color="k", lw=0.4, ls="--", alpha=0.5)
    a2.axvline(0, color="k", lw=0.6, ls=":")
    a2.set_xlabel("ms from stimulus")
    a2.set_ylim(ys[-1] - h, ys[0] + h)
    a2.set_title(f"CSD, column x = {col['x_um']:g} µm, {len(ys)} sites {h:g} µm apart"
                 f"{', 3-point Hamming' if smooth else ''}\ndashed = edge sites (Vaknin, less reliable)",
                 fontsize=9)
    cb = fig.colorbar(im, ax=a2, fraction=0.04)
    cb.set_label("µV/mm²   (− sink · source +)")
    a1.set_ylabel("height above tip (µm)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return C


def fig_trials(X, t_ms, names, y, title, path):
    """Every channel's trials as an image (rows = trials in recording order), one shared colour scale."""
    n = len(names)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    after = t_ms > ARTEFACT_MS
    lim = np.percentile(np.abs(X[:, after]), 99)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 1.5 * nrow), sharex=True, sharey=True)
    for k, ax in enumerate(axes.T.ravel()):
        if k >= n:
            ax.axis("off")
            continue
        im = ax.imshow(X[:, :, k], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                       extent=[t_ms[0], t_ms[-1], X.shape[0] + 0.5, 0.5])
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.text(0.99, 0.95, label(names[k], y), transform=ax.transAxes, ha="right", va="top", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("ms from stimulus", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("trial", fontsize=8)
    fig.colorbar(im, ax=axes, fraction=0.015, label="µV")
    fig.suptitle(title + f"\nsingle trials, first stimulus at the top; colour clipped at ±{lim:.0f} µV", fontsize=9)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", help="Open Ephys session folder (default: --index in the data folder)")
    ap.add_argument("--data", type=Path, default=DATA_DIR, help="folder of sessions")
    ap.add_argument("--index", type=int, default=0, help="which session of --data, 0 = first")
    ap.add_argument("--node", type=int, default=102, help="Record Node (102 = Channel Map + CAR, 112 = raw)")
    ap.add_argument("--ttl-line", type=int, default=None, help="align on this TTL line instead of the artefact")
    ap.add_argument("--pre-ms", type=float, default=PRE_MS)
    ap.add_argument("--post-ms", type=float, default=POST_MS)
    ap.add_argument("--no-baseline", action="store_true", help="keep each trial's offset")
    ap.add_argument("--times-node", type=int, default=TIMES_NODE,
                    help="detect the stimuli on this Record Node (same clock as every node of the session); "
                         "falls back to --node when the session does not have it")
    ap.add_argument("--lowpass", type=float, default=0.0, help="zero-phase low-pass cut-off in Hz, e.g. 300; 0 = raw")
    ap.add_argument("--notch", type=float, default=0.0,
                    help=f"notch this mains frequency and its harmonics up to {NOTCH_MAX_HZ:g} Hz, e.g. 60; 0 = off")
    ap.add_argument("--blank-ms", type=float, default=BLANK_MS,
                    help="before filtering, bridge the artefact from -0.2 ms to this many ms with a straight line; 0 = off")
    ap.add_argument("--n-random", type=int, default=N_RANDOM, help="random-time sets for the chance level; 0 = skip")
    ap.add_argument("--bad", default="", help="comma list of contacts to interpolate from their column neighbours in the CSD")
    ap.add_argument("--csd-no-smooth", action="store_true", help="no 3-point Hamming smoothing across sites")
    ap.add_argument("--out", type=Path, default=HERE / "output")
    a = ap.parse_args(argv)

    session = Path(a.session) if a.session else sessions(a.data)[a.index]
    node_dir = session / f"Record Node {a.node}"
    if not node_dir.is_dir():
        have = sorted(p.name for p in session.glob("Record Node *"))
        raise SystemExit(f"{session.name} has no Record Node {a.node} (has: {', '.join(have)})")
    ts = io.load(node_dir)
    print(f"{session.name} / {node_dir.name}: {len(ts.names)} channels, {ts.t[-1] - ts.t[0]:.1f} s")

    times_dir = session / f"Record Node {a.times_node}"
    if a.times_node != a.node and times_dir.is_dir():
        onsets, source = stim_times(io.load(times_dir), a.ttl_line)
        source += f", Record Node {a.times_node}"
    else:
        onsets, source = stim_times(ts, a.ttl_line)
    names, y = depth_order(ts, session)
    X, t_ms, onsets = epochs(ts, onsets, names, a.pre_ms, a.post_ms, not a.no_baseline, a.lowpass, a.blank_ms,
                             a.notch)
    print(f"{len(onsets)} stimuli from {source}; median interval {np.median(np.diff(onsets)):.3f} s")
    if a.notch:
        source += f"; notch {a.notch:g} Hz + harmonics to {NOTCH_MAX_HZ:g} Hz"
    if a.lowpass:
        source += f"; low-pass {a.lowpass:g} Hz"
    if (a.notch or a.lowpass) and a.blank_ms:
        source += f", artefact bridged to {a.blank_ms:g} ms"

    out = a.out / session.name / (f"node{a.node}" + (f"_notch{a.notch:g}" if a.notch else "")
                                  + (f"_lp{a.lowpass:g}" if a.lowpass else ""))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "stim_times.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "time_s", "time_from_start_s"])
        for i, s in enumerate(onsets):
            w.writerow([i + 1, f"{s:.6f}", f"{s - ts.t[0]:.6f}"])
    np.savez_compressed(out / "epochs.npz", epochs_uV=X.astype(np.float32), t_ms=t_ms, onsets_s=onsets,
                        channels=np.array(names), height_um=np.array([y[n] for n in names]) if y else np.array([]),
                        source=source, baseline=not a.no_baseline)

    title = f"{session.parent.name} / {session.name} / {node_dir.name} — stimuli: {source}"
    N = pct = None
    if a.n_random:
        N = null_means(ts, onsets, names, a.pre_ms, a.post_ms, not a.no_baseline, a.n_random,
                       lowpass_hz=a.lowpass, blank_ms=a.blank_ms, notch_hz=a.notch)
        pct = control_table(X.mean(0), N, t_ms, names, y, out / "control.csv")
        print(f"mean above the 95th percentile of random-time means on {int((pct >= 95).sum())}/{len(names)} channels "
              f"(chance: ~{0.05 * len(names):.1f})")
    fig_channels(X, t_ms, names, y, title, out / "channels.png", N, pct)
    fig_depth(X, t_ms, names, y, title, out / "depth_mean.png")
    fig_trials(X, t_ms, names, y, title, out / "trials.png")
    bad = [b.strip() for b in a.bad.split(",") if b.strip()]
    csds = {}
    for i, col in enumerate(probe_columns(session, ts, names) if y else []):
        csds[f"col{i}"] = fig_csd(X, t_ms, names, y, col, title, out / f"csd_col{i}.png", bad, not a.csd_no_smooth)
        csds[f"col{i}_names"] = np.array(col["names"])
        csds[f"col{i}_y_um"] = col["y_um"]
    if csds:
        np.savez_compressed(out / "csd.npz", t_ms=t_ms, bad=np.array(bad), **csds)
    print(f"saved to {out}")
    return {"out": out, "title": title, "n_stim": len(onsets),
            "trial_sd_uV": float(np.median(X[:, t_ms < 0].std(1))),
            "n_above_chance": int((pct >= 95).sum()) if pct is not None else None, "n_channels": len(names)}


if __name__ == "__main__":
    main()
