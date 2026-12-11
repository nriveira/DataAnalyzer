"""Raw LFP around each stimulation, per channel (was projects/stim_response/stim_response.py and run_all.py).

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


Chance level: the same number of trials is cut at random times (away from any stimulus) N_RANDOM
times; the 95 % range of those means is drawn behind each channel's mean, and control.csv says per
channel how many of them are quieter than the real mean after the artefact.

CSD: the Poly2's contacts zigzag between two columns 43 µm apart, so each column is used on its own
as a linear track of 16 sites 50 µm apart (csd_col0.png = x 0 µm, tip column; csd_col1.png = x 43 µm),
second spatial derivative of the mean with Vaknin edges (``dataanalyzer.csd.csd``), sinks negative,
µV/mm² without conductivity. The two columns are independent estimates of the same profile.

Config keys: `data` (folder of sessions), `sessions` (names; empty = every session in it), `nodes`, `filters`
([[filters]]: label, notch, lowpass), `pre_ms`, `post_ms`, `times_node`, `ttl_line`, `baseline`, `blank_ms`, `n_random`,
`bad`, `csd_smooth`, `ttl_merge_ms` (rising edges this close are one stimulus), `fmt` ("png" | "svg" | "pdf"), `panels`
(also every panel as its own file, in <figure>_panels/). Output: <out>/<session>/node<N>[_notch60][_lp300]/ (figures, stim_times.csv, control.csv,
epochs.npz, csd.npz), a page per session and one for all sessions.
"""
from __future__ import annotations

import csv
import html
from pathlib import Path

import matplotlib
import matplotlib.collections
import matplotlib.image
import matplotlib.transforms
import numpy as np

from . import common, config
from .common import plt

from dataanalyzer import analysis, channels, io, probe, stim  # noqa: E402
from dataanalyzer import csd as csd_mod  # noqa: E402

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


SAVE = dict(fmt="png", panels=False)    # set from the config by run(): file format, and every panel as its own file too


def _slug(text: str) -> str:
    keep = "".join(c if c.isalnum() else "_" for c in text.split("\n")[0].strip())
    return "_".join(w for w in keep.split("_") if w)[:40]


def save_panels(fig, path: Path):
    """Every panel (axes) of fig as its own file in <stem>_panels/, the others hidden while it is saved, so panels can be
    arranged freely. A colour bar is saved with the panel it belongs to. Names: <nn>_<the panel's label or title>."""
    d = path.parent / f"{path.stem}_panels"
    d.mkdir(exist_ok=True)
    for old in d.glob("*" + path.suffix):
        old.unlink()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    cbars = {}
    for ax in fig.axes:
        cb = getattr(ax, "_colorbar", None)
        if cb is not None:
            parent = getattr(cb.mappable, "axes", None)
            if parent is not None:
                cbars.setdefault(parent, []).append(ax)
    order = getattr(fig, "panel_order", None) or fig.axes          # a figure may say what order its panels go in
    panels = [ax for ax in order if ax.get_visible() and ax.axison and not hasattr(ax, "_colorbar")]
    texts = list(fig.texts) + ([fig._suptitle] if fig._suptitle else [])
    vis = {a: a.get_visible() for a in fig.axes}
    for t in texts:
        t.set_visible(False)
    # a panel of a shared-axis grid has no tick labels or axis labels of its own: give it them while it is saved
    xlab = next((a.get_xlabel() for a in panels if a.get_xlabel()), "")
    ylab = next((a.get_ylabel() for a in panels if a.get_ylabel()), "")
    for i, ax in enumerate(panels, 1):
        show = [ax] + cbars.get(ax, [])
        for a in fig.axes:
            a.set_visible(a in show)
        lab = next((t.get_text() for t in ax.texts if t.get_text().strip()), "") or ax.get_title() or ax.get_ylabel()
        old = (ax.get_xlabel(), ax.get_ylabel())
        ax.tick_params(labelbottom=True, labelleft=True)
        if not old[0]:
            ax.set_xlabel(xlab, fontsize=8)
        if not old[1]:
            ax.set_ylabel(ylab, fontsize=8)
        fig.canvas.draw()
        bb = matplotlib.transforms.Bbox.union([a.get_tightbbox(r) for a in show]).padded(4)
        fig.savefig(d / f"{i:02d}_{_slug(lab) or 'panel'}{path.suffix}", dpi=300,
                    bbox_inches=bb.transformed(fig.dpi_scale_trans.inverted()))
        ax.xaxis.label.set_text(old[0]); ax.yaxis.label.set_text(old[1])
    for a, v in vis.items():
        a.set_visible(v)
    for t in texts:
        t.set_visible(True)


def _done(fig, path, tight=False):
    """Save when given a path; close in scripts (Agg), keep the figure in a notebook. In SVG the heat maps are embedded
    300 dpi images and everything else (traces, text, axes) stays vector; text stays editable text."""
    if path is not None:
        path = Path(path).with_suffix("." + SAVE["fmt"])
        if SAVE["fmt"] in ("svg", "pdf"):
            for ax in fig.axes:
                for art in [*ax.images, *ax.collections]:
                    if isinstance(art, (matplotlib.image.AxesImage, matplotlib.collections.QuadMesh)):
                        art.set_rasterized(True)
        with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
            fig.savefig(path, dpi=300 if SAVE["fmt"] in ("svg", "pdf") else 130, bbox_inches="tight" if tight else None)
            if SAVE["panels"]:
                save_panels(fig, path)
    if matplotlib.get_backend().lower() == "agg":
        plt.close(fig)
    return fig


def sessions(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def merge_onsets(on: np.ndarray, merge_ms: float) -> np.ndarray:
    """Rising edges closer than merge_ms to the previous kept one are the same stimulus (a stimulator that writes each
    stimulus as a pair of 0.1 ms pulses)."""
    if not merge_ms or len(on) < 2:
        return on
    keep = [on[0]]
    for x in on[1:]:
        if x - keep[-1] > merge_ms / 1e3:
            keep.append(x)
    return np.array(keep)


def stim_times(ts, ttl_line: int | None, merge_ms: float = 0.0) -> tuple[np.ndarray, str]:
    """Stimulus onsets in seconds on the recording's clock, and where they came from. A TTL line the open stream
    recorded itself is preferred over one a sibling Record Node recorded."""
    if ttl_line is not None:
        for d in sorted(ts.ttl, key=lambda d: bool(d.get("node"))):
            if d.get("line") == ttl_line and len(d.get("on", [])):
                on = np.sort(np.asarray(d["on"], float))
                m = merge_onsets(on, merge_ms)
                tag = f", {len(on)} pulses within {merge_ms:g} ms merged to {len(m)}" if len(m) < len(on) else ""
                return m, f"TTL{ttl_line} rising edges ({d.get('source', '')}{tag})"
        raise ValueError(f"TTL{ttl_line} has no pulses in this recording")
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
    if path is not None:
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
    fig.panel_order = list(axes.T.ravel())          # panel files numbered from the top of the probe down
    for k, ax in enumerate(axes.T.ravel()):        # fill columns first so depth runs down each column
        if k >= n:
            ax.axis("off")
            continue
        ax.plot(t_ms, X[:, :, k].T, color=TRIAL_INK, lw=0.4, alpha=0.5, rasterized=True)   # single trials as an image in SVG/PDF (vector: 300 MB)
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
    return _done(fig, path)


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
    return _done(fig, path)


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
    _done(fig, path)
    return C


def fig_trials(X, t_ms, names, y, title, path):
    """Every channel's trials as an image (rows = trials in recording order), one shared colour scale."""
    n = len(names)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    after = t_ms > ARTEFACT_MS
    lim = np.percentile(np.abs(X[:, after]), 99)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 1.5 * nrow), sharex=True, sharey=True)
    fig.panel_order = list(axes.T.ravel())          # panel files numbered from the top of the probe down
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
    return _done(fig, path, tight=True)


# ------------------------------------------------------------------ one variant, every session (was main() and run_all.py)

DEFAULTS = dict(data="", sessions=[], nodes=[102, 112], pre_ms=50.0, post_ms=500.0, times_node=TIMES_NODE, ttl_line=-1,
                baseline=True, blank_ms=BLANK_MS, n_random=N_RANDOM, bad=[], csd_smooth=True, ttl_merge_ms=0.0,
                fmt="png", panels=False)
NODE_WHAT = {102: "Channel Map + CAR", 112: "raw", 110: "Channel Map", 121: "band-passed 150–250 Hz"}
FIGURES = [("depth_mean.png", "mean by depth"), ("csd_col0.png", "CSD, column x = 0 µm"),
           ("csd_col1.png", "CSD, column x = 43 µm"), ("channels.png", "trials per channel"), ("trials.png", "trial images")]
STYLE = ("<style>body{font:14px system-ui;margin:16px;background:#fff;color:#222}"
         "table{border-collapse:collapse}td,th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left}"
         "section{margin:28px 0}figure{display:inline-block;margin:0 8px 8px 0;vertical-align:top}"
         "img{width:560px;border:1px solid #ddd}figcaption{font-size:12px;color:#555}</style>")
NOTE_CHANCE = ("<p style='font-size:12px;color:#555'>channels above chance = the mean after 2 ms has a larger RMS "
               "than 95 % of means of as many trials at random times (expected by chance: ~1.6 of 32).</p>")


def params(cfg):
    p = common.params(cfg, DEFAULTS)
    p.filters = cfg.get("filters") or [{"label": "unfiltered"}]
    return p


def session_dirs(p) -> list[Path]:
    root = config.data(p.data)
    return [root / s for s in p.sessions] if p.sessions else sessions(root)


def variant_name(node, f) -> str:
    return f"node{node}" + (f"_notch{f['notch']:g}" if f.get("notch") else "") + (f"_lp{f['lowpass']:g}" if f.get("lowpass") else "")


def load_variant(session: Path, node: int, f: dict, p) -> dict:
    """Open one node, find the stimuli (on times_node when the session has it) and cut every trial."""
    node_dir = session / f"Record Node {node}"
    ts = io.load(node_dir)
    print(f"{session.name} / {node_dir.name}: {len(ts.names)} channels, {ts.t[-1] - ts.t[0]:.1f} s")
    ttl = p.ttl_line if p.ttl_line is not None and p.ttl_line >= 0 else None
    times_dir = session / f"Record Node {p.times_node}"
    if p.times_node != node and times_dir.is_dir():
        onsets, source = stim_times(io.load(times_dir), ttl, p.ttl_merge_ms)
        source += f", Record Node {p.times_node}"
    else:
        onsets, source = stim_times(ts, ttl, p.ttl_merge_ms)
    names, y = depth_order(ts, session)
    lowpass, notch = float(f.get("lowpass", 0.0)), float(f.get("notch", 0.0))
    X, t_ms, onsets = epochs(ts, onsets, names, p.pre_ms, p.post_ms, p.baseline, lowpass, p.blank_ms, notch)
    print(f"{len(onsets)} stimuli from {source}; median interval {np.median(np.diff(onsets)):.3f} s")
    if notch:
        source += f"; notch {notch:g} Hz + harmonics to {NOTCH_MAX_HZ:g} Hz"
    if lowpass:
        source += f"; low-pass {lowpass:g} Hz"
    if (notch or lowpass) and p.blank_ms:
        source += f", artefact bridged to {p.blank_ms:g} ms"
    title = f"{session.parent.name} / {session.name} / {node_dir.name} — stimuli: {source}"
    return dict(session=session, node=node, filter=f, ts=ts, onsets=onsets, source=source, names=names, y=y,
                X=X, t_ms=t_ms, title=title, lowpass=lowpass, notch=notch)


def chance(v, p, out: Path | None):
    """Means of as many trials at random times: the 95 % band and each channel's percentile."""
    if not p.n_random:
        return None, None
    N = null_means(v["ts"], v["onsets"], v["names"], p.pre_ms, p.post_ms, p.baseline, p.n_random,
                   lowpass_hz=v["lowpass"], blank_ms=p.blank_ms, notch_hz=v["notch"])
    pct = control_table(v["X"].mean(0), N, v["t_ms"], v["names"], v["y"], out / "control.csv" if out else None)
    print(f"mean above the 95th percentile of random-time means on {int((pct >= 95).sum())}/{len(v['names'])} channels "
          f"(chance: ~{0.05 * len(v['names']):.1f})")
    return N, pct


def run_variant(session: Path, node: int, f: dict, p, out_root: Path | None) -> dict:
    v = load_variant(session, node, f, p)
    X, t_ms, names, y, title = v["X"], v["t_ms"], v["names"], v["y"], v["title"]
    out = None
    if out_root is not None:
        out = out_root / session.name / variant_name(node, f)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "stim_times.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["trial", "time_s", "time_from_start_s"])
            for i, s in enumerate(v["onsets"]):
                w.writerow([i + 1, f"{s:.6f}", f"{s - v['ts'].t[0]:.6f}"])
        np.savez_compressed(out / "epochs.npz", epochs_uV=X.astype(np.float32), t_ms=t_ms, onsets_s=v["onsets"],
                            channels=np.array(names), height_um=np.array([y[n] for n in names]) if y else np.array([]),
                            source=v["source"], baseline=p.baseline)
    N, pct = chance(v, p, out)
    P = (lambda name: out / name) if out else (lambda name: None)
    fig_channels(X, t_ms, names, y, title, P("channels.png"), N, pct)
    fig_depth(X, t_ms, names, y, title, P("depth_mean.png"))
    fig_trials(X, t_ms, names, y, title, P("trials.png"))
    csds = {}
    for i, col in enumerate(probe_columns(session, v["ts"], names) if y else []):
        csds[f"col{i}"] = fig_csd(X, t_ms, names, y, col, title, P(f"csd_col{i}.png"), p.bad, p.csd_smooth)
        csds[f"col{i}_names"] = np.array(col["names"])
        csds[f"col{i}_y_um"] = col["y_um"]
    if csds and out:
        np.savez_compressed(out / "csd.npz", t_ms=t_ms, bad=np.array(p.bad), **csds)
    return {"out": out, "title": title, "source": v["source"], "n_stim": len(v["onsets"]), "trial_sd_uV": float(np.median(X[:, t_ms < 0].std(1))),
            "n_above_chance": int((pct >= 95).sum()) if pct is not None else None, "n_channels": len(names)}


def node_naming_check(out: Path) -> str | None:
    """Node 102 should be node 112 minus the channel average, channel for channel: match each node-102 channel to the raw
    channel it copies and report those whose names differ (a wrong depth order on one of the nodes)."""
    a, b = out / "node102" / "epochs.npz", out / "node112" / "epochs.npz"
    if not (a.exists() and b.exists()):
        return None
    A, B = np.load(a), np.load(b)
    names = list(A["channels"])
    if names != list(B["channels"]):
        return None
    xa = A["epochs_uV"].reshape(-1, len(names))
    xb = (B["epochs_uV"] - B["epochs_uV"].mean(2, keepdims=True)).reshape(-1, len(names))
    xa, xb = (xa - xa.mean(0)) / xa.std(0), (xb - xb.mean(0)) / xb.std(0)
    R = xa.T @ xb / len(xa)
    moved = [(names[i], names[j], R[i, j]) for i, j in enumerate(R.argmax(1)) if i != j]
    if not moved:
        return "<p>Node 102 is node 112 minus the channel average, channel for channel: the names agree.</p>"
    pairs = ", ".join(f"{x}={y}" for x, y, _ in moved)
    return (f"<p style='color:#a33'><b>Channel names disagree between the nodes.</b> {len(moved)} of {len(names)} node-102 "
            f"channels copy a differently named raw channel: {pairs}.</p>")


def above(r) -> str:
    return "" if r["n_above_chance"] is None else f"{r['n_above_chance']}/{r['n_channels']}"


def session_page(session: Path, rows: list, out_root: Path, p) -> Path:
    out = out_root / session.name
    page = [f"<!doctype html><meta charset=utf-8><title>{session.name} stimulus response</title>", STYLE,
            "<p><a href='../index.html'>← all sessions</a></p>",
            f"<h1>{html.escape(session.parent.name)} / {html.escape(session.name)}</h1>",
            f"<p>Stimuli: {html.escape(rows[0][2]['source'])}, used on every node. "
            f"Window −{p.pre_ms:g} to +{p.post_ms:g} ms, each trial minus its pre-stimulus mean. Click a figure for full size.</p>",
            "<table><tr><th>node</th><th>filter</th><th>stimuli</th><th>trial SD before stimulus</th><th>channels above chance</th></tr>"]
    for node, fname, r in rows:
        page.append(f"<tr><td><a href='#{r['out'].name}'>{node} ({NODE_WHAT.get(node, '')})</a></td><td>{fname}</td>"
                    f"<td>{r['n_stim']}</td><td>{r['trial_sd_uV']:.0f} µV</td><td>{above(r)}</td></tr>")
    page.append("</table>" + NOTE_CHANCE)
    check = node_naming_check(out)
    if check:
        page.append(check)
    for node, fname, r in rows:
        d = r["out"].name
        page.append(f"<section id='{d}'><h2>Record Node {node} ({NODE_WHAT.get(node, '')}) — {fname}</h2>")
        for f, cap in FIGURES:
            f = Path(f).with_suffix("." + p.fmt).name
            if (r["out"] / f).exists():
                page.append(f"<figure><a href='{d}/{f}'><img src='{d}/{f}' loading=lazy></a><figcaption>{cap}</figcaption></figure>")
        page.append("</section>")
    (out / "index.html").write_text("\n".join(page))
    return out / "index.html"


def run(cfg: dict, out: Path | None = None) -> dict:
    p = params(cfg)
    SAVE.update(fmt=str(p.fmt).lower().lstrip("."), panels=bool(p.panels))
    table = []
    for session in session_dirs(p):
        rows = []
        for node in p.nodes:
            if not (session / f"Record Node {node}").is_dir():
                continue
            for f in p.filters:
                print(f"\n=== {session.name}: node {node} ({NODE_WHAT.get(node, '')}), {f.get('label', '')} ===")
                rows.append((node, f.get("label", ""), run_variant(session, node, f, p, out)))
        if out is not None and rows:
            session_page(session, rows, out, p)
        table += [(session.name, *r) for r in rows]
    summary = {f"{name} · node {node} · {fname}": dict(n_stim=r["n_stim"], trial_sd_uV=r["trial_sd_uV"],
                                                       n_above_chance=r["n_above_chance"]) for name, node, fname, r in table}
    if out is not None:
        page = [f"<!doctype html><meta charset=utf-8><title>{cfg.get('title', 'stimulus response')}</title>", STYLE,
                f"<h1>{html.escape(cfg.get('title', 'Response to stimulation'))}</h1>",
                "<p>Click a session for its figures.</p>",
                "<table><tr><th>session</th><th>node</th><th>filter</th><th>stimuli</th><th>trial SD before stimulus</th>"
                "<th>channels above chance</th></tr>"]
        for name, node, fname, r in table:
            page.append(f"<tr><td><a href='{name}/index.html'>{name}</a></td><td>{node} ({NODE_WHAT.get(node, '')})</td><td>{fname}</td>"
                        f"<td>{r['n_stim']}</td><td>{r['trial_sd_uV']:.0f} µV</td><td>{above(r)}</td></tr>")
        page.append("</table>" + NOTE_CHANCE)
        (out / "index.html").write_text("\n".join(page))
        s = common.Saver(out)
        s.summary = summary
        s.write()
        print(f"\nall sessions: {out / 'index.html'}")
    return summary
