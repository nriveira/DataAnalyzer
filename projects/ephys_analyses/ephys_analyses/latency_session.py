"""Closed-loop latency of one session (was notebooks/latency_session.ipynb).

Each trial leaves three TTL edges on one clock: TTL3 input (the test pulse), TTL1 detection (the Ripple Detector
firing) and TTL2 stimulation (the stimulator triggered). `dataanalyzer.latency.measure` chains them per trial;
`latency.stim_response` finds the stimulus itself in the recording when it reached the electrodes.

Config keys: `session`, `stream`, `show` (electrode in the raw figures; empty = the Ripple Detector's input),
`t_range`, `max_ms`, `merge_ms`, `min_ms`, `response`, `threshold_sd`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import common, config
from .common import plt

from dataanalyzer import io as dio, latency  # noqa: E402

DEFAULTS = dict(session="", stream="", show="", t_range=[], max_ms=50.0, merge_ms=1.0, min_ms=0.05,
                response=True, threshold_sd=20.0)
COLOR = {"detection": "C0", "stimulation": "C1", "full": "C2", "response": "C3", "output": "C4"}


def params(cfg):
    return common.params(cfg, DEFAULTS)


def system_of(ts):
    return "Intan RHD USB" if "Rhythm" in ts.stream else "GLANCE" if "Broadband" in ts.stream else ts.stream


def measure(p) -> dict:
    path = config.data(p.session)
    ts = dio.load(path, stream=p.stream or None)
    info = latency.settings(ts, path)
    m = latency.measure(ts, max_ms=p.max_ms, merge_ms=p.merge_ms, min_ms=p.min_ms, t_range=tuple(p.t_range) or None)
    electrodes = ts.headstage_channels()
    show = p.show
    if not show:
        k = int(info["detector"].get("ripple_input") or 1) - 1
        show = ts.names[k] if 0 <= k < len(ts.names) else electrodes[0]
    print(f"{path.parent.name}/{path.name}: {system_of(ts)}, {ts.stream}, {ts.duration:.0f} s, {info['os']}, audio {info['audio']} "
          f"({info['buffer_ms']:.2f} ms), Ripple Detector {info['detector']}")
    print(f"TTL3 inputs {m['n']['input']}, TTL1 detections {m['n']['detection']}, TTL2 stimulations {m['n']['stimulation']} "
          f"(after merging pulses within {p.merge_ms:g} ms); full chains {m['n']['matched']}")
    print(f"detections that follow no input: {m['unmatched_det']}, stimulations that follow no matched detection: {m['unmatched_stim']}")
    print(f"shown electrode: {show}")
    return dict(path=path, ts=ts, info=info, m=m, show=show, electrodes=electrodes)


def stimulus(s, p):
    """Per trial, the median across electrodes of |first difference| in robust SDs of the pre-input baseline; the
    search starts after the input's own artefact has decayed (guard_ms). A TTL2 inside that artefact is hidden."""
    ts, m = s["ts"], s["m"]
    resp = latency.stim_response(ts, m["t_in"], t_stim=m["t_stim"], threshold_sd=p.threshold_sd) if p.response else None
    if resp is not None:
        m["response"] = (resp["peak"] - m["t_in"]) * 1000.0
        m["output"] = (resp["peak"] - m["t_stim"]) * 1000.0
        m["onset"] = (resp["onset"] - m["t_in"]) * 1000.0
        found = np.isfinite(resp["peak"])
        print(f"guard {resp['guard_ms']:.2f} ms; stimulus found in {found.sum()}/{found.size} trials, "
              f"hidden in the input's artefact {int(resp['hidden'].sum())}")
        miss = np.isfinite(m["t_stim"]) & ~found & ~resp["hidden"]
        if miss.any():
            print(f"  {miss.sum()} trials have a TTL2 after the guard but no artefact over threshold")
        if found.any():
            print(f"  TTL2 → onset {latency.fmt(m['onset'] - m['full'])}")
    s["resp"] = resp
    s["stages"] = latency.STAGES + ([x for x in latency.RESPONSE_STAGES if np.isfinite(m[x[0]]).any()] if resp is not None else [])
    return resp


def fig_raw(s):
    """The shown electrode around each event in turn; bottom row zoomed on −1…+3 ms."""
    ts, m, resp, show = s["ts"], s["m"], s["resp"], s["show"]
    align = [("t_in", "TTL3 input"), ("t_det", "TTL1 detection"), ("t_stim", "TTL2 stimulation")]
    if resp is not None and np.isfinite(resp["peak"]).any():
        m["t_peak"] = resp["peak"]
        align.append(("t_peak", "stimulus peak"))
    cuts = {key: latency.cut(ts, m[key], [show], 5.0, 25.0) for key, _ in align}
    lim = np.percentile(np.abs(np.concatenate([X.ravel() for _, X, _ in cuts.values()])), 99.9) * 1.05
    fig, ax = plt.subplots(2, len(align), figsize=(4.2 * len(align), 6.5), sharey=True, layout="constrained", squeeze=False)
    for j, (key, name) in enumerate(align):
        t, X, ok = cuts[key]
        for i, (x0, x1) in enumerate([(-5, 25), (-1, 3)]):
            a = ax[i, j]
            a.plot(t, X[:, :, 0].T, color="0.25", lw=0.5, alpha=min(0.3, 15 / max(len(X), 1)))
            a.axvline(0, color="k", lw=1)
            a.set_xlim(x0, x1); a.set_ylim(-lim, lim)
            a.set_xlabel(f"time from {name} (ms)")
        ax[0, j].set_title(f"aligned on {name}, {len(X)} trials", fontsize=10)
    for i in range(2):
        ax[i, 0].set_ylabel(f"{show} ({ts.unit(show)})")
    fig.suptitle(f"{s['path'].name} · {system_of(ts)}", fontsize=11)
    return fig


def fig_trials(s, p):
    """Each row a trial sorted by TTL latency, coloured by the artefact score; markers at TTL1, TTL2, stimulus peak."""
    m, resp = s["m"], s["resp"]
    order = np.argsort(np.where(np.isfinite(m["full"]), m["full"], np.inf))
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    if resp is not None:
        Z = resp["score"][order]
        im = ax.imshow(np.log10(np.clip(Z, 1, None)), aspect="auto", cmap="viridis", interpolation="nearest",
                       extent=[resp["t_ms"][0], resp["t_ms"][-1], len(order), 0])
        fig.colorbar(im, ax=ax, label="log10 artefact score (robust SD)")
        ax.axvline(resp["guard_ms"], color="w", ls=":", lw=1)
    y = np.arange(len(order)) + 0.5
    ax.plot(m["detection"][order], y, "|", color="C0", ms=4, label="TTL1 detection")
    ax.plot(m["full"][order], y, "|", color="C1", ms=4, label="TTL2 stimulation")
    if "response" in m:
        ax.plot(m["response"][order], y, ".", color="w", ms=2.5, label="stimulus peak")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlim(-2, min(p.max_ms, np.nanmax(m["full"]) * 1.3 + 3))
    ax.set_xlabel("time from TTL3 input (ms)"); ax.set_ylabel("trial (sorted by TTL3 → TTL2)")
    ax.legend(loc="lower right", fontsize=8, facecolor="0.9")
    return fig


def fig_histograms(s):
    ts, m, stages = s["ts"], s["m"], s["stages"]

    def bins_for(v, fs=ts.fs):
        lo, hi = np.nanmin(v), np.nanmax(v)
        bw = 1000.0 / fs if hi - lo < 0.5 else 0.05 if hi - lo < 1.5 else 0.1 if hi - lo < 6 else 0.5
        return np.arange(lo - 1.5 * bw, hi + 2 * bw, bw)

    fig, ax = plt.subplots(1, len(stages), figsize=(3.8 * len(stages), 3.4), layout="constrained", squeeze=False)
    for a, (key, name) in zip(ax[0], stages):
        v = m[key][np.isfinite(m[key])]
        st = latency.summary(v)
        a.hist(v, bins=bins_for(v), color=COLOR[key], edgecolor="white", lw=0.4)
        a.axvline(st["median"], color="k", ls="--", lw=1)
        a.set_title(f"{name}\n{st['mean']:.2f} ± {st['sd']:.2f} ms, median {st['median']:.2f}\n"
                    f"5–95 % {st['p5']:.2f}–{st['p95']:.2f}, n {st['n']}", fontsize=9)
        a.set_xlabel("latency (ms)")
        a.yaxis.get_major_locator().set_params(integer=True)
    ax[0, 0].set_ylabel("trials")
    return fig


def fig_over_session(s):
    ts, m, stages = s["ts"], s["m"], s["stages"]
    fig, ax = plt.subplots(len(stages), 1, figsize=(12, 1.9 * len(stages)), sharex=True, layout="constrained", squeeze=False)
    for a, (key, name) in zip(ax[:, 0], stages):
        ok = np.isfinite(m[key])
        a.plot(m["t_in"][ok] - ts.t[0], m[key][ok], ".", color=COLOR[key], ms=3)
        a.axhline(np.median(m[key][ok]), color="k", ls="--", lw=0.8)
        a.set_ylabel("ms"); a.set_title(name, fontsize=9, loc="left")
    ax[-1, 0].set_xlabel("time from the start of the recording (s)")
    return fig


def fig_against_ttl(s):
    """Measured full latency (TTL3 → stimulus peak) against TTL3 → TTL2, and the artefact around TTL2."""
    ts, m, electrodes = s["ts"], s["m"], s["electrodes"]
    if not ("response" in m and np.isfinite(m["response"]).any()):
        print("no stimulus found in the recording: nothing to compare")
        return None
    ok = np.isfinite(m["response"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax[0].plot(m["full"][ok], m["response"][ok], ".", color="C3", ms=4)
    lo, hi = np.nanmin(m["full"][ok]), np.nanmax(m["response"][ok])
    ax[0].plot([lo, hi], [lo, hi], "k:", lw=0.8)
    ax[0].set_xlabel("TTL3 → TTL2 (ms)"); ax[0].set_ylabel("TTL3 → stimulus peak (ms)")
    ax[0].set_title(f"r = {np.corrcoef(m['full'][ok], m['response'][ok])[0, 1]:.4f}", fontsize=10)
    t, X, _ = latency.cut(ts, m["t_stim"], electrodes, 0.5, 1.0, base_ms=0.3)
    med = np.median(X, axis=2)
    ax[1].plot(t, med.T, color="0.3", lw=0.5, alpha=min(0.3, 15 / len(med)))
    ax[1].axvline(0, color="C1", lw=1, label="TTL2")
    ax[1].axvline(np.nanmedian(m["output"]), color="C3", ls="--", lw=1, label="median stimulus peak")
    ax[1].set_xlabel("time from TTL2 (ms)"); ax[1].set_ylabel(f"median across electrodes ({ts.unit(electrodes[0])})")
    ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("the stimulus artefact, every trial", fontsize=10)
    return fig


def summary(s) -> dict:
    out = {}
    for key, name in s["stages"]:
        print(f"{name:42s} {latency.fmt(s['m'][key])}")
        out[name] = {k: float(v) for k, v in latency.summary(s["m"][key][np.isfinite(s["m"][key])]).items()}
    return out


def run(cfg: dict, out: Path | None = None) -> dict:
    p = params(cfg)
    save = common.Saver(out)
    s = measure(p)
    stimulus(s, p)
    save.fig(fig_raw(s), "raw_aligned")
    save.fig(fig_trials(s, p), "trials")
    save.fig(fig_histograms(s), "histograms")
    save.fig(fig_over_session(s), "over_session")
    save.fig(fig_against_ttl(s), "against_ttl")
    save.summary["stages"] = summary(s)
    save.write()
    return save.summary
