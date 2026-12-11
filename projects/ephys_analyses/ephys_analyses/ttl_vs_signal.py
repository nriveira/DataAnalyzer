"""Does the digital-input TTL mark when the test pulse was recorded? (was notebooks/ttl_vs_signal.ipynb)

Every saline latency is measured from the digital-input TTL edge, which only means something if that edge sits where
the pulse shows up in the recorded signal. This finds every test pulse in the signal itself (a sharp rise of more than
`thr_uv` above the signal's own recent baseline, on the electrode the audio is fed to), and only then pairs each with
the nearest digital-input edge: onset (first sample above 10 % of the amplitude), half-rise (50 %) and peak.

Config keys: `thr_uv`, `base_ms`, `dead_ms`, `match_ms`, `art_ms`, `[session_types]` (name -> stream, channel,
din = [source, line], trg = [source, line]) and `[[sessions]]` (label, day, path, type).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats

from . import common, config
from .common import plt

from dataanalyzer import io as dio  # noqa: E402

DEFAULTS = dict(thr_uv=1000.0, base_ms=[2.0, 0.5], dead_ms=20.0, match_ms=5.0, art_ms=[-0.5, 3.0])


def params(cfg):
    return common.params(cfg, DEFAULTS)


def sessions(cfg):
    types = cfg.get("session_types", {})
    out = []
    for s in cfg["sessions"]:
        s = {**types.get(s.get("type", ""), {}), **s}
        s["path"] = config.data(s["path"])
        s["din"], s["trg"] = tuple(s["din"]), tuple(s["trg"])
        out.append(s)
    return out


def find_pulses(ts, ch, thr_uv, base_ms, dead_ms, chunk_s=30.0):
    """(onset, half-rise, peak, amplitude) of every sharp rise on `ch`, from the signal alone, read in overlapping chunks."""
    fs = float(ts.fs)
    b0, b1 = int(round(base_ms[0] / 1000 * fs)), int(round(base_ms[1] / 1000 * fs))
    w_after = int(round(1.5 / 1000 * fs))
    step, pad = int(chunk_s * fs), b0 + w_after + 2
    out, last = [], -10 ** 12
    for lo in range(0, ts.n, step):
        a, b = max(lo - pad, 0), min(lo + step + pad, ts.n)
        y = ts.block(a, b, [ch])[:, 0].astype(float)
        c = np.r_[0.0, np.cumsum(y)]
        i = np.arange(b0, y.size)
        d = np.full(y.size, -np.inf)
        d[i] = y[i] - (c[i - b1] - c[i - b0]) / (b0 - b1)        # signal minus its mean over [t-b0, t-b1)
        for j in np.flatnonzero((d[1:] > thr_uv) & (d[:-1] <= thr_uv)) + 1:
            g = a + j
            if not (lo <= g < lo + step) or g - last < dead_ms / 1000 * fs or j + w_after > y.size:
                continue
            last = g
            base = y[j - b0:j - b1].mean()
            r = y[j - b0:j + w_after] - base
            k = b0 + int(np.argmax(r[b0:]))
            amp = r[k]
            below = np.flatnonzero(r[:k] < 0.1 * amp)
            on = below[-1] + 1 if below.size else 0
            below = np.flatnonzero(r[:k] < 0.5 * amp)
            half = below[-1] + 1 if below.size else k
            t0 = g - b0
            out.append((ts.t[t0 + on], ts.t[t0 + half], ts.t[t0 + k], amp))
    return np.array(out).reshape(-1, 4)


def rising(ts, source, line):
    hit = [l for l in ts.ttl if l["source"] == source and l["line"] == line and (l["stream"] or ts.stream) == ts.stream]
    if not hit:
        raise ValueError(f"no {source} TTL{line} on {ts.stream}")
    return np.sort(hit[0]["on"])


def nearest(edges, t):
    """Nearest edge to each time, and the signed offset t - edge in ms."""
    k = np.clip(np.searchsorted(edges, t), 1, max(edges.size - 1, 1))
    left, right = edges[k - 1], edges[np.minimum(k, edges.size - 1)]
    e = np.where(np.abs(t - left) <= np.abs(t - right), left, right)
    return e, (t - e) * 1000.0


def measure(cfg, p) -> list[dict]:
    """Each pulse is a test pulse (onset within match_ms of a digital-input edge, one per edge: the closest), the
    stimulus artefact (starting art_ms after a trigger edge) or unexplained."""
    results = []
    for s in sessions(cfg):
        if not s["path"].is_dir():
            print(f"MISSING, left out: {s['label']} ({s['path']})")
            continue
        ts = dio.load(s["path"], stream=s["stream"])
        P = find_pulses(ts, s["channel"], p.thr_uv, p.base_ms, p.dead_ms)
        din, trg = rising(ts, *s["din"]), rising(ts, *s["trg"])
        e, off = nearest(din, P[:, 0])
        test = np.abs(off) <= p.match_ms
        for edge in np.unique(e[test]):
            idx = np.flatnonzero(test & (e == edge))
            if idx.size > 1:
                test[idx[np.argsort(np.abs(off[idx]))[1:]]] = False
        _, toff = nearest(trg, P[:, 0])
        art = ~test & (toff >= p.art_ms[0]) & (toff <= p.art_ms[1])
        other = ~test & ~art
        m = P[test]
        r = dict(s, ts=ts, fs=float(ts.fs), P=P, din=din, trg=trg, test=test, art=art, other=other, edge=e[test],
                 on=(m[:, 0] - e[test]) * 1000.0, half=(m[:, 1] - e[test]) * 1000.0, peak=(m[:, 2] - e[test]) * 1000.0,
                 amp=m[:, 3], din_missing=din.size - np.unique(e[test]).size)
        results.append(r)
        print(f"{s['label']:26s} {ts.duration:5.0f} s  pulses found {len(P):4d}: test {test.sum():4d} "
              f"(of {din.size} digital-input edges, {r['din_missing']} with no pulse), artefact {art.sum():3d}, unexplained {other.sum():2d}")
    return results


def offsets_table(results) -> dict:
    """Median and 1–99 % of each offset (ms), the onset offset in samples, and its drift over the session."""
    def pct(v):
        return f"{np.median(v):6.3f} [{np.percentile(v, 1):6.3f}, {np.percentile(v, 99):6.3f}]"

    out = {}
    print(f"{'session':26s} {'n':>4s}  {'onset ms':>24s}  {'half-rise ms':>24s}  {'peak ms':>24s}  onset samples (counts)            drift")
    for r in results:
        smp = np.round(r["on"] / 1000 * r["fs"]).astype(int)
        vals, cnt = np.unique(smp, return_counts=True)
        top = ", ".join(f"{v:+d}:{c}" for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1])[:4])
        t = r["edge"] - r["ts"].t[0]
        slope, _, rr, _, _ = stats.linregress(t, r["on"]) if len(t) > 2 else (np.nan, 0, np.nan, 0, 0)
        print(f"{r['label']:26s} {len(r['on']):4d}  {pct(r['on'])}  {pct(r['half'])}  {pct(r['peak'])}  {top:32s} "
              f"{slope * 1000 * 100:+.2f} µs/100 s (r = {rr:+.2f})")
        out[r["label"]] = dict(n=int(len(r["on"])), onset_ms=float(np.median(r["on"])), half_ms=float(np.median(r["half"])),
                               peak_ms=float(np.median(r["peak"])), drift_us_per_100s=float(slope * 1000 * 100))
    return out


def _grid(n, cols=4, h=2.8):
    rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(15, h * rows), layout="constrained", squeeze=False)
    for a in ax.flat[n:]:
        a.axis("off")
    return fig, ax


def fig_samples(results):
    """Onset offset in samples: a TTL that marks the pulse puts every trial on one or two neighbouring bars."""
    fig, ax = _grid(len(results))
    for a, r in zip(ax.flat, results):
        smp = np.round(r["on"] / 1000 * r["fs"]).astype(int)
        lo, hi = min(smp.min(), -3), max(smp.max(), 4)
        a.hist(smp, bins=np.arange(lo - 0.5, hi + 1.5), color="C0", edgecolor="white")
        a.set_yscale("log")
        a.set_title(f"{r['label']} (n={smp.size})", fontsize=10)
        a.set_xlabel("onset − digital input (samples)")
    return fig


def fig_over_session(results):
    n = len(results)
    fig, ax = plt.subplots(n, 1, figsize=(13, 1.9 * n), layout="constrained", squeeze=False)
    for a, r in zip(ax[:, 0], results):
        t = r["edge"] - r["ts"].t[0]
        a.plot(t, r["peak"], ".", ms=3, color="C2", label="peak")
        a.plot(t, r["half"], ".", ms=3, color="C1", label="half-rise")
        a.plot(t, r["on"], ".", ms=3, color="C0", label="onset")
        a.axhline(0, color="k", lw=0.8)
        a.set_ylabel("ms"); a.set_title(r["label"], fontsize=10, loc="left")
    ax[0, 0].legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
    ax[-1, 0].set_xlabel("time from the start of the recording (s)")
    return fig


def fig_at_edge(results):
    """The input electrode on each digital-input edge, sample by sample: median and 5–95 %."""
    fig, ax = _grid(len(results), h=2.9)
    for a, r in zip(ax.flat, results):
        ts, fs = r["ts"], r["fs"]
        w0, w1 = int(round(0.3e-3 * fs)), int(round(1.5e-3 * fs))
        idx = np.searchsorted(ts.t, r["din"])
        idx = idx[(idx - w0 - 60 >= 0) & (idx + w1 + 1 <= ts.n)]
        X = np.array([ts.block(int(i - w0 - 60), int(i + w1 + 1), [r["channel"]])[:, 0] for i in idx])
        X = X[:, 60:] - X[:, :60].mean(1, keepdims=True)
        tm = np.arange(-w0, w1 + 1) / fs * 1000.0
        q5, q50, q95 = np.percentile(X, [5, 50, 95], axis=0)
        a.fill_between(tm, q5, q95, color="C0", alpha=0.2, lw=0)
        a.plot(tm, q50, ".-", color="C0", ms=3, lw=1)
        a.axvline(0, color="C3", lw=1)
        a.set_title(r["label"], fontsize=10)
        a.set_xlabel("time from digital-input edge (ms)"); a.set_ylabel(f"{r['channel']} (µV)")
    return fig


def unexplained(results):
    """Pulses neither near a digital-input edge nor a trigger's artefact, and digital-input edges with no pulse."""
    for r in results:
        P = r["P"]
        if r["other"].any():
            for t, amp in zip(P[r["other"], 0], P[r["other"], 3]):
                _, d_din = nearest(r["din"], np.array([t]))
                _, d_trg = nearest(r["trg"], np.array([t]))
                print(f"{r['label']:26s} unexplained pulse at {t:9.4f} s, {amp:6.0f} µV "
                      f"(nearest digital input {d_din[0]:+9.2f} ms, nearest trigger {d_trg[0]:+9.2f} ms)")
        if r["din_missing"]:
            has = set(np.round(r["edge"], 6))
            miss = [t for t in r["din"] if round(t, 6) not in has]
            print(f"{r['label']:26s} digital-input edges with no pulse: {len(miss)} at "
                  + ", ".join(f"{t:.3f}" for t in miss[:10]) + (" …" if len(miss) > 10 else ""))


def run(cfg: dict, out: Path | None = None) -> dict:
    p = params(cfg)
    save = common.Saver(out)
    results = measure(cfg, p)
    save.summary["offsets"] = offsets_table(results)
    save.fig(fig_samples(results), "onset_samples")
    save.fig(fig_over_session(results), "over_session")
    save.fig(fig_at_edge(results), "at_edge")
    unexplained(results)
    save.write()
    return save.summary
