"""Closed-loop latency, head-to-head comparisons of single recordings (was notebooks/latency_head_to_head_1031.ipynb).

One recording per condition, each chained as in latency_session from three pulses: the input TTL pulse, the
OpenEphys detection pulse and the stimulation trigger pulse (read back on the line the condition names). The pairs are
compared with the median difference and its bootstrap 95 % interval, P(b > a) (the Mann–Whitney effect size) and
Levene on the spread; then stability over each recording, missed inputs and stray detections, and raw traces.

Config keys: `base`, `lockout_s`, `[conditions]` (name -> [input, detection, trigger] TTL lines; the recording is the
first `2026-*` folder inside `base/<name>`), `[colors]` (name -> colour), `pairs` ([[a, b], ...]; differences b − a).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats

from . import common, config
from .common import plt

from dataanalyzer import io as dio, latency  # noqa: E402

INPUT, DETECTION, TRIGGER = "input TTL pulse", "OpenEphys detection pulse", "stimulation trigger pulse"
STAGES = [("detection", f"{INPUT} → {DETECTION}"), ("stimulation", f"{DETECTION} → {TRIGGER}"),
          ("full", f"{INPUT} → {TRIGGER} (full)")]


def load(cfg) -> dict:
    base = config.data(cfg["base"])
    R = {}
    for name, lines in cfg["conditions"].items():
        path = next(q for q in sorted((base / name).glob("2026-*")) if q.is_dir())
        ts = dio.load(path)
        info = latency.settings(ts, path)
        m = latency.measure(ts, lines=tuple(lines))
        det = np.unique(latency.rising(latency.find_line(ts, 1, detector=True)))
        stray = det[~np.isin(det, m["t_det"])]
        missed = m["t_in"][~np.isfinite(m["t_det"])]
        gaps = np.diff(ts.t) > 1.5 / ts.fs
        R[name] = dict(m, ts=ts, info=info, stray=stray, missed=missed, gaps=gaps, color=cfg["colors"][name],
                       channel=ts.headstage_channels()[int(info["detector"]["ripple_input"]) - 1])
    return R


def table_conditions(R) -> str:
    rows = ["| condition | OS | audio | ripple input | inputs | chained | missed | stray | dropped-sample gaps |",
            "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for name, r in R.items():
        rows.append(f"| {name} | {r['info']['os']} | {r['info']['audio']} | {r['channel']} | {r['n']['input']} | {r['n']['matched']} "
                    f"| {r['missed'].size} | {r['stray'].size} | {int(r['gaps'].sum())} |")
    return "\n".join(rows)


def table_latency(R) -> str:
    rows = ["| condition | stage | n | median | mean ± SD | 5–95 % | range |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, r in R.items():
        for k, _ in STAGES:
            s = latency.summary(r[k])
            rows.append(f"| {name} | {k} | {s['n']} | {s['median']:.2f} | {s['mean']:.2f} ± {s['sd']:.2f} "
                        f"| {s['p5']:.2f}–{s['p95']:.2f} | {s['min']:.2f}–{s['max']:.2f} |")
    return "\n".join(rows)


def finite(R, name, k):
    v = R[name][k]
    return v[np.isfinite(v)]


def head_to_head(R, pairs) -> tuple[dict, str]:
    """Median difference b − a with a bootstrap 95 % interval, P(b > a), Mann–Whitney and Levene for every pair."""
    rng = np.random.default_rng(0)

    def boot_median_diff(x, y, n=5000):
        d = np.median(rng.choice(y, (n, y.size)), axis=1) - np.median(rng.choice(x, (n, x.size)), axis=1)
        return np.percentile(d, [2.5, 97.5])

    H2H = {}
    rows = ["| a | b | stage | median a | median b | b − a [95 % CI] | SD a | SD b | P(b > a) | Mann–Whitney p | Levene p |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a, b in pairs:
        for k, _ in STAGES:
            x, y = finite(R, a, k), finite(R, b, k)
            u = stats.mannwhitneyu(y, x)
            lo, hi = np.round(boot_median_diff(x, y), 2) + 0.0     # + 0.0 turns -0.00 into 0.00
            d = round(np.median(y) - np.median(x), 2) + 0.0
            H2H[a, b, k] = f"{d:+.2f} ms [{lo:+.2f}, {hi:+.2f}]"
            rows.append(f"| {a} | {b} | {k} | {np.median(x):.2f} | {np.median(y):.2f} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {x.std():.2f} | {y.std():.2f} "
                        f"| {u.statistic / (x.size * y.size):.2f} | {u.pvalue:.2g} | {stats.levene(x, y).pvalue:.2g} |")
    return H2H, "\n".join(rows)


def fig_pairs(R, pairs, H2H):
    """One row per comparison, one column per stage; bins never finer than a sample; medians dashed."""
    fig, ax = plt.subplots(len(pairs), 3, figsize=(13, 2.5 * len(pairs)), constrained_layout=True, squeeze=False)
    for i, (a, b) in enumerate(pairs):
        for j, (k, label) in enumerate(STAGES):
            x, y = finite(R, a, k), finite(R, b, k)
            hi = np.percentile(np.r_[x, y], 99.5) * 1.05 + 0.02
            step = max(1000 / 30000, hi / 60)
            edges = np.arange(-step / 2, hi + step, step)
            w = ax[i, j]
            for n, v in ((a, x), (b, y)):
                w.hist(np.minimum(v, hi), bins=edges, color=R[n]["color"], alpha=0.6, label=n)
                w.axvline(np.median(v), color=R[n]["color"], ls="--", lw=1.2)
            w.set_xlim(left=0)
            w.set_ylim(top=w.get_ylim()[1] * 1.3)
            w.text(0.98, 0.97, f"second − first:\n{H2H[a, b, k]}", transform=w.transAxes, ha="right", va="top", fontsize=8.5,
                   zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5))
            if i == 0:
                w.set_title(label.replace(" → ", " →\n"), fontsize=10)
            if i == len(pairs) - 1:
                w.set_xlabel("latency (ms)")
            if j == 0:
                w.set_ylabel("trials")
            if j == 2:
                w.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig


def fig_cdfs(R, pairs, H2H):
    fig, ax = plt.subplots(1, len(pairs), figsize=(3.3 * len(pairs), 3), constrained_layout=True, squeeze=False)
    for w, (a, b) in zip(ax[0], pairs):
        for n in (a, b):
            x = np.sort(finite(R, n, "full"))
            w.step(x, np.arange(1, x.size + 1) / x.size, where="post", color=R[n]["color"], lw=1.6,
                   label=f"{n}\nmedian {np.median(x):.2f}, 95 % {np.percentile(x, 95):.2f} ms")
        w.axhline(0.95, color="0.6", ls=":", lw=1)
        w.set_title(f"second − first: {H2H[a, b, 'full']}", fontsize=9)
        w.set_xlim(left=0); w.set_ylim(0, 1.02)
        w.set_xlabel(f"{INPUT} → {TRIGGER} (ms)", fontsize=9)
        w.legend(frameon=False, fontsize=7, loc="lower right")
    ax[0, 0].set_ylabel("share of trials")
    return fig


def _grid(R):
    n = len(R)
    ncol = (n + 1) // 2
    fig, ax = plt.subplots(2, ncol, figsize=(13, 4.5), constrained_layout=True, sharex=True, squeeze=False)
    order = [ax[i % 2, i // 2] for i in range(n)]      # down the columns, as the notebook placed them
    return fig, ax, order


def fig_stability(R):
    """Full latency against time; first-half and second-half medians printed."""
    fig, ax, order = _grid(R)
    for w, (name, r) in zip(order, R.items()):
        ok = np.isfinite(r["full"])
        w.plot(r["t_in"][ok] - r["ts"].t[0], r["full"][ok], ".", ms=3, color=r["color"])
        w.set_title(name, fontsize=9); w.set_ylim(bottom=0)
        half = r["t_in"][ok] < np.median(r["t_in"][ok])
        print(f"{name:26s} median first half {np.median(r['full'][ok][half]):6.2f}, second half {np.median(r['full'][ok][~half]):6.2f} ms")
    for w in ax[1]:
        w.set_xlabel("time (s)")
    for w in ax[:, 0]:
        w.set_ylabel("full latency (ms)")
    return fig


def missed_and_stray(R, lockout_s):
    """Every missed input with the time since the last detection; strays' size against a real test pulse (p-p, ±2 ms)."""
    def ptp(ts, times, ch):
        t, X, ok = latency.cut(ts, np.asarray(times, float), [ch], pre_ms=2, post_ms=2, base_ms=None)
        return np.ptp(X[:, :, 0], axis=1) if len(X) else np.array([])

    for name, r in R.items():
        if not (r["missed"].size or r["stray"].size):
            print(f"{name:26s} none")
            continue
        all_det = np.sort(np.r_[r["t_det"][np.isfinite(r["t_det"])], r["stray"]])
        k = np.searchsorted(all_det, r["missed"]) - 1
        since = r["missed"] - np.where(k >= 0, all_det[np.maximum(k, 0)], -np.inf)
        real, st = ptp(r["ts"], r["t_in"][np.isfinite(r["t_det"])], r["channel"]), ptp(r["ts"], r["stray"], r["channel"])
        print(f"{name:26s} missed {r['missed'].size}: {(since < lockout_s).sum()} inside the lockout, s since last detection {np.round(since, 2)}")
        print(f"{'':26s} stray {r['stray'].size} at {np.round(r['stray'] - r['ts'].t[0], 1)} s; p-p µV median "
              f"{np.median(st) if st.size else float('nan'):.0f} vs test pulse {np.median(real):.0f} µV")


def fig_raw(R, pre=2.0, post=22.0):
    """The detector's input channel aligned on the input pulse; ticks at the top = the trigger pulses."""
    fig, ax, order = _grid(R)
    for w, (name, r) in zip(order, R.items()):
        t, X, ok = latency.cut(r["ts"], r["t_in"], [r["channel"]], pre_ms=pre, post_ms=post, base_ms=1.5)
        w.plot(t, X[:, :, 0].T, color=r["color"], lw=0.4, alpha=0.15)
        lat = r["full"][np.isfinite(r["full"])]
        lim = np.percentile(np.abs(X), 99.9)
        w.set_ylim(-lim * 1.1, lim * 1.35)
        w.vlines(lat, lim * 1.15, lim * 1.3, color="k", lw=0.5, alpha=0.3)
        w.set_title(f"{name} · {r['channel']}", fontsize=9)
    for w in ax[1]:
        w.set_xlabel(f"time from {INPUT} (ms)")
    for w in ax[:, 0]:
        w.set_ylabel("µV")
    return fig


def run(cfg: dict, out: Path | None = None) -> dict:
    save = common.Saver(out)
    pairs = [tuple(x) for x in cfg["pairs"]]
    R = load(cfg)
    tables = [table_conditions(R), table_latency(R)]
    H2H, t3 = head_to_head(R, pairs)
    tables.append(t3)
    print("\n\n".join(tables))
    save.fig(fig_pairs(R, pairs, H2H), "comparisons")
    save.fig(fig_cdfs(R, pairs, H2H), "cdfs_full")
    save.fig(fig_stability(R), "stability")
    missed_and_stray(R, cfg.get("lockout_s", 1.0))
    save.fig(fig_raw(R), "raw_input")
    if out is not None:
        (out / "tables.md").write_text("\n\n".join(tables) + "\n")
    save.summary["head_to_head"] = {f"{b} − {a} · {k}": v for (a, b, k), v in H2H.items()}
    save.write()
    return save.summary
