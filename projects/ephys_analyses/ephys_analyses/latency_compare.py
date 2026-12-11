"""Closed-loop latency of every session in a set of folders (was notebooks/latency_compare.ipynb).

The measurement of latency_session (`dataanalyzer.latency`) on every Open Ephys session (`2026-…`) inside `folders`:
detection = TTL3 → TTL1, stimulation = TTL1 → TTL2, full = TTL3 → TTL2, and where the stimulus reached the electrodes
and is not hidden in the input's artefact, the measured TTL3 → stimulus peak. Settings (OS, audio device and buffer,
acquisition system, Ripple Detector) come from each recording's settings.xml; sessions are pooled by `group_keys`,
within each `within` (acquisition system) for every other key.

Config keys: `base`, `folders`, `t_range` (table: session folder name -> [t0, t1]), `skip`, `max_ms`, `merge_ms`,
`min_ms`, `threshold_sd`, `group_keys`, `within`, `stim_folder`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats

from . import common, config
from .common import plt

from dataanalyzer import io as dio, latency  # noqa: E402

DEFAULTS = dict(base="", folders=[], t_range={}, skip=[], max_ms=50.0, merge_ms=1.0, min_ms=0.05, threshold_sd=20.0,
                group_keys=["system", "os", "buffer", "folder"], within="system", stim_folder="")


def params(cfg):
    p = common.params(cfg, DEFAULTS)
    p.t_range = cfg.get("t_range", {})          # a table, so common.params leaves it out
    return p


def measure(p) -> list[dict]:
    base = config.data(p.base)
    sessions = [dict(folder=f, path=q) for f in p.folders for q in sorted((base / f).glob("2026-*"))
                if q.is_dir() and q.name not in set(p.skip)]
    results = []
    for s in sessions:
        ts = dio.load(s["path"])
        info = latency.settings(ts, s["path"])
        tr = p.t_range.get(s["path"].name)
        m = latency.measure(ts, max_ms=p.max_ms, merge_ms=p.merge_ms, min_ms=p.min_ms, t_range=tuple(tr) if tr else None)
        resp = latency.stim_response(ts, m["t_in"], t_stim=m["t_stim"], threshold_sd=p.threshold_sd)
        if np.isfinite(resp["peak"]).sum() >= 0.5 * np.isfinite(m["t_stim"]).sum():   # the stimulus is in the recording
            m["response"] = (resp["peak"] - m["t_in"]) * 1000.0
            m["output"] = (resp["peak"] - m["t_stim"]) * 1000.0
        system = "Intan RHD USB" if "Rhythm" in ts.stream else "GLANCE" if "Broadband" in ts.stream else ts.stream
        r = dict(s, **m, ts=ts, resp=resp, system=system, os=info["os"], audio=info["audio"], detector=info["detector"],
                 buffer=("small" if info["buffer_ms"] < 1 else "large") if info["buffer_ms"] else None)
        r["label"] = f"{s['path'].name[5:16]} · {info['os']} · {'Intan' if system.startswith('Intan') else system} · {info['audio']}"
        results.append(r)
        d = info["detector"]
        print(f"{r['label']:52s} {ts.duration:4.0f} s  inputs {m['n']['input']:3d}  chains {m['n']['matched']:3d}  "
              f"stray det {m['unmatched_det']}  ripple_input {d.get('ripple_input')} pulse_sds {d.get('pulse_sds')}  "
              f"stimulus {'found ' + str(int(np.isfinite(resp['peak']).sum())) if 'response' in m else 'not measurable'}"
              f"{' (hidden in input artefact: ' + str(int(resp['hidden'].sum())) + ')' if resp['hidden'].any() else ''}")
    for i, r in enumerate(results):
        r["color"] = f"C{i % 10}"
    return results


STAGES = latency.STAGES + latency.RESPONSE_STAGES


def summary_table(results):
    for key, name in STAGES:
        print(f"\n{name} (ms)")
        for r in results:
            if key in r:
                print(f"  {r['label']:52s} {latency.fmt(r[key])}")


def xmax(vals):
    """Right edge of a latency axis: the 99.5th percentile of every trial of the stage, plus a margin."""
    return np.percentile(np.concatenate(vals), 99.5) * 1.05 + 0.02


def beyond(a, vals, hi):
    n = int(sum((v > hi).sum() for v in vals))
    if n:
        a.text(0.99, 0.01, f"{n} beyond {hi:.1f} ms", transform=a.transAxes, ha="right", va="bottom", fontsize=7, color="0.4")


def fig_distributions(results):
    """Every trial as a jittered dot with the box of median and quartiles, one panel per stage."""
    rng = np.random.default_rng(0)
    shown = [(k, n) for k, n in STAGES if any(k in r for r in results)]
    fig, ax = plt.subplots(1, len(shown), figsize=(4.2 * len(shown), 0.45 * len(results) + 1.6), sharey=True,
                           layout="constrained", squeeze=False)
    for a, (key, name) in zip(ax[0], shown):
        allv = []
        for i, r in enumerate(results):
            if key not in r:
                continue
            v = r[key][np.isfinite(r[key])]
            allv.append(v)
            a.plot(v, i + rng.uniform(-0.25, 0.25, v.size), ".", color=r["color"], ms=2, alpha=0.5)
            a.boxplot(v, positions=[i], vert=False, widths=0.6, showfliers=False, manage_ticks=False,
                      medianprops=dict(color="k"), boxprops=dict(color="0.3"), whiskerprops=dict(color="0.3"), capprops=dict(color="0.3"))
        hi = xmax(allv)
        a.set_xlim(0, hi)
        beyond(a, allv, hi)
        a.set_title(name, fontsize=10); a.set_xlabel("latency (ms)")
    ax[0, 0].set_yticks(range(len(results)), [r["label"] for r in results], fontsize=8)
    ax[0, 0].invert_yaxis()
    return fig


def fig_histograms(results):
    """One row per session, one column per stage, shared bins down each column, cut at the 99.5th percentile."""
    def bins_for(vals, sample_ms=1000.0 / 30000.0):
        lo, hi = min(v.min() for v in vals), np.percentile(np.concatenate(vals), 99.5)
        bw = max(sample_ms, (hi - lo) / 80)
        return np.arange(lo - 1.5 * bw, hi + 2 * bw, bw)

    fig, ax = plt.subplots(len(results), len(latency.STAGES), figsize=(4.4 * len(latency.STAGES), 1.3 * len(results) + 0.8),
                           sharex="col", layout="constrained", squeeze=False)
    for j, (key, name) in enumerate(latency.STAGES):
        b = bins_for([r[key][np.isfinite(r[key])] for r in results if key in r])
        for i, r in enumerate(results):
            a = ax[i, j]
            a.set_yticks([])
            if key not in r:
                a.text(0.5, 0.5, "not measured", transform=a.transAxes, ha="center", va="center", fontsize=8, color="0.5")
                continue
            v = r[key][np.isfinite(r[key])]
            a.hist(v, bins=b, color=r["color"])
            a.axvline(np.median(v), color="k", ls="--", lw=0.8)
            far = int((v > b[-1]).sum())
            a.text(0.99, 0.9, f"median {np.median(v):.2f} ms" + (f"\n{far} beyond {b[-1]:.1f} ms" if far else ""),
                   transform=a.transAxes, ha="right", va="top", fontsize=7)
            a.set_xlim(b[0], b[-1])
        ax[0, j].set_title(name, fontsize=10)
        ax[-1, j].set_xlabel("latency (ms)")
    for i, r in enumerate(results):
        ax[i, 0].set_ylabel(r["label"].replace(" · ", "\n", 2), fontsize=6, rotation=0, ha="right", va="center")
    return fig


def fig_cdfs(results):
    fig, ax = plt.subplots(1, len(latency.STAGES), figsize=(4.6 * len(latency.STAGES), 4.2), layout="constrained", squeeze=False)
    for a, (key, name) in zip(ax[0], latency.STAGES):
        allv = [r[key][np.isfinite(r[key])] for r in results]
        for r in results:
            if key in r:
                x = np.sort(r[key][np.isfinite(r[key])])
                a.step(x, np.arange(1, x.size + 1) / x.size, where="post", color=r["color"], lw=1.4, label=r["label"])
        a.set_title(name, fontsize=10); a.set_xlabel("latency (ms)")
        hi = xmax(allv)
        a.set_xlim(0, hi)
        beyond(a, allv, hi)
    ax[0, 0].set_ylabel("fraction of trials ≤ latency")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=7, frameon=False)
    return fig


def fig_against_ttl(results, p):
    meas = [r for r in results if "response" in r]
    fig = None
    if meas:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for r in meas:
            ok = np.isfinite(r["response"])
            ax[0].plot(r["full"][ok], r["response"][ok], ".", ms=3, color=r["color"], label=r["label"])
            ax[1].hist(r["output"][ok], bins=np.arange(-0.05, 0.4, 1000 / 30000), color=r["color"], alpha=0.7)
        lo, hi = ax[0].get_xlim()
        ax[0].plot([lo, hi], [lo, hi], "k:", lw=0.8)
        ax[0].set_xlabel("TTL3 → TTL2 (ms)"); ax[0].set_ylabel("TTL3 → stimulus peak (ms)"); ax[0].legend(frameon=False, fontsize=7)
        ax[1].set_xlabel("TTL2 → stimulus peak (ms)"); ax[1].set_ylabel("trials")
    for r in results:
        if "response" not in r and r["folder"] == p.stim_folder:
            print(f"{r['label']}: stimulus not measurable, {int(r['resp']['hidden'].sum())} of {r['n']['matched']} TTL2s fall "
                  f"inside the input's artefact (guard {r['resp']['guard_ms']:.2f} ms, median TTL3 → TTL2 {np.nanmedian(r['full']):.2f} ms)")
    return fig


def fig_stim_sessions(results, p):
    """The stimulation sessions' detector-input electrode around TTL3, TTL1, TTL2 and the stimulus peak."""
    align = [("t_in", "TTL3 input"), ("t_det", "TTL1 detection"), ("t_stim", "TTL2 stimulation"), ("t_peak", "stimulus peak")]
    runs = [r for r in results if r["folder"] == p.stim_folder]
    if not runs:
        return None
    fig, ax = plt.subplots(2 * len(runs), len(align), figsize=(4.2 * len(align), 3.0 * 2 * len(runs)), layout="constrained", squeeze=False)
    for si, r in enumerate(runs):
        ts = r["ts"]
        k = int(r["detector"].get("ripple_input") or 1) - 1
        show = ts.names[k] if 0 <= k < len(ts.names) else ts.headstage_channels()[0]
        times = dict(r, t_peak=r["resp"]["peak"])
        cuts = {key: latency.cut(ts, times[key], [show], 5.0, 25.0) for key, _ in align if np.isfinite(times[key]).any()}
        lim = np.percentile(np.abs(np.concatenate([X.ravel() for _, X, _ in cuts.values()])), 99.9) * 1.05
        for j, (key, name) in enumerate(align):
            for i, (x0, x1) in enumerate([(-5, 25), (-1, 3)]):
                a = ax[2 * si + i, j]
                if key not in cuts:
                    a.axis("off")
                    if i == 0:
                        a.text(0.5, 0.5, f"stimulus hidden in the test pulse\n({int(r['resp']['hidden'].sum())}/{r['n']['matched']} trials)",
                               transform=a.transAxes, ha="center", va="center", fontsize=9, color="0.4")
                    continue
                t, X, _ = cuts[key]
                a.plot(t, X[:, :, 0].T, color=r["color"], lw=0.5, alpha=min(0.3, 15 / max(len(X), 1)))
                a.axvline(0, color="k", lw=1)
                a.set_xlim(x0, x1); a.set_ylim(-lim, lim)
                a.set_xlabel(f"time from {name} (ms)", fontsize=8)
                if j == 0:
                    a.set_ylabel(f"{show} ({ts.unit(show)})")
                if i == 0:
                    a.set_title(f"{r['label']}\naligned on {name}, {len(X)} trials", fontsize=8)
    return fig


def pooled_figure(gk, groups, title):
    print(f"\n======== {title}: " + ", ".join(f"{g} ({len(rs)})" for g, rs in groups.items()))
    if len(groups) < 2:
        print("  fewer than two groups: nothing to compare")
        return None
    fig, ax = plt.subplots(1, len(latency.STAGES), figsize=(4.2 * len(latency.STAGES), 3.3), layout="constrained", squeeze=False)
    for a, (key, name) in zip(ax[0], latency.STAGES):
        pool = {g: np.concatenate([r[key][np.isfinite(r[key])] for r in rs]) for g, rs in groups.items()}
        print(f"  {name}")
        for g, v in pool.items():
            print(f"    {g:22s} {latency.fmt(v)}")
        names = list(pool)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                x, y = pool[names[i]], pool[names[j]]
                print(f"    {names[j]} − {names[i]}: median {np.median(y) - np.median(x):+.3f} ms "
                      f"(Mann–Whitney p = {stats.mannwhitneyu(x, y).pvalue:.2g}); "
                      f"SD {y.std():.2f} vs {x.std():.2f} (Levene p = {stats.levene(x, y).pvalue:.2g})")
        for k, (g, v) in enumerate(pool.items()):
            xs = np.sort(v)
            a.step(xs, np.arange(1, xs.size + 1) / xs.size, where="post", lw=1.8, color=f"C{k}", label=f"{g} (n={v.size})")
        hi = xmax(list(pool.values()))
        a.set_xlim(0, hi)
        beyond(a, list(pool.values()), hi)
        a.set_title(name, fontsize=10); a.set_xlabel("latency (ms)")
    ax[0, 0].set_ylabel("fraction of trials ≤ latency")
    ax[0, 0].legend(frameon=False, fontsize=8, title=gk, title_fontsize=8)
    fig.suptitle(title, fontsize=11)
    return fig


def pooled(results, p):
    """For each group key, pooled within each acquisition system (except when grouping by the system itself)."""
    figs = []
    for gk in p.group_keys:
        strata = {None: results} if gk == p.within else {w: [r for r in results if r[p.within] == w]
                                                        for w in dict.fromkeys(r[p.within] for r in results)}
        for w, rs_w in strata.items():
            groups = {}
            for r in rs_w:
                if r.get(gk):
                    groups.setdefault(r[gk], []).append(r)
            figs.append((f"{gk}" + (f"_{w}" if w else ""), pooled_figure(gk, groups, f"pooled by {gk}" + (f" · {w} only" if w else ""))))
    return figs


def run(cfg: dict, out: Path | None = None) -> dict:
    p = params(cfg)
    save = common.Saver(out)
    results = measure(p)
    summary_table(results)
    save.fig(fig_distributions(results), "distributions")
    save.fig(fig_histograms(results), "histograms")
    save.fig(fig_cdfs(results), "cdfs")
    save.fig(fig_against_ttl(results, p), "against_ttl")
    save.fig(fig_stim_sessions(results, p), "stim_sessions")
    for name, fig in pooled(results, p):
        save.fig(fig, f"pooled_{name}".replace(" ", "_"))
    save.summary["sessions"] = {r["label"]: {name: {k: float(v) for k, v in latency.summary(r[key][np.isfinite(r[key])]).items()}
                                             for key, name in STAGES if key in r and np.isfinite(r[key]).any()} for r in results}
    save.write()
    return save.summary
