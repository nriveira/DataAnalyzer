"""Figures. Every function takes analysed ``Session`` objects and returns a matplotlib Figure."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from . import detectors as det
from .compare import key_of, match_online
from .responses import CGRID, cut, local_csd
from .session import METHODS, Session
from .signal import bandpass, ripple_band

INK, FLAG, MARK, STIM = "0.15", "#D55E00", "#0072B2", "#CC0000"
MCOL = {"A": "#0072B2", "B": "#56B4E9", "C": "#009E73", "D": "#E69F00", "E": "#CC79A7", "online": "#222222"}
LANE = 25.0
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def session_colors(n: int):
    return [plt.cm.viridis(k / max(n - 1, 1) * 0.9) for k in range(n)]


# ---------------------------------------------------------------- shared pieces

def padded_lfp(s: Session, times, pre_ms, post_ms, band=(1.0, 300.0), rows=None):
    """Trials × rows × samples of the band-passed decimated signal, filtered on a padded window."""
    pad = 200.0
    C, tm = cut(s.X if rows is None else s.X[rows], s.t, s.fs, times, pre_ms + pad, post_ms + pad)
    if C.shape[0]:
        C = bandpass(C.astype(float), s.fs, *band, axis=-1)
    k = (tm >= -pre_ms) & (tm <= post_ms)
    return C[..., k], tm[k]


def raw_window(s: Session, t0: float, t1: float, names=None):
    i0, i1 = s.rec.index_of(t0), s.rec.index_of(t1)
    Y = s.rec.block(i0, i1, names or s.lay.names).T
    return s.rec.t[i0:i1], Y - np.median(Y, 1, keepdims=True)


def draw_lanes(a, tms, Y, s: Session, sc, mark=(), clip=1.5, lw=0.4):
    for j, n in enumerate(s.lay.names):
        col = MARK if n in mark else (INK if s.good[j] else FLAG)
        a.plot(tms, np.clip(Y[j] * sc, -clip * LANE, clip * LANE) + s.lay.z[j], color=col, lw=lw)
    a.set_xlim(tms[0], tms[-1])


def depth_ticks(a, s: Session, every=2):
    a.set_yticks(s.lay.z[::every])
    a.set_yticklabels([f"{n} · {h:.0f}" for n, h in zip(s.lay.names[::every], s.lay.z[::every])], fontsize=6)
    for lab, ok in zip(a.get_yticklabels(), s.good[::every]):
        lab.set_color(INK if ok else FLAG)
    a.set_ylim(s.lay.z.min() - 3 * LANE, s.lay.z.max() + 3 * LANE)


def stimulated_split(s: Session, nss_only: bool = False):
    from .features import det_mask
    return s.online.detections[det_mask(s, "stimulated", nss_only)], s.online.detections[det_mask(s, "unstimulated", nss_only)]


def _auto_times(s: Session, nss_only: bool = False) -> np.ndarray:
    """Stimulated detections in a stimulated session, all in a control (NSS-confirmed only if asked)."""
    from .features import det_mask
    return s.online.detections[det_mask(s, "auto", nss_only)]


def _nss_title(s: Session, which: str = "auto") -> str:
    from .features import nss_note
    return nss_note(s, which)


NSS_ONLY_NOTE = " — NSS-confirmed detections only"


# ---------------------------------------------------------------- 1. sessions compared

def fig_overview(sessions: list[Session]):
    labels = [s.label for s in sessions]
    x = np.arange(len(sessions))
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6), layout="constrained")
    ax[0].bar(x, [s.online.detections.size / (s.duration / 60) for s in sessions], color=INK, label="all")
    ax[0].bar(x, [s.online.stimulated.sum() / (s.duration / 60) for s in sessions], color=STIM, alpha=0.6, label="followed by a stimulus")
    ax[0].set_ylabel("online detections / min"); ax[0].legend(frameon=False, fontsize=7)
    for k, s in enumerate(sessions):
        lat = s.online.stim_latency_ms[np.isfinite(s.online.stim_latency_ms)]
        if lat.size:
            ax[1].scatter(np.full(lat.size, k) + np.random.default_rng(k).uniform(-0.25, 0.25, lat.size), lat, s=5, color=INK, alpha=0.5)
    ax[1].set_ylabel("detection → stimulus (ms)"); ax[1].set_ylim(0, 15)
    amp = [stim_artifact_uV(s) for s in sessions]
    ax[2].bar(x, [a if np.isfinite(a) else 0 for a in amp], color=STIM, alpha=0.7)
    ax[2].set_ylabel("stimulus artefact (µV, median p-p)")
    for m in "ABCDE":
        ax[3].plot(x, [len(s.offline[m]) / (s.duration / 60) for s in sessions], "o-", color=MCOL[m], ms=4, label=f"{m}: {METHODS[m]}")
    ax[3].set_ylabel("offline events / min"); ax[3].legend(frameon=False, fontsize=6)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(labels, rotation=45, fontsize=8)
    return fig


def stim_artifact_uV(s: Session, n: int = 40) -> float:
    """Median over stimuli of the median peak-to-peak across electrodes, −0.5 to 3 ms, full rate."""
    if not s.online.stim_on.size:
        return float("nan")
    names = [n_ for n_, g in zip(s.lay.names, s.good) if g]
    pp = []
    for x in s.online.stim_on[:n]:
        i = s.rec.index_of(x)
        Y = s.rec.block(i - int(0.0005 * s.rec.fs), i + int(0.003 * s.rec.fs), names)
        pp.append(np.median(np.ptp(Y, 0)))
    return float(np.median(pp))


def fig_stim_response(sessions: list[Session], pre_ms=50.0, post_ms=500.0, band=(1.0, 300.0)):
    """Mean LFP (heat map) and CSD by depth around every stimulus, one column per stimulated session, and the
    control session (no stimulation) aligned on its online detections. In a closed loop the stimulus follows a
    detection by a few ms, so the stimulus-locked mean is mostly the sharp-wave ripple that triggered it; the
    bottom row therefore subtracts the control's detection-locked mean, shifted by the session's median
    detection → stimulus latency: what the stimulus added. Common colour scale per row."""
    stim = [s for s in sessions if s.online.stim_on.size]
    ctrls = [s for s in sessions if not s.online.stim_on.size]
    S = stim + ctrls
    rows = []
    for s in S:
        times = s.online.stim_on if s.online.stim_on.size else s.online.detections
        C, tm = padded_lfp(s, times, pre_ms, post_ms, band)
        M = C.mean(0)
        diff = None
        if ctrls and s.online.stim_on.size:
            lat = np.nanmedian(s.online.stim_latency_ms) / 1000
            cm = [padded_lfp(c, c.online.detections + lat, pre_ms, post_ms, band)[0].mean(0) for c in ctrls]
            diff = M - np.mean(cm, 0)
        g = s.good
        rows.append(dict(s=s, M=M, tm=tm, n=C.shape[0], csd=local_csd(M[g], s.lay.z[g], s.lay.col[g].astype(float)), diff=diff))
    v = np.percentile(np.abs(np.concatenate([r["M"][r["s"].good].ravel() for r in rows])), 99)
    vc = np.nanpercentile(np.abs(np.concatenate([r["csd"].ravel() for r in rows])), 99)
    dd = [r["diff"][r["s"].good].ravel() for r in rows if r["diff"] is not None]
    vd = np.percentile(np.abs(np.concatenate(dd)), 99) if dd else 1.0
    nrow = 3 if dd else 2
    fig, ax = plt.subplots(nrow, len(S), figsize=(3.2 * len(S), 4.4 * nrow), sharey=True, layout="constrained", squeeze=False)
    o = np.argsort(S[0].lay.z)
    for k, r in enumerate(rows):
        s, tm = r["s"], r["tm"]
        a = ax[0, k]; a.set_facecolor("0.85")
        im = a.pcolormesh(tm, s.lay.z[o], np.where(s.good[o, None], r["M"][o], np.nan), cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
        kind = "stimuli" if s.online.stim_on.size else "detections (control)"
        a.set_title(f"{s.label}\n{r['n']} {kind}", fontsize=9)
        b = ax[1, k]; b.set_facecolor("0.85")
        imc = b.pcolormesh(tm, CGRID, np.ma.masked_invalid(r["csd"]), cmap="RdBu_r", vmin=-vc, vmax=vc, shading="nearest")
        targets = [a, b]
        if nrow == 3:
            d = ax[2, k]; d.set_facecolor("0.85")
            if r["diff"] is not None:
                imd = d.pcolormesh(tm, s.lay.z[o], np.where(s.good[o, None], r["diff"][o], np.nan), cmap="RdBu_r", vmin=-vd, vmax=vd, shading="nearest")
            else:
                d.text(0.5, 0.5, "control", transform=d.transAxes, ha="center", va="center", color="0.4"); d.set_xlim(tm[0], tm[-1])
            targets.append(d)
        for a_ in targets:
            a_.axvline(0, color="k", lw=0.5); a_.set_xlabel("ms from the stimulus")
    ax[0, 0].set_ylabel("height above tip (µm)\nLFP 1–300 Hz"); ax[1, 0].set_ylabel("height above tip (µm)\nCSD (sink blue)")
    fig.colorbar(im, ax=ax[0], shrink=0.6, label="µV"); fig.colorbar(imc, ax=ax[1], shrink=0.6, label="µV/mm²")
    if nrow == 3:
        ax[2, 0].set_ylabel("height above tip (µm)\nLFP minus control")
        fig.colorbar(imd, ax=ax[2], shrink=0.6, label="µV")
    return fig


def disruption(s: Session, rows=None, pre_ms=100.0, post_ms=300.0, nss_only: bool = False):
    """Ripple-band envelope (mean over ``rows``, default the layer contacts) around online detections, in
    units of its rest median: (stimulated trials, unstimulated trials, time axis)."""
    rows = rows if rows is not None else s.rows(s.cfg["detection"]["layer"])
    env = (s.E[rows] / s.cen[rows, None]).mean(0)[None]
    st, un = stimulated_split(s, nss_only)
    A, tm = cut(env, s.t, s.fs, st, pre_ms, post_ms)
    B, _ = cut(env, s.t, s.fs, un, pre_ms, post_ms)
    return A[:, 0], B[:, 0], tm


def fig_disruption(sessions: list[Session], win=(10.0, 60.0), nss_only: bool = False):
    """Does the stimulus cut the ripple short? Ripple-band envelope at the layer around online detections,
    detections that were followed by a stimulus against those that were not. Within a stimulated session the
    unstimulated ones fell inside the 1 s lockout, i.e. shortly after another ripple, so the control sessions'
    detections (stimulator not connected), pooled, are drawn as the reference in every panel."""
    D = [(s,) + disruption(s, nss_only=nss_only) for s in sessions]
    cB = [B for s, A, B, tm in D if not s.online.stim_on.size]
    ctrl = ("+".join(s.label for s, A, B, tm in D if not s.online.stim_on.size), np.concatenate(cB)) if cB else None
    m = (D[0][3] >= win[0]) & (D[0][3] < win[1])
    allv = np.concatenate([np.r_[A[:, m].mean(1), B[:, m].mean(1)] for s, A, B, tm in D if A.size or B.size])
    top = np.percentile(allv, 99.5) * 1.15
    ref = float(np.median(ctrl[1][:, m].mean(1))) if ctrl else None
    fig, ax = plt.subplots(2, len(sessions), figsize=(2.6 * len(sessions), 6.5), sharey="row", layout="constrained", squeeze=False)
    summary = []
    for k, (s, A, B, tm) in enumerate(D):
        a = ax[0, k]
        if ctrl and s.online.stim_on.size:
            a.plot(tm, np.median(ctrl[1], 0), color="0.55", lw=1, ls="--", label=f"controls {ctrl[0]} ({ctrl[1].shape[0]})")
        for T, col, lab in ((A, STIM, "stimulated"), (B, INK, "not stimulated")):
            if T.shape[0] >= 3:
                med = np.median(T, 0); q1, q3 = np.percentile(T, [25, 75], 0)
                a.fill_between(tm, q1, q3, color=col, alpha=0.15, lw=0); a.plot(tm, med, color=col, lw=1.2, label=f"{lab} ({T.shape[0]})")
        a.axvline(0, color="0.5", lw=0.6); a.axvspan(*win, color="0.9", zorder=-1)
        a.set_title(f"{s.label}\n{_nss_title(s, 'all')}", fontsize=8.5); a.set_xlabel("ms from detection"); a.legend(frameon=False, fontsize=6)
        rA = A[:, m].mean(1) if A.shape[0] else np.array([]); rB = B[:, m].mean(1) if B.shape[0] else np.array([])
        summary.append((s.label, rA, rB))
        b = ax[1, k]
        for v, x0, col in ((rA, 0, STIM), (rB, 1, INK)):
            if v.size:
                b.scatter(np.full(v.size, x0) + np.random.default_rng(1).uniform(-0.2, 0.2, v.size), np.minimum(v, top * 0.98), s=6, color=col, alpha=0.5)
                b.plot([x0 - 0.3, x0 + 0.3], [np.median(v)] * 2, color=col, lw=2)
                if (v > top).any():
                    b.text(x0, top * 0.99, f"{(v > top).sum()} above", ha="center", va="top", fontsize=6, color=col)
        if ref is not None:
            b.axhline(ref, color="0.55", ls="--", lw=1)
        b.set_xticks([0, 1]); b.set_xticklabels(["stim", "no stim"], fontsize=8); b.set_xlim(-0.6, 1.6); b.set_ylim(0, top)
    ax[0, 0].set_ylabel("150–250 Hz envelope at the layer\n(× rest median; median, IQR)")
    ax[1, 0].set_ylabel(f"mean {win[0]:.0f}–{win[1]:.0f} ms after detection\n(dashed: controls' median)")
    if nss_only:
        fig.suptitle("150–250 Hz envelope at the layer" + NSS_ONLY_NOTE, fontsize=10)
    return fig, summary


# ---------------------------------------------------------------- 2. every online detection

def fig_event_grid(s: Session, idx: list[int], half_ms: float = 150.0, ncols: int = 6, matches: dict | None = None):
    """Small multiples of online detections ``idx``: the online contact raw (grey, median removed) and its
    150–250 Hz band (black, × 5) on one axis; stimulus in red; offline methods that found it in the title."""
    name = s.cfg["detection"]["online_contact"]
    nr = -(-len(idx) // ncols)
    fig, ax = plt.subplots(nr, ncols, figsize=(2.9 * ncols, 1.9 * nr), layout="constrained", squeeze=False)
    for a, i in zip(ax.flat, idx):
        d = s.online.detections[i]
        tr, Y = raw_window(s, d - half_ms / 1000 - 0.1, d + half_ms / 1000 + 0.1, [name])
        rb = ripple_band(Y[0], s.rec.fs, 150, 250)
        k = (tr >= d - half_ms / 1000) & (tr <= d + half_ms / 1000)
        tm = (tr[k] - d) * 1000
        y = Y[0][k]; lim = np.percentile(np.abs(y), 99) * 1.3 or 1.0
        a.plot(tm, np.clip(y, -lim, lim), color="0.6", lw=0.4)
        a.plot(tm, np.clip(5 * rb[k], -lim, lim) - 1.2 * lim, color=INK, lw=0.4)
        a.axvline(0, color=MARK, lw=0.6, ls="--")
        if s.online.stimulated[i]:
            a.axvline(s.online.stim_latency_ms[i], color=STIM, lw=0.8)
        tags = "".join(m for m in "ABCDE" if matches and matches[m][i] >= 0) or "—"
        a.set_title(f"#{i + 1} · {d - s.t[0]:.1f} s · {'stim' if s.online.stimulated[i] else 'no stim'} · offline {tags}", fontsize=6.5)
        a.set_yticks([]); a.set_ylim(-2.4 * lim, lim); a.tick_params(labelsize=6)
    for a in ax.flat[len(idx):]:
        a.set_visible(False)
    return fig


def fig_event_depth(s: Session, t0: float, title: str = "", half_ms: float = 100.0):
    """One event on every contact: raw, LFP 1–300 Hz heat map, CSD of 1–40 Hz, and at the peak (±10 ms) the
    CSD profile and each contact's 150–250 Hz envelope over its rest median."""
    tr, Y = raw_window(s, t0 - half_ms / 1000, t0 + half_ms / 1000)
    i = int(np.searchsorted(s.t, t0))
    L300, tm = padded_lfp(s, [t0], half_ms, half_ms, (1.0, 300.0)); L40, _ = padded_lfp(s, [t0], half_ms, half_ms, (1.0, 40.0))
    L300, L40 = L300[0], L40[0]
    g = s.good; o = np.argsort(s.lay.z)
    C = local_csd(L40[g], s.lay.z[g], s.lay.col[g].astype(float))
    pk = np.abs(tm) <= 10
    w = int(0.01 * s.fs)
    rprof = s.E[:, max(i - w, 0):i + w].max(1) / np.maximum(s.cen, 1e-9)
    fig, ax = plt.subplots(1, 4, figsize=(19, 7.5), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1, 1, 0.6]})
    sr = LANE / max(np.median(np.percentile(np.abs(Y[g]), 98, axis=1)), 1.0)
    draw_lanes(ax[0], (tr - t0) * 1000, Y, s, sr); depth_ticks(ax[0], s)
    ax[0].set_title(f"raw, {LANE / sr:.0f} µV per lane", fontsize=9)
    v = np.percentile(np.abs(L300[g]), 99)
    ax[1].set_facecolor("0.85")
    im = ax[1].pcolormesh(tm, s.lay.z[o], np.where(g[o, None], L300[o], np.nan), cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
    fig.colorbar(im, ax=ax[1], shrink=0.5, label="µV"); ax[1].set_title("LFP 1–300 Hz", fontsize=9)
    vc = np.nanpercentile(np.abs(C), 99) if np.isfinite(C).any() else 1.0
    ax[2].set_facecolor("0.85")
    im = ax[2].pcolormesh(tm, CGRID, np.ma.masked_invalid(C), cmap="RdBu_r", vmin=-vc, vmax=vc, shading="nearest")
    fig.colorbar(im, ax=ax[2], shrink=0.5, label="µV/mm²"); ax[2].set_title("CSD of 1–40 Hz (sink blue)", fontsize=9)
    for a in ax[:3]:
        a.axvline(0, color="k", lw=0.4); a.set_xlabel("ms")
    for a in ax[1:3]:
        a.set_ylim(s.lay.z.min() - 30, s.lay.z.max() + 30)
    for x in s.online.stim_on[np.abs(s.online.stim_on - t0) < half_ms / 1000]:
        for a in ax[:3]:
            a.axvline((x - t0) * 1000, color=STIM, lw=0.8)
    b = ax[3]; b.plot(C[:, pk].mean(1), CGRID, color=INK, lw=1.3); b.axvline(0, color="0.6", lw=0.6)
    b.set_xlabel("CSD ±10 ms", fontsize=8); b.set_ylim(s.lay.z.min() - 30, s.lay.z.max() + 30)
    b2 = b.twiny(); b2.plot(rprof[g], s.lay.z[g], "o-", ms=3, color=MCOL["D"], lw=1)
    b2.set_xlabel("150–250 Hz / rest median", color=MCOL["D"], fontsize=8); b2.tick_params(axis="x", colors=MCOL["D"])
    fig.suptitle(title, fontsize=10)
    return fig


# ---------------------------------------------------------------- 3. online vs offline

def online_offline_table(s: Session):
    """Per method: share of online detections it also found, share of its events (at rest) the online
    detector caught, online time − offline start (ms) for the matches, and the share of its events that are
    local in depth (``detectors.locality``). Key "online": the online detections' own locality, read
    within ±15 ms of 10 ms after each detection (the detector fires early in the ripple)."""
    c = s.cfg["detection"]
    rows = {}
    Z = s.zr()
    for m in "ABCDE":
        di, hit = match_online(s.online.detections, s.offline[m], c.get("match_before_ms", 20.0), c.get("match_after_ms", 20.0))
        ev = s.offline[m]
        at_rest = np.array([s.rest[s.at(e["peak"])] for e in ev], bool) if ev else np.array([], bool)
        lat = np.array([(d - ev[j]["start"]) * 1000 for d, j in zip(s.online.detections, di) if j >= 0])
        loc = det.locality(Z, s.gi, s.lay.z, s.at([e["peak"] for e in ev]), s.fs) if ev else {"local": np.array([])}
        rows[m] = dict(n=len(ev), online_found=float(np.mean(di >= 0)) if di.size else np.nan,
                       caught=float(hit[at_rest].mean()) if at_rest.any() else np.nan, latency=lat, det_idx=di,
                       local=float(loc["local"].mean()) if ev else np.nan)
    lo = det.locality(Z, s.gi, s.lay.z, s.at(s.online.detections + 0.01), s.fs, win_ms=15.0) if s.online.detections.size else None
    rows["online"] = dict(n=int(s.online.detections.size), local=float(lo["local"].mean()) if lo is not None else np.nan,
                          local_flags=lo["local"] if lo is not None else np.array([], bool))
    return rows


def fig_online_offline(sessions: list[Session], tables: list[dict]):
    x = np.arange(len(sessions))
    fig, ax = plt.subplots(1, 3, figsize=(17, 4), layout="constrained")
    w = 0.16
    for k, m in enumerate("ABCDE"):
        ax[0].bar(x + (k - 2) * w, [100 * tb[m]["online_found"] for tb in tables], w, color=MCOL[m], label=m)
        ax[1].bar(x + (k - 2) * w, [100 * tb[m]["caught"] for tb in tables], w, color=MCOL[m])
    ax[0].set_ylabel("% of online detections\nthe method also found"); ax[0].legend(frameon=False, fontsize=7, ncol=5)
    ax[1].set_ylabel("% of the method's events at rest\nthat the online detector caught")
    for a in ax[:2]:
        a.set_xticks(x); a.set_xticklabels([s.label for s in sessions], rotation=45, fontsize=8); a.set_ylim(0, 100)
    for m in "ABCDE":
        lat = np.concatenate([tb[m]["latency"] for tb in tables])
        if lat.size:
            ax[2].hist(lat, bins=np.arange(-40, 121, 4), histtype="step", color=MCOL[m], lw=1.3, label=f"{m} (median {np.median(lat):.0f} ms)")
    ax[2].axvline(0, color="0.5", lw=0.7); ax[2].set_xlabel("online detection − offline event start (ms)")
    ax[2].set_ylabel("matched detections"); ax[2].legend(frameon=False, fontsize=7)
    return fig


def fig_combos(pooled: list[dict], order: list[str], rest_flags: np.ndarray, min_n: int = 3, title: str = ""):
    from collections import Counter
    keys = [key_of(c["methods"], order) for c in pooled]
    cnt = Counter(keys)
    rows = [(k, n) for k, n in cnt.most_common() if n >= min_n]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(2, 1, figsize=(max(8, 0.55 * len(rows) + 2), 6), sharex=True, layout="constrained",
                           gridspec_kw={"height_ratios": [2, 1.2]})
    for xi, (k, n) in zip(x, rows):
        r = np.mean([rf for kk, rf in zip(keys, rest_flags) if kk == k])
        ax[0].bar(xi, n, color=INK); ax[0].text(xi, n, f"{r:.0%}\nrest", ha="center", va="bottom", fontsize=6)
        for yi, m in enumerate(order):
            ax[1].plot(xi, yi, "o", ms=7, color=MCOL.get(m, INK) if m in k.split("+") else "0.88")
    ax[0].set_yscale("log"); ax[0].set_ylabel("events"); ax[0].set_title(title, fontsize=10)
    ax[1].set_yticks(range(len(order))); ax[1].set_yticklabels(order); ax[1].invert_yaxis(); ax[1].set_xticks([])
    return fig, rows


# ---------------------------------------------------------------- controls against stimulated sessions

def _p_stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def fig_feature_compare(sessions: list[Session], feats: list[dict], keys: list[tuple[str, str]], title: str = "",
                        ref: list[str] | None = None):
    """One panel per feature: every session's events (points) and median (bar), control sessions grey, each
    control's median as a dashed line. Each stimulated session is tested against the controls named in
    ``ref`` (default: all controls pooled; Mann–Whitney, stars above)."""
    from scipy.stats import mannwhitneyu
    is_c = [not s.online.stim_on.size for s in sessions]
    use = [c and (ref is None or s.label in ref) for s, c in zip(sessions, is_c)]
    dashes = [(4, 2), (1, 1.5), (6, 2, 1, 2)]
    fig, ax = plt.subplots(1, len(keys), figsize=(3.1 * len(keys), 3.8), layout="constrained", squeeze=False)
    x = np.arange(len(sessions))
    for a, (key, lab) in zip(ax[0], keys):
        ctrl = np.concatenate([f[key] for f, c in zip(feats, use) if c]) if any(use) else np.array([])
        ctrl = ctrl[np.isfinite(ctrl)]
        vals = [f[key][np.isfinite(f[key])] for f in feats]
        allv = np.concatenate(vals) if vals else np.array([])
        lo, hi = (np.percentile(allv, [0.5, 99.5]) if allv.size else (0, 1))
        for k, (v, c) in enumerate(zip(vals, is_c)):
            col = "0.55" if c else STIM
            if v.size:
                a.scatter(k + np.random.default_rng(k).uniform(-0.25, 0.25, v.size), np.clip(v, lo, hi), s=4, color=col, alpha=0.35, lw=0)
                a.plot([k - 0.32, k + 0.32], [np.median(v)] * 2, color="k" if c else "#8B0000", lw=2)
                if not c and ctrl.size >= 3 and v.size >= 3:
                    a.text(k, hi, _p_stars(mannwhitneyu(v, ctrl).pvalue), ha="center", va="bottom", fontsize=7)
        for n_, (s_, f_, c_) in enumerate((x for x in zip(sessions, feats, is_c) if x[2])):
            v_ = f_[key][np.isfinite(f_[key])]
            if v_.size:
                a.axhline(np.median(v_), color="0.4", lw=0.9, dashes=dashes[n_ % 3], label=f"{s_.label} control")
        a.set_xticks(x); a.set_xticklabels([s.label + (" c" if c else "") for s, c in zip(sessions, is_c)], rotation=60, fontsize=7)
        a.set_title(lab, fontsize=9); a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.12 * (hi - lo))
    ax[0, 0].legend(frameon=False, fontsize=6, loc="lower left")
    ref_txt = "the pooled controls" if ref is None else " + ".join(ref)
    fig.suptitle(f"{title} — stars: each stimulated session against {ref_txt} (Mann–Whitney)", fontsize=10)
    return fig


def fig_lfp_compare(sessions: list[Session], pre_ms=100.0, post_ms=300.0, nss_only: bool = False):
    """Detection-locked mean LFP (1–300 Hz) on the ripple layer contact (one contact for every session: the
    laminar detector's most frequent choice) and the radiatum contacts, and the layer contact's spectrum 10–60 ms after the detection over its spectrum 60–10 ms before. Controls grey
    (dashed lines, all their detections), stimulated sessions coloured by artefact size (stimulated detections)."""
    from .features import spectrum
    c = sessions[0].cfg["detection"]
    stim = [s for s in sessions if s.online.stim_on.size]
    amp = {s.label: stim_artifact_uV(s) for s in stim}
    order = sorted(amp, key=amp.get)
    cmap = {lab: plt.cm.Reds(0.35 + 0.6 * k / max(len(order) - 1, 1)) for k, lab in enumerate(order)}
    from collections import Counter
    layer_name = Counter(s.lay.names[s.laminar_info["channel"]] for s in sessions).most_common(1)[0][0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), layout="constrained")
    for s in sessions:
        ctl = not s.online.stim_on.size
        times = _auto_times(s, nss_only)
        lay = s.lay.index(layer_name)
        rad = s.rows(c["radiatum"])
        L, tm = padded_lfp(s, times, pre_ms, post_ms)
        kw = dict(color="0.45", ls="--", lw=1.3) if ctl else dict(color=cmap[s.label], lw=1.3)
        lab = f"{s.label} {'control' if ctl else f'{amp[s.label] / 1000:.1f} mV'} ({len(times)})"
        ax[0].plot(tm, L[:, lay].mean(0), label=lab, **kw)
        ax[1].plot(tm, L[:, rad].mean((0, 1)), **kw)
        f, Ppost = spectrum(s, times, (10.0, 60.0), lay)
        _, Ppre = spectrum(s, times, (-60.0, -10.0), lay)
        ax[2].plot(f, 10 * np.log10(Ppost / Ppre), **kw)
    ax[0].set_title(f"ripple layer, {layer_name} (the laminar detector's usual choice), 1–300 Hz", fontsize=9)
    ax[1].set_title(f"radiatum ({', '.join(c['radiatum'])}), 1–300 Hz", fontsize=9)
    ax[2].set_title("layer contact: power 10–60 ms after / 60–10 ms before the detection", fontsize=9)
    for a in ax[:2]:
        a.axvline(0, color="0.6", lw=0.6); a.set_xlabel("ms from detection"); a.set_ylabel("µV")
    ax[2].axhline(0, color="0.6", lw=0.6); ax[2].set_xlabel("Hz"); ax[2].set_ylabel("dB"); ax[2].set_xlim(20, 300)
    ax[0].legend(frameon=False, fontsize=7)
    if nss_only:
        fig.suptitle("Detection-locked LFP" + NSS_ONLY_NOTE, fontsize=10)
    return fig


def fig_stim_timing(sessions: list[Session], timings: list[dict], lim_ms: float = 50.0):
    """Ripple peak and sharp-wave peak relative to the stimulus, every trial: per session (points and
    median), and pooled over the stimulated sessions as histograms with the controls' virtual stimulus
    (detection + loop latency) beside them."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.4, 1.4, 1]})
    x = np.arange(len(sessions))
    for a, key, name in ((ax[0], "ripple_peak_ms", "ripple peak"), (ax[1], "sw_peak_ms", "sharp-wave peak")):
        for k, (s, tm) in enumerate(zip(sessions, timings)):
            v = tm[key][np.isfinite(tm[key])]
            col = "0.55" if tm["virtual"] else STIM
            a.scatter(k + np.random.default_rng(k).uniform(-0.28, 0.28, v.size), np.clip(v, -lim_ms, lim_ms), s=5, color=col, alpha=0.4, lw=0)
            if v.size:
                a.plot([k - 0.33, k + 0.33], [np.median(v)] * 2, color="k" if tm["virtual"] else "#8B0000", lw=2)
                a.text(k, lim_ms * 1.02, f"{np.median(v):+.1f}", ha="center", va="bottom", fontsize=7)
        a.axhline(0, color=STIM, lw=0.8); a.axhspan(-1, 5, color=STIM, alpha=0.08, lw=0)
        a.set_xticks(x); a.set_xticklabels([s.label + (" c" if tm["virtual"] else "") + f"\n{tm['ripple_peak_ms'].size}" for s, tm in zip(sessions, timings)], rotation=60, fontsize=7)
        a.set_ylim(-lim_ms * 1.05, lim_ms * 1.12); a.set_ylabel(f"{name} − stimulus (ms)")
        a.set_title(f"{name} relative to the stimulus (controls: detection + loop latency); median above", fontsize=9)
    b = ax[2]; bins = np.arange(-lim_ms, lim_ms + 1, 2.5)
    for key, col, lab in (("ripple_peak_ms", MCOL["D"], "ripple peak"), ("sw_peak_ms", MCOL["A"], "sharp-wave peak")):
        st = np.concatenate([tm[key] for tm in timings if not tm["virtual"]]); st = st[np.isfinite(st)]
        ct = np.concatenate([tm[key] for tm in timings if tm["virtual"]]) if any(tm["virtual"] for tm in timings) else np.array([])
        ct = ct[np.isfinite(ct)]
        b.hist(np.clip(st, -lim_ms, lim_ms), bins, density=True, histtype="stepfilled", color=col, alpha=0.35, label=f"{lab}, stimulated ({st.size})")
        if ct.size:
            b.hist(np.clip(ct, -lim_ms, lim_ms), bins, density=True, histtype="step", color=col, lw=1.4, ls="--", label=f"{lab}, controls ({ct.size})")
    b.axvline(0, color=STIM, lw=0.8); b.axvspan(-1, 5, color=STIM, alpha=0.08, lw=0)
    b.set_xlabel("ms relative to the stimulus (shaded: artefact filled)"); b.set_ylabel("density"); b.legend(frameon=False, fontsize=7)
    return fig


def stim_raw_average(s: Session, times: np.ndarray, pre_ms: float, post_ms: float, base_ms=(-20.0, -5.0)):
    """Mean raw signal (full rate, nothing filtered or filled) of every contact around ``times``; each trial
    on its own baseline. Returns (time axis in ms, contacts × samples, trials used). Summed as it reads,
    so a long session never holds every trial."""
    fs = s.rec.fs
    a, b = int(round(pre_ms / 1000 * fs)), int(round(post_ms / 1000 * fs))
    tm = np.arange(-a, b) / fs * 1000
    bm = (tm >= base_ms[0]) & (tm < base_ms[1])
    acc, n = np.zeros((len(s.lay.names), a + b)), 0
    for x in times:
        i = int(s.rec.index_of(x))
        if i - a < 0 or i + b > s.rec.n:
            continue
        Y = s.rec.block(i - a, i + b, s.lay.names).T
        acc += Y - Y[:, bm].mean(1, keepdims=True); n += 1
    return tm, acc / max(n, 1), n


def fig_stim_raw(sessions: list[Session], loop_ms: float = 4.5, window_ms: tuple[float, float] = (-5.0, 50.0)):
    """Average raw trace after the stimulus on every contact, one column per session (controls: a virtual
    stimulus at each detection + ``loop_ms``), over ``window_ms``. One µV scale for every session, set by the
    signal after +10 ms in the session where it is largest, so the artefact is clipped but nothing after it."""
    rows = []
    for s in sessions:
        ctl = not s.online.stim_on.size
        times = s.online.detections + loop_ms / 1000 if ctl else s.online.stim_on
        tm, M, n = stim_raw_average(s, times, max(-window_ms[0], 20.0), window_ms[1])
        k = tm >= window_ms[0]
        rows.append((s, ctl, tm[k], M[:, k], n))
    late = [np.median(np.percentile(np.abs(M[s.good][:, tm > 10]), 98, axis=1)) for s, ctl, tm, M, n in rows]
    sc = LANE / (max(late) or 1.0)
    fig, ax = plt.subplots(1, len(rows), figsize=(2.9 * len(rows), 9), sharey=True, layout="constrained", squeeze=False)
    for a, (s, ctl, tm, M, n) in zip(ax[0], rows):
        draw_lanes(a, tm, M, s, sc, clip=1.5, lw=0.6)
        a.axvline(0, color=STIM, lw=0.7)
        kind = "virtual stimulus (control)" if ctl else f"stimuli, artefact {stim_artifact_uV(s) / 1000:.1f} mV"
        a.set_title(f"{s.label}\n{n} {kind}", fontsize=8.5); a.set_xlabel("ms from the stimulus")
    depth_ticks(ax[0, 0], sessions[0])
    fig.suptitle(f"Mean raw signal after the stimulus, every contact (no filtering, no artefact fill); {LANE / sc:.0f} µV per lane in every "
                 f"session, traces cut at ±1.5 lanes. Orange labels: contacts left out of the analyses.", fontsize=10)
    return fig

def _command_latency_ms(s: Session) -> np.ndarray:
    """Detection → next command pulse (ms, within 50 ms) in a control session whose stimulation line still
    carried commands (sent, but no stimulator attached)."""
    cp = getattr(s, "command_pulses", None)
    if cp is None or not len(cp):
        return np.array([])
    d = s.online.detections
    j = np.searchsorted(cp, d)
    ok = j < len(cp)
    lat = (cp[j[ok]] - d[ok]) * 1000
    return lat[lat <= 50]


def fig_envelope_detection(sessions: list[Session], contact: str | None = None, pre_ms: float = 100.0, post_ms: float = 300.0,
                           win=(10.0, 60.0), nss_only: bool = False):
    """Top: the mean 150–250 Hz envelope on one contact (default: the online detector's input) around every
    online detection (the detector's threshold crossing, t = 0), in units of that contact's rest median, ± 1
    SEM: detections followed by a stimulus (red), not followed by one (black), the control sessions'
    detections pooled (dashed grey); the stimulus TTL at its median latency (red line, 5–95 % shaded).
    Bottom: the detection → stimulus TTL latency of every stimulated detection (controls: command pulses
    sent with no stimulator attached, grey)."""
    contact = contact or sessions[0].cfg["detection"]["online_contact"]
    def cuts(s, times):
        j = s.lay.index(contact)
        C, tm = cut((s.E[j] / s.cen[j])[None], s.t, s.fs, times, pre_ms, post_ms)
        return C[:, 0], tm
    ctrl = [cuts(s, _auto_times(s, nss_only)) for s in sessions if not s.online.stim_on.size]
    cC = np.concatenate([c for c, _ in ctrl]) if ctrl else None
    lats = [s.online.stim_latency_ms[np.isfinite(s.online.stim_latency_ms)] for s in sessions]
    allat = np.concatenate([l for l in lats if l.size] or [np.array([4.5])])
    bins = np.arange(np.floor(allat.min() * 2) / 2 - 0.5, min(np.ceil(np.percentile(allat, 99.5)), 50) + 0.6, 0.25)
    fig, ax = plt.subplots(2, len(sessions), figsize=(2.6 * len(sessions), 6.2), sharey="row", layout="constrained",
                           gridspec_kw={"height_ratios": [1.5, 1]}, squeeze=False)
    for k, s in enumerate(sessions):
        a = ax[0, k]
        st, un = stimulated_split(s, nss_only) if s.online.stim_on.size else (np.array([]), _auto_times(s, nss_only))
        A, tm = cuts(s, st); B, _ = cuts(s, un)
        if cC is not None and s.online.stim_on.size:
            m, e = cC.mean(0), cC.std(0) / np.sqrt(len(cC))
            a.fill_between(tm, m - e, m + e, color="0.55", alpha=0.15, lw=0)
            a.plot(tm, m, color="0.45", ls="--", lw=1, label=f"controls ({len(cC)})")
        for T, col, lab in ((A, STIM, "stimulated"), (B, INK, "not stimulated")):
            if T.shape[0] >= 3:
                m, e = T.mean(0), T.std(0) / np.sqrt(T.shape[0])
                a.fill_between(tm, m - e, m + e, color=col, alpha=0.2, lw=0); a.plot(tm, m, color=col, lw=1.2, label=f"{lab} ({T.shape[0]})")
        a.axvline(0, color="0.5", lw=0.6); a.axvspan(*win, color="0.92", zorder=-1)
        l = lats[k]
        if l.size:
            a.axvspan(*np.percentile(l, [5, 95]), color=STIM, alpha=0.18, lw=0, zorder=-1)
            a.axvline(np.median(l), color=STIM, lw=0.9, label=f"stimulus TTL, {np.median(l):.1f} ms")
        a.set_title(s.label + (" (control)" if not s.online.stim_on.size else "") + f"\n{_nss_title(s, 'all')}", fontsize=8.5)
        a.set_xlabel("ms from detection TTL"); a.legend(frameon=False, fontsize=6)
        b = ax[1, k]
        if l.size:
            b.hist(l, bins, color=STIM, alpha=0.75)
            b.axvline(np.median(l), color="#8B0000", lw=1)
            b.set_title(f"median {np.median(l):.2f} ms, IQR {np.percentile(l, 25):.2f}–{np.percentile(l, 75):.2f}\n"
                        f"{l.size} of {s.online.detections.size} detections stimulated", fontsize=7.5)
        else:
            cl = _command_latency_ms(s)
            if cl.size:
                b.hist(cl, bins, color="0.6", alpha=0.75)
                b.set_title(f"command pulses only (no stimulator)\nmedian {np.median(cl):.2f} ms, {cl.size} of {s.online.detections.size}", fontsize=7.5)
            else:
                b.text(0.5, 0.5, "no stimulation line pulses", transform=b.transAxes, ha="center", va="center", fontsize=8, color="0.4")
        b.set_xlim(bins[0], bins[-1]); b.set_xlabel("detection → stim TTL (ms)")
    ax[0, 0].set_ylabel(f"150–250 Hz envelope on {contact}\n(× rest median; mean ± SEM)")
    ax[1, 0].set_ylabel("detections")
    if nss_only:
        fig.suptitle(f"150–250 Hz envelope on {contact}" + NSS_ONLY_NOTE, fontsize=10)
    return fig


# ---------------------------------------------------------------- a series of sessions (e.g. stimulus currents)

def series_colors(values: list[float]):
    """Controls (value 0) grey; the others from light to dark red with the value."""
    vs = sorted({v for v in values if v})
    return [("0.45" if not v else plt.cm.Reds(0.35 + 0.6 * vs.index(v) / max(len(vs) - 1, 1))) for v in values]


def fig_depth_profiles(sessions: list[Session], values: list[float], unit: str = "µA", nss_only: bool = False):
    """At the online detections, by depth, one line per session (controls dashed grey, the rest coloured by
    ``values``): the 150–250 Hz envelope just before the stimulus could act (peak from −15 to +3 ms, × the
    contact's rest median); the same from +10 to +60 ms over that peak; and the 1–40 Hz deflection from −10
    to +3 ms against the −250 to −150 ms baseline (µV). Medians over detections; contacts left out are gaps."""
    cols = series_colors(values)
    fig, ax = plt.subplots(1, 3, figsize=(15, 7), sharey=True, layout="constrained")
    for s, v, col in zip(sessions, values, cols):
        i = s.at(_auto_times(s, nss_only))
        i = i[(i > int(0.3 * s.fs)) & (i < s.t.size - int(0.1 * s.fs))]
        if not i.size:
            continue
        a0, a1, b0, b1 = (int(round(x / 1000 * s.fs)) for x in (-15, 3, 10, 60))
        pre = np.median([s.E[:, k + a0:k + a1].max(1) / np.maximum(s.cen, 1e-9) for k in i], 0)
        post = np.median([s.E[:, k + b0:k + b1].mean(1) / np.maximum(s.E[:, k + a0:k + a1].max(1), 1e-9) for k in i], 0)
        L = bandpass(s.X.astype(float), s.fs, 1.0, 40.0, axis=-1)
        sw = np.median([L[:, k - int(0.01 * s.fs):k + a1].min(1) - L[:, k - int(0.25 * s.fs):k - int(0.15 * s.fs)].mean(1) for k in i], 0)
        g = s.good; kw = dict(color=col, lw=1.4, ls="--" if not v else "-", marker="o", ms=2.5)
        lab = f"{s.label} ({i.size}; {_nss_title(s)})"
        for a, y in zip(ax, (pre, post, sw)):
            yy = np.where(g, y, np.nan)
            a.plot(yy, s.lay.z, label=lab, **kw)
    for n in sessions[0].cfg["detection"]["layer"]:
        for a in ax:
            a.axhline(sessions[0].lay.z[sessions[0].lay.index(n)], color=MARK, lw=0.4, alpha=0.6)
    ax[0].set_xlabel("150–250 Hz peak, −15 to +3 ms (× rest)"); ax[1].set_xlabel("+10 to +60 ms mean / that peak")
    ax[2].set_xlabel("1–40 Hz minimum, −10 to +3 ms (µV)"); ax[0].set_ylabel("height above tip (µm)")
    ax[1].axvline(0, color="0.8", lw=0.6); ax[2].axvline(0, color="0.6", lw=0.6)
    ax[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Ripple profiles by depth at the online detections (stimulated ones in stimulated sessions); blue lines: layer contacts"
                 + (NSS_ONLY_NOTE if nss_only else ""), fontsize=10)
    return fig


def fig_dose_response(sessions: list[Session], values: list[float], feats: list[dict], keys: list[tuple[str, str]],
                      unit: str = "µA", title: str = ""):
    """One panel per feature against the series value: every event (points), each session's median with its
    interquartile range, controls (value 0) grey and offset so both show. Spearman ρ over the stimulated
    events (value > 0) and Mann–Whitney of each session against the pooled controls (stars)."""
    from scipy.stats import mannwhitneyu, spearmanr
    cols = series_colors(values)
    xs = np.array(values, float)
    off = {}
    for k, v in enumerate(values):                          # spread sessions that share a value
        n = sum(1 for u in values[:k] if u == v); off[k] = v + (n - 0.5 * (values.count(v) - 1)) * 4.0
    fig, ax = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.9), layout="constrained", squeeze=False)
    for a, (key, lab) in zip(ax[0], keys):
        ctrl = np.concatenate([f[key][np.isfinite(f[key])] for f, v in zip(feats, values) if not v] or [np.array([])])
        sx, sy = [], []
        for k, (f, v, col) in enumerate(zip(feats, values, cols)):
            y = f[key][np.isfinite(f[key])]
            if not y.size:
                continue
            x0 = off[k]
            a.scatter(x0 + np.random.default_rng(k).uniform(-1.5, 1.5, y.size), y, s=4, color=col, alpha=0.3, lw=0)
            q1, m, q3 = np.percentile(y, [25, 50, 75])
            a.errorbar(x0, m, yerr=[[m - q1], [q3 - m]], fmt="o", color="k" if not v else "#8B0000", ms=5, capsize=3, lw=1.3)
            if v and ctrl.size >= 3 and y.size >= 3:
                a.text(x0, q3, _p_stars(mannwhitneyu(y, ctrl).pvalue), ha="center", va="bottom", fontsize=7)
            if v:
                sx.append(np.full(y.size, v)); sy.append(y)
        if ctrl.size:
            a.axhline(np.median(ctrl), color="0.5", ls="--", lw=0.8)
        rho_txt = ""
        if sx:
            rho, p = spearmanr(np.concatenate(sx), np.concatenate(sy)); rho_txt = f"\nρ = {rho:+.2f} (p {p:.2g}) over {unit} > 0"
        a.set_title(lab + rho_txt, fontsize=8.5); a.set_xlabel(unit)
        a.set_xticks(sorted(set(values)))
        lo, hi = np.nanpercentile(np.concatenate([f[key] for f in feats]), [1, 99])
        a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo))
    fig.suptitle(title + " — dashed: the controls' median; stars: each session against the pooled controls (Mann–Whitney)", fontsize=10)
    return fig


def fig_poststim_csd_profiles(sessions: list[Session], values: list[float] | None = None, loop_ms: float = 4.5,
                              windows=((5, 15), (15, 40), (40, 100), (100, 250)), band=(1.0, 300.0), unit: str = "µA"):
    """What the stimulus added, as current-source density by depth. For each stimulated session the mean
    1–300 Hz LFP around the stimuli minus the control sessions' mean around their detections shifted by the
    loop latency (the ripple that triggered the stimulus is in both and cancels), turned into a CSD (quadratic
    in depth plus a column term within ±125 µm; sinks negative) and averaged over each window after the
    stimulus. Top row: the difference CSD as a map per session; bottom: its profile in every window, one line
    per session. Windows start at 5 ms: the signal is filled until 5 ms after each stimulus."""
    stim = [s for s in sessions if s.online.stim_on.size]
    ctrls = [s for s in sessions if not s.online.stim_on.size]
    vals = values if values is not None else [stim_artifact_uV(s) for s in sessions]
    vmap = {s.label: v for s, v in zip(sessions, vals)}
    cols = dict(zip([s.label for s in stim], series_colors([vmap[s.label] for s in stim])))
    pre, post = 20.0, max(w[1] for w in windows) + 50.0
    cm = [padded_lfp(c, c.online.detections + loop_ms / 1000, pre, post, band)[0].mean(0) for c in ctrls] if ctrls else []
    C0 = np.mean(cm, 0) if cm else None
    res = []
    for s in stim:
        L, tm = padded_lfp(s, s.online.stim_on, pre, post, band)
        D = L.mean(0) - (C0 if C0 is not None else 0)
        g = s.good
        res.append((s, tm, local_csd(D[g], s.lay.z[g], s.lay.col[g].astype(float))))
    vc = np.nanpercentile(np.abs(np.concatenate([r[2][:, r[1] >= 5].ravel() for r in res])), 99)
    n = len(res)
    fig = plt.figure(figsize=(max(3.0 * n, 3.2 * len(windows)), 10), layout="constrained")
    top = fig.subfigures(2, 1, height_ratios=[1, 1])
    ax = top[0].subplots(1, n, sharey=True, squeeze=False)[0]
    for a, (s, tm, C) in zip(ax, res):
        a.set_facecolor("0.85")
        im = a.pcolormesh(tm, CGRID, np.ma.masked_invalid(np.where(tm[None] >= 5, C, np.nan)), cmap="RdBu_r", vmin=-vc, vmax=vc, shading="nearest")
        a.axvline(0, color=STIM, lw=0.7)
        for w in windows:
            a.axvline(w[0], color="0.4", lw=0.4, ls=":")
        a.set_title(f"{s.label}\n{s.online.stim_on.size} stimuli", fontsize=9); a.set_xlabel("ms from the stimulus")
        a.set_ylim(s.lay.z.min() - 20, s.lay.z.max() + 20)
    ax[0].set_ylabel("height above tip (µm)\nCSD, stimulated − controls")
    top[0].colorbar(im, ax=ax, shrink=0.7, label="µV/mm² (sink < 0)")
    bx = top[1].subplots(1, len(windows), sharey=True, squeeze=False)[0]
    for b, w in zip(bx, windows):
        for s, tm, C in res:
            m = (tm >= w[0]) & (tm < w[1])
            b.plot(C[:, m].mean(1), CGRID, color=cols[s.label], lw=1.5, marker="o", ms=2.5, label=s.label)
        b.axvline(0, color="0.6", lw=0.6); b.set_title(f"{w[0]}–{w[1]} ms after the stimulus", fontsize=9)
        b.set_xlabel("CSD (µV/mm², sink < 0)")
        for nm in sessions[0].cfg["detection"]["layer"]:
            b.axhline(sessions[0].lay.z[sessions[0].lay.index(nm)], color=MARK, lw=0.4, alpha=0.6)
    bx[0].set_ylabel("height above tip (µm)"); bx[0].legend(frameon=False, fontsize=8)
    bx[0].set_ylim(sessions[0].lay.z.min() - 20, sessions[0].lay.z.max() + 20)
    top[0].suptitle("What the stimulus added: CSD of the stimulus-locked LFP minus the controls' detection-locked LFP (blue lines: layer contacts)", fontsize=10)
    return fig


# ---------------------------------------------------------------- sorted units (swr_analysis.sorting)

def fig_units(res: dict, sessions: list[Session]):
    """Every sorted unit: template on its peak contact (black = passes the quality thresholds, grey = not),
    height on the probe against amplitude, and SNR against ISI violations."""
    units = res["units"]; T = res["templates"]
    good = np.array([u["good"] == "True" for u in units])
    n = len(units); nc = min(n, 10); nr = -(-n // nc)
    fig = plt.figure(figsize=(1.7 * nc + 7, max(1.5 * nr, 4.5)), layout="constrained")
    sf = fig.subfigures(1, 2, width_ratios=[1.7 * nc, 7])
    ax = sf[0].subplots(nr, nc, squeeze=False)
    fs = float(res.get("fs", 30000.0)) if not isinstance(res.get("fs"), np.ndarray) else 30000.0
    for a, u, tmpl, g in zip(ax.flat, units, T, good):
        pk = int(np.argmax(np.ptp(tmpl, 0)))
        a.plot(np.arange(tmpl.shape[0]) / 30.0, tmpl[:, pk], color="k" if g else "0.6", lw=1.2)
        a.set_title(f"u{u['unit']} · {u['peak_contact']}\n{float(u['amplitude_uV']):.0f} µV, SNR {float(u['snr']):.1f}", fontsize=6.5)
        a.set_xticks([]); a.set_yticks([])
    for a in ax.flat[n:]:
        a.set_visible(False)
    b = sf[1].subplots(2, 1)
    h = np.array([float(u["height_um"]) for u in units]); amp = np.array([float(u["amplitude_uV"]) for u in units])
    snr = np.array([float(u["snr"]) for u in units]); isi = np.array([float(u["isi_violations_ratio"]) for u in units])
    b[0].scatter(amp, h, c=np.where(good, "k", "0.7"), s=18)
    for nm in sessions[0].cfg["detection"]["layer"]:
        b[0].axhline(sessions[0].lay.z[sessions[0].lay.index(nm)], color=MARK, lw=0.5, alpha=0.6)
    b[0].set_xlabel("template amplitude (µV, peak contact)"); b[0].set_ylabel("height above tip (µm)")
    b[1].scatter(snr, np.clip(isi, 0, 5), c=np.where(good, "k", "0.7"), s=18); b[1].set_xlabel("SNR"); b[1].set_ylabel("ISI violation ratio (clipped at 5)")
    sf[0].suptitle(f"{n} units, {good.sum()} pass SNR / ISI / presence thresholds (black)", fontsize=10)
    return fig


def unit_peth(res: dict, sessions: list[Session], unit: int, times_by_session: list[np.ndarray], pre_ms=200.0, post_ms=300.0, bin_ms=5.0):
    """Firing rate (Hz) of one unit around the given times, per session: (bin centres in ms, sessions × bins)."""
    edges = np.arange(-pre_ms, post_ms + bin_ms, bin_ms)
    out = []
    for j, (s, times) in enumerate(zip(sessions, times_by_session)):
        st = np.sort(res["time"][(res["unit"] == unit) & (res["session"] == j)])
        if not len(times):
            out.append(np.full(edges.size - 1, np.nan)); continue
        c = np.zeros(edges.size - 1)
        for t0 in times:
            a, b = np.searchsorted(st, [t0 - pre_ms / 1000, t0 + post_ms / 1000])
            c += np.histogram((st[a:b] - t0) * 1000, edges)[0]
        out.append(c / len(times) / (bin_ms / 1000))
    return (edges[:-1] + edges[1:]) / 2, np.array(out)


def fig_unit_rates_and_peth(res: dict, sessions: list[Session], values: list[float], unit_ids: list[int] | None = None,
                            pre_ms=200.0, post_ms=300.0, bin_ms=5.0, unit: str = "µA", nss_only: bool = False):
    """Left: each good unit's firing rate in every session (lines), controls at the ends. Right: the population
    (mean over good units, each unit's rate divided by its mean rate in the controls) around the online
    detections: stimulated ones in stimulated sessions, all in the controls. Spikes within 1 ms before to 5 ms
    after a stimulus were removed with the artefact."""
    units = [u for u in res["units"] if u["good"] == "True"]
    ids = unit_ids or [int(u["unit"]) for u in units]
    cols = series_colors(values)
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), layout="constrained", gridspec_kw={"width_ratios": [1, 1.4]})
    labels = [s.label for s in sessions]
    for u in units:
        if int(u["unit"]) not in ids:
            continue
        r = list(u["rates"])
        ax[0].plot(range(len(r)), r, color="0.4", lw=0.7, marker="o", ms=2.5, alpha=0.7)
    ax[0].set_xticks(range(len(labels))); ax[0].set_xticklabels(labels, rotation=45, fontsize=8); ax[0].set_yscale("log")
    ax[0].set_ylabel("firing rate (Hz)"); ax[0].set_title(f"{len(ids)} good units, rate per session", fontsize=9)
    times = [_auto_times(s, nss_only) for s in sessions]
    ctrl_idx = [j for j, s in enumerate(sessions) if not s.online.stim_on.size]
    P = []
    for uid in ids:
        tm, R = unit_peth(res, sessions, uid, times, pre_ms, post_ms, bin_ms)
        base = np.nanmean(R[ctrl_idx]) if ctrl_idx else np.nanmean(R)
        if base > 0:
            P.append(R / base)
    P = np.array(P)
    for j, (s, col) in enumerate(zip(sessions, cols)):
        if not P.size:
            break
        m = np.nanmean(P[:, j], 0); e = np.nanstd(P[:, j], 0) / np.sqrt(P.shape[0])
        ax[1].fill_between(tm, m - e, m + e, color=col, alpha=0.15, lw=0)
        ax[1].plot(tm, m, color=col, lw=1.4, ls="--" if not s.online.stim_on.size else "-", label=f"{s.label} ({len(times[j])})")
    ax[1].axvline(0, color="0.5", lw=0.6); ax[1].axvspan(3.4, 9.5, color=STIM, alpha=0.08, lw=0)
    ax[1].set_xlabel("ms from the online detection (shaded: stimulus artefact removed)"); ax[1].set_ylabel("rate / the unit's mean rate around control detections")
    ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("good units, mean ± SEM, around the online detections" + (NSS_ONLY_NOTE if nss_only else ""), fontsize=9)
    return fig


def example_candidates(s: Session) -> np.ndarray:
    """Online detections the NSS 150–250 Hz detector also found (stimulated ones in a stimulated session)."""
    from .compare import match_online
    c = s.cfg["detection"]
    di, _ = match_online(s.online.detections, s.offline["B"], c.get("match_before_ms", 20.0), c.get("match_after_ms", 20.0))
    return np.flatnonzero((di >= 0) & (s.online.stimulated if s.online.stim_on.size else True))


def fig_ripple_examples(s: Session, n: int = 3, seed: int = 0, half_ms: float = 100.0, idx: list[int] | None = None):
    """``n`` online detections drawn at random (fixed seed) among those the NSS 150–250 Hz detector also found
    (stimulated ones in a stimulated session), each on every contact: raw (median removed) and 150–250 Hz
    with any stimulus artefact filled first (as in the event browser). Dashed: detection; red: stimulus.
    ``idx`` gives the detections to draw instead (indices into the online detections)."""
    from .signal import fill_gap
    c = s.cfg["detection"]
    if idx is None:
        cand = example_candidates(s)
        pick = sorted(np.random.default_rng(seed).choice(cand, min(n, cand.size), replace=False)) if cand.size else []
    else:
        pick = list(idx)
    fig, ax = plt.subplots(1, 2 * len(pick), figsize=(5.2 * len(pick), 8.5), sharey=True, layout="constrained", squeeze=False)
    st = s.cfg["stimulation"]; b0, b1 = st.get("blank_ms", [-1.0, 5.0])
    fs = s.rec.fs; pad = 0.1
    for k, i in enumerate(pick):
        d = s.online.detections[i]
        tr, Y = raw_window(s, d - half_ms / 1000 - pad, d + half_ms / 1000 + pad)
        Yb = Y.copy()
        for x in s.online.stim_on[np.abs(s.online.stim_on - d) < half_ms / 1000 + pad]:
            j0 = int(np.searchsorted(tr, x + b0 / 1000)); j1 = int(np.searchsorted(tr, x + b1 / 1000 + 0.0003))
            fill_gap(Yb, j0, j1, int(fs / 1000), axis=1)
        Rb = ripple_band(Yb, fs, 150, 250, axis=-1)
        keep = (tr >= d - half_ms / 1000) & (tr <= d + half_ms / 1000)
        tm = (tr[keep] - d) * 1000
        Yk, Rk = Y[:, keep], Rb[:, keep]
        sr = LANE / max(np.median(np.percentile(np.abs(Yk[s.good]), 98, axis=1)), 1.0)
        sb = LANE / max(np.percentile(np.abs(Rk[s.good]), 99.5), 1.0) * 1.2
        a, b = ax[0, 2 * k], ax[0, 2 * k + 1]
        draw_lanes(a, tm, Yk, s, sr, mark=(c["online_contact"],), lw=0.4)
        draw_lanes(b, tm, Rk, s, sb, mark=(c["online_contact"],), lw=0.4, clip=2.0)
        for a_ in (a, b):
            a_.axvline(0, color=MARK, ls="--", lw=0.6); a_.set_xlabel("ms from the detection")
            if s.online.stimulated[i]:
                a_.axvline(s.online.stim_latency_ms[i], color=STIM, lw=0.8)
        state = "rest" if s.rest[s.at(d)] else "theta" if s.theta[s.at(d)] else "other state"
        a.set_title(f"#{i + 1} at {d - s.t[0]:.1f} s ({state}): raw, {LANE / sr:.0f} µV per lane", fontsize=8.5)
        b.set_title(f"150–250 Hz, {LANE / sb:.0f} µV per lane", fontsize=8.5)
    if pick:
        depth_ticks(ax[0, 0], s)
    fig.suptitle(f"{s.label}: online detections {', '.join(f'#{i + 1}' for i in pick)}, drawn at random among those also found by NSS 150–250 Hz "
                 f"({'stimulated' if s.online.stim_on.size else 'control'}); blue trace: the online contact", fontsize=10)
    return fig


def fig_ripple_examples_raw(sessions: list[Session], picks: list, half_ms: float = 100.0, uv_per_lane: float | None = None,
                            blank_ms: tuple[float, float] | None = None):
    """Raw traces only, sessions side by side: one column per session, one row per example (``picks[k]`` = indices
    into session k's online detections), every panel on the **same µV scale** and nothing clipped, so the ripples,
    sharp waves and what follows the stimulus compare directly between sessions. Each contact's median over the
    window is removed. The stimulus artefact (``blank_ms`` around each stimulus, default the config's blank) is
    left out (a gap, shaded) rather than filled: in the raw signal it is millivolts and would set the scale.
    ``uv_per_lane`` = the spacing between contacts in µV (default: the median 98th percentile of |raw| over all
    panels, outside the artefact)."""
    nrow = max(len(p) for p in picks)
    if blank_ms is None:
        blank_ms = tuple(sessions[0].cfg["stimulation"].get("blank_ms", [-1.0, 5.0]))
    cut_ = []
    for s, pick in zip(sessions, picks):
        col = []
        for i in pick:
            d = s.online.detections[i]
            tr, Y = raw_window(s, d - half_ms / 1000, d + half_ms / 1000)
            Y = Y.astype(float)
            stims = s.online.stim_on[np.abs(s.online.stim_on - d) < half_ms / 1000 + 0.01]
            for x in stims:
                Y[:, (tr >= x + blank_ms[0] / 1000) & (tr <= x + blank_ms[1] / 1000 + 0.0003)] = np.nan
            col.append(dict(i=i, d=d, tm=(tr - d) * 1000, Y=Y, stims=(stims - d) * 1000))
        cut_.append(col)
    if uv_per_lane is None:
        uv_per_lane = float(np.median([np.nanmedian(np.nanpercentile(np.abs(c["Y"][s.good]), 98, axis=1))
                                       for s, col in zip(sessions, cut_) for c in col]))
    sc = LANE / uv_per_lane
    fig, ax = plt.subplots(nrow, len(sessions), figsize=(3.0 * len(sessions), 6.2 * nrow), sharey=True, layout="constrained", squeeze=False)
    for k, (s, col) in enumerate(zip(sessions, cut_)):
        oc = s.cfg["detection"]["online_contact"]
        for r in range(nrow):
            a = ax[r, k]
            if r >= len(col):
                a.axis("off"); continue
            c = col[r]
            for j, n in enumerate(s.lay.names):
                a.plot(c["tm"], c["Y"][j] * sc + s.lay.z[j], color=MARK if n == oc else (INK if s.good[j] else FLAG), lw=0.4)
            a.axvline(0, color=MARK, ls="--", lw=0.6)
            for x in c["stims"]:
                a.axvspan(x + blank_ms[0], x + blank_ms[1], color=STIM, alpha=0.15, lw=0)
                a.axvline(x, color=STIM, lw=0.8)
            a.set_xlim(-half_ms, half_ms)
            state = "rest" if s.rest[s.at(c["d"])] else "theta" if s.theta[s.at(c["d"])] else "other"
            a.set_title((f"{s.label}\n" if r == 0 else "") + f"#{c['i'] + 1} at {c['d'] - s.t[0]:.1f} s ({state})", fontsize=8.5)
            if r == nrow - 1:
                a.set_xlabel("ms from the detection")
    for r in range(nrow):
        depth_ticks(ax[r, 0], sessions[0])
    fig.suptitle(f"Example ripples, raw, every session on one scale: {uv_per_lane:.0f} µV between contacts, nothing clipped "
                 f"(contact median removed).\nDashed blue: online detection; red: stimulus, its artefact "
                 f"({blank_ms[0]:g} to +{blank_ms[1]:g} ms, shaded) left out; blue trace: the online contact; orange: flagged contacts.",
                 fontsize=10)
    return fig


# ---------------------------------------------------------------- single units in detail

UNIT_WINDOWS = (("before", -60.0, -15.0), ("ripple", -15.0, 3.0), ("early after", 10.0, 50.0), ("late after", 50.0, 150.0))


def unit_waveforms(res: dict, sessions: list[Session], uid: int, n: int = 300, half_ms: float = 1.5, band=(300.0, 6000.0), seed: int = 0):
    """Up to ``n`` spikes of one unit drawn evenly over all sessions, 300–6000 Hz, on every contact the sort used:
    (time axis in ms, spikes × contacts × samples, session index of each spike, the contacts, each spike's time in
    its session in s from the session's start)."""
    from .signal import bandpass
    names = res["contacts"]
    sel = np.flatnonzero(res["unit"] == uid)
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(sel, min(n, sel.size), replace=False))
    fs = sessions[0].rec.fs; h = int(half_ms / 1000 * fs); pad = int(0.002 * fs)
    W, js, ts_ = [], [], []
    for k in sel:
        s = sessions[int(res["session"][k])]
        i = int(s.rec.index_of(res["time"][k]))
        if i - h - pad < 0 or i + h + pad >= s.rec.n:
            continue
        Y = bandpass(s.rec.block(i - h - pad, i + h + pad + 1, names).T, fs, *band, axis=-1)
        W.append(Y[:, pad:pad + 2 * h + 1]); js.append(int(res["session"][k])); ts_.append(float(res["time"][k] - s.t[0]))
    return np.arange(-h, h + 1) / fs * 1000, np.array(W), np.array(js), names, np.array(ts_)


def spike_shape(tm: np.ndarray, w: np.ndarray) -> dict:
    """Trough-to-peak (ms, trough to the following maximum) and half-width (ms, width of the trough at half
    its depth) of a mean waveform, interpolated to 1 µs."""
    t = np.linspace(tm[0], tm[-1], int((tm[-1] - tm[0]) * 1000) + 1)
    y = np.interp(t, tm, w)
    it = int(np.argmin(y)); ip = it + int(np.argmax(y[it:]))
    half = y[it] / 2
    a = it
    while a > 0 and y[a] < half: a -= 1
    b = it
    while b < y.size - 1 and y[b] < half: b += 1
    return dict(trough_to_peak_ms=float(t[ip] - t[it]), half_width_ms=float(t[b] - t[a]), trough_uV=float(y[it]), peak_uV=float(y[ip]))


def fig_unit_characteristics(res: dict, sessions: list[Session], uid: int):
    """One unit: its mean waveform on the peak contact and its neighbours (by depth), single spikes on the peak
    contact with the mean, trough-to-peak and half-width; ISI histogram (log time, refractory 2 ms marked) with
    the share of ISIs under 2 ms and of bursts (< 10 ms); autocorrelogram ±50 ms; spike amplitude through the
    recording (sessions shaded alternately); firing rate per session."""
    u = next(x for x in res["units"] if int(x["unit"]) == uid)
    tm, W, js, names, tsp = unit_waveforms(res, sessions, uid)
    M = W.mean(0); pk = int(np.argmax(np.ptp(M, 1)))
    z = np.array([sessions[0].lay.z[sessions[0].lay.index(n)] for n in names])
    order = np.argsort(-z); r = int(np.flatnonzero(order == pk)[0]); near = order[max(r - 4, 0):r + 5]
    shape = spike_shape(tm, M[pk])
    labels = [s.label for s in sessions]
    fig = plt.figure(figsize=(18, 4.2), layout="constrained")
    ax = fig.subplots(1, 6, gridspec_kw={"width_ratios": [1, 1.2, 1.2, 1.1, 1.8, 1.1]})
    sc = 1.0 / (np.ptp(M[pk]) or 1.0)
    for j in near:
        ax[0].plot(tm, M[j] * sc * 40 + z[j], color="k" if j == pk else "0.5", lw=1.2 if j == pk else 0.8)
    ax[0].set_yticks(z[near]); ax[0].set_yticklabels([f"{names[j]} · {z[j]:.0f}" for j in near], fontsize=6)
    ax[0].set_xlabel("ms"); ax[0].set_title(f"mean on nearby contacts\n({np.ptp(M[pk]):.0f} µV p-p on {names[pk]})", fontsize=8)
    for w in W[:120, pk]:
        ax[1].plot(tm, w, color="0.75", lw=0.3)
    ax[1].plot(tm, M[pk], color="k", lw=1.6)
    ax[1].set_title(f"{names[pk]}: trough-to-peak {shape['trough_to_peak_ms']:.2f} ms,\nhalf-width {shape['half_width_ms']:.2f} ms", fontsize=8)
    ax[1].set_xlabel("ms"); ax[1].set_ylabel("µV (300–6000 Hz)")
    isi = []
    for j in range(len(sessions)):
        t = np.sort(res["time"][(res["unit"] == uid) & (res["session"] == j)]); isi.append(np.diff(t) * 1000)
    isi = np.concatenate(isi)
    ax[2].hist(isi, np.logspace(0, 3.5, 60), color="0.3"); ax[2].set_xscale("log"); ax[2].axvline(2, color=STIM, lw=0.8)
    ax[2].set_xlabel("inter-spike interval (ms)")
    ax[2].set_title(f"ISIs < 2 ms: {np.mean(isi < 2):.1%}; in bursts (< 10 ms): {np.mean(isi < 10):.0%}", fontsize=8)
    lags = []
    for j in range(len(sessions)):
        t = np.sort(res["time"][(res["unit"] == uid) & (res["session"] == j)])
        for k in range(t.size):
            a, b = np.searchsorted(t, [t[k] - 0.05, t[k] + 0.05])
            d = (t[a:b] - t[k]) * 1000; lags.append(d[d != 0])
    lags = np.concatenate(lags) if lags else np.array([])
    ax[3].hist(lags, np.arange(-50, 51, 1), color="0.3"); ax[3].set_xlabel("lag (ms)"); ax[3].set_title("autocorrelogram", fontsize=8)
    off = 0.0
    for j, s in enumerate(sessions):
        if j % 2:
            ax[4].axvspan(off, off + s.duration / 60, color="0.93", lw=0)
        m = js == j
        ax[4].text(off + s.duration / 120, 0.98, s.label, transform=ax[4].get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
        if m.any():                                  # the sampled spikes at their time in the session
            ax[4].scatter(off + tsp[m] / 60, -W[m, pk].min(1), s=4, color="k", alpha=0.5)
        off += s.duration / 60
    ax[4].set_xlabel("minutes (sessions in order)"); ax[4].set_ylabel("trough depth (µV)"); ax[4].set_title("amplitude through the recording (sampled spikes)", fontsize=8)
    rates = list(u["rates"])
    ax[5].bar(range(len(labels)), rates, color=["0.6" if s.control else STIM for s in sessions])
    ax[5].set_xticks(range(len(labels))); ax[5].set_xticklabels(labels, rotation=45, fontsize=7); ax[5].set_ylabel("Hz")
    ax[5].set_title("firing rate per session", fontsize=8)
    kind = "wide (putative pyramidal)" if shape["trough_to_peak_ms"] >= 0.45 else "narrow (putative interneuron)"
    fig.suptitle(f"unit {uid}: {names[pk]}, {float(u['height_um']):.0f} µm above the tip, {float(u['firing_rate_hz']):.2f} Hz overall, "
                 f"SNR {float(u['snr']):.1f}, ISI violation ratio {float(u['isi_violations_ratio']):.2f} — {kind} spike", fontsize=10)
    shape.update(unit=uid, contact=names[pk], isi_lt2=float(np.mean(isi < 2)), burst_frac=float(np.mean(isi < 10)), kind=kind)
    return fig, shape


def _unit_trials(res, s, j, uid, times, pre_ms, post_ms):
    st = np.sort(res["time"][(res["unit"] == uid) & (res["session"] == j)])
    out = []
    for t0 in times:
        a, b = np.searchsorted(st, [t0 - pre_ms / 1000, t0 + post_ms / 1000]); out.append((st[a:b] - t0) * 1000)
    return out


def fig_unit_poststim(res: dict, sessions: list[Session], values: list[float], uid: int, pre_ms=150.0, post_ms=300.0, bin_ms=5.0,
                      nss_only: bool = False):
    """One unit around the online detections, one column per session (stimulated detections in stimulated
    sessions, all in the controls): raster (red tick = the stimulus) over its rate (5 ms bins, Hz), then the
    rate in each window of ``UNIT_WINDOWS`` per session with each stimulated session against the pooled
    controls (Mann–Whitney on per-detection rates). Spikes from 1 ms before to 5 ms after a stimulus were removed
    with the artefact (shaded), so the early window starts at +10 ms."""
    from scipy.stats import mannwhitneyu
    cols = series_colors(values)
    edges = np.arange(-pre_ms, post_ms + bin_ms, bin_ms); ctr = (edges[:-1] + edges[1:]) / 2
    fig = plt.figure(figsize=(2.7 * len(sessions) + 4, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, len(sessions) + 1, height_ratios=[1.6, 1], width_ratios=[1] * len(sessions) + [1.5])
    per = []
    ymax = 0
    rate_axes = []
    for j, (s, col) in enumerate(zip(sessions, cols)):
        from .features import det_mask
        mk = det_mask(s, "auto", nss_only)
        times = s.online.detections[mk]
        tr = _unit_trials(res, s, j, uid, times, pre_ms, post_ms)
        a = fig.add_subplot(gs[0, j]); b = fig.add_subplot(gs[1, j], sharex=a)
        for k, x in enumerate(tr):
            a.vlines(x, k, k + 0.8, color="k", lw=0.5)
        if s.online.stim_on.size:
            lat = s.online.stim_latency_ms[mk]
            a.scatter(lat, np.arange(len(lat)) + 0.4, marker="|", color=STIM, s=8, lw=0.8)
        a.set_ylim(0, max(len(tr), 1)); a.set_title(f"{s.label} ({len(tr)})\n{_nss_title(s)}", fontsize=8); a.axvline(0, color=MARK, lw=0.6, ls="--")
        h = np.histogram(np.concatenate(tr) if tr else [], edges)[0] / max(len(tr), 1) / (bin_ms / 1000)
        b.bar(ctr, h, width=bin_ms, color=col, lw=0); b.axvline(0, color=MARK, lw=0.6, ls="--")
        b.axvspan(3.4, 9.6, color=STIM, alpha=0.1, lw=0) if s.online.stim_on.size else None
        b.set_xlabel("ms from detection"); ymax = max(ymax, h.max()); rate_axes.append(b)
        per.append([np.array([np.sum((x >= w0) & (x < w1)) / ((w1 - w0) / 1000) for x in tr]) for _, w0, w1 in UNIT_WINDOWS])
        if j == 0:
            a.set_ylabel("detection"); b.set_ylabel("Hz")
    for b in rate_axes:
        b.set_ylim(0, ymax * 1.05)
    c = fig.add_subplot(gs[:, -1])
    ctrl = [j for j, s in enumerate(sessions) if not s.online.stim_on.size]
    for w, (name, w0, w1) in enumerate(UNIT_WINDOWS):
        cv = np.concatenate([per[j][w] for j in ctrl]) if ctrl else np.array([])
        for j, (s, col) in enumerate(zip(sessions, cols)):
            v = per[j][w]
            x = w + (j - (len(sessions) - 1) / 2) * 0.13
            c.errorbar(x, v.mean(), yerr=v.std() / np.sqrt(max(v.size, 1)), fmt="o", color=col, ms=4, capsize=2)
            if s.online.stim_on.size and cv.size >= 3 and v.size >= 3:
                c.text(x, v.mean() + v.std() / np.sqrt(v.size), _p_stars(mannwhitneyu(v, cv).pvalue).replace("n.s.", ""), ha="center", va="bottom", fontsize=7)
    c.set_xticks(range(len(UNIT_WINDOWS))); c.set_xticklabels([f"{n}\n{w0:+.0f}…{w1:+.0f} ms" for n, w0, w1 in UNIT_WINDOWS], fontsize=7.5)
    c.set_ylabel("rate (Hz, mean ± SEM over detections)"); c.set_title("per window; stars: against the controls", fontsize=8.5)
    for j, s in enumerate(sessions):
        c.plot([], [], "o", color=cols[j], label=s.label)
    c.legend(frameon=False, fontsize=7)
    u = next(x for x in res["units"] if int(x["unit"]) == uid)
    fig.suptitle(f"unit {uid} ({u['peak_contact']}, {float(u['height_um']):.0f} µm) around the online detections" + (NSS_ONLY_NOTE if nss_only else ""), fontsize=10)
    return fig, per


def fig_units_poststim_summary(res: dict, sessions: list[Session], values: list[float], uids: list[int], pre_ms=150.0, post_ms=300.0,
                               min_ctrl_spikes: int = 15, n_boot: int = 2000, seed: int = 0, nss_only: bool = False):
    """Every good unit, every window: its mean rate per session over its mean rate around the control detections
    in the same window (1 = like the controls; a drop shows below 1), with a 95 % bootstrap interval over
    detections. A unit enters a window only if it fired at least ``min_ctrl_spikes`` spikes there around the
    control detections; sparser units cannot show a change and are listed instead."""
    cols = series_colors(values)
    ctrl = [j for j, s in enumerate(sessions) if not s.online.stim_on.size]
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, len(UNIT_WINDOWS), figsize=(3.8 * len(UNIT_WINDOWS), 4.2), sharey=True, layout="constrained")
    trials = {}
    for uid in uids:
        for j, s in enumerate(sessions):
            trials[uid, j] = _unit_trials(res, s, j, uid, _auto_times(s, nss_only), pre_ms, post_ms)
    marks = ["o", "s", "^", "D", "v", "P", "X"]
    for w, (name, w0, w1) in enumerate(UNIT_WINDOWS):
        a = ax[w]; left_out = []; shown = 0
        for m_i, uid in enumerate(uids):
            counts = {j: np.array([np.sum((x >= w0) & (x < w1)) for x in trials[uid, j]], float) for j in range(len(sessions))}
            cc = np.concatenate([counts[j] for j in ctrl]) if ctrl else np.array([])
            if cc.sum() < min_ctrl_spikes:
                left_out.append(f"u{uid}"); continue
            base = cc.mean(); shown += 1
            off = (m_i - (len(uids) - 1) / 2) * 0.09
            ys = []
            for j, col in enumerate(cols):
                v = counts[j]
                if not v.size:
                    ys.append(np.nan); continue
                bs = rng.choice(v, (n_boot, v.size)).mean(1) / base
                lo, hi = np.percentile(bs, [2.5, 97.5]); y = v.mean() / base; ys.append(y)
                a.plot([j + off] * 2, [lo, hi], color=col, lw=1.1)
                a.plot(j + off, y, marker=marks[m_i % len(marks)], color=col, ms=5, ls="none", mec="k", mew=0.4)
            a.plot(np.arange(len(sessions)) + off, ys, color="0.6", lw=0.5, zorder=0)
        a.axhline(1, color="0.5", lw=0.8, ls="--")
        a.set_xticks(range(len(sessions))); a.set_xticklabels([f"{s.label}\n{len(trials[uids[0], j])}" for j, s in enumerate(sessions)], rotation=45, fontsize=7)
        a.set_title(f"{name}: {w0:+.0f} to {w1:+.0f} ms\n{shown} units" + (f"; too sparse: {', '.join(left_out)}" if left_out else ""), fontsize=8.5)
    for m_i, uid in enumerate(uids):
        ax[0].plot([], [], marker=marks[m_i % len(marks)], color="0.5", ls="none", mec="k", mew=0.4, label=f"unit {uid}")
    ax[0].legend(frameon=False, fontsize=7); ax[0].set_ylabel("rate / the controls' rate in the same window\n(95 % bootstrap over detections)")
    fig.suptitle("Good units around the online detections (stimulated ones in stimulated sessions), relative to the controls"
                 + (NSS_ONLY_NOTE if nss_only else " — " + "; ".join(f"{s.label} {_nss_title(s)}" for s in sessions)), fontsize=9)
    return fig


# ---------------------------------------------------------------- online against offline, as a diagram

def reference_events(s: Session, ref: str = "B") -> list[dict]:
    """The offline events to compare the online detector with: one method's events ("A"…"E"), or "consensus3":
    events found by at least three of the ripple methods A–D (pooled, spanning their union)."""
    if ref != "consensus3":
        return s.offline[ref]
    from .compare import pool
    return [dict(start=c["start"], end=c["end"], peak=c["t"]) for c in pool({m: s.offline[m] for m in "ABCD"}, np.array([]))
            if len(c["methods"] & set("ABCD")) >= 3]


def online_offline_categories(s: Session, ref: str = "B", refractory_ms: float | None = None) -> dict:
    """Every online detection and every reference event sorted into: both (matched), online only, and missed
    (reference events with no online detection), the misses split into those inside the detector's
    refractory period after a detection (it could not fire) and those while it was free."""
    from .compare import match_online
    c = s.cfg["detection"]
    ev = reference_events(s, ref)
    di, hit = match_online(s.online.detections, ev, c.get("match_before_ms", 20.0), c.get("match_after_ms", 20.0))
    refr = refractory_ms if refractory_ms is not None else float(s.online.detector_params.get("refr_time", 140.0))
    det = s.online.detections
    busy = np.zeros(len(ev), bool)
    for k, e in enumerate(ev):
        j = np.searchsorted(det, e["start"]) - 1
        busy[k] = j >= 0 and (e["start"] - det[j]) * 1000 <= refr
    return dict(events=ev, det_matched=di >= 0, ev_hit=hit, ev_busy=busy & ~hit, ev_free=~busy & ~hit, refr_ms=refr)


def fig_online_offline_diagram(sessions: list[Session], ref: str = "B", contact: str | None = None):
    """Top: one bar per session, laid out like a Venn diagram: online detections the reference does not have
    (online only), events both found, and reference events the online detector missed, split by whether the
    detector was in its refractory period. Bottom, pooled over sessions: the reference events' peak ripple-band
    z on the online contact, caught against missed; the online detections' ripple-band peak, confirmed against
    online only; and the share of each group at rest."""
    contact = contact or sessions[0].cfg["detection"]["online_contact"]
    name = {"B": "NSS 150–250 Hz", "A": "NSS 120–200 Hz", "C": "consensus trace", "D": "laminar", "E": "sharp wave first",
            "consensus3": "≥ 3 offline ripple methods"}[ref]
    C = [online_offline_categories(s, ref) for s in sessions]
    colors = dict(online="#D55E00", both="#7B5EA7", busy="#9ecae1", free="#0072B2")
    fig = plt.figure(figsize=(15, 3.2 + 0.55 * len(sessions)), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[0.55 * len(sessions) + 0.8, 3.2])
    a = top.subplots()
    for k, (s, c) in enumerate(zip(sessions, C)):
        n_on = int((~c["det_matched"]).sum()); n_both = int(c["ev_hit"].sum()); n_busy = int(c["ev_busy"].sum()); n_free = int(c["ev_free"].sum())
        y = len(sessions) - 1 - k; x = 0.0
        for key, n in (("online", n_on), ("both", n_both), ("busy", n_busy), ("free", n_free)):
            if n:
                a.barh(y, n, left=x, color=colors[key], height=0.7, edgecolor="white", lw=0.6)
                if n >= 4:
                    a.text(x + n / 2, y, str(n), ha="center", va="center", fontsize=7.5, color="white" if key != "busy" else "k")
            x += n
        n_det = len(c["det_matched"]); n_ev = len(c["events"])
        a.text(x + 2, y, f"{n_both / max(n_det, 1):.0%} of online confirmed, {n_both / max(n_ev, 1):.0%} of {name} caught",
               va="center", fontsize=7.5)
    a.set_yticks(range(len(sessions))); a.set_yticklabels([s.label + (" (control)" if not s.online.stim_on.size else "") for s in sessions][::-1], fontsize=8)
    a.set_xlabel("events"); a.spines["left"].set_visible(False)
    for key, lab in (("online", "online only (not in the reference)"), ("both", "found by both"),
                     ("busy", f"missed, detector refractory (≤ {C[0]['refr_ms']:.0f} ms after a detection)"), ("free", "missed, detector free")):
        a.barh(0, 0, color=colors[key], label=lab)
    a.legend(frameon=False, fontsize=7.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    a.set_xlim(0, max(len(c["det_matched"]) + int((c["ev_busy"] | c["ev_free"]).sum()) for c in C) * 1.45)
    top.suptitle(f"Online Ripple Detector against {name}", fontsize=10, y=1.08)
    b = bot.subplots(1, 3)
    zc, zm, oc, oo, st = [], [], [], [], {k: [] for k in ("both", "online only", "missed (free)")}
    for s, c in zip(sessions, C):
        j = s.lay.index(contact)
        if not s.good[j]:
            continue
        zz = (s.E[j] - s.cen[j]) / s.mad[j]
        w = int(0.01 * s.fs)
        pk = lambda t0, t1: float(zz[max(int(s.at(t0)) - w, 0):int(s.at(t1)) + w + 1].max())
        for e, h, f in zip(c["events"], c["ev_hit"], c["ev_free"]):
            (zc if h else zm if f else []).append(pk(e["start"], e["end"]))
            if h: st["both"].append(s.rest[s.at(e["peak"])])
            elif f: st["missed (free)"].append(s.rest[s.at(e["peak"])])
        for d, m in zip(s.online.detections, c["det_matched"]):
            (oc if m else oo).append(pk(d - 0.015, d + 0.003))
            if not m: st["online only"].append(s.rest[s.at(d)])
    bins = np.linspace(0, np.percentile(zc + zm + oc + oo or [1], 99), 40)
    b[0].hist(zc, bins, color=colors["both"], alpha=0.6, density=True, label=f"caught ({len(zc)})")
    b[0].hist(zm, bins, color=colors["free"], alpha=0.6, density=True, label=f"missed, detector free ({len(zm)})")
    b[0].set_xlabel(f"peak 150–250 Hz z on {contact} during the event"); b[0].set_title(f"{name} events", fontsize=9); b[0].legend(frameon=False, fontsize=7)
    b[1].hist(oc, bins, color=colors["both"], alpha=0.6, density=True, label=f"confirmed ({len(oc)})")
    b[1].hist(oo, bins, color=colors["online"], alpha=0.6, density=True, label=f"online only ({len(oo)})")
    b[1].set_xlabel(f"peak 150–250 Hz z on {contact}, −15 to +3 ms"); b[1].set_title("online detections", fontsize=9); b[1].legend(frameon=False, fontsize=7)
    keys = list(st)
    b[2].bar(range(3), [100 * np.mean(st[k]) if st[k] else 0 for k in keys], color=[colors["both"], colors["online"], colors["free"]])
    b[2].set_xticks(range(3)); b[2].set_xticklabels([f"{k}\n({len(st[k])})" for k in keys], fontsize=8); b[2].set_ylabel("% at rest")
    b[2].set_title("behavioural state", fontsize=9)
    for x in b[:2]:
        x.set_ylabel("density")
    return fig, C


def agreement_matrix(s: Session, ref: str = "B", tol_ms: float = 20.0) -> np.ndarray:
    """2 × 2 counts, rows = reference found / not, columns = online detected / not:
    [[both, reference only], [online only, neither]]. The first three cells are those of
    ``online_offline_categories``; *neither* counts the candidate events of the other offline methods (pooled)
    that overlap no reference event and no online detection (± tol_ms)."""
    from .compare import pool
    c = online_offline_categories(s, ref)
    both = int(c["ev_hit"].sum()); ref_only = int((~c["ev_hit"]).sum()); on_only = int((~c["det_matched"]).sum())
    others = {m: s.offline[m] for m in "ABCDE" if m != ref}
    ev = c["events"]; det = s.online.detections; tol = tol_ms / 1000
    neither = 0
    for cl in pool(others, np.array([])):
        a, b = cl["start"] - tol, cl["end"] + tol
        if any(e["start"] <= b and e["end"] >= a for e in ev):
            continue
        if det.size and np.any((det >= a) & (det <= b)):
            continue
        neither += 1
    return np.array([[both, ref_only], [on_only, neither]])


def _kappa(M: np.ndarray) -> float:
    n = M.sum()
    if not n:
        return float("nan")
    po = (M[0, 0] + M[1, 1]) / n
    pe = (M[0].sum() * M[:, 0].sum() + M[1].sum() * M[:, 1].sum()) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def fig_agreement_matrices(sessions: list[Session], ref: str = "B"):
    """One 2 × 2 matrix per session and for the controls and the stimulated sessions pooled: reference (rows)
    against the online detector (columns), counts with row percentages, the online detector's sensitivity
    (both / reference events) and precision (both / online detections) against the reference, and Cohen's κ."""
    name = {"B": "NSS 150–250 Hz", "consensus3": "≥ 3 offline methods"}.get(ref, ref)
    Ms = [agreement_matrix(s, ref) for s in sessions]
    groups = [(s.label + (" (control)" if not s.online.stim_on.size else ""), M) for s, M in zip(sessions, Ms)]
    cm = [M for s, M in zip(sessions, Ms) if not s.online.stim_on.size]; sm = [M for s, M in zip(sessions, Ms) if s.online.stim_on.size]
    if cm: groups.append(("controls pooled", np.sum(cm, 0)))
    if sm: groups.append(("stimulated pooled", np.sum(sm, 0)))
    n = len(groups); nc = min(n, 4); nr = -(-n // nc)
    fig, ax = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.5 * nr), layout="constrained", squeeze=False)
    for a, (lab, M) in zip(ax.flat, groups):
        R = M / np.maximum(M.sum(1, keepdims=True), 1)
        a.imshow(R, cmap="Purples", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{M[i, j]}\n{R[i, j]:.0%}", ha="center", va="center", fontsize=10, color="w" if R[i, j] > 0.55 else "k")
        a.set_xticks([0, 1]); a.set_xticklabels(["online\ndetected", "online\nnot detected"], fontsize=8)
        a.set_yticks([0, 1]); a.set_yticklabels([f"{name}\nfound", f"{name}\nnot found"], fontsize=8)
        sens = M[0, 0] / max(M[0].sum(), 1); prec = M[0, 0] / max(M[:, 0].sum(), 1)
        a.set_title(f"{lab}\nsensitivity {sens:.0%}, precision {prec:.0%}, κ {_kappa(M):.2f}", fontsize=8.5)
    for a in ax.flat[n:]:
        a.set_visible(False)
    fig.suptitle(f"Online detector against {name}: rows = {name}, columns = online; % of each row. "
                 f"'not found / not detected' = candidate events of the other offline methods that neither flagged", fontsize=9)
    return fig, dict(zip([g[0] for g in groups], [g[1] for g in groups]))


REF_NAMES = {"A": "NSS 120–200 Hz", "B": "NSS 150–250 Hz", "C": "consensus trace", "D": "laminar", "E": "sharp wave first",
             "consensus3": "≥ 3 ripple methods"}


def fig_online_offline_bars(sessions: list[Session], refs=("A", "B", "C", "D", "E", "consensus3"), ncols: int = 3):
    """The online detector against each offline algorithm: one panel per algorithm, one bar per session, laid
    out like a Venn diagram (online only | both | missed while the detector was refractory | missed while free).
    Headline: the share of the algorithm's events the online detector caught, all sessions pooled, with the
    controls and the stimulated sessions below it."""
    colors = dict(online="#D55E00", both="#7B5EA7", busy="#9ecae1", free="#0072B2")
    cats = {r: [online_offline_categories(s, r) for s in sessions] for r in refs}
    xmax = max(len(c["det_matched"]) + int((c["ev_busy"] | c["ev_free"]).sum()) for r in refs for c in cats[r])
    nr = -(-len(refs) // ncols)
    fig, ax = plt.subplots(nr, ncols, figsize=(5.6 * ncols, (0.42 * len(sessions) + 1.6) * nr), sharex=True, layout="constrained", squeeze=False)
    ctl = np.array([not s.online.stim_on.size for s in sessions])
    for a, r in zip(ax.flat, refs):
        C = cats[r]
        for k, c in enumerate(C):
            y = len(sessions) - 1 - k; x = 0.0
            for key, n in (("online", int((~c["det_matched"]).sum())), ("both", int(c["ev_hit"].sum())),
                           ("busy", int(c["ev_busy"].sum())), ("free", int(c["ev_free"].sum()))):
                if n:
                    a.barh(y, n, left=x, color=colors[key], height=0.72, edgecolor="white", lw=0.5)
                    if n >= 6:
                        a.text(x + n / 2, y, str(n), ha="center", va="center", fontsize=7, color="k" if key == "busy" else "white")
                x += n
            a.text(x + 1.5, y, f"{c['ev_hit'].mean():.0%}" if len(c["events"]) else "–", va="center", fontsize=7.5)
        hit = lambda m: (sum(int(c["ev_hit"].sum()) for c, k in zip(C, m) if k), sum(len(c["events"]) for c, k in zip(C, m) if k))
        h_all, n_all = hit(np.ones(len(C), bool)); h_c, n_c = hit(ctl); h_s, n_s = hit(~ctl)
        prec = sum(int(c["det_matched"].sum()) for c in C) / max(sum(len(c["det_matched"]) for c in C), 1)
        a.set_title(f"{REF_NAMES.get(r, r)}: {h_all / max(n_all, 1):.0%} caught\n"
                    f"controls {h_c / max(n_c, 1):.0%} ({h_c}/{n_c}), stimulated {h_s / max(n_s, 1):.0%} ({h_s}/{n_s}); "
                    f"{prec:.0%} of online detections confirmed", fontsize=8.5)
        a.set_yticks(range(len(sessions))); a.set_yticklabels([s.label for s in sessions][::-1], fontsize=7.5)
        a.spines["left"].set_visible(False); a.set_xlim(0, xmax * 1.12)
    for a in ax.flat[len(refs):]:
        a.set_visible(False)
    for a in ax[-1]:
        a.set_xlabel("events")
    for key, lab in (("online", "online only"), ("both", "found by both"), ("busy", f"missed, detector refractory (≤ {cats[refs[0]][0]['refr_ms']:.0f} ms)"),
                     ("free", "missed, detector free")):
        ax[0, 0].barh(0, 0, color=colors[key], label=lab)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Online Ripple Detector against each offline algorithm (number at the end of a bar: % of that session's events caught)", fontsize=10, y=1.08)
    return fig, cats
