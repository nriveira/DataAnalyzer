"""Theta CSD from the probe geometry (was notebooks/theta_csd.ipynb).

Generated from the notebook: each step below is one of its code cells, kept as it was, with the markdown
before it as the docstring. `_st` carries every variable from step to step (_st.name), and the UPPER_CASE
settings come from the config's [params] (_st._params). `run(cfg, out)` runs every step and saves each figure.

The notebook's introduction:

> **Do not use the CSD results in this notebook.** With this kernel the estimate is close to the mean-centred LFP (r = 0.96–0.97 at the theta trough), and it spreads a localised current along the whole probe, so the upper stripes and the sink–source crossing are not measured currents. The colour map is also reversed: sinks are drawn red, not blue as written below. See `where_in_hippocampus.ipynb`.

# Theta CSD from the probe geometry

A current source density profile says where along the probe current enters and leaves the tissue, which makes it
independent of the reference and of anything volume-conducted. During theta in dorsal CA1 it has a known shape: a strong
sink in *stratum lacunosum-moleculare* near the fissure (entorhinal input), and return sources and rhythmic currents
around *s. pyramidale* and *s. radiatum*.

**Why the geometry matters.** The A1x32-Poly2 is one line of 32 contacts in a **zigzag**: each contact is 25 µm deeper than
the last and 43 µm to the side of it. A second difference along the sequence assumes they all lie on a straight line,
so any difference between the left and right contacts becomes a checkerboard; a CSD of each column alone is free of that
but throws away half the depth sampling (50 µm). Here the contacts are used **together at their true (x, depth)
positions**: a kernel CSD (kCSD; Potworowski et al. 2012). The tissue is modelled as a smooth sum of Gaussian current
sources around the probe, the potential each would produce at every contact is computed from the real distance
to that contact, and the sources are fitted to the recorded LFP with ridge regression. So:

- the 43 µm offset is in the forward model, and the output has 25 µm depth sampling;
- a left-out contact is simply absent, nothing is interpolated into the data;
- a free constant over the contacts absorbs whatever is shared through the reference;
- sources extend beyond the probe, so a far generator is not forced onto the end contacts;
- the smoothing is not a free choice: source widths and the ridge are set by **leave-one-contact-out** prediction, which
  also shows which contacts the model cannot predict (a gain error or a bad contact).

The fit from each column alone is kept as a check: real laminar currents appear in both.

**High-amplitude theta.** Stretches where the theta envelope on the largest-theta contact is in its top `TOP_FRAC` for at
least `MIN_CYCLES` cycles; each trough of the reference there is one cycle. Cycles with an outlying deflection on any
contact are dropped, and every map is split into odd and even cycles to show how repeatable it is. Conductivity is not
applied, so values are relative (µV/mm²), sinks negative.
"""
from __future__ import annotations

from . import common, config  # noqa: F401  (common puts DataAnalyzer on the path)
from .common import plt, State, run_steps  # noqa: F401

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
from dataanalyzer import io as dio, probe as pr, swr, channels as chq

STEPS = []


@STEPS.append
def s01_settings(_st):
    """## 1. Settings

All eight 10-31 recordings on the raw branch (Record Node 110: Channel Map only). `exclude` adds contacts to those the channel
check flags: from 13:16 on the group at 575–700 µm carries large coupled events that are not a field (they correlate at ≥ 0.98
with an abrupt edge below them), so they are left out and the CSD has a gap there. `pyr` is the contact offline ripples are
detected on in section 7: the presumed *s. pyramidale*, except at 11:39, where it is a contact in the dense spiking at the tip."""
    BASE = _st._params['BASE']
    COUPLED = _st._params['COUPLED']
    RECORDINGS = _st._params['RECORDINGS']
    PAIR = _st._params['PAIR']   # the two compared in section 6: before and after the turn
    FS_TARGET = _st._params['FS_TARGET']
    THETA = _st._params['THETA']
    LFP_BAND = _st._params['LFP_BAND']               # what is averaged over the cycle, so the theta waveform keeps its shape
    TOP_FRAC = _st._params['TOP_FRAC']                      # high amplitude = the envelope in this top fraction
    MIN_CYCLES = _st._params['MIN_CYCLES']                       # ...for at least this many cycles
    HALF_MS = _st._params['HALF_MS']                      # shown around the trough: about a cycle either side
    MAX_GAP_UM = _st._params['MAX_GAP_UM']                   # neighbours further apart than this in a column are not differentiated across
    OUTLIER_MAD = _st._params['OUTLIER_MAD']                    # a cycle whose peak-to-peak on any contact exceeds median + this × MAD is dropped
    N_BOOT = _st._params['N_BOOT']
    SEED = _st._params['SEED']
    _st.keep(locals())


@STEPS.append
def s02_probe_and_csd(_st):
    """## 2. Probe and CSD

`forward` is the potential at a contact from a unit Gaussian source (widths `Rz` in depth, `Rl` sideways), by quadrature
over the source, with the contact's radius as the closest approach. `fit` builds the linear operator from the contacts'
LFP to the CSD on the probe axis (x = 21.5 µm), on a 25 µm grid. Output more than `MASK_UM` from any contact used is
blank, so a hole in the probe stays a hole. Values are −∇²φ with conductivity left out, in µV/mm², sinks negative."""
    FS_TARGET, RECORDINGS = _st.FS_TARGET, _st.RECORDINGS
    from numpy.polynomial.hermite_e import hermegauss

    def bp(X, band, fs, order=3):
        return sosfiltfilt(butter(order, band, btype="band", fs=fs, output="sos"), X, axis=-1)

    AXIS_X = _st._params['AXIS_X']
    CONTACT_R_UM = _st._params['CONTACT_R_UM']                   # 177 µm² sites
    MASK_UM = _st._params['MASK_UM']
    RZ_GRID = _st._params['RZ_GRID']   # source width in depth, µm
    RL_GRID = _st._params['RL_GRID']        # source width sideways, µm
    LAMBDAS = np.logspace(-6, -1, 16)    # ridge, relative to the mean diagonal of the kernel
    ZC = np.arange(-200.0, 976.0, 25.0)  # source centres in depth: beyond both ends of the probe

    def nodes(n):
        u, w = hermegauss(n)
        return u, w / w.sum()

    def forward(xz, Rz, Rl):
        """(contacts, sources): potential (µV for unit charge in µV·mm units) at positions xz of Gaussian sources of unit integral."""
        xc = AXIS_X + np.array([-1.0, -0.5, 0.0, 0.5, 1.0]) * max(Rl, 43.0)
        cx, cz = np.meshgrid(xc, ZC, indexing="ij"); cx, cz = cx.ravel(), cz.ravel()
        ux, wx = nodes(5); uz, wz = nodes(9)
        px, py, pz = np.meshgrid(ux * Rl, ux * Rl, uz * Rz, indexing="ij")
        wt = (wx[:, None, None] * wx[None, :, None] * wz[None, None, :]).ravel()
        px, py, pz = px.ravel(), py.ravel(), pz.ravel()
        B = np.empty((xz.shape[0], cx.size))
        for i, (x, z) in enumerate(xz):
            r = np.sqrt((x - (cx[:, None] + px)) ** 2 + py ** 2 + (z - (cz[:, None] + pz)) ** 2)
            B[i] = (wt / (np.maximum(r, CONTACT_R_UM) / 1000.0)).sum(1)       # 1 / r, r in mm
        return B, cx, cz

    def density(grid, cx, cz, Rz, Rl):
        """(grid, sources): source density on the probe axis, per mm³, times 4π so the output is −∇²φ."""
        n = 1.0 / ((2 * np.pi) ** 1.5 * Rl ** 2 * Rz) * 1e9
        return 4 * np.pi * n * np.exp(-0.5 * ((AXIS_X - cx[None, :]) / Rl) ** 2 - 0.5 * ((grid[:, None] - cz[None, :]) / Rz) ** 2)

    def ridge(B, lam):
        """(contacts × sources) with a free constant over the contacts: returns Bᵀ H (K + λ)⁻¹ H and the inverse used."""
        n = B.shape[0]; H = np.eye(n) - 1.0 / n
        K = H @ (B @ B.T) @ H
        K = K / (np.trace(K) / n)
        scale = np.sqrt(np.trace(H @ (B @ B.T) @ H) / n)
        inv = np.linalg.inv(K + lam * np.eye(n))
        return (B.T / scale) @ H @ inv @ H / scale, H @ inv @ H, K

    def loo(B, lam, Y):
        """Leave-one-contact-out residuals of Y (contacts, ...), centred over the contacts."""
        _, G, _ = ridge(B, lam)
        d = np.diag(G)
        Yc = Y - Y.mean(0)
        return (G @ Yc) / d[(...,) + (None,) * (Y.ndim - 1)], Yc

    def choose(xz, Y):
        best = None
        for Rz in RZ_GRID:
            for Rl in RL_GRID:
                B, cx, cz = forward(xz, Rz, Rl)
                for lam in LAMBDAS:
                    res, Yc = loo(B, lam, Y)
                    r2 = 1 - (res ** 2).sum() / (Yc ** 2).sum()
                    if best is None or r2 > best["r2"]:
                        best = dict(Rz=Rz, Rl=Rl, lam=lam, r2=r2)
        return best

    def choose_shared(sets):
        """One kernel for several recordings, so their maps are comparable: the best summed left-out R²."""
        best = None
        for Rz in RZ_GRID:
            for Rl in RL_GRID:
                Bs = [forward(xz, Rz, Rl)[0] for xz, _ in sets]
                for lam in LAMBDAS:
                    r2 = 0.0
                    for B, (_, Y) in zip(Bs, sets):
                        res, Yc = loo(B, lam, Y)
                        r2 += 1 - (res ** 2).sum() / (Yc ** 2).sum()
                    if best is None or r2 > best["r2"]:
                        best = dict(Rz=Rz, Rl=Rl, lam=lam, r2=r2)
        best["r2"] /= len(sets)
        return best

    def operator(xz, hp, grid=None):
        grid = GRID if grid is None else grid
        B, cx, cz = forward(xz, hp["Rz"], hp["Rl"])
        A, _, _ = ridge(B, hp["lam"])
        M = density(grid, cx, cz, hp["Rz"], hp["Rl"]) @ A
        far = np.abs(grid[:, None] - xz[:, 1][None, :]).min(1) > MASK_UM
        M[far] = np.nan
        return M

    def load(rec):
        ts = dio.load(rec["path"], stream=rec["stream"])
        layout = pr.auto_probe(ts.source, len(ts.headstage_channels())).layout(ts.names, ts.channel_info, ts.units)
        by = sorted(layout["contacts"], key=lambda c: -c["y_um"])
        names = [c["name"] for c in by]
        z = np.array([c["y_um"] for c in by], float)
        col = np.array([c["column"] for c in by])
        q = chq.channel_quality(ts, layout)
        bad = sorted(set(q.get("auto") or {}) | set(rec["exclude"]))
        t, X, fs = swr.decimated(ts, names, FS_TARGET)
        X = np.asarray(X, float)
        good = ~np.isin(names, bad)
        print(f"{rec['label']}: {ts.duration:.0f} s; columns at x = {sorted({c['x_um'] for c in by})} µm, {(col == 0).sum()} + {(col == 1).sum()} contacts, "
              f"{np.median(np.diff(z[col == 0][::-1])):.0f} µm apart, offset {abs(z[col == 0].min() - z[col == 1].min()):.0f} µm; "
              f"left out: {', '.join(bad) or 'none'}")
        return dict(rec, ts=ts, names=names, z=z, col=col, bad=bad, good=good, t=t, X=X, fs=fs)

    S = [load(r) for r in RECORDINGS]
    GRID = np.arange(0.0, 800.0, 25.0)

    fig, ax = plt.subplots(1, len(S), figsize=(3.2 * len(S), 6), sharey=True, layout="constrained", squeeze=False)
    for a, s in zip(ax[0], S):
        x = np.where(s["col"] == 0, 0, 43)
        a.scatter(x[s["good"]], s["z"][s["good"]], marker="s", s=30, c=np.array(["C0", "C1"])[s["col"][s["good"]]])
        a.scatter(x[~s["good"]], s["z"][~s["good"]], marker="s", s=30, facecolors="none", edgecolors="C3")
        a.set_xlim(-40, 90); a.set_xlabel("x (µm)"); a.set_title(f"{s['label']}: blue / orange = the two columns,\nred = left out", fontsize=9)
    ax[0, 0].set_ylabel("height above tip (µm)")
    _st.keep(locals())


@STEPS.append
def s03_does_it_recover_a_known_current(_st):
    """### Does it recover a known current?

A synthetic sink and source at known heights, put through the forward model at the real contact positions, with a 10 %
random gain error on each contact and a 200 µV constant. The full fit against a plain second difference along the sequence."""
    AXIS_X, GRID, S, ax, choose, density = _st.AXIS_X, _st.GRID, _st.S, _st.ax, _st.choose, _st.density
    forward, operator = _st.forward, _st.operator
    s0 = S[-1]
    xz0 = np.c_[np.where(s0["col"] == 0, 0.0, 43.0), s0["z"]]
    rng_t = np.random.default_rng(1)
    Bt, cxt, czt = forward(xz0, 50.0, 150.0)
    i_sink = np.argmin(np.abs(cxt - AXIS_X) + np.abs(czt - 100.0)); i_src = np.argmin(np.abs(cxt - AXIS_X) + np.abs(czt - 400.0))
    q = np.zeros(cxt.size); q[i_sink] = -1.0; q[i_src] = 0.6
    truth = density(GRID, cxt, czt, 50.0, 150.0) @ q
    phi = Bt @ q; phi = phi / np.abs(phi).max() * 300.0; truth = truth * 300.0 / np.abs(Bt @ q).max()
    phi_e = phi * (1 + 0.1 * rng_t.standard_normal(phi.size)) + 200.0
    hp_t = choose(xz0, phi_e[:, None])
    est = (operator(xz0, hp_t) @ phi_e[:, None])[:, 0]
    o_ = np.argsort(xz0[:, 1]); pz = xz0[o_, 1]; pv = phi_e[o_]
    nv = np.full(pv.size, np.nan); nv[1:-1] = -(pv[:-2] - 2 * pv[1:-1] + pv[2:]) / 0.025 ** 2
    okg = np.isfinite(est)
    print(f"truth: sink at 100 µm, source at 400 µm. kernel fit: sink at {GRID[np.nanargmin(est)]:.0f} µm, source at {GRID[np.nanargmax(est)]:.0f} µm, r = {np.corrcoef(est[okg], truth[okg])[0, 1]:.2f}. "
          f"Sequence second difference: sink at {pz[np.nanargmin(nv)]:.0f} µm, source at {pz[np.nanargmax(nv)]:.0f} µm, r = {np.corrcoef(nv[1:-1], truth[o_][1:-1] if truth.size == nv.size else np.interp(pz[1:-1], GRID, truth))[0, 1]:.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 5), sharey=True, layout="constrained")
    ax[0].plot(truth, GRID, "k", label="truth"); ax[0].plot(est, GRID, color="C3", label="kernel fit"); ax[0].legend(frameon=False); ax[0].set_ylabel("height above tip (µm)"); ax[0].set_xlabel("µV/mm²")
    ax[1].plot(nv, pz, color="C0", lw=0.8, label="sequence second difference"); ax[1].plot(truth, GRID, "k"); ax[1].legend(frameon=False); ax[1].set_xlabel("µV/mm²")
    _st.keep(locals())


@STEPS.append
def s04_high_amplitude_theta_cycles(_st):
    """## 3. High-amplitude theta cycles

The reference is the good contact with the largest theta. Top: its envelope over the recording with the threshold and the
stretches used. Bottom: 3 s of the strongest stretch on every good contact."""
    HALF_MS, LFP_BAND, MIN_CYCLES, OUTLIER_MAD, S, SEED = _st.HALF_MS, _st.LFP_BAND, _st.MIN_CYCLES, _st.OUTLIER_MAD, _st.S, _st.SEED
    THETA, TOP_FRAC, a, ax, bp, s = _st.THETA, _st.TOP_FRAC, _st.a, _st.ax, _st.bp, _st.s
    rng = np.random.default_rng(SEED)

    def theta_cycles(s):
        fs = s["fs"]
        th = bp(s["X"], THETA, fs)
        gi = np.flatnonzero(s["good"])
        amp = np.median(np.abs(hilbert(th[gi], axis=-1)), 1)
        ref = int(gi[np.argmax(amp)])
        env = np.abs(hilbert(th[ref]))
        env_s = np.convolve(env, np.ones(int(0.25 * fs)) / int(0.25 * fs), "same")
        thr = np.quantile(env_s, 1 - TOP_FRAC)
        hi = env_s >= thr
        d = np.diff(hi.astype(int)); a = np.flatnonzero(d == 1) + 1; b = np.flatnonzero(d == -1) + 1
        if hi[0]: a = np.insert(a, 0, 0)
        if hi[-1]: b = np.append(b, hi.size)
        fc = np.mean(THETA)
        keep = (b - a) >= MIN_CYCLES / fc * fs
        y = th[ref]
        troughs = []
        for i0, i1 in zip(a[keep], b[keep]):
            seg = np.arange(max(i0, 1), min(i1, y.size - 1))
            tr = seg[(y[seg] < y[seg - 1]) & (y[seg] <= y[seg + 1])]
            troughs += list(tr)
        w = int(HALF_MS / 1000 * fs)
        troughs = np.array([i for i in troughs if i - w >= 0 and i + w < y.size])
        freq = fs / np.median(np.diff(troughs)[np.diff(troughs) < fs / 4])
        L = bp(s["X"], LFP_BAND, fs)
        cyc = np.array([L[:, i - w:i + w + 1] for i in troughs])
        pp = np.ptp(cyc[:, s["good"]], 2)
        med = np.median(pp, 0); mad = 1.4826 * np.median(np.abs(pp - med), 0)
        ok = (pp <= med + OUTLIER_MAD * mad).all(1)
        s.update(th=th, ref=ref, env=env_s, thr=thr, hi=hi, epochs=np.c_[a[keep], b[keep]], troughs=troughs[ok], cyc=cyc[ok],
                 tm=np.arange(-w, w + 1) / fs * 1000, freq=freq, L=L)
        print(f"{s['label']}: reference {s['names'][ref]} ({s['z'][ref]:.0f} µm); {keep.sum()} stretches, {(b - a)[keep].sum() / fs:.0f} s; "
              f"{ok.sum()} of {ok.size} cycles kept; theta at {freq:.1f} Hz; envelope threshold {thr:.0f} µV")

    for s in S:
        theta_cycles(s)

    fig, ax = plt.subplots(len(S), 1, figsize=(14, 2.2 * len(S)), layout="constrained", squeeze=False)
    for a, s in zip(ax[:, 0], S):
        tt = s["t"] - s["t"][0]; st = max(1, tt.size // 5000)
        a.plot(tt[::st], s["env"][::st], color="C0", lw=0.7); a.axhline(s["thr"], color="k", ls="--", lw=0.8)
        a.fill_between(tt[::st], 0, s["env"].max(), where=s["hi"][::st], color="C1", alpha=0.2, lw=0)
        a.set_ylabel("theta envelope (µV)"); a.set_title(f"{s['label']}: {s['names'][s['ref']]}", loc="left", fontsize=10)
    ax[-1, 0].set_xlabel("time from the start of the recording (s)")

    fig, ax = plt.subplots(1, len(S), figsize=(8 * len(S), 8), sharey=True, layout="constrained", squeeze=False)
    for a, s in zip(ax[0], S):
        i0, i1 = s["epochs"][int(np.argmax(s["epochs"][:, 1] - s["epochs"][:, 0]))]
        c = (i0 + i1) // 2; h = int(1.5 * s["fs"])
        sl = slice(max(c - h, 0), c + h)
        tt = s["t"][sl] - s["t"][sl.start]
        sc = 25 / max(np.percentile(np.abs(s["L"][s["good"]][:, sl] - np.median(s["L"][s["good"]][:, sl], 1, keepdims=True)), 99.5), 1)
        for j in np.flatnonzero(s["good"]):
            a.plot(tt, (s["L"][j, sl] - np.median(s["L"][j, sl])) * sc + s["z"][j], lw=0.5, color=("C0" if s["col"][j] == 0 else "C1"))
        a.set_title(f"{s['label']}: 1–40 Hz, longest high-theta stretch ({25 / sc:.0f} µV per 25 µm)", fontsize=10); a.set_xlabel("s")
    ax[0, 0].set_ylabel("height above tip (µm)")
    _st.keep(locals())


@STEPS.append
def s05_the_cycle_average_and_its_csd(_st):
    """## 4. The cycle average and its CSD

For each recording: the average LFP by depth around the reference trough (blue / orange = left / right contacts of the
zigzag); the kernel CSD from all contacts at their true positions; the same from each side of the zigzag alone; and,
for comparison, a plain second difference along the contact sequence (the checkerboard this notebook is built to avoid).
`side r` is the correlation between the two one-sided maps, `split r` between odd and even cycles of the full map.
Sinks are blue, sources red."""
    GRID, S, a, ax, choose, choose_shared = _st.GRID, _st.S, _st.a, _st.ax, _st.choose, _st.choose_shared
    fig, forward, j, loo, operator, s = _st.fig, _st.forward, _st.j, _st.loo, _st.operator, _st.s
    sc = _st.sc
    def maps(cyc, s):
        """kCSD from one column, from the other, and from all good contacts at their true positions."""
        L = cyc.mean(0)
        return tuple(M @ L[g] for M, g in s["ops"])

    def corr(A, B):
        ok = np.isfinite(A) & np.isfinite(B)
        return np.corrcoef(A[ok], B[ok])[0, 1] if ok.sum() > 10 else np.nan

    def xz_of(s):
        return np.c_[np.where(s["col"] == 0, 0.0, 43.0), s["z"]]

    HP = choose_shared([(xz_of(s)[s["good"]], s["cyc"].mean(0)[s["good"]]) for s in S])
    print(f"one kernel for all recordings: Rz = {HP['Rz']:.0f} µm, Rl = {HP['Rl']:.0f} µm, λ = {HP['lam']:.1e}")

    for s in S:
        g = np.flatnonzero(s["good"])
        xz = xz_of(s)
        Lm = s["cyc"].mean(0)
        s["hp"] = choose(xz[g], Lm[g])
        print(f"{s['label']}: on its own the best kernel would be Rz = {s['hp']['Rz']:.0f}, Rl = {s['hp']['Rl']:.0f} (left-out R² {s['hp']['r2'] * 100:.1f} %)")
        s["hp"] = dict(HP, r2=1 - (lambda r: (r[0] ** 2).sum() / (r[1] ** 2).sum())(loo(forward(xz[g], HP["Rz"], HP["Rl"])[0], HP["lam"], Lm[g])))
        res, Yc = loo(forward(xz[g], s["hp"]["Rz"], s["hp"]["Rl"])[0], s["hp"]["lam"], Lm[g])
        s["loo_frac"] = np.full(len(s["names"]), np.nan); s["loo_frac"][g] = np.sqrt((res ** 2).mean(1))
        g0, g1 = g[s["col"][g] == 0], g[s["col"][g] == 1]
        s["ops"] = [(operator(xz[g0], s["hp"]), g0), (operator(xz[g1], s["hp"]), g1), (operator(xz[g], s["hp"]), g)]
        print(f"{s['label']}: shared kernel: Rz = {s['hp']['Rz']:.0f} µm, Rl = {s['hp']['Rl']:.0f} µm, "
              f"λ = {s['hp']['lam']:.1e}, explains {s['hp']['r2'] * 100:.1f} % of the LFP at the left-out contact")
        worst = g[np.argsort(s["loo_frac"][g])[::-1][:4]]
        print("    hardest to predict (rms error, µV): " + ", ".join(f"{s['names'][j]} {s['z'][j]:.0f} µm {s['loo_frac'][j]:.0f}" for j in worst))
        s["c0"], s["c1"], s["cc"] = maps(s["cyc"], s)
        _, _, odd = maps(s["cyc"][::2], s); _, _, even = maps(s["cyc"][1::2], s)
        s["col_r"], s["split_r"] = corr(s["c0"], s["c1"]), corr(odd, even)
        gz = s["z"][s["good"]]; o = np.argsort(gz)
        Lg = s["cyc"].mean(0)[s["good"]][o]
        naive = np.full_like(Lg, np.nan); naive[1:-1] = -(Lg[:-2] - 2 * Lg[1:-1] + Lg[2:]) / 0.025 ** 2
        s["naive"], s["naive_z"] = naive, gz[o]
        print(f"{s['label']}: side r = {s['col_r']:.2f}, split r = {s['split_r']:.2f}")

    for s in S:
        fig, ax = plt.subplots(1, 5, figsize=(21, 7), sharey=True, layout="constrained")
        L = s["cyc"].mean(0); tm = s["tm"]
        sc = 25 / max(np.ptp(L[s["good"]], 1).max(), 1)
        for j in np.flatnonzero(s["good"]):
            ax[0].plot(tm, (L[j] - L[j].mean()) * sc + s["z"][j], color="C0" if s["col"][j] == 0 else "C1", lw=0.9)
        ax[0].axvline(0, color="k", lw=0.5); ax[0].set_ylabel("height above tip (µm)")
        ax[0].set_title(f"{s['label']}: LFP, {len(s['cyc'])} cycles\n({25 / sc:.0f} µV per 25 µm)", fontsize=10)
        v = np.nanpercentile(np.abs(s["cc"]), 98)
        for a, C, title, zz in ((ax[1], s["cc"], f"all contacts, true (x, depth)\nside r = {s['col_r']:.2f}, split r = {s['split_r']:.2f}", GRID),
                                (ax[2], s["c0"], "left contacts only (x = 0)", GRID), (ax[3], s["c1"], "right contacts only (x = 43)", GRID),
                                (ax[4], s["naive"], "second difference along the sequence\n(for comparison)", s["naive_z"])):
            vv = v if a is not ax[4] else np.nanpercentile(np.abs(C), 98)
            im = a.pcolormesh(tm, zz, np.ma.masked_invalid(C), cmap="RdBu", vmin=-vv, vmax=vv, shading="nearest")
            a.set_title(title, fontsize=10); a.set_xlabel("ms from the reference trough"); a.axvline(0, color="k", lw=0.5)
            fig.colorbar(im, ax=a, shrink=0.5, label="µV/mm²" if a is ax[4] else None)
        plt.show()
    _st.keep(locals())


@STEPS.append
def s06_profiles(_st):
    """## 5. Profiles

Over one cycle at the theta frequency each depth has an **amplitude and a phase** of current (the cycle average projected
on a sine at the recording's theta frequency), and at the trough a **sign**. Left: CSD at the trough, all contacts and
each side alone, with the 5–95 % range over resampled cycles for the full fit: where that band clears zero, the sink or
source is measured reliably. Middle: amplitude of the theta current by depth. Right: its phase, relative to the reference LFP."""
    C, GRID, N_BOOT, S, a, ax = _st.C, _st.GRID, _st.N_BOOT, _st.S, _st.a, _st.ax
    i_sink, j, maps, rng, s, tm = _st.i_sink, _st.j, _st.maps, _st.rng, _st.s, _st.tm
    def theta_complex(C, tm, f):
        """Projection on a sine at f over a whole number of cycles around the trough."""
        n = max(int(np.floor((tm[-1] - tm[0]) / 1000 * f)), 1)
        half = n / f / 2 * 1000
        m = np.abs(tm) <= half
        return 2 * np.mean(C[:, m] * np.exp(-2j * np.pi * f * tm[m] / 1000), 1)

    def trough_prof(C, tm, half=15.0):
        return C[:, np.abs(tm) <= half].mean(1)

    for s in S:
        tm = s["tm"]
        s["boot"] = np.array([trough_prof(maps(s["cyc"][rng.integers(0, len(s["cyc"]), len(s["cyc"]))], s)[2], tm) for _ in range(N_BOOT)])
        s["prof"] = trough_prof(s["cc"], tm)
        s["cplx"] = theta_complex(s["cc"], tm, s["freq"])
        s["lo"], s["hi95"] = np.nanpercentile(s["boot"], [5, 95], 0)

    fig, ax = plt.subplots(len(S), 3, figsize=(15, 4.5 * len(S)), sharey=True, layout="constrained", squeeze=False)
    for r, s in enumerate(S):
        tm = s["tm"]; a = ax[r]
        a[0].fill_betweenx(GRID, s["lo"], s["hi95"], color="0.8", label="all contacts, 5–95 %")
        a[0].plot(s["prof"], GRID, "k-", lw=1.5, label="all contacts")
        a[0].plot(trough_prof(s["c0"], tm), GRID, ".-", color="C0", lw=0.8, label="left only")
        a[0].plot(trough_prof(s["c1"], tm), GRID, ".-", color="C1", lw=0.8, label="right only")
        a[0].axvline(0, color="0.5", lw=0.8); a[0].set_xlabel("CSD at the trough (µV/mm²; sink < 0)")
        a[0].set_ylabel("height above tip (µm)"); a[0].set_title(s["label"], fontsize=10); a[0].legend(frameon=False, fontsize=8)
        for C, col in ((s["c0"], "C0"), (s["c1"], "C1"), (s["cc"], "k")):
            z_ = theta_complex(C, tm, s["freq"])
            a[1].plot(np.abs(z_), GRID, ".-", color=col, lw=1.5 if col == "k" else 0.8)
            a[2].plot(np.degrees(np.angle(z_)), GRID, ".", color=col)
        a[1].set_xlabel("theta current amplitude (µV/mm²)"); a[2].set_xlabel("phase of the current (°)"); a[2].set_xlim(-180, 180)

    def crossing(p):
        """Height of the lowest change from sink below to source above, by linear interpolation."""
        ok = np.flatnonzero(np.isfinite(p))
        for i, j in zip(ok[:-1], ok[1:]):
            if j == i + 1 and p[i] < 0 <= p[j]:
                return GRID[i] + 25 * (-p[i]) / (p[j] - p[i])
        return np.nan

    for s in S:
        p, lo, hi = s["prof"], s["lo"], s["hi95"]
        s["cross"] = crossing(p)
        bc = np.array([crossing(b) for b in s["boot"]])
        s["cross_ci"] = np.nanpercentile(bc, [5, 95])
        amp = np.abs(s["cplx"]); deep = np.isfinite(amp) & (GRID <= 500)
        s["amp_min"] = GRID[deep][int(np.argmin(amp[deep]))]
        i_sink = int(np.nanargmin(p))
        print(f"{s['label']}: sink below, source above; they cross at {s['cross']:.0f} µm (5–95 %: {s['cross_ci'][0]:.0f}–{s['cross_ci'][1]:.0f}); "
              f"theta current smallest at {s['amp_min']:.0f} µm; strongest sink {GRID[i_sink]:.0f} µm"
              + (" — the end of the probe, so its true peak is here or below it" if GRID[i_sink] == GRID[np.isfinite(p)][0] else ""))
    _st.keep(locals())


@STEPS.append
def s07_does_the_csd_follow_the_tissue(_st):
    """## 6. Does the CSD follow the tissue?

Unlike the LFP-based profiles of `where_am_i`, the theta current is generated in the tissue, so between two recordings it
should move along the probe by as much as the probe moved. The complex theta-current profile of the later recording is
slid over the earlier one (real and imaginary parts together, at least `MIN_OVERLAP_UM` of overlap)."""
    GRID, PAIR, S, a, ax, o = _st.GRID, _st.PAIR, _st.S, _st.a, _st.ax, _st.o
    r, s, x = _st.r, _st.s, _st.x
    MIN_OVERLAP_UM = _st._params['MIN_OVERLAP_UM']
    if len(S) >= 2:
        a, b = [next(s for s in S if s["label"] == l) for l in PAIR]
        za, zb = a["cplx"], b["cplx"]
        shifts = np.arange(-450, 451, 25)
        r = []
        for k in shifts:
            o = int(round(k / 25))
            x = za[max(0, -o):za.size - max(0, o)]
            y = zb[max(0, o):zb.size - max(0, -o)]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() * 25 < MIN_OVERLAP_UM:
                r.append(np.nan); continue
            x_, y_ = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
            r.append(np.abs(np.vdot(x_, y_)) / (np.linalg.norm(x_) * np.linalg.norm(y_)))
        r = np.array(r)
        best = shifts[int(np.nanargmax(r))]
        print(f"{a['label']} → {b['label']}: sink–source crossing moved {b['cross'] - a['cross']:+.0f} µm up the probe, smallest current {b['amp_min'] - a['amp_min']:+.0f} µm")
        print(f"{a['label']} → {b['label']}: best match with the later profile {best:+.0f} µm higher up the probe (|r| = {np.nanmax(r):.2f}; at 0: {r[shifts == 0][0]:.2f})")
        fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]})
        ax[0].plot(shifts, r, "k.-"); ax[0].axvline(best, color="C3", ls="--"); ax[0].axvline(0, color="0.6")
        ax[0].set_xlabel("feature higher up the probe in the later recording (µm)"); ax[0].set_ylabel("|complex correlation|")
        ax[1].plot(np.abs(za), GRID, ".-", color="C0", label=a["label"]); ax[1].plot(np.abs(zb), GRID, ".-", color="C1", label=b["label"])
        ax[1].plot(np.abs(za), GRID + best, "--", color="C0", lw=0.8, label=f"{a['label']} moved {best:+.0f} µm")
        ax[1].set_xlabel("theta current amplitude (µV/mm²)"); ax[1].set_ylabel("height above tip (µm)"); ax[1].legend(frameon=False, fontsize=8)
    _st.keep(locals())


@STEPS.append
def s08_the_same_landmarks_through_the_day(_st):
    """## 7. The same landmarks through the day

Every recording on one line: the theta current's crossing and minimum, the phase half-way point is in `where_am_i_20261031_all`,
and the wave under the ripples. For the wave: offline ripples (NSS) on `pyr`, per contact the median over events of the 1–40 Hz
LFP within ±10 ms of the peak relative to −100 to −60 ms. The drive history: 11:39 → 12:04 and 12:20 → 13:16 are each 7/8 of a
turn deeper (≈ 247 µm), with no move otherwise."""
    GRID, S, ax, c, g, i_sink = _st.GRID, _st.S, _st.ax, _st.c, _st.g, _st.i_sink
    j, k, p, s = _st.j, _st.k, _st.p, _st.s
    def wave(s):
        t_, _, sig, _ = swr.nss_signal(s["ts"], s["pyr"], low_hz=120.0, high_hz=200.0, order=3, smooth_ms=swr.NSS_SMOOTH_MS)
        kept, _ = swr.nss_events(sig, t_, 2.0, 5.0, 15.0, 100.0, 30.0)
        fs = s["fs"]; idx = np.searchsorted(s["t"], [e["peak"] for e in kept])
        idx = idx[(idx > int(0.2 * fs)) & (idx < s["t"].size - int(0.2 * fs))]
        w, b0, b1 = int(0.010 * fs), int(0.100 * fs), int(0.060 * fs)
        d = np.array([s["L"][:, i - w:i + w + 1].mean(1) - s["L"][:, i - b0:i - b1].mean(1) for i in idx])
        return np.median(d, 0), idx.size

    print(f"{'recording':12s} {'crossing µm':>16s} {'smallest µm':>12s} {'sink µm':>8s} {'side r':>7s} {'LOO %':>6s} {'ripples':>8s} {'wave µV':>8s} {'at µm':>6s} {'half-height µm':>15s}")
    for s in S:
        p = wave(s); s["wave"] = p[0]; g = np.flatnonzero(s["good"]); j = g[np.argmin(p[0][g])]
        half = g[p[0][g] <= p[0][j] / 2]
        i_sink = int(np.nanargmin(s["prof"]))
        print(f"{s['label']:12s} {s['cross']:6.0f} ({s['cross_ci'][0]:.0f}–{s['cross_ci'][1]:.0f}) {s['amp_min']:9.0f} {GRID[i_sink]:8.0f} {s['col_r']:7.2f} {s['hp']['r2'] * 100:6.1f} {p[1]:8d} {p[0][j]:8.0f} {s['z'][j]:6.0f} {s['z'][half].min():7.0f}–{s['z'][half].max():.0f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 6), sharey=True, layout="constrained")
    cmap = plt.get_cmap("viridis")
    for k, s in enumerate(S):
        c = cmap(k / max(len(S) - 1, 1)); g = s["good"]
        ax[0].plot(s["prof"], GRID, color=c, lw=1.2, label=s["label"][6:])
        ax[1].plot(np.abs(s["cplx"]), GRID, color=c, lw=1.2)
        ax[2].plot(s["wave"][g], s["z"][g], color=c, lw=1.2)
    ax[0].axvline(0, color="0.7", lw=0.8); ax[2].axvline(0, color="0.7", lw=0.8)
    ax[0].set_xlabel("CSD at the theta trough (µV/mm²; sink < 0)"); ax[1].set_xlabel("theta current amplitude (µV/mm²)"); ax[2].set_xlabel("LFP at the ripple (µV)")
    ax[0].set_ylabel("height above tip (µm)"); ax[0].legend(frameon=False, fontsize=8)
    _st.keep(locals())


def run(cfg: dict, out=None) -> dict:
    return run_steps(STEPS, cfg, out)
