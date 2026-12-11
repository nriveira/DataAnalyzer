"""CSD at ripple peaks and theta troughs computed in several frequency bands: 11-06 17:04 (the last recording with a real ripple layer), 12-02 11:00 (before the
full turn down) and 12-07 15:55 (after it). Run from projects/ephys_analyses."""
import sys
from pathlib import Path
sys.path.insert(0, ".")
from ephys_analyses import common, config  # noqa: F401  (puts DataAnalyzer on the path)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert
from dataanalyzer import io as dio, probe as pr, csd as csdmod, swr, channels as chq, detect

OUT = Path("output/where_am_i/U1_20261207/csd_bands_column"); OUT.mkdir(parents=True, exist_ok=True)
U1 = Path("/Volumes/Extreme/RippleDetection/U1")
RECS = [("11-06 17:04", U1 / "20261106STIMTEST/2026-11-06_17-04-37/Record Node 110"),
        ("12-02 11:00", U1 / "20261202ProbeMove/2026-12-02_11-00-05/Record Node 110"),
        ("12-07 15:55", U1 / "20261207ProbeMove/2026-12-07_15-55-32/Record Node 110")]
FS = 1250.0
RIPPLE, SHARP, WIDE = (120.0, 250.0), (1.0, 40.0), (1.0, 300.0)
MIN_DET_UM = 100.0          # the detection contact is chosen above this height: the tip contacts carry the most ripple-band power in every session (a bias)


def sos(b, fs, o=3):
    return butter(o, b, btype="band", fs=fs, output="sos")


def bp(X, b, fs):
    return sosfiltfilt(sos(b, fs), X, axis=-1)


def load(label, path):
    ts = dio.load(path, stream="BroadbandStream-A")
    probe = pr.auto_probe(ts.source, len(ts.headstage_channels()))
    layout = probe.layout(ts.names, ts.channel_info, ts.units)
    ax = csdmod.depth_axis(layout, ts.headstage_channels())
    names = ax["names"]; by = {c["name"]: c for c in layout["contacts"]}
    bad = sorted((chq.channel_quality(ts, layout).get("auto") or {}).keys())
    t, X, fs = swr.decimated(ts, names, FS)
    X = chq.interpolate_bad(X.astype(float), names, bad)
    keep = np.ones(t.size, bool)
    for l in ts.ttl:
        if l["line"] == 2 and (l["stream"] or ts.stream) == ts.stream:
            for i in np.searchsorted(t, l["on"]):
                keep[max(i - int(0.2 * fs), 0):i + int(0.2 * fs)] = False
    med = np.median(X, 0)
    pw = lambda b: np.convolve(np.abs(hilbert(bp(med, b, fs))) ** 2, np.ones(int(2 * fs)) / int(2 * fs), "same")
    ratio = pw((6, 10)) / pw((1, 4))
    mo = detect.motion_signal(ts)
    m = np.interp(t, *mo) if mo is not None else np.zeros(t.size)
    mz = (m - np.median(m)) / (1.4826 * np.median(np.abs(m - np.median(m))) or 1.0)
    rest = keep & (ratio < np.median(ratio[keep])) & (mz < 2)
    return dict(label=label, names=names, depth=np.array(ax["depth_um"], float), spacing=ax["spacing_um"],
                x=np.array([by[n]["x_um"] for n in names]), bad=bad, t=t, X=X, fs=fs, rest=rest, theta=keep & (ratio > np.quantile(ratio[keep], 0.8)))


def detect_nss(s):
    fs, X = s["fs"], s["X"]
    R = bp(X, RIPPLE, fs); Rr = R - np.median(R, 0)
    amp = np.median(np.abs(hilbert(Rr, axis=-1))[:, s["rest"]], 1)
    ok = (s["depth"] >= MIN_DET_UM) & (s["depth"] <= 725) & ~np.isin(s["names"], s["bad"])
    j = int(np.flatnonzero(ok)[np.argmax(amp[ok])])
    sq = np.convolve(Rr[j] ** 2, np.ones(11) / 11, "same")
    z = (sq - sq[s["rest"]].mean()) / sq[s["rest"]].std()
    above = z > 2
    e = np.flatnonzero(np.diff(np.r_[0, above.astype(int), 0]))
    ev = []
    for a, b in zip(e[::2], e[1::2]):
        if 15 <= (b - a) / fs * 1000 <= 100 and z[a:b].max() >= 5 and s["rest"][a:b].all():
            pk = a + int(np.argmax(z[a:b]))
            if not ev or pk - ev[-1] > 0.03 * fs:
                ev.append(pk)
    w = int(0.25 * fs)
    ev = np.array([i for i in ev if w + 500 < i < s["t"].size - w - 500], int)
    s.update(R=R, Rr=Rr, rip_amp=amp, det=j, ev=ev, z=z)
    return s


def column_csd(s, L):
    C = np.full_like(L, np.nan)
    for xv in np.unique(s["x"]):
        idx = np.flatnonzero(s["x"] == xv)
        sp = float(np.median(np.abs(np.diff(s["depth"][idx]))))
        C[idx] = csdmod.csd(L[idx], sp, smooth=True)
        C[idx[[0, -1]]] = np.nan
    return C


def lanes(a, tm, L, s, scale_frac=0.6, color="0.15"):
    gap = np.median(np.ptp(L, 1)) * scale_frac or 1.0
    for j, n in enumerate(s["names"]):
        a.plot(tm, L[j] / gap * 25 + s["depth"][j], color="0.65" if n in s["bad"] else color, lw=0.8)
    a.plot([tm[0] + 5] * 2, [s["depth"].max() + 20, s["depth"].max() + 20 + 25], color="k", lw=2)
    a.text(tm[0] + 10, s["depth"].max() + 30, f"{gap:.0f} µV", fontsize=7)


def heat(fig, a, tm, s, C, title):
    v = np.nanpercentile(np.abs(C), 98) or 1.0
    im = a.pcolormesh(tm, s["depth"], C, cmap="RdBu", vmin=-v, vmax=v, shading="nearest")
    fig.colorbar(im, ax=a, label="µV/mm²  (sink < 0, red)", shrink=0.8)
    a.set_title(title, fontsize=10); a.set_xlabel("ms from ripple peak")


RECS = [r for r in RECS if not r[0].startswith("12-02")]       # 12-02 had no real ripples
LOCKED = [("1–10 Hz", (1.0, 10.0)), ("1–40 Hz", (1.0, 40.0)), ("6–10 Hz theta", (6.0, 10.0)), ("1–300 Hz wideband", (1.0, 300.0))]
ENV = [("30–80 Hz gamma", (30.0, 80.0)), ("80–150 Hz fast gamma", (80.0, 150.0)), ("120–250 Hz ripple", (120.0, 250.0))]
PAD = 400


def theta_troughs(s):
    fs, X = s["fs"], s["X"]
    ref = int(np.flatnonzero(~np.isin(s["names"], s["bad"]))[0])
    ph = np.angle(hilbert(bp(X[ref], (6.0, 10.0), fs)))
    tr = np.flatnonzero((ph[:-1] > 2.5) & (ph[1:] < -2.5))
    w = int(0.25 * fs)
    tr = tr[s["theta"][tr] & (tr > w + PAD) & (tr < X.shape[1] - w - PAD - 1)]
    return tr[:: max(1, tr.size // 800)], ref


def segs(s, idx, w, band, env):
    col = s["col"]
    out = np.zeros((col.size, 2 * w + 1))
    for i in idx:
        Y = bp(s["X"][col, i - w - PAD:i + w + PAD + 1], band, s["fs"])
        C = csdmod.csd(Y, s["col_sp"], smooth=True)
        out += (np.abs(hilbert(C, axis=-1)) if env else C)[:, PAD:-PAD]
    return out / len(idx)


def baseline_env(s, mask, w, band, n=400):
    rng = np.random.default_rng(1)
    pool = np.flatnonzero(mask); pool = pool[(pool > w + PAD) & (pool < s["t"].size - w - PAD - 1)]
    E = segs(s, rng.choice(pool, min(n, pool.size), replace=False), w, band, True)
    return E.mean(1, keepdims=True)


for label, path in RECS:
  s0 = detect_nss(load(label, path))
  for ci, xv in enumerate(np.unique(s0["x"])):
    s = dict(s0)
    s["col"] = np.flatnonzero(s["x"] == xv)                      # one column, shallow -> deep, 50 µm apart
    s["col_sp"] = float(np.median(np.abs(np.diff(s["depth"][s["col"]]))))
    D = s["depth"][s["col"]]
    fs = s["fs"]
    tr, ref = theta_troughs(s)
    rip = s["ev"]
    w_r, w_t = int(0.15 * fs), int(0.25 * fs)
    cols = [("SWR", rip, w_r, s["rest"], f"{rip.size} ripple peaks ({s['names'][s['det']]})"),
            ("theta", tr, w_t, s["theta"], f"{tr.size} theta troughs ({s['names'][ref]})")]
    rows = LOCKED + ENV
    fig, ax = plt.subplots(len(rows), 2, figsize=(13, 3.3 * len(rows)), sharey=True, layout="constrained")
    for c, (kind, idx, w, mask, desc) in enumerate(cols):
        tm = np.arange(-w, w + 1) / fs * 1000
        for r, (name, band) in enumerate(rows):
            a = ax[r, c]
            env = (name, band) in ENV
            M = segs(s, idx, w, band, env)
            if env:
                M = M / baseline_env(s, mask, w, band)
                v = max(np.nanpercentile(np.abs(M - 1), 99), 0.05)
                im = a.pcolormesh(tm, D, M, cmap="magma", vmin=max(1 - v, 0), vmax=1 + v, shading="nearest")
                fig.colorbar(im, ax=a, label="|CSD| / state baseline", shrink=0.85)
            else:
                v = np.nanpercentile(np.abs(M), 98) or 1.0
                im = a.pcolormesh(tm, D, M, cmap="RdBu", vmin=-v, vmax=v, shading="nearest")
                fig.colorbar(im, ax=a, label="µV/mm² (sink < 0, red)", shrink=0.85)
                # the averaged LFP of the same band on top, thin
                L = np.zeros_like(M)
                for i in idx:
                    L += bp(s["X"][s["col"], i - w - PAD:i + w + PAD + 1], band, fs)[:, PAD:-PAD]
                L /= len(idx)
                g = np.median(np.ptp(L, 1)) or 1.0
                for j in range(L.shape[0]):
                    a.plot(tm, L[j] / g * 35 + D[j], color="k", lw=0.4, alpha=0.6)
            for n in s["bad"]:
                if s["names"].index(n) in s["col"]:
                    a.axhline(s["depth"][s["names"].index(n)], color="0.6", lw=0.8, ls=":")
            a.axvline(0, color="w" if env else "k", lw=0.6)
            a.set_title(f"{kind}: {name}" + (" — envelope of the CSD" if env else ""), fontsize=10)
            if c == 0:
                a.set_ylabel("height above tip (µm)")
            if r == len(rows) - 1:
                a.set_xlabel(f"ms from {'ripple peak' if kind == 'SWR' else 'theta trough'}")
        ax[0, c].set_title(f"{label}, column {ci + 1} (x = {xv:.0f} µm, {s['col'].size} contacts, {s['col_sp']:.0f} µm apart) — {desc}\n{kind}: {rows[0][0]}", fontsize=10)
    fig.savefig(OUT / f"csd_bands_{label[:5].replace('-', '')}_column{ci + 1}.png", dpi=100); plt.close(fig)
    print(label, f"column {ci + 1} x={xv:.0f}: bad here", [n for n in s["bad"] if s["names"].index(n) in s["col"]], "done:", rip.size, "ripples,", tr.size, "troughs")
print("saved to", OUT)
