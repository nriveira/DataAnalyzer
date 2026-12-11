"""CSD profiles at detected ripples: 11-06 17:04 (the last recording with a real ripple layer), 12-02 11:00 (before the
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

OUT = Path("output/where_am_i/U1_20261207/ripple_csd"); OUT.mkdir(parents=True, exist_ok=True)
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
                x=np.array([by[n]["x_um"] for n in names]), bad=bad, t=t, X=X, fs=fs, rest=rest)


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


def averages(s):
    fs, X, ev = s["fs"], s["X"], s["ev"]
    w = int(0.2 * fs); pad = 400
    seg = lambda i, b: bp(X[:, i - w - pad:i + w + pad + 1], b, fs)[:, pad:-pad]
    L = np.mean([seg(i, SHARP) for i in ev], 0)
    tm = np.arange(-w, w + 1) / fs * 1000
    # ripple band: per event, |CSD| and |LFP (median removed)| RMS over ±25 ms, against random rest times
    h = int(0.025 * fs)
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(s["rest"]); pool = pool[(pool > h) & (pool < s["t"].size - h)]
    base = rng.choice(pool, min(2000, pool.size), replace=False)
    def rms(idx):
        lf, cs = [], []
        for i in idx:
            Y = s["R"][:, i - h:i + h + 1]
            lf.append(np.sqrt(np.mean(s["Rr"][:, i - h:i + h + 1] ** 2, 1)))
            cs.append(np.sqrt(np.mean(csdmod.csd(Y, s["spacing"], smooth=True) ** 2, 1)))
        return np.mean(lf, 0), np.mean(cs, 0)
    lfE, csE = rms(ev); lfB, csB = rms(base)
    s.update(tm=tm, L=L, C25=csdmod.csd(L, s["spacing"], smooth=True), Ccol=column_csd(s, L),
             rip_lfp=lfE / lfB, rip_csd=csE / csB, rip_csd_abs=csE)
    # locality: event ripple RMS on the detection contact vs probe median, and share left after median removal
    rawE = np.mean([np.sqrt(np.mean(s["R"][:, i - h:i + h + 1] ** 2, 1)) for i in ev], 0)
    s["local_ratio"] = rawE[s["det"]] / np.median(rawE)
    s["local_left"] = lfE[s["det"]] / rawE[s["det"]]
    return s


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


S = [averages(detect_nss(load(*r))) for r in RECS]

# figure 1: per recording, sharp-wave LFP + CSD (25 µm and per column) + ripple-band profile
for s in S:
    fig, ax = plt.subplots(1, 4, figsize=(19, 6.5), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [1, 1.2, 1.2, 0.8]})
    lanes(ax[0], s["tm"], s["L"], s)
    dj = s["det"]
    ax[0].axhline(s["depth"][dj], color="C1", lw=0.8, ls=":")
    ax[0].set_title(f"{s['label']}: average LFP {SHARP[0]:g}–{SHARP[1]:g} Hz at {s['ev'].size} ripple peaks", fontsize=10)
    ax[0].set_ylabel("height above tip (µm)"); ax[0].set_xlabel("ms from ripple peak")
    heat(fig, ax[1], s["tm"], s, s["C25"], "CSD, 25 µm sequence (3-point smoothed)")
    heat(fig, ax[2], s["tm"], s, s["Ccol"], "CSD within each column (50 µm, smoothed)")
    for a in ax[:3]:
        a.axvline(0, color="k", lw=0.6)
    ax[3].plot(s["rip_lfp"], s["depth"], "o-", ms=3, color="C1", label="ripple-band LFP (median removed)")
    ax[3].plot(s["rip_csd"], s["depth"], "s-", ms=3, color="C0", label="ripple-band CSD")
    ax[3].axvline(1, color="0.5", lw=0.6, ls="--")
    for n in s["bad"]:
        ax[3].axhline(s["depth"][s["names"].index(n)], color="0.85", lw=3, zorder=0)
    ax[3].set_xlabel("RMS ±25 ms at ripples / at random rest times"); ax[3].legend(fontsize=7, frameon=False, loc="upper right")
    ax[3].set_title(f"ripple band by depth (detected on {s['names'][dj]}, {s['depth'][dj]:.0f} µm)", fontsize=10)
    fig.savefig(OUT / f"ripple_csd_{s['label'][:5].replace('-', '')}.png", dpi=120); plt.close(fig)

# figure 2: single events (wideband LFP + CSD) for the four strongest ripples of each recording
for s in S:
    fs = s["fs"]; top = s["ev"][np.argsort(s["z"][s["ev"]])[::-1][:4]]
    w = int(0.1 * fs); pad = 400
    fig, ax = plt.subplots(2, 4, figsize=(18, 11), sharey=True, layout="constrained")
    for c, i in enumerate(top):
        Y = bp(s["X"][:, i - w - pad:i + w + pad + 1], WIDE, fs)[:, pad:-pad]
        tm = np.arange(-w, w + 1) / fs * 1000
        lanes(ax[0, c], tm, Y, s, scale_frac=0.35)
        ax[0, c].set_title(f"{s['label']} at {s['t'][i] - s['t'][0]:.1f} s (z {s['z'][i]:.0f})", fontsize=9)
        heat(fig, ax[1, c], tm, s, csdmod.csd(Y, s["spacing"], smooth=True), "CSD 1–300 Hz")
    ax[0, 0].set_ylabel("height above tip (µm)"); ax[1, 0].set_ylabel("height above tip (µm)")
    fig.savefig(OUT / f"ripple_examples_{s['label'][:5].replace('-', '')}.png", dpi=110); plt.close(fig)

# figure 3: profiles of the three recordings side by side
fig, ax = plt.subplots(1, 3, figsize=(15, 6.5), sharey=True, layout="constrained")
cols = ["0.4", "C2", "C3"]
for s, c in zip(S, cols):
    zero = np.argmin(np.abs(s["tm"])); win = slice(zero - int(0.02 * s["fs"]), zero + int(0.02 * s["fs"]) + 1)
    ax[0].plot(s["L"][:, win].mean(1), s["depth"], "o-", ms=3, color=c, label=s["label"])
    ax[1].plot(s["C25"][:, win].mean(1), s["depth"], "o-", ms=3, color=c, label=s["label"])
    ax[2].plot(s["rip_csd"], s["depth"], "o-", ms=3, color=c, label=s["label"])
ax[0].set_xlabel("sharp wave: LFP ±20 ms around the ripple peak (µV)"); ax[0].axvline(0, color="k", lw=0.6)
ax[1].set_xlabel("sharp-wave CSD ±20 ms (µV/mm², sink < 0)"); ax[1].axvline(0, color="k", lw=0.6)
ax[2].set_xlabel("ripple-band CSD RMS at ripples / at rest"); ax[2].axvline(1, color="k", lw=0.6, ls="--")
ax[0].set_ylabel("height above tip (µm)")
for a in ax:
    a.legend(frameon=False, fontsize=8)
fig.suptitle("Sharp-wave and ripple profiles at detected ripples: before the 11-10 drift, before and after the 12-07 turn")
fig.savefig(OUT / "profiles_compare.png", dpi=120); plt.close(fig)

for s in S:
    zero = np.argmin(np.abs(s["tm"])); win = slice(zero - int(0.02 * s["fs"]), zero + int(0.02 * s["fs"]) + 1)
    sw = s["L"][:, win].mean(1); cs = s["C25"][:, win].mean(1)
    k = int(np.nanargmax(np.where(np.isin(s["names"], s["bad"]), np.nan, s["rip_csd"])))
    sink = int(np.nanargmin(np.where((s["depth"] > 25) & (s["depth"] < 750), cs, np.nan)))
    mins = s["rest"].sum() / s["fs"] / 60
    print(f"{s['label']}: {s['ev'].size} ripples ({s['ev'].size / mins:.1f}/min of rest) on {s['names'][s['det']]} ({s['depth'][s['det']]:.0f} µm); "
          f"local: {s['local_ratio']:.2f}× the probe median, {s['local_left'] * 100:.0f} % left after median removal")
    print(f"   sharp wave ±20 ms: top {sw[0]:+.0f} µV, most negative {sw.min():+.0f} µV at {s['depth'][np.argmin(sw)]:.0f} µm, "
          f"most positive {sw.max():+.0f} µV at {s['depth'][np.argmax(sw)]:.0f} µm, tip {sw[-1]:+.0f} µV")
    print(f"   sharp-wave CSD strongest sink at {s['depth'][sink]:.0f} µm; ripple-band CSD peak {s['rip_csd'][k]:.2f}× rest at {s['depth'][k]:.0f} µm "
          f"(profile {' '.join(f'{v:.1f}' for v in s['rip_csd'])})")
print("saved to", OUT)
