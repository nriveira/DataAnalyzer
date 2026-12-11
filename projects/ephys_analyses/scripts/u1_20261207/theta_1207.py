"""Theta by depth: profiles, trough-averaged LFP and CSD, raw theta epochs, at: 11-06 17:04 (the last recording with a real ripple layer), 12-02 11:00 (before the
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

OUT = Path("output/where_am_i/U1_20261207/theta"); OUT.mkdir(parents=True, exist_ok=True)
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


THETA = (6.0, 10.0)


def theta(s):
    fs, X = s["fs"], s["X"]
    T = bp(X, THETA, fs)
    A = hilbert(T, axis=-1)
    m = s["theta"]
    amp = np.median(np.abs(A[:, m]), 1)
    ok = ~np.isin(s["names"], s["bad"])
    ref = int(np.flatnonzero(ok)[0])                       # shallowest good contact = phase reference
    rel = A[:, m] * np.conj(A[ref, m]) / np.abs(A[ref, m])
    rel /= np.abs(rel)
    ph = np.degrees(np.angle(rel.mean(1))); plv = np.abs(rel.mean(1))
    ph = ph - ph[ref]
    Tr = T - np.median(T, 0)                                # median removed
    amp_r = np.median(np.abs(hilbert(Tr, axis=-1))[:, m], 1)
    # trough average on the reference contact's theta (theta state)
    phr = np.angle(A[ref])
    tr = np.flatnonzero((phr[:-1] > 2.5) & (phr[1:] < -2.5))
    w, pad = int(0.25 * fs), 400
    tr = tr[m[tr] & (tr > w + pad) & (tr < X.shape[1] - w - pad - 1)]
    tr = tr[:: max(1, tr.size // 1500)]
    L = np.mean([bp(X[:, i - w - pad:i + w + pad + 1], SHARP, fs)[:, pad:-pad] for i in tr], 0)
    tm = np.arange(-w, w + 1) / fs * 1000
    s.update(amp=amp, amp_r=amp_r, ph=ph, plv=plv, ref=ref, tm=tm, L=L, ntr=tr.size,
             C25=csdmod.csd(L, s["spacing"], smooth=True), Ccol=column_csd(s, L))
    # an example: the 2 s with the strongest theta on the median signal inside the theta state
    p = np.convolve(np.abs(hilbert(bp(np.median(X, 0), THETA, fs))) * m, np.ones(int(2 * fs)), "same")
    s["ex"] = int(np.argmax(p))
    return s


S = [theta(load(*r)) for r in RECS]

for s in S:
    fig, ax = plt.subplots(1, 4, figsize=(19, 6.5), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [1, 1.2, 1.2, 1]})
    lanes(ax[0], s["tm"], s["L"], s)
    ax[0].set_title(f"{s['label']}: LFP {SHARP[0]:g}–{SHARP[1]:g} Hz averaged on {s['ntr']} theta troughs\n(of {s['names'][s['ref']]}, {s['depth'][s['ref']]:.0f} µm)", fontsize=10)
    ax[0].set_ylabel("height above tip (µm)"); ax[0].set_xlabel("ms from theta trough")
    heat(fig, ax[1], s["tm"], s, s["C25"], "CSD, 25 µm sequence (3-point smoothed)")
    heat(fig, ax[2], s["tm"], s, s["Ccol"], "CSD within each column (50 µm, smoothed)")
    for a in ax[1:3]:
        a.set_xlabel("ms from theta trough")
    for a in ax[:3]:
        a.axvline(0, color="k", lw=0.6)
    a = ax[3]
    a.plot(s["amp"], s["depth"], "o-", ms=3, color="C0", label="amplitude, as recorded (µV)")
    a.plot(s["amp_r"], s["depth"], "o--", ms=3, color="C0", alpha=0.6, label="amplitude, median removed (µV)")
    a.set_xlabel(f"theta {THETA[0]:g}–{THETA[1]:g} Hz amplitude (µV)", color="C0")
    b = a.twiny()
    b.plot(s["ph"], s["depth"], "s-", ms=3, color="C3", label="phase vs the top contact (°)")
    b.set_xlabel("phase vs the top good contact (°)", color="C3"); b.set_xlim(-180, 180); b.axvline(0, color="C3", lw=0.5, ls=":")
    for n in s["bad"]:
        a.axhline(s["depth"][s["names"].index(n)], color="0.88", lw=3, zorder=0)
    a.legend(fontsize=7, frameon=False, loc="lower left"); b.legend(fontsize=7, frameon=False, loc="lower right")
    fig.savefig(OUT / f"theta_csd_{s['label'][:5].replace('-', '')}.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(18, 6.5), sharey=True, layout="constrained")
for s, c in zip(S, ["0.4", "C2", "C3"]):
    ax[0].plot(s["amp"], s["depth"], "o-", ms=3, color=c, label=s["label"])
    ax[1].plot(s["amp_r"], s["depth"], "o-", ms=3, color=c, label=s["label"])
    ax[2].plot(s["ph"], s["depth"], "o-", ms=3, color=c, label=s["label"])
    ax[3].plot(s["plv"], s["depth"], "o-", ms=3, color=c, label=s["label"])
for a, l in zip(ax, ["theta amplitude, as recorded (µV)", "theta amplitude, median removed (µV)", "phase vs the top good contact (°)", "phase locking to the top contact"]):
    a.set_xlabel(l); a.legend(frameon=False, fontsize=8)
ax[2].set_xlim(-180, 180); ax[2].axvline(0, color="k", lw=0.5)
ax[0].set_ylabel("height above tip (µm)")
fig.suptitle(f"Theta {THETA[0]:g}–{THETA[1]:g} Hz by depth (theta state: top 20 % of theta/delta)")
fig.savefig(OUT / "theta_profiles_compare.png", dpi=120); plt.close(fig)

fig, ax = plt.subplots(1, len(S), figsize=(6 * len(S), 10), sharey=True, layout="constrained")
for a, s in zip(ax, S):
    fs = s["fs"]; i = s["ex"]; w = int(1.0 * fs); pad = 400
    Y = bp(s["X"][:, i - w - pad:i + w + pad + 1], (1.0, 40.0), fs)[:, pad:-pad]
    lanes(a, np.arange(-w, w + 1) / fs * 1000, Y, s, scale_frac=0.5)
    a.set_title(f"{s['label']}: 2 s of strong theta at {s['t'][i] - s['t'][0]:.0f} s (1–40 Hz)", fontsize=10); a.set_xlabel("ms")
ax[0].set_ylabel("height above tip (µm)")
fig.savefig(OUT / "theta_raw_examples.png", dpi=110); plt.close(fig)

for s in S:
    ok = ~np.isin(s["names"], s["bad"])
    d, ph, amp = s["depth"][ok], s["ph"][ok], s["amp"][ok]
    st = np.abs(np.degrees(np.angle(np.exp(1j * np.radians(np.diff(ph))))))
    k = int(np.argmax(st))
    sink = np.nanargmin(np.where((s["depth"] > 25) & (s["depth"] < 750), s["C25"][:, np.argmin(np.abs(s["tm"]))], np.nan))
    print(f"{s['label']}: {s['ntr']} troughs, theta state {s['theta'].mean() * 100:.0f} %; amplitude {amp.min():.0f}–{amp.max():.0f} µV "
          f"(min at {d[np.argmin(amp)]:.0f}, max at {d[np.argmax(amp)]:.0f} µm, top {amp[0]:.0f}, tip {amp[-1]:.0f}); "
          f"median-removed max {s['amp_r'][ok].max():.0f} µV at {d[np.argmax(s['amp_r'][ok])]:.0f} µm; "
          f"phase top→tip {ph[-1]:+.0f}°, range {ph.min():+.0f} to {ph.max():+.0f}°, largest step {st[k]:.0f}° between {d[k]:.0f} and {d[k + 1]:.0f} µm; "
          f"min PLV {s['plv'][ok].min():.2f} at {d[np.argmin(s['plv'][ok])]:.0f} µm; trough CSD strongest sink at {s['depth'][sink]:.0f} µm")
print("saved to", OUT)
