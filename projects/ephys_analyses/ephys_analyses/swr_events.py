"""Detected SWR events: overlays and an event viewer (was notebooks/swr_events.ipynb).

Generated from the notebook: each step below is one of its code cells, kept as it was, with the markdown
before it as the docstring. `_st` carries every variable from step to step (_st.name), and the UPPER_CASE
settings come from the config's [params] (_st._params). `run(cfg, out)` runs every step and saves each figure.

The notebook's introduction:

# Detected SWR events: overlays and an event viewer

A closed-loop recording writes the same 32 electrodes twice, once per branch of the signal chain:

- **the raw branch** — a Record Node that only reorders the channels (Channel Map) — is what this notebook reads the
  data from;
- **the detection branch** — a Bandpass Filter in front of the online **Ripple Detector** and a Record Node after it —
  holds the band-passed signal the detector actually saw, and the detector's output TTL line: one pulse per detection.

The notebook takes the detections from the TTL line and asks what the raw signal looks like at them: every event
overlaid on the detection channel, the averages over the whole probe by depth (wideband LFP, ripple-band power,
spiking, CSD) against random times, the standard offline detector run on the same channel and compared event by
event, and a viewer that draws every detection. The depth indicators of `where_am_i.ipynb` are run on the raw branch
separately (`where_am_i_<date>.ipynb`).
"""
from __future__ import annotations

from . import common, config  # noqa: F401  (common puts DataAnalyzer on the path)
from .common import plt, State, run_steps  # noqa: F401

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, sosfilt, hilbert
from dataanalyzer import io as dio, probe as pr, csd as csdmod, swr, channels as chq, detect

STEPS = []


@STEPS.append
def s01_recording(_st):
    """## 1. Recording

`FOLDER` holds the sessions of one day; `SESSION = None` takes the latest one (by the date and time in its name). The
raw branch is the Record Node whose path alters the data only by reordering it; the detection branch is the one with
a Ripple Detector on it."""
    FOLDER = _st._params['FOLDER']
    SESSION = _st._params['SESSION']

    HALF_MS = _st._params['HALF_MS']                      # every event is cut out ±HALF_MS around its rising edge
    RIPPLE = _st._params['RIPPLE']
    SPIKE_BAND = _st._params['SPIKE_BAND']
    SHARP = _st._params['SHARP']
    BIN_MS = _st._params['BIN_MS']                         # ripple power and spiking are averaged into bins this wide
    N_CONTROL = _st._params['N_CONTROL']                     # random control times; None = as many as there are events
    SEED = _st._params['SEED']

    sessions = sorted(p for p in FOLDER.iterdir() if p.is_dir() and p.name[:4].isdigit())
    session = FOLDER / SESSION if SESSION else max(sessions, key=lambda p: p.name)
    print("sessions:", ", ".join(p.name for p in sessions))
    print("using   :", session.name)

    def chain(node):
        stream = next((node / "experiment1/recording1/continuous").iterdir()).name.split(".")[-1]
        ts = dio.load(node, stream=stream)
        return ts, [p for p in (ts.recording_meta.get("signal_chain") or []) if p["on_path"]]

    raw = det = None
    for node in sorted(session.glob("Record Node *")):
        ts, procs = chain(node)
        names = [p["name"] for p in procs]
        if "Ripple Detector" in names:
            det, det_procs = ts, procs
        elif not any(p["alters"] and p["name"] != "Channel Map" for p in procs):
            raw = ts
        print(f"{node.name}: {ts.stream}, {ts.duration:.0f} s — " + " → ".join(names))
    assert raw is not None and det is not None, "need a raw branch and a branch with a Ripple Detector"

    rd = next(p for p in det_procs if p["name"] == "Ripple Detector")["params"]
    bpf = next((p for p in det_procs if p["name"] == "Bandpass Filter"), None)
    if bpf:
        RIPPLE = (float(bpf["params"]["low_cut"]), float(bpf["params"]["high_cut"]))
    DET_CH = det.names[int(rd["ripple_input"]) - 1]          # 1-based, in the detection branch's own channel order
    print(f"\nRipple Detector: input {rd['ripple_input']} = {DET_CH}, band {RIPPLE[0]:g}–{RIPPLE[1]:g} Hz, on > {rd['ripple_std']} SD "
          f"for {rd['time_thresh']} ms, RMS over {rd['rms_samples']} samples, refractory {rd['refr_time']} ms, "
          f"movement gate {'on' if rd.get('mov_detect') not in ('0', None) else 'off'}")
    _st.keep(locals())


@STEPS.append
def s02_the_detections(_st):
    """## 2. The detections

The Ripple Detector's TTL line, as recorded by the detection branch and put on the raw branch's clock (both branches
share the acquisition clock). Every other TTL line of the recording is listed but not used."""
    DET_CH, HALF_MS, raw = _st.DET_CH, _st.HALF_MS, _st.raw
    for l in raw.ttl:
        print(f"TTL{l['line']} from {l.get('source')}{(' (' + l['node'] + ')') if l.get('node') else ''}: {len(l['on'])} pulses")
    line = next(l for l in raw.ttl if l.get("source") == "Ripple Detector")
    on = np.asarray(line["on"], float)
    off = np.asarray(line["off"], float)
    t0 = float(raw.t[0])
    half = HALF_MS / 1000
    on = on[(on - half > raw.t[0] + 0.5) & (on + half < raw.t[-1] - 0.5)]
    N = on.size
    isi = np.diff(on) * 1000
    print(f"\n{N} detections in {raw.duration:.0f} s ({N / raw.duration * 60:.1f}/min); intervals: min {isi.min():.0f} ms, "
          f"median {np.median(isi):.0f} ms; pulse width {np.median((off[:len(line['on'])] - np.asarray(line['on'])[:off.size]) * 1000):.2f} ms")

    probe = pr.auto_probe(raw.source, len(raw.headstage_channels()))
    layout = probe.layout(raw.names, raw.channel_info, raw.units)
    axis = csdmod.depth_axis(layout, raw.headstage_channels())
    NAMES, DEPTH = axis["names"], np.array(axis["depth_um"], float)
    q = chq.channel_quality(raw, layout)
    BAD = sorted(q.get("auto") or {})
    kdet = NAMES.index(DET_CH)
    print(f"detection channel {DET_CH} is {DEPTH[kdet]:.0f} µm above the tip; bad contacts: {', '.join(BAD) or 'none'}")
    _st.keep(locals())


@STEPS.append
def s03_when_they_happened(_st):
    """### When they happened

Detections over the recording, beside the theta / delta ratio of the detection channel (high while the animal moves,
low at rest, when ripples happen) and the accelerometer. Then the intervals between detections: the detector's
refractory period is the hard lower edge."""
    BAD, NAMES, isi, kdet, on, raw = _st.BAD, _st.NAMES, _st.isi, _st.kdet, _st.on, _st.raw
    rd, t0 = _st.rd, _st.t0
    FS_LFP = _st._params['FS_LFP']
    tl, XL, fsl = swr.decimated(raw, NAMES, FS_LFP)
    XL = chq.interpolate_bad(XL.astype(np.float64), NAMES, BAD)

    def bp(X, band, fs, order=3):
        return sosfiltfilt(butter(order, band, btype="band", fs=fs, output="sos"), X, axis=-1)

    def smooth(y, n):
        return np.convolve(y, np.ones(n) / n, "same")

    th = bp(XL[kdet], (6, 10), fsl); de = bp(XL[kdet], (1, 4), fsl)
    ratio = smooth(np.abs(hilbert(th)) ** 2, int(2 * fsl)) / smooth(np.abs(hilbert(de)) ** 2, int(2 * fsl))
    mo = detect.motion_signal(raw)
    motion = np.interp(tl, *mo) if mo is not None else np.zeros(tl.size)
    mz = (motion - np.median(motion)) / (1.4826 * np.median(np.abs(motion - np.median(motion))) or 1.0)
    ratio_at = np.interp(on, tl, ratio); mz_at = np.interp(on, tl, mz)
    rest = (ratio < np.median(ratio)) & (mz < 1.0)
    print(f"{np.mean(np.interp(on, tl, rest.astype(float)) > 0.5) * 100:.0f} % of detections fall in rest "
          f"(theta / delta below its median and the accelerometer quiet), which is {rest.mean() * 100:.0f} % of the recording")

    fig, ax = plt.subplots(2, 1, figsize=(14, 5), sharex=True, layout="constrained", gridspec_kw={"height_ratios": [1, 2]})
    cnt, edges = np.histogram(on - t0, bins=np.arange(0, raw.duration + 10, 10))
    ax[0].bar(edges[:-1], cnt / 10 * 60, width=10, align="edge", color="C3")
    ax[0].set_ylabel("detections / min")
    ax[1].plot(tl - t0, ratio, lw=0.6, color="C0", label="theta / delta"); ax[1].set_yscale("log"); ax[1].set_ylabel("theta / delta")
    ax[1].vlines(on - t0, ratio.max() * 0.6, ratio.max(), color="C3", lw=0.4)
    b = ax[1].twinx(); b.plot(tl - t0, mz, lw=0.5, color="0.5"); b.set_ylabel("accelerometer (z)", color="0.5")
    ax[1].set_xlabel("time from the start of the recording (s)")

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5), layout="constrained")
    ax[0].hist(isi, bins=np.arange(0, 3000, 25), color="C3"); ax[0].axvline(float(rd["refr_time"]), color="k", ls="--", lw=1)
    ax[0].set_xlabel("interval to the next detection (ms)"); ax[0].set_ylabel("count"); ax[0].set_title("intervals (dashed: refractory)", fontsize=10)
    ax[1].scatter(ratio_at, mz_at, s=6, color="C3", alpha=0.5)
    ax[1].set_xscale("log"); ax[1].set_xlabel("theta / delta at the detection"); ax[1].set_ylabel("accelerometer z at the detection")
    ax[1].set_title("state at each detection", fontsize=10)
    _st.keep(locals())


@STEPS.append
def s04_cutting_out_the_events(_st):
    """## 3. Cutting out the events

Every detection, and as many **random times** (control: what the same averages look like when nothing in particular
happens), cut out ±`HALF_MS` from the raw branch at the full rate. Per event and contact this keeps:

- the wideband signal of the detection channel (full rate), and the same stretch of the detection branch — the
  band-passed signal the detector itself was given;
- the **ripple-band power** (`RIPPLE`, zero-phase band-pass, squared Hilbert envelope) on every contact, in `BIN_MS`
  bins;
- the **spiking** (300–3000 Hz with the probe-wide median removed, rectified) on every contact, in the same bins;
- the **1–40 Hz LFP** on every contact at 1250 Hz, for the sharp wave and the CSD."""
    BAD, BIN_MS, DET_CH, HALF_MS, N, NAMES = _st.BAD, _st.BIN_MS, _st.DET_CH, _st.HALF_MS, _st.N, _st.NAMES
    N_CONTROL, RIPPLE, SEED, SHARP, SPIKE_BAND, XL = _st.N_CONTROL, _st.RIPPLE, _st.SEED, _st.SHARP, _st.SPIKE_BAND, _st.XL
    bp, det, fsl, half, kdet, on = _st.bp, _st.det, _st.fsl, _st.half, _st.kdet, _st.on
    raw, tl = _st.raw, _st.tl
    fs = float(raw.fs)
    W = int(round(half * fs)); PAD = int(0.1 * fs)
    nb = int(round(BIN_MS / 1000 * fs))
    sos_r = butter(3, RIPPLE, btype="band", fs=fs, output="sos")
    sos_s = butter(3, SPIKE_BAND, btype="band", fs=fs, output="sos")
    idx_raw = [raw.names.index(n) for n in NAMES]

    def cut(times):
        """Per event: wideband detection channel, ripple power and spiking by contact (binned)."""
        wide, pw, mua = [], [], []
        for tt in times:
            i = int(np.searchsorted(raw.t, tt))
            X = raw.block(i - W - PAD, i + W + PAD, NAMES).T.astype(np.float64)
            X = chq.interpolate_bad(X, NAMES, BAD)
            R = sosfiltfilt(sos_r, X, axis=-1)
            P = np.abs(hilbert(R, axis=-1)) ** 2
            S = sosfiltfilt(sos_s, X, axis=-1); S = np.abs(S - np.median(S, 0))
            sl = slice(PAD, PAD + 2 * W)
            wide.append(X[kdet, sl].astype(np.float32))
            pw.append(P[:, sl].reshape(len(NAMES), -1, nb).mean(-1).astype(np.float32))
            mua.append(S[:, sl].reshape(len(NAMES), -1, nb).mean(-1).astype(np.float32))
        return np.array(wide), np.array(pw), np.array(mua)

    rng = np.random.default_rng(SEED)
    nc = N_CONTROL or N
    ctrl = np.sort(rng.uniform(raw.t[0] + half + 1, raw.t[-1] - half - 1, nc))
    WIDE, PW, MUA = cut(on)
    WIDE_C, PW_C, MUA_C = cut(ctrl)
    tw = (np.arange(2 * W) - W) / fs * 1000                     # ms, full rate
    tb = (np.arange(PW.shape[-1]) + 0.5) * BIN_MS - HALF_MS     # ms, bin centres

    # the detection branch's own (band-passed) signal of the detection channel, same stretches
    jd = det.names.index(DET_CH)
    DETSIG = np.array([det.block(int(np.searchsorted(det.t, tt)) - W, int(np.searchsorted(det.t, tt)) + W, [DET_CH])[:, 0] for tt in on], float)
    DETSIG_C = np.array([det.block(int(np.searchsorted(det.t, tt)) - W, int(np.searchsorted(det.t, tt)) + W, [DET_CH])[:, 0] for tt in ctrl], float)

    li = np.searchsorted(tl, on); lw_ = int(round(half * fsl))
    LFP = np.array([bp(XL[:, i - lw_ - 200:i + lw_ + 200], SHARP, fsl)[:, 200:-200] for i in li])
    lic = np.searchsorted(tl, ctrl)
    LFP_C = np.array([bp(XL[:, i - lw_ - 200:i + lw_ + 200], SHARP, fsl)[:, 200:-200] for i in lic])
    tlfp = (np.arange(LFP.shape[-1]) - lw_) / fsl * 1000
    print(f"{N} events and {nc} control times cut out; detection channel {DET_CH}")
    _st.keep(locals())


@STEPS.append
def s05_overlays_on_the_detection_channel(_st):
    """## 4. Overlays on the detection channel

Top: every detection's wideband signal on the detection channel, aligned on the TTL rising edge (one translucent line
each) with their mean; beside it the control times the same way. Middle: what the detector was given — the band-passed
signal of the detection branch — overlaid, with its RMS over the detector's own window (`rms_samples`) averaged over the
events and the control times. Bottom: a time–frequency map (wavelet power, relative to the control times)."""
    DETSIG, DETSIG_C, DET_CH, N, RIPPLE, W = _st.DETSIG, _st.DETSIG_C, _st.DET_CH, _st.N, _st.RIPPLE, _st.W
    WIDE, WIDE_C, ax, fig, fs, nc = _st.WIDE, _st.WIDE_C, _st.ax, _st.fig, _st.fs, _st.nc
    rd, tw = _st.rd, _st.tw
    ALPHA = max(0.02, min(0.3, 8 / N))
    fig, ax = plt.subplots(2, 2, figsize=(15, 8), sharex=True, layout="constrained")
    for a, Y, title in ((ax[0, 0], WIDE, f"{N} detections"), (ax[0, 1], WIDE_C, f"{nc} random times")):
        Yc = Y - np.median(Y[:, :W // 2], 1, keepdims=True)
        a.plot(tw, Yc.T, color="C0", alpha=ALPHA, lw=0.5)
        a.plot(tw, Yc.mean(0), color="k", lw=1.5)
        a.set_title(f"{DET_CH} wideband, {title}", fontsize=10); a.set_ylabel("µV")
    lim = np.percentile(np.abs(WIDE - np.median(WIDE, 1, keepdims=True)), 99.5)
    ax[0, 0].set_ylim(-lim, lim); ax[0, 1].set_ylim(-lim, lim)
    rms_n = int(float(rd["rms_samples"]))
    def rms(Y):
        return np.sqrt(np.apply_along_axis(lambda y: np.convolve(y ** 2, np.ones(rms_n) / rms_n, "same"), 1, Y))
    for a, Y, title in ((ax[1, 0], DETSIG, "detections"), (ax[1, 1], DETSIG_C, "random times")):
        a.plot(tw, Y.T, color="C3", alpha=ALPHA, lw=0.4)
        a.set_title(f"detection branch ({RIPPLE[0]:g}–{RIPPLE[1]:g} Hz) at the {title}", fontsize=10); a.set_ylabel("µV")
        a.set_xlabel("ms from the TTL rising edge")
    r_ev, r_c = rms(DETSIG).mean(0), rms(DETSIG_C).mean(0)
    ax[1, 0].plot(tw, r_ev, color="k", lw=1.5, label="RMS, detections"); ax[1, 0].plot(tw, r_c, color="0.5", lw=1.5, label="RMS, random times")
    ax[1, 1].plot(tw, r_c, color="0.5", lw=1.5)
    for a in ax[1]:
        a.set_ylim(-np.percentile(np.abs(DETSIG), 99.8), np.percentile(np.abs(DETSIG), 99.8))
    ax[1, 0].legend(frameon=False, fontsize=8, loc="lower left")
    print(f"RMS of the detector's input at the rising edge: {r_ev[W]:.1f} µV vs {r_c.mean():.1f} µV at random times "
          f"({r_ev[W] / r_c.mean():.1f}×); peak of the event average {r_ev.max():.1f} µV at {tw[int(np.argmax(r_ev))]:+.1f} ms")

    # wavelet (Morlet) power, decimated to 2.5 kHz first
    from scipy.signal import decimate as sdecimate
    def morlet_power(Y, fsy, freqs, n_cycles=7):
        """Analytic Morlet power: a Gaussian around each frequency on the positive frequencies only, so |.|² is the envelope."""
        n = Y.shape[-1]; F = np.fft.fft(Y, axis=-1); f = np.fft.fftfreq(n, 1 / fsy)
        out = np.empty((Y.shape[0], freqs.size, n))
        for k, f0 in enumerate(freqs):
            g = np.where(f > 0, 2 * np.exp(-0.5 * ((f - f0) / (f0 / n_cycles)) ** 2), 0.0)
            out[:, k] = np.abs(np.fft.ifft(F * g, axis=-1)) ** 2
        return out
    freqs = np.geomspace(5, 400, 60)
    Wd, Wcd = sdecimate(WIDE, 12, axis=-1), sdecimate(WIDE_C, 12, axis=-1)
    fsw = fs / 12
    P_ev = morlet_power(Wd.astype(float), fsw, freqs).mean(0)
    P_c = morlet_power(Wcd.astype(float), fsw, freqs).mean(0).mean(-1, keepdims=True)
    twd = (np.arange(Wd.shape[-1]) - Wd.shape[-1] // 2) / fsw * 1000
    fig, a = plt.subplots(1, 1, figsize=(10, 4), layout="constrained")
    m = slice(int(0.05 * Wd.shape[-1]), int(0.95 * Wd.shape[-1]))
    im = a.pcolormesh(twd[m], freqs, 10 * np.log10(P_ev[:, m] / P_c), cmap="RdBu_r", vmin=-4, vmax=4, shading="nearest")
    a.set_yscale("log"); a.set_ylabel("Hz"); a.set_xlabel("ms from the TTL rising edge")
    a.axhline(RIPPLE[0], color="k", ls=":", lw=0.8); a.axhline(RIPPLE[1], color="k", ls=":", lw=0.8)
    fig.colorbar(im, ax=a, label="dB vs random times"); a.set_title(f"{DET_CH}: power at the detections relative to random times", fontsize=10)
    _st.keep(locals())


@STEPS.append
def s06_what_the_detector_s_input_is_made_of_and(_st):
    """### What the detector's input is made of, and what the TTL itself does

The detector compares the RMS of its band-passed input with its own running SD, so a steady line in the band raises
the threshold and every brief transient that adds to it can cross. Left: the spectrum of the detection branch on the
detection channel (one minute), with the share of the band in the mains harmonics. Right: the 300–3000 Hz average of
the raw branch on every contact aligned on the TTL **falling** edge: anything locked to the output pulse itself (cross
talk from the TTL into the headstage) appears on every contact at the same delay, whatever the tissue does."""
    DET_CH, NAMES, PAD, RIPPLE, ax, det = _st.DET_CH, _st.NAMES, _st.PAD, _st.RIPPLE, _st.ax, _st.det
    fs, kdet, line, raw, sos_s = _st.fs, _st.kdet, _st.line, _st.raw, _st.sos_s
    from scipy.signal import welch
    mid = det.n // 2
    yd = det.block(mid - int(30 * fs), mid + int(30 * fs), [DET_CH])[:, 0].astype(float)
    f, P = welch(yd, fs=fs, nperseg=2 ** 15)
    inb = (f >= RIPPLE[0]) & (f <= RIPPLE[1])
    line_share = {h: P[inb & (np.abs(f - h) < 2)].sum() / P[inb].sum() for h in range(60, int(RIPPLE[1]) + 1, 60) if RIPPLE[0] <= h <= RIPPLE[1]}
    print("share of the detector's band in mains harmonics: " + ", ".join(f"{h} Hz {v * 100:.0f} %" for h, v in line_share.items()))
    offs = np.asarray(line["off"], float)[:len(line["on"])]
    offs = offs[(offs - 0.03 > raw.t[0]) & (offs + 0.03 < raw.t[-1])]
    w2 = int(0.02 * fs)
    HF = np.mean([sosfiltfilt(sos_s, raw.block(int(np.searchsorted(raw.t, tt)) - w2 - PAD, int(np.searchsorted(raw.t, tt)) + w2 + PAD, NAMES).T.astype(float), axis=-1)[:, PAD:-PAD]
                  for tt in offs], 0)
    t2 = (np.arange(2 * w2) - w2) / fs * 1000
    k_art = int(np.argmax(np.abs(HF).mean(0)))
    print(f"TTL-locked transient: largest {t2[k_art]:+.2f} ms after the falling edge, {np.median(np.abs(HF[:, k_art])):.0f} µV median over the contacts "
          f"(range {np.abs(HF[:, k_art]).min():.0f}–{np.abs(HF[:, k_art]).max():.0f}): " + ("on every contact alike — cross talk from the pulse, not tissue"
          if np.abs(HF[:, k_art]).min() > 0.5 * np.median(np.abs(HF[:, k_art])) else "uneven over the contacts"))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), layout="constrained")
    sel = (f >= 50) & (f <= 400)
    ax[0].semilogy(f[sel], P[sel], color="C3", lw=0.8); ax[0].axvspan(*RIPPLE, color="0.9")
    ax[0].set_xlabel("Hz"); ax[0].set_ylabel("µV²/Hz"); ax[0].set_title(f"detection branch, {DET_CH}", fontsize=10)
    for j in range(len(NAMES)):
        ax[1].plot(t2, HF[j], color="C3" if j == kdet else "0.3", lw=0.6, alpha=0.7)
    ax[1].axvline(0, color="C0", ls="--", lw=0.8); ax[1].set_xlabel("ms from the TTL falling edge"); ax[1].set_ylabel("µV")
    ax[1].set_title("300–3000 Hz average on every contact, aligned on the falling edge", fontsize=10)
    _st.keep(locals())


@STEPS.append
def s07_over_the_probe_by_depth(_st):
    """## 5. Over the probe, by depth

A ripple is local to *stratum pyramidale* and comes with a sharp wave that reverses just below it and a burst of
pyramidal-cell spiking. So the averages over all detections, by depth:

1. **ripple-band power** relative to the control times (dB) — a real ripple layer is a band of a few contacts;
2. **spiking** relative to the control times;
3. the **1–40 Hz LFP** (sharp wave), as recorded, with the probe-wide median removed beside it;
4. its **CSD** within each of the probe's two columns (50 µm spacing; sinks blue).

The profile at the detection (±25 ms) is drawn against depth beside the maps, with the control's spread (5–95 % of
200 resamplings of the control times) as the band a real effect must leave."""
    BAD, DEPTH, MUA, MUA_C, NAMES, PW = _st.BAD, _st.DEPTH, _st.MUA, _st.MUA_C, _st.NAMES, _st.PW
    PW_C, RIPPLE, a, ax, b, fig = _st.PW_C, _st.RIPPLE, _st.a, _st.ax, _st.b, _st.fig
    im, kdet, nc, rng, tb, title = _st.im, _st.kdet, _st.nc, _st.rng, _st.tb, _st.title
    def rel_db(E, C):
        return 10 * np.log10(E.mean(0) / C.mean(0).mean(-1, keepdims=True))
    RP, MP = rel_db(PW, PW_C), rel_db(MUA, MUA_C)
    win = np.abs(tb) <= 25
    prof_r, prof_m = RP[:, win].mean(1), MP[:, win].mean(1)
    boot_r, boot_m = [], []
    for _ in range(200):
        k = rng.integers(0, nc, nc); h = rng.integers(0, nc, nc)
        boot_r.append(10 * np.log10(PW_C[k][:, :, win].mean((0, 2)) / PW_C[h].mean((0, 2))))
        boot_m.append(10 * np.log10(MUA_C[k][:, :, win].mean((0, 2)) / MUA_C[h].mean((0, 2))))
    boot_r, boot_m = np.percentile(boot_r, [5, 95], 0), np.percentile(boot_m, [5, 95], 0)
    badrow = np.isin(NAMES, BAD)

    fig, ax = plt.subplots(1, 4, figsize=(16, 7), layout="constrained", gridspec_kw={"width_ratios": [2, 1, 2, 1]})
    for (a, b), M, prof, boot, title in (((ax[0], ax[1]), RP, prof_r, boot_r, f"ripple-band power ({RIPPLE[0]:g}–{RIPPLE[1]:g} Hz)"),
                                         ((ax[2], ax[3]), MP, prof_m, boot_m, "spiking (300–3000 Hz)")):
        v = max(1.0, np.percentile(np.abs(M), 99))
        im = a.pcolormesh(tb, DEPTH, M, cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
        fig.colorbar(im, ax=a, label="dB vs random times", shrink=0.7)
        a.set_title(title, fontsize=10); a.set_xlabel("ms from the TTL"); a.set_ylabel("height above tip (µm)")
        a.axhline(DEPTH[kdet], color="k", lw=0.8, ls=":")
        b.fill_betweenx(DEPTH, boot[0], boot[1], color="0.85", label="random times, 5–95 %")
        b.plot(prof, DEPTH, "o-", ms=3, color="C3", label="detections, ±25 ms")
        b.plot(prof[badrow], DEPTH[badrow], "x", color="k", ms=6)
        b.axvline(0, color="0.5", lw=0.8); b.set_xlabel("dB"); b.set_yticks([]); b.legend(frameon=False, fontsize=7)
    for name, prof, boot in (("ripple-band power", prof_r, boot_r), ("spiking", prof_m, boot_m)):
        above = (prof > boot[1]) & ~badrow
        print(f"{name}: largest at {NAMES[int(np.argmax(prof))]} ({DEPTH[int(np.argmax(prof))]:.0f} µm, {prof.max():+.1f} dB); "
              f"above the control on {above.sum()} contacts" + (f" ({DEPTH[above].min():.0f}–{DEPTH[above].max():.0f} µm)" if above.any() else ""))
    _st.keep(locals())


@STEPS.append
def s08(_st):
    """(no notes)"""
    DEPTH, LFP, LFP_C, NAMES, a, ax = _st.DEPTH, _st.LFP, _st.LFP_C, _st.NAMES, _st.a, _st.ax
    badrow, fig, im, j, kdet, layout = _st.badrow, _st.fig, _st.im, _st.j, _st.kdet, _st.layout
    title, tlfp, v = _st.title, _st.tlfp, _st.v
    def column_csd(L):
        """Second difference within each column of the Poly2 (50 µm), sinks negative, rows at the column's contacts."""
        out = np.full_like(L, np.nan)
        x = np.array([next(c for c in layout["contacts"] if c["name"] == n)["x_um"] for n in NAMES])
        for xc in np.unique(x):
            rows = np.flatnonzero(x == xc)
            rows = rows[np.argsort(-DEPTH[rows])]
            Lc = L[rows]
            d = np.diff(DEPTH[rows]).mean() / 1000.0
            C = np.full_like(Lc, np.nan)
            C[1:-1] = -(Lc[:-2] - 2 * Lc[1:-1] + Lc[2:]) / d ** 2
            out[rows] = C
        return out

    Lm = LFP.mean(0); Lm_c = LFP_C.mean(0)
    Lr = Lm - np.median(Lm, 0)
    C = column_csd(Lm)
    fig, ax = plt.subplots(1, 3, figsize=(16, 7), sharey=True, layout="constrained")
    for a, L, title in ((ax[0], Lm, "as recorded"), (ax[1], Lr, "probe-wide median removed")):
        sc = 25 / max(np.ptp(L, 1).max(), 1e-9)
        for j in range(len(NAMES)):
            a.plot(tlfp, L[j] * sc + DEPTH[j], color="0.6" if badrow[j] else ("C3" if j == kdet else "0.15"), lw=0.8)
        a.set_title(f"1–40 Hz at the detections, {title}\n({25 / sc:.0f} µV per 25 µm)", fontsize=10); a.set_xlabel("ms")
    ax[0].set_ylabel("height above tip (µm)")
    v = np.nanpercentile(np.abs(C), 98) or 1.0
    im = ax[2].pcolormesh(tlfp, DEPTH, np.ma.masked_invalid(C), cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
    fig.colorbar(im, ax=ax[2], label="CSD (µV/mm², sinks negative)", shrink=0.7)
    ax[2].set_title("CSD of the average, within each column", fontsize=10); ax[2].set_xlabel("ms")
    pp = np.ptp(Lm[:, np.abs(tlfp) <= 50], 1)
    print(f"1–40 Hz deflection within ±50 ms: {np.median(pp):.0f} µV median peak-to-peak over the probe "
          f"(random times: {np.median(np.ptp(Lm_c[:, np.abs(tlfp) <= 50], 1)):.0f} µV); "
          f"sign at the detection channel {Lm[kdet, np.argmin(np.abs(tlfp))]:+.0f} µV, "
          f"polarity changes over the probe: {'yes' if (np.sign(Lr[:, np.argmin(np.abs(tlfp))]) > 0).any() and (np.sign(Lr[:, np.argmin(np.abs(tlfp))]) < 0).any() else 'no'} (median removed)")
    _st.keep(locals())


@STEPS.append
def s09_the_offline_detector_on_the_same_channel(_st):
    """## 6. The offline detector on the same channel

The standard offline method (normalised squared signal, 120–200 Hz, peak > 5 SD, edges at 2 SD, 15–100 ms; the
project's `swr_nss`) on the detection channel of the raw branch, and once more on the contact with the most ripple
power. A detection is **confirmed** when it falls within `TOL_MS` of an offline ripple. Offline thresholds are relative
to the whole recording, so the comparison is about *which* events, not how many."""
    BAD, DEPTH, DETSIG, DETSIG_C, DET_CH, L = _st.BAD, _st.DEPTH, _st.DETSIG, _st.DETSIG_C, _st.DET_CH, _st.L
    N, NAMES, XL, a, ax, bp = _st.N, _st.NAMES, _st.XL, _st.a, _st.ax, _st.bp
    fsl, j, on, raw, rms, sel = _st.fsl, _st.j, _st.on, _st.raw, _st.rms, _st.sel
    title, tw = _st.title, _st.tw
    TOL_MS = _st._params['TOL_MS']
    NSS = dict(low_hz=120.0, high_hz=200.0, order=3, smooth_ms=swr.NSS_SMOOTH_MS)
    online = {"name": "online", "label": "Ripple Detector TTL", "events": [{"start": float(a), "end": float(a), "peak": float(a)} for a in on],
              "t0": float(raw.t[0]), "t1": float(raw.t[-1])}

    def offline(ch):
        t, filt, nss, _ = swr.nss_signal(raw, ch, **NSS)
        kept, rej = swr.nss_events(nss, t, 2.0, 5.0, 15.0, 100.0, 30.0)
        return {"name": f"nss_{ch}", "label": f"offline NSS on {ch}", "events": kept, "rejected": rej,
                "t0": float(raw.t[0]), "t1": float(raw.t[-1]), "channel": ch}

    power = [np.mean(bp(XL[j], (120, 200), fsl) ** 2) if NAMES[j] not in BAD else 0 for j in range(len(NAMES))]
    best_ch = NAMES[int(np.argmax(power))]
    OFF = {ch: offline(ch) for ch in dict.fromkeys([DET_CH, best_ch])}
    MATCH = {}
    for ch, res in OFF.items():
        c = detect.compare(res, online, tol_ms=TOL_MS, include_rejected=True)
        MATCH[ch] = c
        st = {}
        for r in c["rows_b"]:
            st[r["status"]] = st.get(r["status"], 0) + 1
        print(f"offline on {ch} ({DEPTH[NAMES.index(ch)]:.0f} µm): {len(res['events'])} ripples ({len(res['events']) / raw.duration * 60:.1f}/min), "
              f"{len(res['rejected'])} rejected by duration")
        print(f"   online detections confirmed: {c['n_matched']} of {N} ({c['n_matched'] / N * 100:.0f} %); "
              f"on an offline candidate rejected by duration: {c['n_b_on_rejected']}; offline ripples caught online: "
              f"{c['n_matched']} of {len(res['events'])} ({(c['a_caught_frac'] or 0) * 100:.0f} %)")
        if c["latency_ms"]:
            L = c["latency_ms"]
            print(f"   TTL − offline start: {L['median']:+.1f} ms median ({L['mean']:+.1f} ± {L['sd']:.1f})")
    status = np.array([r["status"] for r in sorted(MATCH[DET_CH]["rows_b"], key=lambda r: r["start"])])
    confirmed = status == "matched"

    # the averages again, split by whether the offline detector agrees
    fig, ax = plt.subplots(1, 2, figsize=(14, 4), sharey=True, layout="constrained")
    for a, sel, title in ((ax[0], confirmed, "confirmed offline"), (ax[1], ~confirmed, "not confirmed")):
        if sel.any():
            a.plot(tw, rms(DETSIG[sel]).mean(0), color="k", lw=1.5, label="detection branch RMS")
            a.plot(tw, rms(DETSIG_C).mean(0), color="0.5", lw=1.5, label="random times")
        a.set_title(f"{title}: {sel.sum()} detections", fontsize=10); a.set_xlabel("ms from the TTL")
    ax[0].set_ylabel("µV"); ax[0].legend(frameon=False, fontsize=8)
    _st.keep(locals())


@STEPS.append
def s10_spectrograms(_st):
    """## 7. Spectrograms

Wavelet (Morlet, 7 cycles) power of the wideband signal around each event, in dB relative to the same channel at the
random times — so steady lines (the 180 Hz mains harmonic) and the 1/f slope divide out and only what the event adds
is left. On two channels: the detection channel, and `PYR_CH`, the contact the depth analysis puts in or near
*stratum pyramidale* (where ripples are largest; set it after `where_am_i`). Averages for every detection, those the
offline detector confirms and those it does not, and the **offline** ripples themselves (NSS on `PYR_CH`, aligned on
their peak) as the reference for what a ripple looks like here. Then single events, and the frequency each event peaks
at inside the ripple band."""
    DEPTH, DET_CH, N, NAMES, OFF, P = _st.DEPTH, _st.DET_CH, _st.N, _st.NAMES, _st.OFF, _st.P
    PAD, RIPPLE, Y, a, ax, c = _st.PAD, _st.RIPPLE, _st.Y, _st.a, _st.ax, _st.c
    ch, confirmed, ctrl, fig, fs, im = _st.ch, _st.confirmed, _st.ctrl, _st.fig, _st.fs, _st.im
    morlet_power, nc, offline, on, r, raw = _st.morlet_power, _st.nc, _st.offline, _st.on, _st.r, _st.raw
    sdecimate, sel, title = _st.sdecimate, _st.sel, _st.title
    PYR_CH = _st._params['PYR_CH']                     # presumed s. pyramidale (≈ 275 µm above the tip on 10-31); None = the detection channel only
    SPEC_FREQS = np.geomspace(20, 400, 70)
    SPEC_DEC = _st._params['SPEC_DEC']                        # decimate 30 kHz → 2.5 kHz before the wavelet
    SPEC_MS = _st._params['SPEC_MS']
    chans = list(dict.fromkeys([DET_CH] + ([PYR_CH] if PYR_CH else [])))
    ws = int(SPEC_MS / 1000 * fs)

    def wide_cut(times, ch):
        return np.array([raw.block(int(np.searchsorted(raw.t, tt)) - ws - PAD, int(np.searchsorted(raw.t, tt)) + ws + PAD, [ch])[:, 0]
                         for tt in times], float)

    def spec(Y):
        """dB-ready power, (events, freqs, time) at fs / SPEC_DEC, padding trimmed."""
        Yd = sdecimate(Y, SPEC_DEC, axis=-1)
        P = morlet_power(Yd, fs / SPEC_DEC, SPEC_FREQS)
        p = PAD // SPEC_DEC
        return P[..., p:-p]

    off_pyr = offline(PYR_CH) if PYR_CH else OFF[DET_CH]
    off_peaks = np.array([e["peak"] for e in off_pyr["events"]])
    off_peaks = off_peaks[(off_peaks - 0.3 > raw.t[0]) & (off_peaks + 0.3 < raw.t[-1])]
    SP, REF = {}, {}
    for ch in chans:
        REF[ch] = spec(wide_cut(ctrl, ch)).mean((0, 2))[:, None]          # per-frequency power at random times
        SP[ch] = {"detections": spec(wide_cut(on, ch)), "offline": spec(wide_cut(off_peaks, ch))}
    ts_ = (np.arange(SP[DET_CH]["detections"].shape[-1]) - SP[DET_CH]["detections"].shape[-1] // 2) / (fs / SPEC_DEC) * 1000
    print(f"{N} detections, {off_peaks.size} offline ripples on {PYR_CH or DET_CH} ({off_pyr['label']}), "
          f"{nc} random times; channels {', '.join(f'{c} ({DEPTH[NAMES.index(c)]:.0f} µm)' for c in chans)}")

    groups = [("all detections", SP[DET_CH]["detections"].shape[0] and np.ones(N, bool), "detections"),
              ("confirmed offline", confirmed, "detections"), ("not confirmed", ~confirmed, "detections"),
              (f"offline ripples on {PYR_CH or DET_CH}", None, "offline")]
    fig, ax = plt.subplots(len(chans), 4, figsize=(18, 4 * len(chans)), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for r, ch in enumerate(chans):
        for c, (title, sel, key) in enumerate(groups):
            P = SP[ch][key] if sel is None else SP[ch][key][sel]
            a = ax[r, c]
            if not len(P):
                a.set_title(f"{title}: none", fontsize=9); continue
            im = a.pcolormesh(ts_, SPEC_FREQS, 10 * np.log10(P.mean(0) / REF[ch]), cmap="RdBu_r", vmin=-5, vmax=5, shading="nearest")
            a.set_yscale("log"); a.axhline(RIPPLE[0], color="k", ls=":", lw=0.7); a.axhline(RIPPLE[1], color="k", ls=":", lw=0.7)
            a.axvline(0, color="k", lw=0.5)
            a.set_title(f"{ch} ({DEPTH[NAMES.index(ch)]:.0f} µm): {title} (n = {len(P)})", fontsize=9)
        ax[r, 0].set_ylabel("Hz")
    for a in ax[-1]:
        a.set_xlabel("ms from the TTL (offline: from the ripple peak)")
    fig.colorbar(im, ax=ax, label="dB vs random times", shrink=0.6)
    _st.keep(locals())


@STEPS.append
def s11_single_events(_st):
    """### Single events

The first 48 detections in recorded order (the same as the viewer's first page) on `PYR_CH`, 60–400 Hz, only the gain
over the random times (0–12 dB), each with the wideband trace drawn over its spectrogram (white), ✓ = confirmed offline; then the strongest offline ripples the same way."""
    DET_CH, N, P, PAD, PYR_CH, REF = _st.DET_CH, _st.N, _st.P, _st.PAD, _st.PYR_CH, _st.REF
    SP, SPEC_DEC, SPEC_FREQS, Y, a, b = _st.SP, _st.SPEC_DEC, _st.SPEC_FREQS, _st.Y, _st.a, _st.b
    ch, confirmed, fig, im, lim, off_peaks = _st.ch, _st.confirmed, _st.fig, _st.im, _st.lim, _st.off_peaks
    off_pyr, on, raw, sdecimate, t0, ts_ = _st.off_pyr, _st.on, _st.raw, _st.sdecimate, _st.t0, _st.ts_
    wide_cut, yd = _st.wide_cut, _st.yd
    def spec_gallery(P, Y, titles, ch, suptitle, cols=8):
        n = len(P); rows = -(-n // cols)
        fig, axs = plt.subplots(rows, cols, figsize=(2.3 * cols, 1.9 * rows), sharex=True, sharey=True, layout="constrained", squeeze=False)
        for a in axs.flat[n:]:
            a.set_axis_off()
        yd = sdecimate(Y, SPEC_DEC, axis=-1)[:, PAD // SPEC_DEC:-(PAD // SPEC_DEC)]
        hi = SPEC_FREQS >= 60
        lim = np.percentile(np.abs(yd - np.median(yd, 1, keepdims=True)), 99.5)
        for a, Pi, yi, tt in zip(axs.flat, P, yd, titles):
            im = a.pcolormesh(ts_, SPEC_FREQS[hi], 10 * np.log10(Pi[hi] / REF[ch][hi]), cmap="magma", vmin=0, vmax=12, shading="nearest")
            a.set_yscale("log")
            b = a.twinx(); b.plot(ts_, yi - np.median(yi), color="w", lw=0.4, alpha=0.8); b.set_yticks([])
            b.set_ylim(-lim * 2.5, lim * 2.5)
            a.set_title(tt, fontsize=7)
        fig.colorbar(im, ax=axs, label="dB vs random times", shrink=0.5)
        fig.suptitle(suptitle, fontsize=10)
        plt.show()

    ch = PYR_CH or DET_CH
    ids = np.arange(min(48, N))
    spec_gallery(SP[ch]["detections"][ids], wide_cut(on[ids], ch), [f"#{i} {on[i] - t0:.1f} s {'✓' if confirmed[i] else ''}" for i in ids], ch,
                 f"detections 0–{ids[-1]} on {ch}: wavelet power gain with the wideband trace")
    sc_ = np.array([e["score"] for e in off_pyr["events"] if raw.t[0] < e["peak"] - 0.3 and e["peak"] + 0.3 < raw.t[-1]])
    top = np.argsort(sc_)[::-1][:min(24, sc_.size)]
    spec_gallery(SP[ch]["offline"][top], wide_cut(off_peaks[top], ch), [f"{off_peaks[i] - t0:.1f} s, NSS {sc_[i]:.0f}" for i in top], ch,
                 f"the {top.size} strongest offline ripples on {ch}, aligned on their peak")
    _st.keep(locals())


@STEPS.append
def s12_peak_frequency(_st):
    """### Peak frequency

Per event, the frequency of the largest power gain (dB vs random times) between 100 and 300 Hz within ±25 ms of the
alignment point, on `PYR_CH`. Ripples in rat CA1 sit at about 140–200 Hz; a pile-up at one frequency across events is a
line or an artefact, not a rhythm."""
    P, REF, SP, SPEC_FREQS, ax, ch = _st.P, _st.REF, _st.SP, _st.SPEC_FREQS, _st.ax, _st.ch
    confirmed, ts_ = _st.confirmed, _st.ts_
    fb = (SPEC_FREQS >= 100) & (SPEC_FREQS <= 300)
    tw25 = np.abs(ts_) <= 25
    def peak_f(P):
        G = 10 * np.log10(P[:, fb][:, :, tw25].mean(-1) / REF[ch][fb, 0])
        return SPEC_FREQS[fb][np.argmax(G, 1)], G.max(1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
    bins = np.geomspace(100, 300, 25)
    for (label, P), col in zip((("confirmed", SP[ch]["detections"][confirmed]), ("not confirmed", SP[ch]["detections"][~confirmed]),
                                ("offline ripples", SP[ch]["offline"])), ("C2", "C3", "k")):
        if not len(P):
            continue
        pf, g = peak_f(P)
        ax[0].hist(pf, bins=bins, histtype="step", lw=1.5, color=col, density=True, label=f"{label} (median {np.median(pf):.0f} Hz)")
        ax[1].hist(g, bins=30, histtype="step", lw=1.5, color=col, density=True, label=label)
        print(f"{label:16s}: peak {np.median(pf):.0f} Hz median (IQR {np.percentile(pf, 25):.0f}–{np.percentile(pf, 75):.0f}), gain {np.median(g):.1f} dB median")
    ax[0].set_xscale("log"); ax[0].set_xlabel("peak frequency (Hz)"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_xlabel("largest gain, 100–300 Hz (dB vs random times)"); ax[1].legend(frameon=False, fontsize=8)
    _st.keep(locals())


@STEPS.append
def s13_viewer_every_detection(_st):
    """## 8. Viewer: every detection

One tile per detection in recorded order, ±100 ms around the TTL rising edge (dashed): the detection channel wideband
(grey, its own scale) with the ripple band (zero-phase, `RIPPLE`) drawn over it, magnified. The tile's title gives the
detection number, its time, and whether the offline detector confirms it (✓). `PAGE` tiles per figure."""
    DET_CH, N, RIPPLE, WIDE, a, confirmed = _st.DET_CH, _st.N, _st.RIPPLE, _st.WIDE, _st.a, _st.confirmed
    fig, ids, on, sos_r, t0, tw = _st.fig, _st.ids, _st.on, _st.sos_r, _st.t0, _st.tw
    v = _st.v
    PAGE = _st._params['PAGE']
    VIEW_MS = _st._params['VIEW_MS']
    v = np.abs(tw) <= VIEW_MS
    RB = sosfiltfilt(sos_r, WIDE.astype(float), axis=-1)
    ylim = np.percentile(np.abs(WIDE[:, v] - np.median(WIDE[:, v], 1, keepdims=True)), 99.5)
    rlim = np.percentile(np.abs(RB[:, v]), 99.5)
    for p0 in range(0, N, PAGE):
        ids = range(p0, min(p0 + PAGE, N))
        fig, axs = plt.subplots(6, 8, figsize=(18, 11), sharex=True, layout="constrained")
        for a in axs.flat:
            a.set_axis_off()
        for a, i in zip(axs.flat, ids):
            a.set_axis_on(); a.set_yticks([])
            y = WIDE[i, v] - np.median(WIDE[i, v])
            a.plot(tw[v], y, color="0.55", lw=0.5)
            a.plot(tw[v], RB[i, v] / rlim * ylim * 0.5, color="C3", lw=0.6)
            a.axvline(0, color="k", ls="--", lw=0.6)
            a.set_ylim(-ylim, ylim)
            a.set_title(f"#{i}  {on[i] - t0:.1f} s {'✓' if confirmed[i] else ''}", fontsize=8, color="C2" if confirmed[i] else "k")
        fig.suptitle(f"detections {p0}–{min(p0 + PAGE, N) - 1} of {N}: {DET_CH} wideband (grey, ±{ylim:.0f} µV) and "
                     f"{RIPPLE[0]:g}–{RIPPLE[1]:g} Hz (red, ±{rlim:.0f} µV)", fontsize=10)
        plt.show()
    _st.keep(locals())


@STEPS.append
def s14_one_detection_over_the_whole_probe(_st):
    """### One detection over the whole probe

`show_event(i)` draws detection `i` on every contact by depth: wideband, ripple band and spiking band, ±150 ms. Below,
three examples: the detection with the most ripple-band power on its channel, a typical one and the least. With
`ipywidgets` installed the last cell gives a slider over all of them."""
    BAD, DEPTH, DET_CH, N, NAMES, PAD = _st.BAD, _st.DEPTH, _st.DET_CH, _st.N, _st.NAMES, _st.PAD
    RB, RIPPLE, Y, a, ax, badrow = _st.RB, _st.RIPPLE, _st.Y, _st.a, _st.ax, _st.badrow
    confirmed, fig, fs, i, j, k = _st.confirmed, _st.fig, _st.fs, _st.i, _st.j, _st.k
    kdet, on, q, raw, sc, sos_r = _st.kdet, _st.on, _st.q, _st.raw, _st.sc, _st.sos_r
    sos_s, t0, title, tw = _st.sos_s, _st.t0, _st.title, _st.tw
    def show_event(i, half_ms=150.0):
        tt = on[i]; j = int(np.searchsorted(raw.t, tt)); w = int(half_ms / 1000 * fs)
        X = raw.block(j - w - PAD, j + w + PAD, NAMES).T.astype(np.float64)
        X = chq.interpolate_bad(X, NAMES, BAD)
        R = sosfiltfilt(sos_r, X, axis=-1)[:, PAD:-PAD]
        S = sosfiltfilt(sos_s, X, axis=-1); S = (S - np.median(S, 0))[:, PAD:-PAD]
        X = X[:, PAD:-PAD]; X = X - np.median(X, 1, keepdims=True)
        tm = (np.arange(X.shape[1]) - w) / fs * 1000
        fig, ax = plt.subplots(1, 3, figsize=(16, 8), sharey=True, layout="constrained")
        for a, Y, title, q in ((ax[0], X, "wideband", 99), (ax[1], R, f"{RIPPLE[0]:g}–{RIPPLE[1]:g} Hz", 99.5), (ax[2], S, "300–3000 Hz, median removed", 99.9)):
            sc = 12.5 / (np.percentile(np.abs(Y), q) or 1)
            for k in range(len(NAMES)):
                a.plot(tm, Y[k] * sc + DEPTH[k], color="0.6" if badrow[k] else ("C3" if k == kdet else "0.15"), lw=0.5)
            a.axvline(0, color="C0", ls="--", lw=0.8)
            a.set_title(f"{title} ({1 / sc * 25:.0f} µV per 25 µm)", fontsize=10); a.set_xlabel("ms from the TTL")
        ax[0].set_ylabel("height above tip (µm)")
        fig.suptitle(f"detection #{i} at {tt - t0:.2f} s — {'confirmed' if confirmed[i] else 'not confirmed'} offline; "
                     f"{DET_CH} in red", fontsize=11)
        plt.show()

    strength = (RB[:, np.abs(tw) <= 25] ** 2).mean(1)
    order = np.argsort(strength)
    for i in (order[-1], order[N // 2], order[0]):
        show_event(int(i))
    _st.keep(locals())


@STEPS.append
def s15(_st):
    """(no notes)"""
    N, show_event = _st.N, _st.show_event
    try:
        import ipywidgets as widgets
        widgets.interact(show_event, i=widgets.IntSlider(min=0, max=N - 1, step=1, value=0, continuous_update=False),
                         half_ms=widgets.fixed(150.0))
    except ImportError:
        print("ipywidgets is not installed: call show_event(i) for any detection 0 ..", N - 1)
    _st.keep(locals())


def run(cfg: dict, out=None) -> dict:
    return run_steps(STEPS, cfg, out)
