"""Writes swr_stim_sessions.ipynb next to this file. Cells are separated by '# %% [markdown]' / '# %%'.
Run: python notebooks/build_notebook.py, then jupyter nbconvert --execute --inplace notebooks/swr_stim_sessions.ipynb"""
import json
from pathlib import Path

SRC = r'''
# %% [markdown]
# # Closed-loop SWR stimulation: sessions compared, every detection, online vs offline
#
# Recordings in which the online Ripple Detector ran with the same settings while the stimulation changed between sessions.
# The configuration file (`CONFIG` below) lists the sessions, the contacts and every threshold; nothing in this notebook is
# specific to one dataset. Three parts:
#
# 1. **Sessions compared.** What the loop did in each session (detections, stimuli, latency, artefact size), the LFP and CSD
#    around every stimulus by depth, and whether a stimulus cut the ripple short (ripple-band power after stimulated against
#    unstimulated detections).
# 2. **Every online detection**, aligned on the raw signal of the detector's input contact with its 150–250 Hz band, the
#    stimulus and which offline methods found the same event, for inspection by eye; and one interactive page per session
#    with every contact raw and at 150–250 Hz, the CSD and the laminar profiles of each event, and verdict buttons.
# 3. **Online against offline.** Five offline detectors (NSS at 120–200 and 150–250 Hz, the consensus trace, the laminar
#    detector, sharp wave first) on the same sessions: how many online detections each confirms, how many offline events the
#    online detector caught, the timing, which events every method agrees on, and examples of each group.
#
# Signals are decimated to 1250 Hz from the raw branch (Record Node 110: Channel Map only); electrical stimulus artefacts are
# replaced by a straight line from 1 ms before to 5 ms after each stimulus before decimating, so they cannot ring into the
# ripple band. Stretches a transient made unusable (the median over contacts more than 10 robust SDs from baseline, or the
# contacts a detector reads more than 20 robust SDs on their own, ± 0.5 s) are left out of every detector's normalisation, and
# events peaking in them are rejected: one such transient is enough to wreck NSS, which squares the signal before normalising.
# Rest = theta / delta of the probe-wide median below its median with the accelerometer near rest; theta state =
# theta / delta in its top fifth.

# %%
import sys, tomllib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

HERE = Path.cwd()
PKG = HERE.parent if HERE.name == "notebooks" else HERE
sys.path.insert(0, str(PKG))
from swr_analysis import plots as P
from swr_analysis.compare import pool, key_of, match_online
from swr_analysis.session import METHODS, open_session

CONFIG = PKG / "configs" / "u1_20261104_stimtest.toml"
cfg = tomllib.load(open(CONFIG, "rb"))
OUT = PKG / "output" / CONFIG.stem
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110})

S = [open_session(Path(cfg["data"]["root"]) / x["folder"], cfg, x.get("label", ""), x.get("notes", ""), cache_dir=PKG / "output" / "cache",
                  control=bool(x.get("control", False)))
     for x in cfg["sessions"]]

# %% [markdown]
# ## 1. The sessions
#
# 15:21 and 17:37 were recorded without the stimulator connected and are the controls (15:21's TTL2 pulses are commands that
# reached nothing). Detector settings that differ from the most common value are listed per session; the stimulus is grouped from the TTL pulses
# (pulses closer than 50 ms are one stimulus). The artefact is the median, over the first 40 stimuli, of the median
# peak-to-peak across good electrodes from 0.5 ms before to 3 ms after the stimulus, at the full rate. The laminar detector's
# ripple layer and its confidence (how far the layer stands out of the depth profile, robust SDs; > 4 is a clear layer) say
# where the ripples are in each session.

# %%
from collections import Counter
common = {k: Counter(s.online.detector_params.get(k) for s in S).most_common(1)[0][0] for k in S[0].online.detector_params}
art = {s.label: P.stim_artifact_uV(s) for s in S}
print(f"{'session':8s}{'min':>6s}{'masked':>8s}{'det/min':>9s}{'stimuli':>9s}{'pulses':>8s}{'width ms':>10s}{'stim %':>8s}{'lat ms':>8s}{'artefact µV':>13s}{'rest min':>10s}{'layer':>9s}{'conf':>6s}  differs")
for s in S:
    o = s.online
    diff = {k: v for k, v in o.detector_params.items() if v != common.get(k)}
    li = s.laminar_info
    print(f"{s.label:8s}{s.duration / 60:6.1f}{100 * s.masks['A'].mean():7.2f}%{o.detections.size / (s.duration / 60):9.1f}{o.stim_on.size:9d}"
          f"{(np.median(o.pulses_per_stim) if o.stim_on.size else 0):8.0f}{(np.median(o.stim_width_ms) if o.stim_on.size else 0):10.2f}"
          f"{100 * o.stimulated.mean():8.0f}{np.nanmedian(o.stim_latency_ms) if o.stimulated.any() else np.nan:8.2f}{art[s.label]:13.0f}"
          f"{s.rest_min:10.1f}{s.lay.names[li['channel']]:>9s}{li['confidence']:6.1f}  {diff or ''}")
print("\nnotes:"); [print(f"  {s.label}: {s.notes}") for s in S]
print("\ncontacts left out:", {s.label: sorted(s.bad) for s in S[:1]}, "(first session; others in s.bad)")
fig = P.fig_overview(S); plt.show()

# %% [markdown]
# ### Where the ripples are, session by session
#
# Left: the laminar detector's depth profile (each contact's local ripple-band tail, median over neighbours within 50 µm); its
# peak is the ripple layer. Right: the 150–250 Hz envelope at rest by depth. If the probe had moved between sessions, these
# would shift.

# %%
cols = P.session_colors(len(S))
fig, ax = plt.subplots(1, 2, figsize=(11, 6), sharey=True, layout="constrained")
for s, c in zip(S, cols):
    li = s.laminar_info; zr = s.lay.z[li["rows"]]
    ax[0].plot(li["supported"], zr, "o-", ms=3, color=c, label=s.label)
    ax[1].plot(s.cen[s.good], s.lay.z[s.good], "o-", ms=3, color=c)
for n in cfg["detection"]["layer"]:
    for a in ax:
        a.axhline(S[0].lay.z[S[0].lay.index(n)], color=P.MARK, lw=0.4)
ax[0].set_xlabel("local ripple tail (supported profile)"); ax[1].set_xlabel("150–250 Hz envelope at rest (µV)")
ax[0].set_ylabel("height above tip (µm)"); ax[0].legend(frameon=False, fontsize=8)
plt.show()

# %% [markdown]
# ## 2. Responses compared across sessions
#
# ### LFP and CSD around every stimulus
#
# Mean 1–300 Hz LFP by depth from 50 ms before to 500 ms after each stimulus (top), and its CSD (bottom; a quadratic in depth
# plus a side term fitted within ±125 µm, sinks blue, heights without good contacts on both sides grey). One colour scale per
# row across sessions, so sizes compare directly. The control session (no stimulation) is aligned on its online detections;
# the first 5 ms after an electrical stimulus are interpolated. In a closed loop the stimulus comes a few ms after a detection,
# so the stimulus-locked mean is mostly the sharp-wave ripple that triggered it: the third row subtracts the control session's
# mean around its own detections, shifted by the session's median detection → stimulus latency. That difference is what the
# stimulus added (or what differs between the sessions' ripples).

# %%
fig = P.fig_stim_response(S); fig.savefig(OUT / "stim_response.png", dpi=110); plt.show()

# %% [markdown]
# ### The average raw trace after a stimulus
#
# The mean raw signal (full rate, nothing filtered or filled) on every contact around every stimulus, each trial on its own
# baseline (20 to 5 ms before). Top: −20 to +150 ms on one µV scale for all sessions, set by the signal after +10 ms, so the
# artefact runs off the lanes; bottom: the first 10 ms at each session's own scale, which shows the artefact itself and how fast
# it is gone. The controls are averaged on a virtual stimulus at every detection plus the median loop latency.

# %%
LOOP = float(np.nanmedian(np.concatenate([s.online.stim_latency_ms for s in S if s.online.stim_on.size])))
fig = P.fig_stim_raw(S, LOOP); fig.savefig(OUT / "stim_raw_average.png", dpi=100); plt.show()

# %% [markdown]
# ### Does the stimulus cut the ripple short?
#
# First the online detector's own input contact: its mean 150–250 Hz envelope (± 1 SEM, in units of its rest median) around every
# detection TTL (the detector's threshold crossing), stimulated (red) against not stimulated (black) and the control sessions
# pooled (dashed). The red line is the stimulus TTL at its median latency, the band its 5–95 % range; below, the latency from the
# detection TTL to the stimulus TTL for every stimulated detection (15:21: the command pulses it sent with no stimulator attached).
#
# The 150–250 Hz envelope at the layer contacts (in units of each contact's rest median) around every online detection,
# detections followed by a stimulus (red) against those that were not (black), median and quartiles. Within a stimulated session
# the unstimulated detections fell inside the 1 s lockout, shortly after another ripple, so they are a biased comparison; the
# control sessions' detections (stimulator not connected; 15:21 and 17:37 pooled, dashed) are the reference. Below: each detection's mean envelope 10–60 ms
# after it, with the control's median dashed. Mann–Whitney tests against the unstimulated detections of the same session and
# against the control.

# %%
fig = P.fig_envelope_detection(S); fig.savefig(OUT / "envelope_detection_channel.png", dpi=110); plt.show()
for s in S:
    l = s.online.stim_latency_ms[np.isfinite(s.online.stim_latency_ms)]
    if l.size:
        print(f"{s.label}: detection → stimulus TTL median {np.median(l):.2f} ms (IQR {np.percentile(l, 25):.2f}–{np.percentile(l, 75):.2f}, "
              f"5–95 % {np.percentile(l, 5):.2f}–{np.percentile(l, 95):.2f}, max {l.max():.2f}), {l.size} of {s.online.detections.size} detections")

# %% [markdown]
# The same at the layer contacts (mean of their envelopes; median and quartiles over detections), with each detection's mean
# envelope 10–60 ms after it below.

# %%
from scipy.stats import mannwhitneyu
fig, summ = P.fig_disruption(S); fig.savefig(OUT / "disruption.png", dpi=110); plt.show()
cb = [b for (lab, a, b), s in zip(summ, S) if not s.online.stim_on.size]
ctrl = np.concatenate(cb) if cb else None
for (lab, a, b), s in zip(summ, S):
    if not a.size:
        continue
    p1 = mannwhitneyu(a, b).pvalue if b.size >= 3 else np.nan
    line = f"{lab}: 10–60 ms after detection, stimulated median {np.median(a):.2f} (n {a.size}); unstimulated {np.median(b) if b.size else np.nan:.2f} (n {b.size}, p {p1:.3f})"
    if ctrl is not None:
        line += f"; control {np.median(ctrl):.2f} (n {ctrl.size}): {100 * (np.median(a) / np.median(ctrl) - 1):+.0f} %, p {mannwhitneyu(a, ctrl).pvalue:.3g}"
    print(line)

# %% [markdown]
# ### Where in the sharp-wave ripple the stimulus lands
#
# For every stimulated trial: the **ripple peak** (largest 150–250 Hz envelope, on the layer contact where it is largest) and the
# **sharp-wave peak** (most negative radiatum − layer 1–40 Hz value), both searched within ±50 ms of the detection, and the start
# and end of the NSS 150–250 Hz event, all relative to the stimulus onset (negative = before it). In the control sessions a
# virtual stimulus is placed at each detection plus the median loop latency, so they show where a stimulus would have landed
# without anything filled or evoked. A trial whose extreme lies on the edge of the window has no peak inside it and is left out
# (counted in the table). The ripple envelope is filled from 1 ms before to 5 ms after an electrical stimulus (shaded), so a
# ripple peak cannot fall there; that the controls, with nothing filled, give the same ripple-peak times says the fill does not
# move it. Every trial is written to `stim_timing_<session>.csv`.

# %%
import csv
from swr_analysis.features import stim_timing
LOOP_MS = float(np.nanmedian(np.concatenate([s.online.stim_latency_ms for s in S if s.online.stim_on.size])))
TIM = [stim_timing(s, virtual_latency_ms=LOOP_MS) for s in S]
fig = P.fig_stim_timing(S, TIM); fig.savefig(OUT / "stim_timing.png", dpi=110); plt.show()
print(f"loop latency (detection → stimulus) median {LOOP_MS:.2f} ms, used for the controls' virtual stimulus")
print(f"{'session':10s}{'n':>5s} | {'ripple peak − stim, median [IQR] ms':>36s}{'before':>8s}{'no peak':>8s} | {'sharp-wave peak − stim':>26s}{'before':>8s}{'no peak':>8s} | {'event start':>11s}{'end':>7s}")
def tim_row(lab, t):
    def part(v):
        f = v[np.isfinite(v)]
        return f"{np.median(f):10.1f} [{np.percentile(f, 25):6.1f} … {np.percentile(f, 75):5.1f}]{100 * np.mean(f < 0):7.0f}%{np.isnan(v).sum():8d}"
    print(f"{lab:10s}{t['ripple_peak_ms'].size:5d} | {part(t['ripple_peak_ms']):>36s} | {part(t['sw_peak_ms']):>26s} | "
          f"{np.nanmedian(t['event_start_ms']):11.1f}{np.nanmedian(t['event_end_ms']):7.1f}")
for s, t in zip(S, TIM):
    tim_row(s.label + (" c" if t["virtual"] else ""), t)
    with open(OUT / f"stim_timing_{s.folder.name}.csv", "w", newline="") as f:
        w = csv.writer(f); keys = [k for k in t if k != "virtual"]
        w.writerow(["virtual_stimulus"] + keys); w.writerows([[t["virtual"]] + [t[k][n] for k in keys] for n in range(t["stim_s"].size)])
pool_ = lambda virt: {k: np.concatenate([t[k] for t in TIM if t["virtual"] == virt]) for k in ("ripple_peak_ms", "sw_peak_ms", "event_start_ms", "event_end_ms")}
tim_row("stimulated", pool_(False)); tim_row("controls", pool_(True))

# %% [markdown]
# **Does the artefact fill move the ripple peak?** The same fill is applied to the control sessions at their virtual stimulus
# times, on the full-rate signal before decimating exactly as in the stimulated sessions, and each trial's ripple peak is found
# again. A trial whose peak sits close to the gap can move; the median should not.

# %%
from swr_analysis.signal import decimate_session, envelope, smooth
from swr_analysis.signal import ripple_band as rband
for s in [s for s in S if s.control]:
    names = [n for n in cfg["detection"]["layer"] if n in s.lay.names and s.good[s.lay.index(n)]]
    vst = s.online.detections + LOOP_MS / 1000
    b0, b1 = cfg["stimulation"]["blank_ms"]
    peaks = []
    for blank in (None, np.c_[vst + b0 / 1000, vst + 0.0003 + b1 / 1000]):
        t_, X_, fs_ = decimate_session(s.rec, names, s.fs, blank=blank)
        E_ = np.vstack([smooth(envelope(rband(x.astype(float), fs_, 150, 250)), int(0.008 * fs_)) for x in X_])
        pk = []
        for d, v in zip(s.online.detections, vst):
            i = np.searchsorted(t_, d); w = slice(i - int(0.05 * fs_), i + int(0.05 * fs_) + 1)
            j = int(np.argmax(E_[:, w].max(1))); q = w.start + int(np.argmax(E_[j, w]))
            pk.append(np.nan if q in (w.start, w.stop - 1) else (t_[q] - v) * 1000)
        peaks.append(np.array(pk))
    d = peaks[1] - peaks[0]; ok = np.isfinite(d)
    print(f"{s.label}: ripple peak − virtual stimulus, median {np.nanmedian(peaks[0]):.2f} ms as recorded, {np.nanmedian(peaks[1]):.2f} ms with the fill; "
          f"per-trial shift median {np.median(d[ok]):.2f} ms, more than 1 ms in {np.mean(np.abs(d[ok]) > 1):.0%} of {ok.sum()} trials")

# %% [markdown]
# ### Controls against stimulated sessions: frequency, amplitude, duration, LFP
#
# 15:21 and 17:37 were recorded without the stimulator connected (`control = true` in the configuration); their detections are
# the reference. Per online detection (stimulated ones in a stimulated session, all of them in a control), on the layer contact
# where the 150–250 Hz envelope is largest at the detection:
#
# - **ripple frequency** from zero crossings of the 150–250 Hz signal, *before* (−25 to +3 ms: the stimulus follows at ~4.4 ms)
#   and *after* (+10 to +40 ms, past the filled artefact);
# - **amplitude**: the envelope's peak before, and its mean 10–60 ms after, in units of the contact's rest median;
# - **duration** of the NSS 150–250 Hz event the detection falls in, and the time from the detection to its end. Both are
#   confounded in stimulated sessions: the artefact fill (−1 to +5 ms around the stimulus) removes ~6 ms of ripple, and an event
#   that does not resume after it ends there;
# - **sharp wave**: the most negative radiatum − layer 1–40 Hz value from −10 to +30 ms.
#
# The two controls are not alike: 15:21, an hour and a half earlier and with different detector settings (time_thresh 10 ms,
# adaptive baseline off), has smaller sharp waves, longer and faster ripples and a weaker ripple layer than every later session.
# The same holds for the SWRs found offline, so it is the recording that changed, not only what the detector picked. Stars
# therefore compare each stimulated session with **17:37**, the control with the same detector settings recorded right after;
# both controls' medians are drawn, and the table gives the tests against each and against both pooled.

# %%
from swr_analysis.features import detection_features, event_features
DF = [detection_features(s) for s in S]
EF = [event_features(s) for s in S]
CTRL = [s.label for s in S if s.control]
REF = ["17:37"] if "17:37" in CTRL else CTRL
KEYS_D = [("freq_pre_hz", "ripple frequency before (Hz)"), ("freq_post_hz", "ripple frequency after (Hz)"),
          ("amp_pre_x", "peak amplitude before (× rest)"), ("amp_post_x", "amplitude 10–60 ms after (× rest)"),
          ("duration_ms", "duration, NSS event (ms)"), ("tail_ms", "detection → event end (ms)"), ("sw_uV", "sharp wave (µV)")]
KEYS_E = [("freq_hz", "ripple frequency (Hz)"), ("amp_x", "peak amplitude (× rest)"), ("duration_ms", "duration (ms)"), ("sw_uV", "sharp wave (µV)")]
fig = P.fig_feature_compare(S, DF, KEYS_D, "online detections", ref=REF); fig.savefig(OUT / "features_detections.png", dpi=110); plt.show()
fig = P.fig_feature_compare(S, EF, KEYS_E, "every SWR found by ≥ 3 offline ripple methods", ref=REF); fig.savefig(OUT / "features_events.png", dpi=110); plt.show()

def feature_table(F, keys, name):
    print(f"\n{name}: medians; p = Mann–Whitney of each stimulated session against " + ", ".join(CTRL) + ", and both pooled")
    for k, lab in keys:
        v = {s.label: f[k][np.isfinite(f[k])] for s, f in zip(S, F)}
        pooled = np.concatenate([v[c] for c in CTRL])
        cells = []
        for s in S:
            x = v[s.label]
            if s.control:
                cells.append(f"{s.label}c {np.median(x):.1f}")
            else:
                cells.append(f"{s.label} {np.median(x):.1f} (" + " ".join(f"{mannwhitneyu(x, v[c]).pvalue:.2g}" for c in CTRL)
                             + f" {mannwhitneyu(x, pooled).pvalue:.2g})")
        print(f"  {lab:34s} " + "; ".join(cells))
feature_table(DF, KEYS_D, "online detections")
feature_table(EF, KEYS_E, "offline SWRs (≥ 3 ripple methods)")

# %% [markdown]
# **LFP around the detections.** Left: the mean 1–300 Hz LFP on the ripple layer contact (the same contact in every session);
# middle: the radiatum contacts; right: the layer contact's power 10–60 ms after the detection over 60–10 ms before it. Controls
# dashed grey, stimulated sessions in red, darker for a larger stimulus artefact.

# %%
fig = P.fig_lfp_compare(S); fig.savefig(OUT / "lfp_compare.png", dpi=110); plt.show()

# %% [markdown]
# ## 3. Every online detection
#
# Each panel is one online detection, ±150 ms: the online contact as recorded (grey, median removed) and its 150–250 Hz band
# ×5 (black, below). Dashed blue: the detection; red: the stimulus. The title gives the detection's number and time, whether it
# was stimulated, and the offline methods that found an event there (A, B NSS; C consensus; D laminar; E sharp wave first; see
# part 4). Each page is also written to `output/<config>/events/`.

# %%
c = cfg["detection"]
MATCH = {s.label: {m: match_online(s.online.detections, s.offline[m], c["match_before_ms"], c["match_after_ms"])[0] for m in "ABCDE"} for s in S}
PER_PAGE = 48
for s in S:
    n = s.online.detections.size
    d = OUT / "events" / s.label.replace(":", "")
    d.mkdir(parents=True, exist_ok=True)
    print(f"{s.label}: {n} online detections, {s.online.stimulated.sum()} stimulated")
    for p0 in range(0, n, PER_PAGE):
        fig = P.fig_event_grid(s, list(range(p0, min(p0 + PER_PAGE, n))), matches=MATCH[s.label])
        fig.suptitle(f"{s.label}: online detections {p0 + 1}–{min(p0 + PER_PAGE, n)} of {n}", fontsize=10)
        f = d / f"detections_{p0 + 1:03d}.png"; fig.savefig(f, dpi=80); plt.close(fig)
        display(Image(filename=str(f)))

# %% [markdown]
# ### Every detection on every contact
#
# One page per session (`output/<config>/browser/<session>.html`, self-contained, opens in any browser). Per detection, ±150 ms on
# the same depth axis: every contact raw; every contact at 150–250 Hz with the stimulus artefact filled; the CSD of that
# 150–250 Hz signal over ±40 ms (contacts within ±100 µm, sink blue, source red: the ripple's own currents, cycle by cycle); and
# the laminar profiles from 10 ms before to 40 ms after the detection: ripple-band power over its rest level, the 1–40 Hz
# deflection (sharp wave) and the RMS of the ripple-band CSD. Arrow keys step, 1 / 2 / 3 mark a detection as SWR / not / unsure, and
# Export CSV saves the verdicts with the offline matches. Below, the first detection of each session as the page draws it is not
# shown (the page is interactive); the paths are printed.

# %%
from swr_analysis.browser import write_browser
for s in S:
    p = write_browser(s, OUT / "browser" / f"{s.folder.name}.html")
    print(f"{s.label}: {p} ({p.stat().st_size / 1e6:.1f} MB)")

# %% [markdown]
# ## 4. Online against offline
#
# | | method |
# |---|---|
# | A | NSS (Buzsáki lab / FMAToolbox) 120–200 Hz on the online contact: squared, 8.8 ms boxcar, peak > 5 SD, edges 2 SD, 15–100 ms |
# | B | the same at 150–250 Hz, the online detector's band |
# | C | consensus trace (Kay et al. 2016) over the layer contacts, > 3 SD for ≥ 15 ms |
# | D | laminar: ripple z minus the probe-wide median, pooled at the layer it finds; probe-wide and mains bursts rejected |
# | E | sharp wave first: 1–40 Hz radiatum minus layer, < −3 robust SD (at rest) for ≥ 20 ms |
#
# An online detection matches an offline event when it falls between the event's start − 20 ms and end + 20 ms. Left: the share of
# online detections each method also found. Middle: the share of each method's events at rest that the online detector caught
# (it can only fire once per 140 ms refractory period, and stimulated sessions add the 1 s lockout). Right: when the online
# detector fired relative to the start of the offline event. The second table asks the localization question for every set: is
# the ripple-band rise confined in depth, or shared by the whole probe?

# %%
TAB = [P.online_offline_table(s) for s in S]
print("n = events; conf = % of online detections the method also found; caught = % of its events at rest the online detector caught")
print(f"{'session':8s}" + "".join(f"{m + ' n':>7s}{m + ' conf%':>9s}{m + ' caught%':>11s}" for m in "ABCDE"))
for s, tb in zip(S, TAB):
    print(f"{s.label:8s}" + "".join(f"{tb[m]['n']:7d}{100 * tb[m]['online_found']:9.0f}{100 * tb[m]['caught']:11.0f}" for m in "ABCDE"))
print("\n% local in depth (the peak contact ≥ 5 z above the probe median, contacts > 200 µm away under z 2 at the same instant)")
print(f"{'session':8s}{'online':>8s}" + "".join(f"{m:>6s}" for m in "ABCDE"))
for s, tb in zip(S, TAB):
    print(f"{s.label:8s}{100 * tb['online']['local']:8.0f}" + "".join(f"{100 * tb[m]['local']:6.0f}" for m in "ABCDE"))
fig = P.fig_online_offline(S, TAB); fig.savefig(OUT / "online_vs_offline.png", dpi=110); plt.show()

# %% [markdown]
# ### Which detector found what
#
# All events of all sessions pooled: offline peaks within ±25 ms of each other are one event, and an online detection joins the
# event it falls in. Bars: events per combination of methods (at least 5), with the share at rest above each bar.

# %%
ORDER = ["online", "A", "B", "C", "D", "E"]
POOL = {s.label: pool(s.offline, s.online.detections) for s in S}
allp = [c_ for s in S for c_ in POOL[s.label]]
restf = np.array([s.rest[s.at(c_["t"])] for s in S for c_ in POOL[s.label]])
fig, rows = P.fig_combos(allp, ORDER, restf, min_n=5, title="all sessions")
fig.savefig(OUT / "combinations.png", dpi=110); plt.show()
on = [c_ for c_ in allp if "online" in c_["methods"]]
print(f"{len(allp)} pooled events; {len(on)} contain an online detection, of which "
      f"{sum(len(c_['methods'] & set('ABCD')) > 0 for c_ in on)} were also found by a ripple method (A–D) and "
      f"{sum(len(c_['methods'] & set('ABCD')) >= 3 for c_ in on)} by at least three")
for s in S:
    P_ = POOL[s.label]; o = [c_ for c_ in P_ if "online" in c_["methods"]]
    agree = [c_ for c_ in P_ if len(c_["methods"] & set("ABCD")) >= 3]
    print(f"  {s.label}: online {len(o)}, of them with ≥ 3 ripple methods {sum(len(c_['methods'] & set('ABCD')) >= 3 for c_ in o)}; "
          f"events with ≥ 3 ripple methods {len(agree)}, caught online {sum('online' in c_['methods'] for c_ in agree)} "
          f"({sum(s.rest[s.at(c_['t'])] for c_ in agree)} at rest)")

# %% [markdown]
# ### Examples of each group
#
# Three events drawn at random (fixed seed) from each group, pooled over sessions: **confirmed** (online and at least three
# ripple methods), **online only** (no offline method), **missed** (at least three ripple methods at rest, no online detection)
# and **sharp wave only** (method E alone). Per event: raw on every contact, the 1–300 Hz LFP by depth, the CSD of 1–40 Hz, and
# at the peak the CSD profile with each contact's ripple-band envelope over its rest median. Red lines: stimuli.

# %%
GROUPS = [("confirmed", lambda m: "online" in m and len(m & set("ABCD")) >= 3),
          ("online only", lambda m: m == {"online"}),
          ("missed", lambda m: "online" not in m and len(m & set("ABCD")) >= 3),
          ("sharp wave only", lambda m: m == {"E"})]
rng = np.random.default_rng(7)
for gname, rule in GROUPS:
    pool_ = [(s, c_) for s in S for c_ in POOL[s.label] if rule(c_["methods"]) and (gname != "missed" or s.rest[s.at(c_["t"])])]
    pick = [pool_[i] for i in sorted(rng.choice(len(pool_), min(3, len(pool_)), replace=False))] if pool_ else []
    print(f"{gname}: {len(pool_)} events")
    for k, (s, c_) in enumerate(pick, 1):
        t0 = c_["online_t"][0] if "online_t" in c_ else c_["t"]
        fig = P.fig_event_depth(s, t0, f"{gname} {k}: {s.label}, {t0 - s.t[0]:.2f} s, found by {key_of(c_['methods'], ORDER)}, "
                                       f"{'rest' if s.rest[s.at(t0)] else 'theta' if s.theta[s.at(t0)] else 'other state'}")
        fig.savefig(OUT / f"example_{gname.replace(' ', '_')}_{k}.png", dpi=85); plt.show()
'''

cells = []
for block in SRC.strip().split("# %%")[1:]:
    md = block.startswith(" [markdown]")
    body = block.split("\n", 1)[1].strip("\n") if "\n" in block else ""
    if md:
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type": "markdown", "id": f"c{len(cells)}", "metadata": {}, "source": body.splitlines(True)})
    else:
        compile(body, f"cell{len(cells)}", "exec")
        cells.append({"cell_type": "code", "id": f"c{len(cells)}", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(True)})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(Path(__file__).parent / "swr_stim_sessions.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(len(cells), "cells")
