"""Writes stim_120uA.ipynb next to this file (adapted from ../u1_20261106_current_series). Cells are separated by
'# %% [markdown]' / '# %%'. Run from this folder:  python build_notebook.py && jupyter nbconvert --execute --inplace stim_120uA.ipynb"""
import json
from pathlib import Path

SRC = r'''
# %% [markdown]
# # U1, 2026-11-10: ripples under closed-loop stimulation at 120 µA, against two controls
#
# Three sessions, in this order: 13:53 (8.3 min, *ctrl no stim*) with no stimulator connected (no TTL2 line recorded at all);
# 14:34 (11.8 min, *ctrl 0 µA*), set to 120 µA, but no current reached the tissue: the command pulses were sent after each
# detection, yet there is no stimulus artefact (0.1 mV, as with the 0 µA command pulses of 11-06) and no evoked response, so it
# is a command-pulse control like the 0 µA sessions of 11-06; and 14:46 (5.2 min, *120 µA*), with a 4.5 mV artefact and an
# evoked response on every contact at ~8–10 and ~23 ms. The online Ripple Detector has the same settings in all three: input 1
# (A_CH1, 625 µm, moved there from A_CH19 because the ripples looked to have moved), 5 SD for 10 ms; after a detection a pulse
# pair follows by ~4.6–4.9 ms (14:34 and 14:46), with a 1 s lockout. "Against the current" below means the two controls against
# 120 µA. 14:34 is the better control: same stimulator timing and lockout, cleaner signal, and right before the 120 µA session.
#
# **The probe and the tissue.** The drive was not turned after 11-06, but the tissue settled about 200 µm toward the tip (spiking
# profile, where-am-I run `configs/where_am_i/U1_20261110.toml` in ephys_analyses): the 11-06 ripple layer at 375–425 µm is gone,
# and theta became nearly the same on every contact (97–98 % shared, < 25° phase spread), which a move alone does not explain.
# The 13:53 control is also noisier than the other two (13 contacts flagged by the channel check against 2).
#
# **Which detections.** Every comparison uses *online* detections: in a stimulated session those followed by a stimulus, in a
# control all of them. Not every online detection is a ripple, and the share differs between sessions, so each comparison is drawn
# twice: with all online detections (panel titles give how many the offline NSS 150–250 Hz detector also found) and with only the
# NSS-confirmed ones in every group (files ending `_nss`), which compares like with like.
#
# The question is how the ripples compare across sessions: their depth profile, frequency, amplitude, sharp wave and duration
# before the stimulus could act, and what happens to them after it, against the current. Everything is computed with the
# `swr_analysis` package (`../../`); `config.toml` here holds the sessions, contacts and thresholds.
#
# **Contacts.** Ripple power at rest is now largest at 50–100 µm, where the laminar detector also puts the layer in 14:34 and
# 14:46, so A_CH29, A_CH9 and A_CH24 are the layer contacts, and the two deepest (A_CH13, A_CH20, 0–25 µm) the *radiatum*
# reference: s. radiatum is mostly below the tip now, so the sharp-wave measures span only ~50 µm and are weaker than on 11-06.
# The online contact A_CH1 is in the excluded coupled group and is read only for the online-contact measures. The same fixed
# exclusions as on 11-06 apply to every session (automatic check off).

# %%
import sys, tomllib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr

HERE = Path.cwd()
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
from swr_analysis import plots as P
from swr_analysis.session import open_session
from swr_analysis.features import detection_features, event_features, stim_timing

cfg = tomllib.load(open(HERE / "config.toml", "rb"))
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110})
S = [open_session(Path(cfg["data"]["root"]) / x["folder"], cfg, x["label"], x.get("notes", ""), cache_dir=PKG / "output" / "cache",
                  control=bool(x.get("control", False))) for x in cfg["sessions"]]
CUR = [float(x["current_uA"]) for x in cfg["sessions"]]
CTRL = [s.label for s in S if s.control]
from swr_analysis.features import nss_confirmed
SUFFIX = {False: "", True: "_nss"}
print("online detections the NSS 150–250 Hz detector also found (stimulated ones in stimulated sessions, all in controls):")
for s in S:
    m = s.online.stimulated if s.online.stim_on.size else np.ones(s.online.detections.size, bool)
    k = nss_confirmed(s)[m]
    print(f"  {s.label}: {k.sum()} of {k.size} ({k.mean():.0%})")

# %% [markdown]
# ## 1. The sessions
#
# Artefact: median over stimuli of the median peak-to-peak across contacts from 0.5 ms before to 3 ms after the stimulus, at the
# full rate (for the controls, around the command pulses, where no current flowed). Layer: the laminar detector's ripple layer and
# how clearly it stands out (robust SDs; on 11-04 it was 9–17).

# %%
from collections import Counter
print(f"{'session':10s}{'µA':>5s}{'min':>6s}{'artefact µV':>13s}{'det/min':>9s}{'stimulated':>12s}{'latency ms':>12s}{'rest min':>10s}{'layer':>9s}{'conf':>6s}")
ART = {}
for s, c in zip(S, CUR):
    if s.control:
        cmd = s.command_pulses
        from swr_analysis.openephys import load
        names = [n for n, g in zip(s.lay.names, s.good) if g]
        pp = [np.median(np.ptp(s.rec.block(s.rec.index_of(x) - 15, s.rec.index_of(x) + 90, names), 0)) for x in cmd[:40]]
        ART[s.label] = float(np.median(pp)) if pp else np.nan
    else:
        ART[s.label] = P.stim_artifact_uV(s)
    o = s.online; li = s.laminar_info
    print(f"{s.label:10s}{c:5.0f}{s.duration / 60:6.1f}{ART[s.label]:13.0f}{o.detections.size / (s.duration / 60):9.1f}"
          f"{(f'{o.stimulated.sum()}/{o.detections.size}' if o.stim_on.size else f'0/{o.detections.size}'):>12s}"
          f"{(np.nanmedian(o.stim_latency_ms) if o.stimulated.any() else np.nan):12.2f}{s.rest_min:10.1f}{s.lay.names[li['channel']]:>9s}{li['confidence']:6.1f}")
print("\ncontacts used:", ", ".join(n for n, g in zip(S[0].lay.names, S[0].good) if g))
print("artefact: " + ", ".join(f"{s.label} {ART[s.label] / 1000:.1f} mV" for s in S if not s.control) + "; controls: " + ", ".join(f"{s.label} {ART[s.label] / 1000:.2f} mV" for s in S if s.control) + " (13:53 has no command pulses)")

# %% [markdown]
# ## 2. Ripple profiles by depth
#
# At the online detections (stimulated ones in the stimulated sessions, all of them in the controls), one line per session,
# controls dashed grey and the currents from light to dark red. Left: the 150–250 Hz envelope just before the stimulus could act
# (its peak from −15 to +3 ms, in units of each contact's rest median): where the ripple is. Middle: the mean from +10 to +60 ms
# over that peak: how much of the ripple is left after the stimulus. Right: the 1–40 Hz deflection from −10 to +3 ms against the
# −250 to −150 ms baseline (µV): the sharp wave.

# %%
for nss in (False, True):
    fig = P.fig_depth_profiles(S, CUR, nss_only=nss); fig.savefig(OUT / f"depth_profiles{SUFFIX[nss]}.png", dpi=110); plt.show()

# %% [markdown]
# ### Example ripples
#
# `N_EXAMPLES` online detections per session, drawn at random without repeats (fixed seed) among those the NSS 150–250 Hz detector
# also found (stimulated ones in the stimulated sessions), three to a figure, on every contact: raw, and 150–250 Hz with any stimulus
# artefact filled first. Dashed blue: the detection; red: the stimulus; blue trace: the online contact (A_CH19).

# %%
N_EXAMPLES = 9
(OUT / "examples").mkdir(exist_ok=True)
for f in (OUT / "examples").glob("ripples_*.png"):
    f.unlink()
PICKS = []
for k, s in enumerate(S):
    cand = P.example_candidates(s)
    pick = sorted(np.random.default_rng(k).choice(cand, min(N_EXAMPLES, cand.size), replace=False))
    PICKS.append(pick)
    print(f"{s.label}: {len(pick)} of {cand.size} confirmed detections")
    for page in range(0, len(pick), 3):
        fig = P.fig_ripple_examples(s, idx=pick[page:page + 3])
        fig.savefig(OUT / "examples" / f"ripples_{s.folder.name}_{page // 3 + 1}.png", dpi=90); plt.show()

# %% [markdown]
# The same examples, raw only, with the sessions side by side: one column per session (ctrl no stim → ctrl 0 µA → 120 µA), three examples per
# figure, every panel on one µV scale and nothing clipped, so the size of the ripples and sharp waves and what follows the stimulus
# can be compared between sessions directly. The stimulus artefact (−1 to +5 ms) is left out as a shaded gap: raw, it is millivolts.

# %%
for page in range(0, N_EXAMPLES, 3):
    fig = P.fig_ripple_examples_raw(S, [p[page:page + 3] for p in PICKS])
    fig.savefig(OUT / "examples" / f"ripples_raw_all_sessions_{page // 3 + 1}.png", dpi=90); plt.show()

# %% [markdown]
# ## 3. Ripple features: controls against 120 µA
#
# Per online detection, on the layer contact where the 150–250 Hz envelope is largest at the detection: frequency (zero crossings)
# and peak amplitude **before** the stimulus (−25 to +3 ms), the sharp wave before it (radiatum − layer 1–40 Hz minimum, −10 to
# +3 ms), and **after** it: the envelope's mean from +10 to +60 ms (× rest), the frequency from +10 to +40 ms, and the duration of
# the NSS 150–250 Hz event the detection falls in. The stimulus artefact is filled from 1 ms before to 5 ms after the stimulus,
# which removes ~6 ms of ripple, so in stimulated sessions the duration is partly set by the fill (an event that does not resume
# after the gap ends there). Stars compare each stimulated session with the control.

# %%
DF = [detection_features(s) for s in S]
DF_NSS = [detection_features(s, nss_only=True) for s in S]
KEYS = [("freq_pre_hz", "frequency before (Hz)"), ("amp_pre_x", "peak amplitude before (× rest)"), ("sw_pre_uV", "sharp wave before (µV)"),
        ("amp_post_x", "envelope +10…+60 ms (× rest)"), ("freq_post_hz", "frequency after (Hz)"), ("duration_ms", "NSS event duration (ms)")]
fig = P.fig_dose_response(S, CUR, DF, KEYS, title="online detections"); fig.savefig(OUT / "features_vs_current.png", dpi=110); plt.show()
fig = P.fig_dose_response(S, CUR, DF_NSS, KEYS, title="NSS-confirmed online detections only"); fig.savefig(OUT / "features_vs_current_nss.png", dpi=110); plt.show()

def table(F, keys, name):
    print(f"\n{name}: medians [IQR]; p = Mann–Whitney against " + " / ".join(CTRL) + " / both controls")
    for k, lab in keys:
        v = {s.label: f[k][np.isfinite(f[k])] for s, f in zip(S, F)}
        pooled = np.concatenate([v[c] for c in CTRL])
        cells = []
        for s in S:
            x = v[s.label]
            q = f"{np.median(x):.1f} [{np.percentile(x, 25):.1f}–{np.percentile(x, 75):.1f}]"
            cells.append(f"{s.label}: {q}" + ("" if s.control else " p " + "/".join(f"{mannwhitneyu(x, v[c]).pvalue:.2g}" for c in CTRL)
                                                + f"/{mannwhitneyu(x, pooled).pvalue:.2g}"))
        print(f"  {lab}\n    " + "\n    ".join(cells))
table(DF, KEYS, "online detections")
table(DF_NSS, KEYS, "NSS-confirmed online detections only")

# %% [markdown]
# ### The same for every SWR, whatever the loop did
#
# Events found by at least three of the offline ripple methods (NSS 120–200 and 150–250 Hz, consensus trace, laminar), aligned on
# their peak: the ripples of each session as a whole, not only the ones the online detector picked. A change here would be a change
# in the hippocampus over the series (or a lasting effect of stimulation), not something the stimulus did to one ripple.

# %%
EF = [event_features(s) for s in S]
KEYS_E = [("freq_hz", "frequency (Hz)"), ("amp_x", "peak amplitude (× rest)"), ("sw_uV", "sharp wave (µV)"), ("duration_ms", "duration (ms)")]
fig = P.fig_dose_response(S, CUR, EF, KEYS_E, title="every SWR found by ≥ 3 offline ripple methods"); fig.savefig(OUT / "offline_swr_vs_current.png", dpi=110); plt.show()
table(EF, KEYS_E, "offline SWRs (≥ 3 ripple methods)")
for s, f in zip(S, EF):
    print(f"{s.label}: {f['freq_hz'].size} SWRs ({f['freq_hz'].size / (s.duration / 60):.1f}/min, {f['rest'].mean():.0%} at rest, {f['online'].mean():.0%} caught online)")

# %% [markdown]
# ## 4. The ripple around the stimulus
#
# The 150–250 Hz envelope on the online detector's input contact (A_CH1) around every detection, ± 1 SEM, stimulated (red) against
# not stimulated (black, inside the lockout) and the control (dashed); the stimulus TTL at its median latency (red line,
# 5–95 % shaded); below, the detection → stimulus latency of every stimulated detection.

# %%
for nss in (False, True):
    fig = P.fig_envelope_detection(S, nss_only=nss); fig.savefig(OUT / f"envelope_detection_channel{SUFFIX[nss]}.png", dpi=110); plt.show()
for nss in (False, True):
    fig, summ = P.fig_disruption(S, nss_only=nss); fig.savefig(OUT / f"envelope_layer{SUFFIX[nss]}.png", dpi=110); plt.show()
    cb = np.concatenate([b for (lab, a, b), s in zip(summ, S) if s.control])
    print("NSS-confirmed detections only:" if nss else "all online detections:")
    for (lab, a, b), s, c in zip(summ, S, CUR):
        if a.size:
            print(f"  {lab}: layer envelope 10–60 ms after the detection, stimulated median {np.median(a):.2f} (n {a.size}) against the controls "
                  f"{np.median(cb):.2f} (n {cb.size}): {100 * (np.median(a) / np.median(cb) - 1):+.0f} %, p {mannwhitneyu(a, cb).pvalue:.2g}")

# %% [markdown]
# ### Where in the ripple the stimulus lands
#
# Ripple peak and sharp-wave peak relative to the stimulus for every trial (controls: a virtual stimulus at each detection plus the
# median loop latency).

# %%
LOOP = float(np.nanmedian(np.concatenate([s.online.stim_latency_ms for s in S if s.online.stim_on.size])))
TIM = [stim_timing(s, virtual_latency_ms=LOOP) for s in S]
fig = P.fig_stim_timing(S, TIM); fig.savefig(OUT / "stim_timing.png", dpi=110); plt.show()
TIM_NSS = [stim_timing(s, virtual_latency_ms=LOOP, nss_only=True) for s in S]
fig = P.fig_stim_timing(S, TIM_NSS); fig.suptitle("NSS-confirmed detections only", fontsize=10); fig.savefig(OUT / "stim_timing_nss.png", dpi=110); plt.show()
for s, t, tn in zip(S, TIM, TIM_NSS):
    rp, sw = t["ripple_peak_ms"], t["sw_peak_ms"]
    print(f"{s.label} (NSS-confirmed only: ripple peak {np.nanmedian(tn['ripple_peak_ms']):+.1f} ms, sharp wave {np.nanmedian(tn['sw_peak_ms']):+.1f} ms, "
          f"{tn['ripple_peak_ms'].size} trials) — all: ripple peak − stimulus {np.nanmedian(rp):+.1f} ms [{np.nanpercentile(rp, 25):+.1f}, {np.nanpercentile(rp, 75):+.1f}], "
          f"sharp-wave peak {np.nanmedian(sw):+.1f} ms [{np.nanpercentile(sw, 25):+.1f}, {np.nanpercentile(sw, 75):+.1f}] ({rp.size} trials)")

# %% [markdown]
# ### The detection algorithms
#
# Each offline method (and, for reference, the online Ripple Detector as configured in this session's settings.xml) as a chain of
# steps with its parameters, read from the package's code defaults and this analysis' config.toml, so the figure shows what was
# actually run. Beside each, its detection signal around one ripple in the 0 µA control (14:34; the 13:53 control is noisy), with its
# thresholds and the event it kept. A and B are the standard method in two bands on the online contact (A_CH1); C pools the layer
# contacts; D asks that the ripple be confined in depth; E looks for the sharp wave and ignores the ripple.

# %%
from swr_analysis.explain import fig_algorithms
fig = fig_algorithms(S[1]); fig.savefig(OUT / "detectors_explained.png", dpi=110, bbox_inches="tight"); plt.show()

# %% [markdown]
# ### Agreement and misses between the online and offline detectors
#
# First the online detector against each offline algorithm in turn, one panel per algorithm, headed by the share of that
# algorithm's events it caught (all sessions pooled, then controls and stimulated sessions). Then, for NSS 150–250 Hz and the
# ≥ 3-method consensus, the same bars with the reasons below them. One bar per session, laid out like a Venn diagram: online
# detections the offline reference does not have (online only), events both found, and reference events the online detector missed, split by whether it was in its refractory period (140 ms after a
# detection, when it cannot fire) or free. Below, pooled over sessions: how strong the caught and missed events were on the online
# contact (peak 150–250 Hz z), the same for confirmed and online-only detections, and the share of each group at rest. The reference
# is first NSS 150–250 Hz (the online detector's band), then the stricter set of events found by at least three offline ripple methods.

# %%
fig, CATS = P.fig_online_offline_bars(S); fig.savefig(OUT / "online_offline_bars.png", dpi=110, bbox_inches="tight"); plt.show()
for ref in ("B", "consensus3"):
    fig, CAT = P.fig_online_offline_diagram(S, ref); fig.savefig(OUT / f"online_offline_diagram_{ref}.png", dpi=110, bbox_inches="tight"); plt.show()
    print("reference:", ref)
    for s, c in zip(S, CAT):
        n_det, n_ev = len(c["det_matched"]), len(c["events"])
        print(f"  {s.label}: online {n_det} (only online {(~c['det_matched']).sum()}), reference {n_ev}: both {c['ev_hit'].sum()}, "
              f"missed while refractory {c['ev_busy'].sum()}, missed while free {c['ev_free'].sum()}; caught {c['ev_hit'].mean():.0%}")

# %% [markdown]
# ## 5. What the stimulus adds to the LFP
#
# The mean raw signal from 5 ms before to 50 ms after the stimulus on every contact (no filtering, no fill; one µV scale for every
# session, set by the signal after +10 ms in the session where it is largest, so the artefact is clipped), then the LFP and CSD by depth around the stimuli with the controls' detection-locked mean
# (shifted by the loop latency) subtracted, and the detection-locked LFP on the layer and radiatum contacts with the spectrum after
# the detection over before it.

# %%
fig = P.fig_stim_raw(S, LOOP); fig.savefig(OUT / "stim_raw_average.png", dpi=100); plt.show()
fig = P.fig_stim_response(S); fig.savefig(OUT / "stim_response.png", dpi=110); plt.show()
for nss in (False, True):
    fig = P.fig_lfp_compare(S, nss_only=nss); fig.savefig(OUT / f"lfp_compare{SUFFIX[nss]}.png", dpi=110); plt.show()

# %% [markdown]
# ### CSD profiles after the stimulus
#
# What the stimulus added, as current-source density: each stimulated session's mean 1–300 Hz LFP around its stimuli minus the
# controls' mean around their detections at the same delay (the ripple that triggered the stimulus is in both and cancels), turned
# into a CSD (quadratic in depth plus a column term within ±125 µm, sinks negative) and averaged over successive windows after the
# stimulus. The signal is filled until 5 ms after each stimulus, so the first window starts there. Heights without good contacts on
# both sides have no estimate.

# %%
fig = P.fig_poststim_csd_profiles(S, CUR, LOOP); fig.savefig(OUT / "poststim_csd_profiles.png", dpi=110); plt.show()

# %% [markdown]
# ## 6. Single units
#
# Spike sorting of all three sessions together (SpikeInterface + MountainSort5; `python sort_units.py`, parameters in `config.toml`),
# so each unit keeps one identity across the series: band-pass 300–6000 Hz, stimulus artefacts zeroed from 1 ms before to 5 ms after
# each stimulus, common median reference, the sessions concatenated, whitened and sorted (scheme 2, training spread over all
# sessions; the tip contacts A_CH13 and A_CH20 are left out of the sort only, because an artefact on them in the control formed one
# huge cluster that absorbed everything else). A unit is *good* with SNR ≥ 4, ISI violation ratio ≤ 0.5 and presence ratio ≥ 0.8 over the whole recording. Then each
# good unit's rate per session, and the population's firing around the online detections.

# %%
from swr_analysis import sorting as SO
SORT = OUT / "sorting"
if (SORT / "units.npz").exists():
    RES = SO.load(SORT)
    print(f"{RES['meta']['n_units']} units, {RES['meta']['n_good']} good; sorted in {RES['meta']['elapsed_s'] / 60:.0f} min")
    fig = P.fig_units(RES, S); fig.savefig(OUT / "units.png", dpi=110); plt.show()
    for nss in (False, True):
        fig = P.fig_unit_rates_and_peth(RES, S, CUR, nss_only=nss); fig.savefig(OUT / f"units_rates_peth{SUFFIX[nss]}.png", dpi=110); plt.show()
    good = [u for u in RES["units"] if u["good"] == "True"]
    print(f"{'unit':>5s}{'contact':>9s}{'µm':>6s}{'µV':>6s}{'SNR':>6s}" + "".join(f"{s.label:>10s}" for s in S))
    for u in sorted(good, key=lambda u: -float(u["height_um"])):
        print(f"{u['unit']:>5s}{u['peak_contact']:>9s}{float(u['height_um']):6.0f}{float(u['amplitude_uV']):6.0f}{float(u['snr']):6.1f}"
              + "".join(f"{r:10.2f}" for r in u["rates"]))
else:
    print("no sorting yet: run `python sort_units.py` in this folder")

# %% [markdown]
# ### What the units look like
#
# For each good unit: its mean waveform on the peak contact and the contacts around it (by depth), 120 single spikes on the peak
# contact (300–6000 Hz) with the mean, the trough-to-peak time and half-width (trough-to-peak ≥ 0.45 ms is called *wide*, the
# usual mark of a putative pyramidal cell; *narrow* ones are putative interneurons), the inter-spike-interval histogram with the
# share under 2 ms (refractory violations) and under 10 ms (bursts), the autocorrelogram, the amplitude of 300 sampled spikes
# through the three sessions (a unit that drifts or is lost shows here), and the firing rate per session.

# %%
SHAPES = []
if (SORT / "units.npz").exists():
    (OUT / "units").mkdir(exist_ok=True)
    GOOD = [int(u["unit"]) for u in RES["units"] if u["good"] == "True"]
    for uid in GOOD:
        fig, sh = P.fig_unit_characteristics(RES, S, uid); fig.savefig(OUT / "units" / f"unit_{uid}_characteristics.png", dpi=100); plt.show()
        SHAPES.append(sh)
    print(f"{'unit':>5s}{'contact':>9s}{'trough→peak ms':>16s}{'half-width ms':>15s}{'trough µV':>11s}{'ISI<2 ms':>10s}{'ISI<10 ms':>11s}  kind")
    for sh in SHAPES:
        print(f"{sh['unit']:5d}{sh['contact']:>9s}{sh['trough_to_peak_ms']:16.2f}{sh['half_width_ms']:15.2f}{sh['trough_uV']:11.0f}{sh['isi_lt2']:10.1%}{sh['burst_frac']:11.0%}  {sh['kind']}")

# %% [markdown]
# ### Firing after the stimulus
#
# Each good unit around the online detections (stimulated ones in the stimulated sessions, all of them in the controls): a raster
# per session (red ticks: the stimulus) over the rate in 5 ms bins, then its rate in four windows relative to the detection, before
# the ripple (−60 to −15 ms), during it (−15 to +3 ms, before the stimulus can act), early after (+10 to +50 ms) and late after (+50
# to +150 ms), each stimulated session against the control (Mann–Whitney on per-detection rates). Spikes within 1 ms
# before to 5 ms after a stimulus were removed with the artefact, which is why the early window starts at +10 ms. The summary puts
# every unit's rate in every window relative to the controls, with a 95 % bootstrap interval over detections; units with fewer than
# 15 spikes in a window around the control detections cannot show a change there and are listed instead.

# %%
if (SORT / "units.npz").exists():
    from scipy.stats import mannwhitneyu as _mw
    for nss in (False, True):
        print("\n=== NSS-confirmed detections only ===" if nss else "=== all online detections ===")
        for uid in GOOD:
            fig, per = P.fig_unit_poststim(RES, S, CUR, uid, nss_only=nss); fig.savefig(OUT / "units" / f"unit_{uid}_poststim{SUFFIX[nss]}.png", dpi=100); plt.show()
            ci = [j for j, s in enumerate(S) if s.control]
            line = []
            for w, (name, w0, w1) in enumerate(P.UNIT_WINDOWS):
                cv = np.concatenate([per[j][w] for j in ci])
                line.append(f"{name}: controls {cv.mean():.1f} Hz; " + ", ".join(
                    f"{s.label} {per[j][w].mean():.1f} (p {_mw(per[j][w], cv).pvalue:.2g})" for j, s in enumerate(S) if not s.control))
            print(f"unit {uid}\n  " + "\n  ".join(line))
        fig = P.fig_units_poststim_summary(RES, S, CUR, GOOD, nss_only=nss); fig.savefig(OUT / "units" / f"poststim_summary{SUFFIX[nss]}.png", dpi=110); plt.show()

# %% [markdown]
# ## 7. Every detection on every contact
#
# One self-contained page per session in `output/browser/`: every contact raw and at 150–250 Hz, the 150–250 Hz CSD and the laminar
# profiles of each online detection, with verdict buttons and CSV export.

# %%
from swr_analysis.browser import write_browser
for s in S:
    p = write_browser(s, OUT / "browser" / f"{s.folder.name}.html")
    print(f"{s.label}: {p.name} ({p.stat().st_size / 1e6:.1f} MB)")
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
(Path(__file__).parent / "stim_120uA.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(len(cells), "cells")
