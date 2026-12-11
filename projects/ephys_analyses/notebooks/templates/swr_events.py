# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# Each code cell below runs one step of `ephys_analyses/swr_events.py` (one cell of the original notebook,
# kept as it was). Every variable a step makes is in `st` (e.g. `st.raw`); the settings are in `st.p`, from the config.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import swr_events as A

cfg = config.load(ROOT / "{{config}}")
st = common.State(cfg)
st.p

# %% [markdown]
# ## 1. Recording
#
# `FOLDER` holds the sessions of one day; `SESSION = None` takes the latest one (by the date and time in its name). The
# raw branch is the Record Node whose path alters the data only by reordering it; the detection branch is the one with
# a Ripple Detector on it.

# %%
A.s01_recording(st)

# %% [markdown]
# ## 2. The detections
#
# The Ripple Detector's TTL line, as recorded by the detection branch and put on the raw branch's clock (both branches
# share the acquisition clock). Every other TTL line of the recording is listed but not used.

# %%
A.s02_the_detections(st)

# %% [markdown]
# ### When they happened
#
# Detections over the recording, beside the theta / delta ratio of the detection channel (high while the animal moves,
# low at rest, when ripples happen) and the accelerometer. Then the intervals between detections: the detector's
# refractory period is the hard lower edge.

# %%
A.s03_when_they_happened(st)

# %% [markdown]
# ## 3. Cutting out the events
#
# Every detection, and as many **random times** (control: what the same averages look like when nothing in particular
# happens), cut out ±`HALF_MS` from the raw branch at the full rate. Per event and contact this keeps:
#
# - the wideband signal of the detection channel (full rate), and the same stretch of the detection branch — the
#   band-passed signal the detector itself was given;
# - the **ripple-band power** (`RIPPLE`, zero-phase band-pass, squared Hilbert envelope) on every contact, in `BIN_MS`
#   bins;
# - the **spiking** (300–3000 Hz with the probe-wide median removed, rectified) on every contact, in the same bins;
# - the **1–40 Hz LFP** on every contact at 1250 Hz, for the sharp wave and the CSD.

# %%
A.s04_cutting_out_the_events(st)

# %% [markdown]
# ## 4. Overlays on the detection channel
#
# Top: every detection's wideband signal on the detection channel, aligned on the TTL rising edge (one translucent line
# each) with their mean; beside it the control times the same way. Middle: what the detector was given — the band-passed
# signal of the detection branch — overlaid, with its RMS over the detector's own window (`rms_samples`) averaged over the
# events and the control times. Bottom: a time–frequency map (wavelet power, relative to the control times).

# %%
A.s05_overlays_on_the_detection_channel(st)

# %% [markdown]
# ### What the detector's input is made of, and what the TTL itself does
#
# The detector compares the RMS of its band-passed input with its own running SD, so a steady line in the band raises
# the threshold and every brief transient that adds to it can cross. Left: the spectrum of the detection branch on the
# detection channel (one minute), with the share of the band in the mains harmonics. Right: the 300–3000 Hz average of
# the raw branch on every contact aligned on the TTL **falling** edge: anything locked to the output pulse itself (cross
# talk from the TTL into the headstage) appears on every contact at the same delay, whatever the tissue does.

# %%
A.s06_what_the_detector_s_input_is_made_of_and(st)

# %% [markdown]
# ## 5. Over the probe, by depth
#
# A ripple is local to *stratum pyramidale* and comes with a sharp wave that reverses just below it and a burst of
# pyramidal-cell spiking. So the averages over all detections, by depth:
#
# 1. **ripple-band power** relative to the control times (dB) — a real ripple layer is a band of a few contacts;
# 2. **spiking** relative to the control times;
# 3. the **1–40 Hz LFP** (sharp wave), as recorded, with the probe-wide median removed beside it;
# 4. its **CSD** within each of the probe's two columns (50 µm spacing; sinks blue).
#
# The profile at the detection (±25 ms) is drawn against depth beside the maps, with the control's spread (5–95 % of
# 200 resamplings of the control times) as the band a real effect must leave.

# %%
A.s07_over_the_probe_by_depth(st)

# %%
A.s08(st)

# %% [markdown]
# ## 6. The offline detector on the same channel
#
# The standard offline method (normalised squared signal, 120–200 Hz, peak > 5 SD, edges at 2 SD, 15–100 ms; the
# project's `swr_nss`) on the detection channel of the raw branch, and once more on the contact with the most ripple
# power. A detection is **confirmed** when it falls within `TOL_MS` of an offline ripple. Offline thresholds are relative
# to the whole recording, so the comparison is about *which* events, not how many.

# %%
A.s09_the_offline_detector_on_the_same_channel(st)

# %% [markdown]
# ## 7. Spectrograms
#
# Wavelet (Morlet, 7 cycles) power of the wideband signal around each event, in dB relative to the same channel at the
# random times — so steady lines (the 180 Hz mains harmonic) and the 1/f slope divide out and only what the event adds
# is left. On two channels: the detection channel, and `PYR_CH`, the contact the depth analysis puts in or near
# *stratum pyramidale* (where ripples are largest; set it after `where_am_i`). Averages for every detection, those the
# offline detector confirms and those it does not, and the **offline** ripples themselves (NSS on `PYR_CH`, aligned on
# their peak) as the reference for what a ripple looks like here. Then single events, and the frequency each event peaks
# at inside the ripple band.

# %%
A.s10_spectrograms(st)

# %% [markdown]
# ### Single events
#
# The first 48 detections in recorded order (the same as the viewer's first page) on `PYR_CH`, 60–400 Hz, only the gain
# over the random times (0–12 dB), each with the wideband trace drawn over its spectrogram (white), ✓ = confirmed offline; then the strongest offline ripples the same way.

# %%
A.s11_single_events(st)

# %% [markdown]
# ### Peak frequency
#
# Per event, the frequency of the largest power gain (dB vs random times) between 100 and 300 Hz within ±25 ms of the
# alignment point, on `PYR_CH`. Ripples in rat CA1 sit at about 140–200 Hz; a pile-up at one frequency across events is a
# line or an artefact, not a rhythm.

# %%
A.s12_peak_frequency(st)

# %% [markdown]
# ## 8. Viewer: every detection
#
# One tile per detection in recorded order, ±100 ms around the TTL rising edge (dashed): the detection channel wideband
# (grey, its own scale) with the ripple band (zero-phase, `RIPPLE`) drawn over it, magnified. The tile's title gives the
# detection number, its time, and whether the offline detector confirms it (✓). `PAGE` tiles per figure.

# %%
A.s13_viewer_every_detection(st)

# %% [markdown]
# ### One detection over the whole probe
#
# `show_event(i)` draws detection `i` on every contact by depth: wideband, ripple band and spiking band, ±150 ms. Below,
# three examples: the detection with the most ripple-band power on its channel, a typical one and the least. With
# `ipywidgets` installed the last cell gives a slider over all of them.

# %%
A.s14_one_detection_over_the_whole_probe(st)

# %%
A.s15(st)

