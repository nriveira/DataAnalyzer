# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# Each code cell below runs one step of `ephys_analyses/theta_swr.py` (one cell of the original notebook,
# kept as it was). Every variable a step makes is in `st` (e.g. `st.raw`); the settings are in `st.p`, from the config.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import theta_swr as A

cfg = config.load(ROOT / "{{config}}")
st = common.State(cfg)
st.p

# %%
A.s01(st)

# %% [markdown]
# ## 1. Settings

# %%
A.s02_settings(st)

# %% [markdown]
# ## 2. Loading and states
#
# All 32 electrodes decimated to 1250 Hz in one pass, ordered shallow → deep by height above the tip. Theta / delta of the
# probe-wide median, smoothed over 2 s, labels the **theta state** (its top fifth) and **rest** (below its median with the
# accelerometer near its resting level).

# %%
A.s03_loading_and_states(st)

# %% [markdown]
# ## 3. Theta events
#
# The reference is the good contact with the largest 6–10 Hz amplitude. A theta event is a stretch where its envelope (smoothed
# 250 ms) is in the top fifth for at least three cycles; cycles are aligned on the reference's troughs, and cycles with an
# outlying peak-to-peak on any good contact are dropped.

# %%
A.s04_theta_events(st)

# %% [markdown]
# ### Raw traces of theta events
#
# The three longest theta events, one second each around their middle, as recorded at 30 kHz (median removed per contact),
# every contact on its lane, one scale per panel. Blue lines are the reference's troughs. Excursions are cut at ±1.5 lanes.

# %%
A.s05_raw_traces_of_theta_events(st)

# %% [markdown]
# ### The same events, 4–10 Hz
#
# The same three seconds band-passed 4–10 Hz on every contact (one scale for all three), then the average over every kept cycle,
# aligned on the reference trough, as lanes and as a depth map.

# %%
A.s06_the_same_events_4_10_hz(st)

# %% [markdown]
# ### CSD of the theta events
#
# The cycle average turned into a CSD by the second derivative along depth: at each height a quadratic, plus a term for the
# difference between the two sides of the zigzag, is fitted to the good contacts within ±125 µm, and CSD = −2 × its curvature
# (µV/mm², conductivity not applied, **sinks blue**). Heights without good contacts on both sides stay blank. The profile at the
# trough (±15 ms) is redrawn 300 times with a random 10 % gain error on every contact: where the grey 5–95 % band crosses zero,
# the data do not decide between sink and source. Left vs right side and odd vs even cycles say how far the map can be trusted.

# %%
A.s07_csd_of_the_theta_events(st)

# %% [markdown]
# ### Theta phase and amplitude by depth
#
# Over the theta events each contact's 4–10 Hz signal is compared with the reference: the angle of
# `⟨z_j z_ref* / |z_j z_ref|⟩` is its phase, its length the phase locking; the band is 5–95 % over resampled events. Phase is
# drawn from the deepest locking contact upward. Amplitude is the median 4–10 Hz envelope inside the events.

# %%
A.s08_theta_phase_and_amplitude_by_depth(st)

# %% [markdown]
# ## 4. Ripples: 150–250 Hz on every contact
#
# Each good contact's signal is band-passed 150–250 Hz with the 180 and 240 Hz mains harmonics notched out (`swr.ripple_band`),
# its envelope smoothed over 8 ms and turned into a robust z (median and MAD over rest, outside the TTL blanks). First the
# amplitude itself: the median envelope at rest by depth, and how often each contact's envelope is high.

# %%
A.s09_ripples_150_250_hz_on_every_contact(st)

# %% [markdown]
# ### Detection on each contact
#
# On every good contact separately: an event is a stretch where the contact's ripple z stays over `Z_EDGE` and peaks over
# `Z_PEAK`; events closer than 30 ms are one, and 15–100 ms are kept. The events of all contacts are then pooled (overlapping
# ones are one event) and each pooled event is given to the contact where its z peaks highest. A pooled event is **rejected** when
# the median z over all good contacts at its peak is over `GLOBAL_Z` (something on the whole probe — movement, EMG, a transient, not
# a local ripple), when the electrodes jump together from one sample to the next (a step or a clip, whose edge rings through the
# band-pass: `TRANS_Z`, the median over the good contacts of each contact's |first difference| as a robust z), when it is **not local**
# (the peak contact's z is less than `LOCAL_Z` above the probe-wide median, or the contacts more than `FAR_UM` away are not back under
# `Z_EDGE` at the peak — a ripple belongs to a layer, an amplitude rise shared by the whole probe does not), when the left-out coupled group (with A_CH3) bursts in the same band during the event (its transients ring
# through the band-pass and spread to neighbours), when more than half its excess spectrum sits on a mains harmonic (a burst of hum), or for its duration.

# %%
A.s10_detection_on_each_contact(st)

# %% [markdown]
# ### Where are they largest?
#
# Left: how many kept events peak on each contact. Middle: for all kept events, each contact's 150–250 Hz envelope at the event
# peak divided by its own median at rest (median over events): the depth profile of ripple power during the events. Right: the
# same for the rejected *global* events, for comparison: a ripple is local, a probe-wide event is flat.

# %%
A.s11_where_are_they_largest(st)

# %% [markdown]
# ### Are they local?
#
# Each contact's ripple z at the event peak against its distance from the peak contact (median and 25–75 % over events), for the
# kept events and for those rejected as probe-wide (`global`) or `not_local`. A local event falls off with distance; a synchronous
# rise on the whole probe stays flat.

# %%
A.s12_are_they_local(st)

# %% [markdown]
# ### Every kept event, 150–250 Hz
#
# Each of the local events on its own, not averaged (ripples are not phase-locked from one event to the next, so an average of the
# band-passed signal would cancel). Per event, read at the full 30 kHz:
#
# - **raw**, ±100 ms, median removed per contact, one scale per event;
# - **150–250 Hz** (mains harmonics notched), ±100 ms, at its own scale;
# - **CSD of the 150–250 Hz signal**, ±25 ms: at each height a quadratic in depth plus a side term fitted to the good contacts within
#   ±`RIP_CSD_WIN_UM` (the ripple field changes over a short distance), CSD = −2 × curvature, µV/mm², **sinks blue**; the band-passed
#   traces of the good contacts are drawn over it. Heights without good contacts on both sides stay grey, which takes out 450–475 µm
#   and everything from about 525 µm up: the upper half of the presumed layer sits on the left-out coupled group and cannot be measured.
#
# The contact the event peaks on is blue. Each figure is also written to `figures/u1_20261102_ripples/`.

# %%
A.s13_every_kept_event_150_250_hz(st)

# %% [markdown]
# ### Against the online Ripple Detector
#
# The Ripple Detector (Record Node 121, its input band-passed 150–250 Hz upstream) wrote a pulse on TTL1 for each detection. Each
# pulse is matched to a pooled candidate within ±50 ms.

# %%
A.s14_against_the_online_ripple_detector(st)

