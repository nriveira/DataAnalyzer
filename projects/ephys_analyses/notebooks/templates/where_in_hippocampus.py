# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# Each code cell below runs one step of `ephys_analyses/where_in_hippocampus.py` (one cell of the original notebook,
# kept as it was). Every variable a step makes is in `st` (e.g. `st.raw`); the settings are in `st.p`, from the config.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import where_in_hippocampus as A

cfg = config.load(ROOT / "{{config}}")
st = common.State(cfg)
st.p

# %%
A.s01(st)

# %% [markdown]
# ## 1. Settings
#
# `moved` is the drive's cumulative lowering in µm; for 11-02 it starts at 494 (no move after 10-31 13:30) and section 5 replaces it
# by the move that best lays its theta profile onto 13:30's (`fit_move`). `show` marks the recording drawn for each depth. `pyr` is the
# contact the offline ripples are detected on: in the presumed *s. pyramidale*, and for 11-02 the contact with the most units.

# %%
A.s02_settings(st)

# %% [markdown]
# ## 2. Probe and high-amplitude theta
#
# High-amplitude theta is found exactly as before: the 6–10 Hz envelope of the largest-theta contact in its top fifth for at least
# three cycles, with outlying cycles dropped. Those events are then filtered 4–10 Hz on every contact (`BAND`).

# %%
A.s03_probe_and_high_amplitude_theta(st)

# %% [markdown]
# ## 3. Raw traces
#
# One second of high-amplitude theta at each depth, unfiltered, each contact on its lane, at the scale printed above each panel.
# Blue lines are the troughs of the reference contact (blue trace), so a phase change with depth shows as peaks sliding off them.
# Flagged contacts are vermillion. Excursions are cut at ±1.5 lanes.

# %%
A.s04_raw_traces(st)

# %% [markdown]
# ### Ripples at each depth
#
# Offline ripples (NSS on `pyr`, blue). Top: the event of median strength, raw. Bottom: the mean of up to 300 events, with its own
# scale, the wave they sit on. A selection on the ripple band cannot by itself make a slow wave, but a sharp edge can make ripple-band
# power, so read the mean beside the single events.

# %%
A.s05_ripples_at_each_depth(st)

# %% [markdown]
# ### The bad signal beside theta
#
# The events that made the group at 575–700 µm unusable: 1–200 Hz peaks on `A_CH11`, the contact just below the group, over 6 ×
# its median absolute amplitude, at least 50 ms apart. First at 13:30, one second each and **on the theta panel's scale**, so
# their size reads directly: high-amplitude theta on the left, then the strongest event, the 75th percentile and the median.
# Traces are cut at ±4 lanes here. Then a close-up of the contacts from 450 to 775 µm, ±150 ms, one median event per recording
# after the turn, at a scale that keeps the whole waveform. Vermillion = flagged or left out, blue = `A_CH11`.

# %%
A.s06_the_bad_signal_beside_theta(st)

# %% [markdown]
# ## 4. High-theta events, 4–10 Hz, across the probe
#
# The same high-amplitude stretches and the same cycles, every one of the 32 contacts band-passed 4–10 Hz (Butterworth order 3, zero
# phase), so what is drawn here is filtered **LFP**, in µV. The CSD of the same data follows in its own figure.
#
# First one second of the longest stretch at each depth, then the average over every cycle, aligned on the trough of the reference
# contact. Lanes: the same µV scale in all panels of a figure. Heat maps: the same average with one colour scale across the depths.
# Flagged contacts and the coupled group are drawn, in vermillion, because this figure is about the signal each contact recorded.

# %%
A.s07_high_theta_events_4_10_hz_across_the_pro(st)

# %% [markdown]
# ### CSD of the same 4–10 Hz data
#
# The cycle average of section 4 turned into a CSD by the second derivative along depth: at each height a quadratic, plus a term for
# the difference between the two sides of the zigzag, is fitted to the contacts within ±`CSD_WIN_UM`, and CSD = −2 × its curvature.
# Height is what matters here: laminar currents barely change along the 43 µm sideways step. Heights without contacts on both sides
# stay blank, which removes the two ends of the probe and the area around the coupled group. Values are relative (µV/mm²), conductivity
# is not applied. **Sinks are blue, sources red.**
#
# **Read the lower row before the maps.** A second derivative of closely spaced contacts magnifies any fixed difference between
# them, and the left and right sides of the zigzag agree poorly even though odd and even cycles agree almost perfectly, which points
# to errors fixed to each contact. So the profile at the trough is redrawn 300 times with a random 10 % gain error on every contact.
# Where the grey 5–95 % band crosses zero, the data do not determine whether that depth is a sink or a source.

# %%
A.s08_csd_of_the_same_4_10_hz_data(st)

# %% [markdown]
# ## 5. Theta phase across the layers
#
# Over the high-amplitude stretches each contact's theta is compared with the reference contact: `c = ⟨z_j z_ref* / |z_j z_ref|⟩`, its
# angle is the phase and its length the phase locking. Stretches are resampled for the 5–95 % band, and each contact's amplitude
# is the median envelope there. Contacts under `MIN_PLV` are not drawn. This figure is LFP only.
#
# In these panels 0° is the deepest contact of each recording that locks, so phase is read going up the probe.

# %%
A.s09_theta_phase_across_the_layers(st)

# %% [markdown]
# ## 6. One profile through the tissue
#
# The same measures in tissue coordinates (height above the 13:30 tip), each recording rotated by one angle onto those already
# placed, starting from 13:30. `overlap r` is how well a recording agrees with the rest where they share tissue. Left: theta
# amplitude. Middle: LFP phase. Right: phase of the theta current from the CSD, drawn only where the current is at least a fifth of
# that recording's largest, since a phase means nothing where there is no current. A wrong move would pull the groups apart.

# %%
A.s10_one_profile_through_the_tissue(st)

# %% [markdown]
# ## 7. What the spikes look like
#
# The units that place *s. pyramidale*, at 10-31 13:30 and 11-02 12:26. Spike band 300–6000 Hz (Butterworth order 3, zero phase) on
# eight 20 s stretches spread over each recording. A spike is a negative crossing of `SPK_SD` × the contact's noise (MAD / 0.6745),
# 1 ms refractory per contact; crossings shared by `SPK_ARTEFACT_N` or more contacts within ±0.5 ms are dropped as artefacts. These are
# threshold crossings, not sorted units: one contact may carry several cells.
#
# First 150 ms of spike-band signal on every contact around the busiest moment in the unit band, at one scale. Then for each good
# contact with at least `SPK_MIN_HZ` the mean waveform (black) over 40 single spikes (grey), with its trough-to-peak width. Last, the
# footprint: the mean of the largest contact's spikes on **every** contact by depth. A cell is seen on a few neighbouring contacts and
# fades with distance; something on all contacts at once is not a cell.

# %%
A.s11_what_the_spikes_look_like(st)

# %% [markdown]
# ### Are they spikes?
#
# Two checks on the same stretches. **Polarity:** an extracellular spike is negative on the contact nearest the cell, while noise
# crosses `+SPK_SD` as often as `−SPK_SD`; so the ratio of negative to positive crossings is about 1 for noise (lower for an artefact
# that goes positive) and clearly above 1 where there are cells. **Mains:** the phase of every negative crossing on the 60 Hz cycle;
# a histogram far from flat means the crossings follow the line, not the tissue. A contact whose ratio stands out from the others,
# with no 60 Hz locking, is the only evidence of spiking here; the waveform panels above cannot tell a cell from noise that just
# crossed threshold.

# %%
A.s12_are_they_spikes(st)

# %% [markdown]
# ## 8. Contact impedances, 11-02
#
# `surgeryRoomImpedance11022026.xml` (Intan, 1 kHz) beside the recordings. The file names contacts `CH1`–`CH32`; they are taken to
# be headstage inputs, the same numbers as `A_CH1`–`A_CH32`. A working contact has a phase of roughly −35° to −50°; one near −90°
# is a capacitor, i.e. open. Drawn by height on the probe with the contacts this notebook leaves out marked.

# %%
A.s13_contact_impedances_11_02(st)

