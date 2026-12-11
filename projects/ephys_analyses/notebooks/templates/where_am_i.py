# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# Each code cell below runs one step of `ephys_analyses/where_am_i.py` (one cell of the original notebook,
# kept as it was). Every variable a step makes is in `st` (e.g. `st.raw`); the settings are in `st.p`, from the config.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import where_am_i as A

cfg = config.load(ROOT / "{{config}}")
st = common.State(cfg)
st.p

# %% [markdown]
# ## 1. Recordings and settings
#
# Each recording is read on a broadband stream **without re-referencing**, so that what is shared between contacts is the
# same in every recording: Record Node 110 where it has only the Channel Map (10-28 10:32, 10:59, 14:17); where node 110
# applies a Common Average Reference (10-28 14:30 and 10-29 until 14:56), the raw branch, Record Node 131, instead (its contacts are in
# headstage order; the probe layout puts each one at its depth by name). From 10-29 15:07 node 110 has the Channel Map only again and is used;
# the other branch (Record Node 121) is band-passed 150–250 Hz for the online Ripple Detector and carries no LFP.
#
# **Drive history** (from the user): 10:32 and 10:59, then a recording not transferred here, then **1.25 turns deeper**
# (≈ 352 µm at ≈ 282 µm per turn), then 14:17 and 14:30 with no movement between them; **no drive move overnight** to 10-29,
# but the tissue may have rebounded, which sinks the probe deeper relative to the tissue by an unknown amount (the units
# that would measure it are mostly gone by 08:36); 08:36 → 09:09 half a turn deeper (≈ 141 µm). Further lowering on the afternoon of 10-29
# (14:21 → 15:18, six recordings), during which spikes came back; those moves are not yet in `KNOWN_MOVES` and are
# estimated from the spiking in section 6. No drive move from 10-29 15:18 to 10-30 08:19, but the tissue had the night to
# settle, so a shift measured between them is the tissue moving along the probe. These are in `KNOWN_MOVES` and are the depth record; the estimates from the
# data in section 6 are checked against them.
# The probe comes from a `probe.json` / `probe.csv` beside the recording, else the A1x32-Poly2 is **assumed**. Contacts
# are flagged bad by the project's channel check (noise or amplitude unlike their neighbours, or uncorrelated with
# them); add your own to `MANUAL_BAD`. Bad contacts are replaced by the interpolation of their good neighbours before
# any profile or CSD. `EXCLUDE_TTL` lists TTL lines whose pulses should be cut out, `EXCLUDE_MS` either side (none here:
# the TTL3/TTL4 pulses in these recordings are test markers that leave no trace on the electrodes).

# %%
A.s01_recordings_and_settings(st)

# %% [markdown]
# ## 2. Loading
#
# All electrodes are low-passed and decimated to `FS_TARGET` in one pass (the project's `swr.decimated`), ordered
# shallow → deep. Time is split into **theta state** (theta / delta in the top `THETA_TOP`), **rest** (theta / delta below
# its median and the accelerometer near its resting level) and the rest of the recording; TTL windows are left out of
# all three.

# %%
A.s02_loading(st)

# %% [markdown]
# ### States
#
# Theta / delta on the probe-wide median (a whole-probe signal is the right one to ask *what state was the animal in*),
# smoothed over 2 s, with the accelerometer beside it.

# %%
A.s03_states(st)

# %% [markdown]
# ### Raw traces
#
# Every contact by depth, as recorded at the full rate (bad contacts grey), over 2 s of the strongest theta and 2 s of
# rest — and the same stretches with the probe-wide median removed, which is what is left for depth to explain. One
# scale for all lanes (the bar).

# %%
A.s04_raw_traces(st)

# %% [markdown]
# ## 3. What every contact shares
#
# For each band: how much of a contact's signal is the probe-wide median (its correlation with the median, squared, is
# the shared fraction of its variance), and the amplitude of what is left. A band that is ~100 % shared carries no
# depth information as recorded; only the CSD and the median-removed profiles can show its layers. With a quiet (cerebellar)
# reference, a ~100 % shared band is a real field that is nearly uniform over the probe: volume-conducted from a source
# away from it, so its **absolute** amplitude, and how that changes as the probe is lowered, is itself a clue to the
# distance from the source.

# %%
A.s05_what_every_contact_shares(st)

# %% [markdown]
# ### Power by depth
#
# Welch spectra of every contact over the recording (TTL windows out), as a depth × frequency map — as recorded (left)
# and with the probe-wide median removed (right), each row divided by the median row so the laminar differences stand
# out (log scale: 0 = the probe's typical power at that frequency).

# %%
A.s06_power_by_depth(st)

# %% [markdown]
# ## 4. Theta
#
# During the theta state only. **Amplitude and phase by depth** against the contact with the largest theta (phase-locking
# value beside it: 1 = a fixed relation), as recorded and with the median removed. A reversal shows as an amplitude
# minimum with a large phase step across it.

# %%
A.s07_theta(st)

# %% [markdown]
# ### Theta-cycle CSD
#
# The 1–40 Hz signal of every contact averaged on the troughs of the probe-wide median theta (theta state only), and its
# CSD: over the 25 µm sequence (both columns, 3-point smoothing) and within each column (50 µm). Sinks are negative (blue
# here: red = source). A layered generator shows as bands of sink and source that keep their depth over the cycle; noise
# shows as a checkerboard that changes sign from contact to contact.

# %%
A.s08_theta_cycle_csd(st)

# %% [markdown]
# ## 5. Sharp-wave ripples
#
# During rest only. First the **ripple-band power by depth** with the median removed (a shared ripple-band signal is noise
# or artefact, not a ripple layer). Then candidate ripples on the contact with the most residual ripple power, by the
# standard method (120–250 Hz, squared, 8.8 ms smoothing, normalised over rest; peak over `NSS_HIGH` SD, edges at
# `NSS_LOW`, 15–100 ms), counting only events that the median-removed signal carries too. If there are at least
# `MIN_EVENTS`, the sharp wave is averaged on their peaks by depth, with its CSD.

# %%
A.s09_sharp_wave_ripples(st)

# %% [markdown]
# ### The strongest candidate ripples, raw
#
# The four candidates with the largest normalised squared signal: every contact as recorded (±150 ms, full rate), the
# same with the median removed, and the ripple band on the detection contact. A real ripple is a burst of 120–250 Hz
# oscillation over a few cycles, largest on a few neighbouring contacts, usually riding on a sharp wave; a shared
# artefact is the same on every contact and disappears when the median is removed.

# %%
A.s10_the_strongest_candidate_ripples_raw(st)

# %%
A.s11(st)

# %% [markdown]
# ## 6. How far did the probe move between recordings?
#
# The probe was moved between the recordings, so the same tissue now sits on different contacts. To measure by how much,
# the notebook needs depth profiles of the **tissue**, not of the contacts: anything set by the electrode itself (its
# impedance sets its noise, and its high-frequency and ripple-band power with it) moves with the probe and always
# matches best at no shift. The profiles used here:
#
# - **spiking**: the rate of negative crossings of the 300–3000 Hz signal (shared part removed) below 4.5 × the contact's
#   **own** noise level, so a quieter or noisier electrode does not change its count; crossings that `ARTEFACT_N` or more
#   contacts share within ±0.5 ms are dropped (artefacts), and each contact's rate is the median over the stretches, so a
#   burst of noise in one stretch cannot set the profile; cell layers and their surroundings stand out, and that pattern
#   belongs to the tissue;
# - **band power** (log, shared part removed) for delta, theta, beta, gamma and ripple — some tissue, some electrode.
#
# For every shift from −`MAX_SHIFT_UM` to +`MAX_SHIFT_UM` in 5 µm steps (profiles interpolated between contacts, bad
# contacts left out) the two recordings' profiles are correlated over the depths they share. **Positive shift = the
# tissue appears that much closer to the tip in the later recording, i.e. the probe was pulled up (or the brain moved
# down) by that much**; negative = the probe went deeper. Each recording is cut into `N_SEG` stretches of `SEG_S` seconds;
# repeating the spiking estimate on every pair of stretches gives the spread of the answer.
#
# **Checked against the known moves** (`KNOWN_MOVES`). For 10-29 08:36 → 09:09 (half a turn, ≈ 141 µm) every LFP-derived
# depth profile tried — band power, each contact's spectral shape with its own level
# removed, the correlation with the neighbouring contacts, the shared fraction — matched best at **no shift** for that
# pair (r ≈ 0.85–0.97): in these recordings they follow the electrodes, not the tissue, so only the spiking profile is
# used for the answer. Spiking needs units, and an estimate is reported as measurable only when both recordings have
# units (≥ 0.5 crossings/s) on at least `MIN_UNIT_CONTACTS` good contacts.
#
# Every **consecutive** pair is compared, and every recording against the **first**: the direct estimates should agree with
# the consecutive steps added up. A shift beyond `MAX_SHIFT_UM` cannot be measured (too little of the probe would overlap),
# and a best shift at the edge of the range says so.

# %%
A.s12_how_far_did_the_probe_move_between_recor(st)

# %% [markdown]
# ### The match
#
# Left: the correlation against shift for every profile (the spiking curve thick). Middle: the spiking profiles of the
# two recordings by depth, the later one also drawn moved by the best spiking shift. Right: the spread of the spiking
# estimate over pairs of stretches.

# %%
A.s13_the_match(st)

# %% [markdown]
# ### The spiking band, raw
#
# 300–3000 Hz on every contact (shared part removed), 0.5 s from the middle of each recording, one scale: where the
# spikes are is what the shift estimate follows.

# %%
A.s14_the_spiking_band_raw(st)

# %% [markdown]
# ### The units at the tip
#
# Spiking on the four deepest contacts in every recording, and the average spike on the tip contact (threshold crossings
# below 4.5 × its noise, artefacts dropped as above) with what the same spikes look like on the contacts above it: a cell
# at or below the tip shows on the tip contact only.

# %%
A.s15_the_units_at_the_tip(st)

# %% [markdown]
# ## 7. Landmarks
#
# Each landmark that the data support, as height above the probe tip, with the evidence for it. A landmark is reported
# only when it passes its test (stated beside it); "not found" means the probe's span shows no such feature.

# %%
A.s16_landmarks(st)

# %% [markdown]
# ### On the probe
#
# The probe drawn to scale with each recording's landmarks; bad contacts hollow.

# %%
A.s17_on_the_probe(st)

# %% [markdown]
# ## 8. Cortex above, or dentate below?
#
# When no CA1 landmark is on the probe, it is either above CA1 (neocortex, white matter, alveus) or below it (past the
# fissure, in the dentate gyrus). Each region has signatures of its own:
#
# | | cortex above | dentate below |
# |---|---|---|
# | units | in layers 2/3 and 5 (6), none in layer 1; a unit-free white-matter band above the hippocampus | sparse granule cells; hilar units |
# | **Down states** | during rest and sleep the units of every layer fall silent together; the slow LFP flips polarity between superficial and deep layers | no cortical Down states; hippocampal units do not follow them as tightly |
# | spindles (10–16 Hz) | during NREM sleep, largest in deep layers | weak |
# | **dentate spikes** | none | large (0.5–3 mV), brief (< 30 ms) **positive** spikes during rest, largest in the hilus; their CSD has a sink in the outer molecular layer |
# | gamma (30–80 Hz) during theta | modest | the strongest in the hippocampus, in the molecular layer and hilus |
# | theta amplitude | grows toward the hippocampus (toward the tip, coming from above) | largest at the fissure, falls going deeper (falls toward the tip) |
#
# This section measures each of these. Spiking is read at the full rate over the whole recording: the 300–3000 Hz
# signal (shared part removed), rectified and averaged into 1 ms bins, per contact (`mua`).

# %%
A.s18_cortex_above_or_dentate_below(st)

# %% [markdown]
# ### Units by depth and a white-matter gap
#
# The spiking rate from section 6 by depth. A **gap** is a run of at least four good contacts (≥ 100 µm) with no units
# (< 0.5 crossings/s) with active contacts **above and below** it: cortex over white matter over hippocampus. A unit-free
# run that reaches the tip is reported separately — it could be white matter, or simply quiet tissue.

# %%
A.s19_units_by_depth_and_a_white_matter_gap(st)

# %% [markdown]
# ### Down states
#
# During rest, a **Down state** is a 50–1000 ms stretch when the pooled spiking of all good contacts (mean robust z)
# drops below its `DOWN_Q` quantile. Then, per contact, its spiking inside the Down states against the 200 ms either side
# — computed against Down states found **without that contact** (pooled over the others), so a contact cannot make its own
# Down states. Cortex: every unit-carrying contact falls to a small fraction during Down states (ratio ≪ 1, together).
# A probe with no cortex shows few such events and ratios near 1.

# %%
A.s20_down_states(st)

# %% [markdown]
# ### Down states, raw
#
# 3 s of rest around the deepest Down states: the 300–3000 Hz band on every contact (shared part removed) with the
# detected Down states shaded.

# %%
A.s21_down_states_raw(st)

# %% [markdown]
# ### The slow wave at the Down → Up transition
#
# The 0.5–20 Hz LFP of every contact (shared part removed) and its CSD averaged on the ends of the Down states (Up
# onsets), ±500 ms. In cortex the slow wave flips polarity between superficial and deep layers and the CSD shows the
# deep-layer sink at the Up onset; with no cortex on the probe the average is flat.

# %%
A.s22_the_slow_wave_at_the_down_up_transition(st)

# %% [markdown]
# ### Spindles and gamma by depth
#
# Spindle-band (10–16 Hz) amplitude during rest and gamma (30–80 Hz) amplitude during theta, shared part removed, each
# relative to its probe median. Spindles largest in a deep cortical band point to cortex; gamma rising strongly toward
# the tip during theta points to the dentate molecular layer and hilus.

# %%
A.s23_spindles_and_gamma_by_depth(st)

# %% [markdown]
# ### Dentate spikes
#
# During rest, peaks of the 1–200 Hz LFP (shared part removed) over `DS_FACTOR` × its median absolute amplitude, at
# least 50 ms apart and at most `DS_MAX_MS` wide, on every contact — positive (dentate spikes) and, as a control,
# negative. Real dentate spikes outnumber the negative peaks several-fold on the contacts in the hilus and are large; noise
# gives similar numbers either way. If a contact has a clear positive excess, its events are averaged by depth with their
# CSD.

# %%
A.s24_dentate_spikes(st)

# %% [markdown]
# ### Verdict
#
# Each test with its outcome; the side with more of its signatures present is where the probe most likely is.

# %%
A.s25_verdict(st)

