# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# Each code cell below runs one step of `ephys_analyses/theta_csd.py` (one cell of the original notebook,
# kept as it was). Every variable a step makes is in `st` (e.g. `st.raw`); the settings are in `st.p`, from the config.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import theta_csd as A

cfg = config.load(ROOT / "{{config}}")
st = common.State(cfg)
st.p

# %% [markdown]
# ## 1. Settings
#
# All eight 10-31 recordings on the raw branch (Record Node 110: Channel Map only). `exclude` adds contacts to those the channel
# check flags: from 13:16 on the group at 575–700 µm carries large coupled events that are not a field (they correlate at ≥ 0.98
# with an abrupt edge below them), so they are left out and the CSD has a gap there. `pyr` is the contact offline ripples are
# detected on in section 7: the presumed *s. pyramidale*, except at 11:39, where it is a contact in the dense spiking at the tip.

# %%
A.s01_settings(st)

# %% [markdown]
# ## 2. Probe and CSD
#
# `forward` is the potential at a contact from a unit Gaussian source (widths `Rz` in depth, `Rl` sideways), by quadrature
# over the source, with the contact's radius as the closest approach. `fit` builds the linear operator from the contacts'
# LFP to the CSD on the probe axis (x = 21.5 µm), on a 25 µm grid. Output more than `MASK_UM` from any contact used is
# blank, so a hole in the probe stays a hole. Values are −∇²φ with conductivity left out, in µV/mm², sinks negative.

# %%
A.s02_probe_and_csd(st)

# %% [markdown]
# ### Does it recover a known current?
#
# A synthetic sink and source at known heights, put through the forward model at the real contact positions, with a 10 %
# random gain error on each contact and a 200 µV constant. The full fit against a plain second difference along the sequence.

# %%
A.s03_does_it_recover_a_known_current(st)

# %% [markdown]
# ## 3. High-amplitude theta cycles
#
# The reference is the good contact with the largest theta. Top: its envelope over the recording with the threshold and the
# stretches used. Bottom: 3 s of the strongest stretch on every good contact.

# %%
A.s04_high_amplitude_theta_cycles(st)

# %% [markdown]
# ## 4. The cycle average and its CSD
#
# For each recording: the average LFP by depth around the reference trough (blue / orange = left / right contacts of the
# zigzag); the kernel CSD from all contacts at their true positions; the same from each side of the zigzag alone; and,
# for comparison, a plain second difference along the contact sequence (the checkerboard this notebook is built to avoid).
# `side r` is the correlation between the two one-sided maps, `split r` between odd and even cycles of the full map.
# Sinks are blue, sources red.

# %%
A.s05_the_cycle_average_and_its_csd(st)

# %% [markdown]
# ## 5. Profiles
#
# Over one cycle at the theta frequency each depth has an **amplitude and a phase** of current (the cycle average projected
# on a sine at the recording's theta frequency), and at the trough a **sign**. Left: CSD at the trough, all contacts and
# each side alone, with the 5–95 % range over resampled cycles for the full fit: where that band clears zero, the sink or
# source is measured reliably. Middle: amplitude of the theta current by depth. Right: its phase, relative to the reference LFP.

# %%
A.s06_profiles(st)

# %% [markdown]
# ## 6. Does the CSD follow the tissue?
#
# Unlike the LFP-based profiles of `where_am_i`, the theta current is generated in the tissue, so between two recordings it
# should move along the probe by as much as the probe moved. The complex theta-current profile of the later recording is
# slid over the earlier one (real and imaginary parts together, at least `MIN_OVERLAP_UM` of overlap).

# %%
A.s07_does_the_csd_follow_the_tissue(st)

# %% [markdown]
# ## 7. The same landmarks through the day
#
# Every recording on one line: the theta current's crossing and minimum, the phase half-way point is in `where_am_i_20261031_all`,
# and the wave under the ripples. For the wave: offline ripples (NSS) on `pyr`, per contact the median over events of the 1–40 Hz
# LFP within ±10 ms of the peak relative to −100 to −60 ms. The drive history: 11:39 → 12:04 and 12:20 → 13:16 are each 7/8 of a
# turn deeper (≈ 247 µm), with no move otherwise.

# %%
A.s08_the_same_landmarks_through_the_day(st)

