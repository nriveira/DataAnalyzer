# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# Each code cell below runs one step of `ephys_analyses/raw_events.py` (one cell of the original notebook,
# kept as it was). Every variable a step makes is in `st` (e.g. `st.raw`); the settings are in `st.p`, from the config.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import raw_events as A

cfg = config.load(ROOT / "{{config}}")
st = common.State(cfg)
st.p

# %%
A.s01(st)

# %% [markdown]
# ## 1. Settings
#
# `pyr` is the contact for the offline ripples: the presumed *s. pyramidale* of each depth. `det` is the online detector's
# input. `pos` is where the large positive events are looked for: `A_CH11`, just below the coupled group, at 13:30 (the rule
# in section 3 lands on a contact with so much theta that its threshold is 1.7 mV), else that rule. `exclude` are the coupled
# contacts at 13:30.

# %%
A.s02_settings(st)

# %% [markdown]
# ## 2. Theta
#
# High-amplitude stretches are those of `theta_csd.ipynb`. The three longest, 2 s each, then the quietest 2 s of theta in
# the recording. The grey band marks the stretch; thin vertical lines are the theta troughs of the reference contact, so a
# phase shift across depth shows as peaks sliding away from them.

# %%
A.s03_theta(st)

# %% [markdown]
# ### One cycle at full resolution
#
# The same stretches, ±200 ms: about three theta cycles, with the spikes riding on them.

# %%
A.s04_one_cycle_at_full_resolution(st)

# %% [markdown]
# ## 3. Finding the other events
#
# - **Offline ripples**: the standard NSS method (120–200 Hz, peak over 5 SD, edges at 2 SD, 15–100 ms) on `pyr`; strength =
#   the peak NSS.
# - **Online detections**: the Ripple Detector's TTL, marked confirmed when the same NSS method on its input agrees within
#   50 ms, as in `swr_events.ipynb`.
# - **Large positive events**: 1–200 Hz peaks over 6 × the median absolute amplitude, 50 ms apart at least, on `pos` or else
#   the good contact where they are largest: the dentate-spike rule, here the way to find the 1–5 mV events of the coupled
#   contacts. Strength = peak height.
# - **Spiking bursts**: 300–3000 Hz, median across good contacts removed, rectified and scaled per contact, averaged over the
#   good contacts, smoothed over 20 ms, peaks over 6 robust SD at least 100 ms apart. Strength = peak z.
# - **Random times**, the same number as the offline ripples.

# %%
A.s05_finding_the_other_events(st)

# %% [markdown]
# ## 4. The events, raw
#
# One figure per event type and recording: five examples at one µV scale, and the mean over the events at its own scale. Top
# row raw; bottom row the same data above 100 Hz with the mains harmonics notched, where ripples and spikes are visible
# without the slow waves they ride on and without the steady 180 Hz. The scale of the examples fits the typical contact, so a
# contact far larger than the rest is cut at ±3 lanes; the means are scaled to their largest good contact.

# %%
A.s06_the_events_raw(st)

# %% [markdown]
# ### Offline ripples

# %%
A.s07_offline_ripples(st)

# %% [markdown]
# ### Online detections
#
# Aligned on the TTL.

# %%
A.s08_online_detections(st)

# %% [markdown]
# ### Large positive events

# %%
A.s09_large_positive_events(st)

# %% [markdown]
# ### Spiking bursts

# %%
A.s10_spiking_bursts(st)

# %% [markdown]
# ### Random times
#
# What any ±100 ms of this recording looks like, to read the rest against.

# %%
A.s11_random_times(st)

# %% [markdown]
# ## 5. What the traces suggest, measured
#
# **Is there a sharp wave under the ripples, and at what depth?** For each contact: the median over events of the 1–40 Hz LFP
# within ±10 ms of the ripple peak, relative to −100 to −60 ms; and the 120–200 Hz power (harmonics notched) within ±25 ms in dB
# over the same at random times. The median, so that a few very large events cannot set it. Events within 200 ms of a large
# positive event are left out. Random times are the control for the first column too.
#
# **What are the large positive events?** Every example shows sharp transients at the same instant on the whole probe, so
# their share at moments of movement (accelerometer, robust z > 2) is compared with random times.

# %%
A.s12_what_the_traces_suggest_measured(st)

# %% [markdown]
# ## 6. Any moment
#
# `show(0, 512.3)` draws recording 0 at that time from its start; `half_ms` sets the width.

# %%
A.s13_any_moment(st)

