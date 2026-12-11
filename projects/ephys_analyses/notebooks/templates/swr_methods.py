# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# Each code cell below runs one step of `ephys_analyses/swr_methods.py` (one cell of the original notebook,
# kept as it was). Every variable a step makes is in `st` (e.g. `st.raw`); the settings are in `st.p`, from the config.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import swr_methods as A

cfg = config.load(ROOT / "{{config}}")
st = common.State(cfg)
st.p

# %%
A.s01(st)

# %% [markdown]
# ## 1. Settings and loading
#
# Left out of every method, as in the other 11-02 notebooks: the contacts the channel check flags, the coupled group at 575–700 µm,
# A_CH3 (capacitive at 1 kHz) and the three flagged in most recordings. `LAYER` are the good contacts of the presumed *s. pyramidale*,
# `RAD` the good contacts around the sharp-wave minimum found before (275–375 µm).

# %%
A.s02_settings_and_loading(st)

# %% [markdown]
# ## 2. The detectors
#
# A, B and D are the project's own implementations (`swr.swr_nss`, `swr.swr_laminar`) run through `detect.run` without saving;
# A and B on `A_CH11` (525 µm, where the local events of the other notebook peaked). C and E are written out here.

# %%
A.s03_the_detectors(st)

# %% [markdown]
# ## 3. What each method found
#
# Per method: events per minute at rest and in the theta state, and their ratio (a sharp-wave ripple detector should give clearly
# more at rest); the share whose ripple-band rise is **local** (at the peak, the contact with the highest 150–250 Hz z stands ≥ 5
# above the probe median and contacts more than 200 µm from it are back under z 2, the rule of the other notebook), the share that is
# **probe-wide** (probe median z over 3), and the share within 5 ms of a TTL test marker (only reported). The 1–40 Hz wave is the
# mean of the radiatum-minus-layer signal within ±20 ms of the peaks, against random rest times (≈ 0).

# %%
A.s04_what_each_method_found(st)

# %% [markdown]
# ## 4. Do the methods find the same events?
#
# The share of each method's events (row) that another method (column) also found within ±25 ms.

# %%
A.s05_do_the_methods_find_the_same_events(st)

# %% [markdown]
# ## 5. By depth
#
# For each method, at its event peaks: each contact's 150–250 Hz envelope relative to its rest median (median over events), and the
# mean 1–40 Hz LFP within ±20 ms of the peak (each event on its own −250 to −150 ms baseline). A sharp-wave ripple in dorsal CA1 has
# its ripple power on one or two neighbouring contacts in *s. pyramidale* and its 1–40 Hz wave negative in *s. radiatum* below.

# %%
A.s06_by_depth(st)

# %% [markdown]
# ## 6. The events every ripple method agrees on
#
# Events found by NSS (A or B), the consensus trace (C) and the laminar detector (D) within ±25 ms of each other, and local in
# depth by the rule above. These are the candidates that no choice of method makes go away. Each is drawn raw and at 150–250 Hz on
# every contact, ±100 ms.

# %%
A.s07_the_events_every_ripple_method_agrees_on(st)

# %% [markdown]
# ## 7. Why is the ripple-band rise probe-wide?
#
# Most NSS and sharp-wave-first events raise the 150–250 Hz band on the whole probe, not only at the layer. Two explanations predict
# different things:
#
# - **Clipping.** A contact whose amplifier saturates goes flat, and the corners of a flat stretch are broadband. Measured as the
#   share of events with a flat run (≥ 0.5 ms of identical 30 kHz samples) on any good contact within ±50 ms, against random rest times.
# - **Volume conduction of the ripple.** Then the distant contacts carry *the same* oscillation: their 150–250 Hz waveform within
#   ±15 ms of the peak correlates with the layer contact's (`A_CH11`). Broadband power from anything else does not. Median r over events
#   per contact, against random rest times.

# %%
A.s08_why_is_the_ripple_band_rise_probe_wide(st)

# %% [markdown]
# ## 8. Who found what
#
# The events of A, B, C3 (the consensus trace at 3 SD; at 2 SD it fires 56 times a minute at rest), D and E are pooled; peaks within
# ±25 ms of each other are one event, and each pooled event remembers which methods found it. Bars: how many events each combination
# of methods has (combinations with at least 3), with the share at rest and the share local in depth (the rule of section 3).

# %%
A.s09_who_found_what(st)

# %% [markdown]
# ## 9. A sample of each group
#
# Four events drawn at random (fixed seed) from each group: found by **all ripple methods** (A or B, C3 and D), by **NSS only**,
# by the **consensus trace only**, by the **laminar detector only**, by **sharp wave first only**, and by the **sharp wave and the
# laminar detector** together. Per event, ±100 ms:
#
# 1. **raw** on every contact (median removed, one scale per event; vermillion = left out);
# 2. **LFP heat map**: 1–300 Hz by depth, left-out contacts grey;
# 3. **CSD heat map** of the 1–40 Hz LFP (quadratic in depth plus a side term within ±125 µm, −2 × curvature, sinks blue; heights
#    without good contacts on both sides grey);
# 4. **profiles at the peak** (±10 ms): the CSD of panel 3, and each contact's 150–250 Hz envelope over its rest median.
#
# Each figure is also written to `figures/u1_20261102_swr_methods/`.

# %%
A.s10_a_sample_of_each_group(st)

