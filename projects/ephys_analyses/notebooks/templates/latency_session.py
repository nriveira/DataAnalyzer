# %% [markdown]
# # {{title}}
#
# {{notes}}

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config
from ephys_analyses import latency_session as ls

cfg = config.load(ROOT / "{{config}}")
p = ls.params(cfg)
s = ls.measure(p)

# %% [markdown]
# ## Finding the stimulus in the recording
#
# Per trial, the median across electrodes of |first difference| in robust SDs of the pre-input baseline. The search starts after
# the input's own artefact has decayed (`guard_ms`); the first crossing of the threshold is the onset, the peak the largest
# deflection within 0.3 ms. A stimulation inside the input's artefact is *hidden*.

# %%
ls.stimulus(s, p);

# %% [markdown]
# ## Raw traces aligned on each event
#
# Whatever is locked to an edge collapses onto one shape in its column: the test pulse under TTL3, the stimulus artefact under
# TTL2 and the stimulus peak. Bottom row: zoomed on −1…+3 ms.

# %%
ls.fig_raw(s);

# %% [markdown]
# ## Every trial, every electrode
#
# Each row a trial sorted by TTL latency, coloured by the artefact score. The white dots (stimulus peak) should sit on the
# bright streak that follows the TTL2 markers.

# %%
ls.fig_trials(s, p);

# %% [markdown]
# ## Latency distributions and over the session

# %%
ls.fig_histograms(s);
ls.fig_over_session(s);

# %% [markdown]
# ## Measured against TTL
#
# TTL3 → stimulus peak against TTL3 → TTL2: on the diagonal plus a constant when TTL2 is a faithful marker of the stimulus.

# %%
ls.fig_against_ttl(s);

# %% [markdown]
# ## Summary

# %%
ls.summary(s);
