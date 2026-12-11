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
from ephys_analyses import ttl_vs_signal as tvs

cfg = config.load(ROOT / "{{config}}")
p = tvs.params(cfg)

# %% [markdown]
# ## Finding the pulses in the signal, every session
#
# The channel is read in 30 s chunks. Where the signal first rises `thr_uv` above its own mean over `base_ms` there is a
# candidate (one per `dead_ms`): peak within 1.5 ms, onset = first sample above 10 % of the amplitude, half-rise = 50 %.
# Nothing here looks at a TTL. Then each pulse is a **test pulse** (onset within `match_ms` of a digital-input edge), the
# **stimulus artefact** (`art_ms` after a trigger edge) or **unexplained**.

# %%
results = tvs.measure(cfg, p)

# %% [markdown]
# ## Offsets: signal − digital-input TTL
#
# Median and 1st–99th percentile of each offset; **drift** is the slope of the onset offset against time (µs per 100 s).

# %%
tvs.offsets_table(results);

# %% [markdown]
# ### Onset offset in samples, over the session, and what the signal does at the edge
#
# A TTL that marks the pulse exactly puts every trial on one bar or two neighbouring ones.

# %%
tvs.fig_samples(results);
tvs.fig_over_session(results);
tvs.fig_at_edge(results);

# %% [markdown]
# ## Events the TTLs do not explain

# %%
tvs.unexplained(results)
