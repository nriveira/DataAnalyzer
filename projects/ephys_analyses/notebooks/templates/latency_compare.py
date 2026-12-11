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
from ephys_analyses import latency_compare as lcmp

cfg = config.load(ROOT / "{{config}}")
p = lcmp.params(cfg)
results = lcmp.measure(p)

# %% [markdown]
# ## Summary table

# %%
lcmp.summary_table(results)

# %% [markdown]
# ## Distributions, session by session
#
# Every trial as a dot with the box of the median and quartiles. Latency axes stop at the 99.5th percentile of the stage's
# trials, so a single missed trigger picked up tens of ms later does not squash the rest; the count beyond is written in.

# %%
lcmp.fig_distributions(results);

# %% [markdown]
# ## Histograms per stage, and cumulative distributions

# %%
lcmp.fig_histograms(results);
lcmp.fig_cdfs(results);

# %% [markdown]
# ## Measured against TTL, and the stimulation sessions' raw traces

# %%
lcmp.fig_against_ttl(results, p);
lcmp.fig_stim_sessions(results, p);

# %% [markdown]
# ## Pooled by setting
#
# For each key in `group_keys`, every stage's trials from all sessions of a group together, within each acquisition system
# (`within`). Mann–Whitney U between groups (medians) and Levene (spread).

# %%
lcmp.pooled(results, p);
