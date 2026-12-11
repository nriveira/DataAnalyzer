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
from ephys_analyses import latency_head_to_head as h2h
from IPython.display import display, Markdown

cfg = config.load(ROOT / "{{config}}")
pairs = [tuple(x) for x in cfg["pairs"]]
R = h2h.load(cfg)
display(Markdown(h2h.table_conditions(R)))

# %% [markdown]
# ## Latency per condition

# %%
display(Markdown(h2h.table_latency(R)))

# %% [markdown]
# ## Median differences
#
# b − a with a bootstrap 95 % interval on the median. **P(b > a)** is the Mann–Whitney effect size: 1 means every b trial was
# slower than every a trial, 0.5 no difference. Levene compares the spread.

# %%
H2H, table = h2h.head_to_head(R, pairs)
display(Markdown(table))

# %% [markdown]
# ## The comparisons
#
# One row per comparison, one column per stage; bins never finer than one sample (33 µs); dashed lines are the medians.

# %%
h2h.fig_pairs(R, pairs, H2H);
h2h.fig_cdfs(R, pairs, H2H);

# %% [markdown]
# ## Is each recording stable?
#
# Full latency against time. A drift would mean a median difference belongs to the moment, not the setup.

# %%
h2h.fig_stability(R);

# %% [markdown]
# ## Missed inputs and stray detections
#
# The Ripple Detector ignores everything for `pulse_lockout` after a detection, so a stray detection can cost the next real input.

# %%
h2h.missed_and_stray(R, cfg.get("lockout_s", 1.0))

# %% [markdown]
# ## Raw traces aligned on the input TTL pulse
#
# The ticks at the top are the stimulation trigger pulses.

# %%
h2h.fig_raw(R);
