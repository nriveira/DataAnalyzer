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
from ephys_analyses import latency_comparison as lc

cfg = config.load(ROOT / "{{config}}")
p = lc.params(cfg)

# %% [markdown]
# ## Measuring each session
#
# Rising edges of each line, trigger pulses closer than `stim_merge_ms` merged into one, narrower than `stim_min_ms` dropped.
# Each stage is matched causally and one-to-one: the first event after each reference edge, within `max_lat_ms`. The trigger's
# grid is checked: the wait from each detection to the next tick of the *previous* trigger's 10 ms grid (which follows the grid's
# slow drift against the recording clock) should equal the detection → trigger latency.

# %%
results = lc.measure(cfg, p)

# %% [markdown]
# ## Each session
#
# **Raw traces aligned on each TTL line**: each session's `show` electrode, every trial overlaid. Whatever is locked to an edge
# collapses onto one shape in that column and is smeared in the others.

# %%
lc.fig_raw(results, p);

# %% [markdown]
# **Latency over the session, beside its distribution**: one latency axis per stage, shared by all sessions; red = median.

# %%
lc.fig_over_session(results);

# %% [markdown]
# **The detector's input around the digital input, and its delay.** For a session whose detector reads the LFP, the broadband
# electrode is drawn behind it in grey. The LFP timestamps lag what the detector processed, so read the delay from the
# detection times, not from the LFP trace.

# %%
lc.fig_input_delay(results, p);

# %% [markdown]
# ## Summary table

# %%
lc.summary_table(results, p)

# %% [markdown]
# ## Latency of each stage, session by session
#
# Same bins for every session within a stage; bottom row the cumulative distributions (the horizontal gap between two curves
# is the difference in latency at that fraction of trials).

# %%
lc.fig_stages(results);

# %% [markdown]
# ## Are the differences real?
#
# Mann–Whitney U (no assumption that latencies are normal; the wait for the trigger is roughly uniform) and Levene's test on the
# spread, which is what matters for the jitter of a closed loop.

# %%
lc.pairwise_tests(results)

# %% [markdown]
# ## What the detector saw, and the trigger's grid
#
# The detector's input around each digital-input edge (median, 10–90 %) with the detection times below. Then detection →
# trigger against the wait to the next 10 ms tick: points on the diagonal were sent on the next tick, 10 ms above it missed it.

# %%
lc.fig_detector_saw(results);
lc.fig_grid(results, p);

# %% [markdown]
# ## Groups
#
# Sessions that share a setting, pooled once for each key in `group_keys`. Pooling assumes the sessions of a group differ only
# in what the group ignores: a session that stands apart within its group says the grouping hides something.

# %%
for k in p.group_keys:
    lc.pooled(results, k)
