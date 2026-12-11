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
from ephys_analyses import stim_response as sr

cfg = config.load(ROOT / "{{config}}")
p = sr.params(cfg)
sessions = sr.session_dirs(p)
[s.name for s in sessions]

# %% [markdown]
# ## One session, step by step
#
# The first session, Record Node 102 (Channel Map + common average reference, depth order), unfiltered. The stimuli come from the
# artefact itself: on at least half of the electrodes the slope exceeds 6 robust SDs at the same sample. They fall on an exact
# 5.042 s grid with skipped slots, and the skipped slots look like background, not missed detections.

# %%
v = sr.load_variant(sessions[0], 102, p.filters[0], p)
X, t_ms, names, y = v["X"], v["t_ms"], v["names"], v["y"]

# %% [markdown]
# ### Chance level
#
# The same number of trials cut at random times (away from any stimulus), `n_random` times: the 95 % range of those means is
# drawn behind each channel's mean, and a channel is "above chance" when its mean after the artefact has a larger RMS than
# 95 % of them.

# %%
N, pct = sr.chance(v, p, None)
sr.fig_channels(X, t_ms, names, y, v["title"], None, N, pct);

# %% [markdown]
# ### Mean by depth, single trials
#
# Top of the probe first (A1x32-Poly2, heights above the tip).

# %%
sr.fig_depth(X, t_ms, names, y, v["title"], None);
sr.fig_trials(X, t_ms, names, y, v["title"], None);

# %% [markdown]
# ### CSD per probe column
#
# The Poly2's contacts zigzag between two columns 43 µm apart, so each column is used on its own as a linear track of 16 sites
# 50 µm apart. CSD is unchanged by anything common to all contacts, so it is the same on the referenced and the raw node.

# %%
for col in sr.probe_columns(sessions[0], v["ts"], names):
    sr.fig_csd(X, t_ms, names, y, col, v["title"], None, p.bad, p.csd_smooth)

# %% [markdown]
# ## Every session, node and filter
#
# What `python -m ephys_analyses run {{config}}` does: every variant's figures, a page per session (with the check that node 102
# is node 112 minus the channel average, channel for channel) and a page for all sessions, in the output folder.

# %%
OUT = config.output_dir(cfg)
summary = sr.run(cfg, OUT)
print(OUT / "index.html")
