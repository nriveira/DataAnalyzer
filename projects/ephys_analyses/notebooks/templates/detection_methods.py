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
from ephys_analyses import detection_methods as dm

cfg = config.load(ROOT / "{{config}}")
p = dm.params(cfg)
ts = dm.open_recording(p)

# %% [markdown]
# ## Reading the signal
#
# The recording is a memory-mapped int16 file, so nothing is read until asked for. Everything below works on the electrodes
# decimated to ~1250 Hz, which is all these methods need.

# %%
t_all, X, fs_d = dm.load_all(ts, p)
print(f"{len(X)} electrodes, {len(t_all):,} samples at {fs_d:g} Hz")

# %% [markdown]
# ## 1 · Ripples, normalised squared signal
#
# > the broadband LFP (1250 Hz) was filtered in the 120–200 Hz band (Butterworth; order = 3) and transformed to a normalised
# > square signal (NSS). Ripple peaks were identified by the signal exceeding 5 standard deviations above the mean NSS. The start
# > and end timestamps were defined by a threshold of 2 standard deviations. Ripple duration limits were between 15 and 100 ms.
#
# The one detail the text leaves out is the smoothing of the squared signal; `FindRipples` uses an 11-sample boxcar at 1250 Hz
# (8.8 ms). Without it the 2 SD crossings that set the edges jitter.

# %%
rip = dm.ripples(ts, t_all, X, fs_d, p)
dm.fig_ripples(t_all, X, fs_d, rip);

# %% [markdown]
# ## 2 · Dentate spikes
#
# > peaks of the filtered LFP (1–200 Hz, Butterworth; order = 4) ... a threshold of 6 times the median absolute amplitude of the
# > filtered LFP, and only events that were at least 50 ms apart.
#
# Dentate spikes are **positive**; the depth profile is what says whether the events come from the dentate rather than being a
# sharp wave or an artefact.

# %%
ds = dm.dentate(ts, t_all, X, fs_d, p)
dm.fig_dentate(t_all, X, fs_d, ds);

# %% [markdown]
# ## 3 · High theta, multitaper spectrogram, 90th percentile
#
# A percentile threshold labels a fixed *share* of the session, about a tenth of it, whatever the animal was doing: it answers
# "when was theta strongest here", not "was there theta at all".

# %%
th = dm.theta(ts, t_all, X, fs_d, p)
dm.fig_theta(th);

# %% [markdown]
# ## 4 · Against what the viewer saved
#
# If the two implementations agree, nearly every event of one is within a few milliseconds of an event of the other. When they
# disagree: a different `auto` channel (pass the same name to both), the Events tab's time ranges, rejected events, or events
# within a second of either end.

# %%
dm.against_app(ts, rip, ds, th, p);
