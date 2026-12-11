# %% [markdown]
# # {{title}}
#
# {{notes}}
#
# The signal is cut out around every pulse of one TTL line and averaged, one step per cell, with the code in
# `ephys_analyses/event_aligned.py` and every setting in `{{config}}`. To change a setting, edit the config (or `p` below)
# and re-run. `python -m ephys_analyses run {{config}}` runs the same steps and saves the figures.
#
# **Edges.** A TTL pulse is a rising edge (line goes high) followed by a falling edge. What the edge *means* depends on the
# experiment (a detector firing, a stimulus trigger, a camera frame), so both are offered. A stimulus delivered at the end
# of a trigger pulse is studied by aligning on the falling edge.

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config, common
from ephys_analyses import event_aligned as ea

cfg = config.load(ROOT / "{{config}}")
p = ea.params(cfg)
p

# %% [markdown]
# ## 1. The recording
#
# Every `structure.oebin` under the configured folder is one recording. A session is usually written by several Record
# Nodes (one per Splitter branch); `recording_index` picks one, `stream` the stream (empty = the highest-rate one).
# Acquisition can drop samples: a window cut across the jump would be squeezed in time, so such trials are left out.

# %%
recordings, rec, ts = ea.open_recording(p)
common.print_recordings(recordings)
ea.describe_recording(rec, ts)

# %% [markdown]
# ## 2. The TTL lines in this recording
#
# Every TTL line as its rising and falling edge times, already on this stream's clock: lines of other processors and
# streams, and lines only a sibling Record Node recorded (`node` says which). `line_labels` gives them display names.

# %%
lines = ea.ttl_lines(ts)
ea.print_lines(lines, p)

# %% [markdown]
# ## 3. From a TTL line to aligned events
#
# Each rising edge is paired with the next falling edge. `merge_ms` > 0 joins pulses whose gap is at most that (a
# stimulator that fires on both edges of its trigger records one stimulus as two pulses a fraction of a millisecond apart);
# `edge` chooses what each event is aligned on; `t_range` keeps only events inside it; `min_width_ms` drops glitches.

# %%
ev = ea.events(ts, lines, p)
ea.fig_events(ts, ev, p);

# %% [markdown]
# ## 4. Cut the signal out around each event
#
# The sample nearest each edge, `pre_ms` before to `post_ms` after, read with `ts.block` (only those samples are read from
# disk). With a `band` every snippet is read with `pad_ms` extra and filtered forwards and backwards. `norm` is applied to
# every trial before averaging: `none`, `baseline` (minus the mean over the `base_ms` before the event) or `baseline_z`.
# The dotted lines mark the median interval to the neighbouring event: in a regular train the response to the previous
# and next one shows up there.

# %%
one = ea.one_channel(ts, ev, p)
ea.fig_one_channel(ev, one, p);

# %% [markdown]
# ### Every electrode: the average by depth
#
# Lanes in recorded order, which for these probes is depth order, on one shared vertical scale.

# %%
allc = ea.average_all(ts, one)
ea.fig_depth(one, allc, p);

# %% [markdown]
# ## 5. Latency from a reference TTL line
#
# Matching is **causal and one-to-one**: each event is paired with the latest reference edge at or before it, no more
# than `max_lat_ms` earlier, and a reference edge is used once. `ref_line = -1` skips this step and the next.

# %%
lat = ea.latency(lines, ev, p)
if lat is not None:
    ea.fig_latency(ev, lat, p)

# %% [markdown]
# ## 6. Raw traces aligned on the reference line
#
# Left: cut around the **reference** edge, so whatever the event caused is smeared by the latency jitter. Right: the same
# trials around the **event** edge. If the response collapses onto one shape here, it follows the event.

# %%
if lat is not None:
    ea.fig_raw_aligned(ts, ev, one, lat, p)

# %% [markdown]
# ## 7. The full chain: digital input → OpenEphys detection time → trigger
#
# Only when the config has a `[chain]` section: the audio test signal also went to a digital input, which splits the loop
# into stages, each matched causally and one-to-one. Then what the detector's input channel showed around each
# digital-input pulse, with the detection time marked (`[detector_input]`; when the detector read the LFP stream, its
# trace is taken from that stream and its timing is approximate).

# %%
ch = ea.chain(lines, ev, cfg, p)
if ch is not None:
    ea.fig_chain(ch, p)
    ea.fig_detector_input(rec, ts, ch, cfg, p)

# %% [markdown]
# ## Check against the app
#
# The viewer's triggered average (`dataanalyzer.triggered`) on the same line, edge, window, band and normalisation. Small
# differences come from the filter and from the app taking the next sample at or after the edge rather than the nearest.

# %%
if p.check_app:
    ea.check_app(ts, ev, one, p)
