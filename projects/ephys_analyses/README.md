# ephys-analyses

The analyses run on the RippleDetection recordings (Open Ephys, Intan RHD / GLANCE headstage on a NeuroNexus A1x32-Poly2),
gathered from the DataAnalyzer notebooks and scripts into one folder that can be moved to a project of its own:

- one **script** per analysis (`ephys_analyses/<analysis>.py`), with a `run(cfg, out)` that does everything;
- one **config** per run (`configs/<analysis>/<run>.toml`): the parameters and the recordings it points at;
- one **demonstration notebook** per run (`notebooks/<analysis>/<run>.ipynb`), which calls the script's functions step by step.

Every run that had its own notebook in DataAnalyzer has its own config and notebook here (48 in all).

## Setup

```bash
pip install -e .                 # numpy, scipy, matplotlib; add [notebook] for jupyter / nbconvert
```

Two paths, in `paths.toml` (or `paths.local.toml`, git-ignored, which overrides it):

- `data_root`: the folder every config names its recordings relative to (now `/Volumes/Extreme/RippleDetection`);
  `$EPHYS_DATA_ROOT` overrides it;
- `dataanalyzer`: the DataAnalyzer repository, which provides the Open Ephys loader, the detectors, CSD, the latency
  measurement and the probe geometry (`$DATAANALYZER` overrides it). It is imported, not copied, so an analysis here runs the
  same code the viewer does.

Results go to `output/<analysis>/<run>/` (git-ignored; `$EPHYS_OUTPUT` moves them).

## Running

```bash
python -m ephys_analyses list                                           # every analysis and its runs
python -m ephys_analyses run configs/event_aligned/SalineLatencyTest1026_2026-10-26_14-01-41.toml
python -m ephys_analyses run latency_comparison                         # every run of one analysis
python -m ephys_analyses run all                                        # everything (needs the data drive)
python notebooks/build.py                                               # (re)write the notebooks from configs + templates
python notebooks/build.py --execute                                     # and run them, outputs saved in place (needs nbconvert)
python tests/test_ephys_analyses.py                                     # synthetic-data tests, no data drive needed
```

A new run is a new config: copy one, change the recording and the parameters, and run `notebooks/build.py` for its notebook.

## Analyses

| analysis | runs | was | what it does |
|---|---:|---|---|
| `event_aligned` | 20 | `event_aligned*.ipynb` | Signal cut around every pulse of one TTL line (rising or falling edge, merged pulses), one channel and every electrode by depth; causal latency from a reference line; the digital input → detection → trigger chain and what the detector's input showed; checked against the app's triggered average. |
| `latency_comparison` | 5 | `latency_comparison*.ipynb` | Saline closed-loop latency per stage across sessions (1014 broadband vs LFP, 1014 buffer size, 1015 audio device, 1026 system × driver, 1027 macOS vs Windows): per-session figures, the 10 ms trigger grid, Mann–Whitney / Levene, pooled groups. |
| `latency_session` | 1 | `latency_session.ipynb` | One latency recording with `dataanalyzer.latency`: TTL3 → TTL1 → TTL2 and the stimulus found in the signal. |
| `latency_compare` | 1 | `latency_compare.ipynb` | The same on every session of a set of folders, settings read from settings.xml, pooled within each acquisition system. |
| `latency_head_to_head` | 1 | `latency_head_to_head_1031.ipynb` | SalineLatencyTest1031: six conditions, five comparisons with bootstrap intervals, stability, missed inputs and strays. |
| `latency_paper_figures` | 1 | `latency_paper_figures_1031.ipynb` | The paper's full-latency histograms and CDFs as PDF / SVG / PNG at printed size. |
| `ttl_vs_signal` | 1 | `ttl_vs_signal.ipynb` | Whether the digital-input TTL marks where the test pulse appears in the recorded signal. |
| `detection_methods` | 1 | `detection_methods.ipynb` | NSS ripples, dentate spikes and multitaper high theta written from scratch and compared with the viewer's saved results. |
| `stim_response` | 2 | `projects/stim_response` | U1 20261102StimTesting: raw / notched / low-passed trials around each stimulus (found from its artefact, no TTL recorded), chance level from random times, mean by depth, column CSDs; −50…+500 ms and −50…+250 ms. |
| `swr_events` | 5 | `swr_events*.ipynb` | Online Ripple Detector detections (U1 10-31): overlays, depth profiles, offline NSS on the same channel, spectrograms, every detection. |
| `raw_events` | 1 | `raw_events.ipynb` | Raw traces on every electrode site for theta, ripples, online detections, large positive events, spiking bursts. |
| `swr_methods` | 1 | `swr_methods_20261102.ipynb` | Five ways to detect SWRs on U1 11-02 12:26 and how far they agree. |
| `theta_swr` | 1 | `theta_swr_20261102.ipynb` | Theta by depth and 150–250 Hz ripples on every contact, U1 11-02 12:26. |
| `where_am_i` | 5 | `where_am_i*.ipynb` | Depth in the hippocampus from theta, SWR and spiking profiles, probe moves between recordings (10-28/29, 10-31, 10-31 13:30, all of 10-31, 11-02). |
| `where_in_hippocampus` | 1 | `where_in_hippocampus.ipynb` | One stitched profile through the tissue from all 10-31 recordings. |
| `theta_csd` | 1 | `theta_csd.ipynb` | Kept for the record: its CSD results were retracted (the kernel estimate is close to the centred LFP; see the notes in the config). |

`swr_analysis/` is the closed-loop SWR stimulation package (U1 20261104STIMTEST, and the 11-06 current series in
`swr_analysis/analyses/`), moved here as it was: its own loader, `python -m swr_analysis run|browse configs/<name>.toml`,
its own tests. Its configs give the data root as an absolute path.

## How the scripts were made

- **Written as functions** (`event_aligned`, the latency family, `ttl_vs_signal`, `detection_methods`, `stim_response`): the
  notebook's code, split into functions that each do one step and return their results and figures; the parameters each
  copy of the notebook used are in its config. The notebook templates (`notebooks/templates/`) keep the explanations.
- **Converted cell by cell** (`swr_events`, `raw_events`, `swr_methods`, `theta_swr`, `where_am_i`, `where_in_hippocampus`,
  `theta_csd`): these were long exploratory notebooks, so each code cell became a step function with the cell's code
  unchanged and the markdown before it as its docstring. A state object (`st` in the notebooks) carries the variables from
  step to step, and every UPPER_CASE setting comes from the config's `[params]` (`data:<path>` is a path under the data
  root; `py:<literal>` a Python literal such as a tuple or `None`). Every copy of a notebook had the same code apart from
  these settings, which was checked during the conversion.

## Verified so far

- `python tests/test_ephys_analyses.py`: every hand-written analysis end to end on synthetic Open Ephys sessions (known
  latencies, stimulus artefacts, ripples, theta), the event-aligned average against the app's own (r = 1.0000), and every
  hand-written notebook template run top to bottom.
- The converted modules import and every name their steps use is defined; they have **not** yet been run on the recordings.
  Run them with the data drive mounted and compare the figures with the original notebooks' saved outputs.
