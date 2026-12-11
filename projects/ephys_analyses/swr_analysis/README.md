# swr-analysis

Offline analysis of closed-loop sharp-wave ripple (SWR) experiments recorded with Open Ephys: what the
online detector and the stimulator did, how the responses compare across sessions, every online detection
laid out for inspection by eye, and five offline SWR detectors to check the online one against.

Written for recordings from a NeuroNexus A1x32-Poly2 (H32 → Intan RHD2132) through the GLANCE / Open Ephys
GUI 1.0 binary format, with the Open Ephys Ripple Detector plug-in running online. It reads the files
directly (no Open Ephys Python tools needed) and needs only `numpy`, `scipy` and `matplotlib`.

## Quick start

```bash
pip install -e .                                          # or: uv pip install -e .
python -m swr_analysis run configs/u1_20261104_stimtest.toml      # figures, CSV tables, summary.json, index.html
python -m swr_analysis browse configs/u1_20261104_stimtest.toml   # one interactive event page per session
python tests/test_swr_analysis.py                         # synthetic-data tests (or: pytest)
jupyter notebook notebooks/swr_stim_sessions.ipynb        # the same analysis, step by step
```

Output goes to `output/<config name>/` (git-ignored). The decimated signal of each session is cached in
`output/cache/`, so a second run takes seconds per session instead of minutes.

## A new dataset

Copy `configs/u1_20261104_stimtest.toml` and change:

- `data.root` and the `[[sessions]]` list (folder, label, notes on what changed);
- `probe.exclude`: contacts to leave out in every session (the automatic channel check adds its own);
- `detection.online_contact`: the contact the online detector listened to (`ripple_input` in settings.xml,
  counted on the un-mapped branch, i.e. the headstage input number);
- `detection.layer` and `detection.radiatum`: contacts in *s. pyramidale* and in *s. radiatum* below it;
- `stimulation.line` / `source`: the TTL line the stimulator's command is read back on;
- `control = true` on a session recorded without the stimulator connected: its command pulses are kept but
  nothing is treated as a stimulus, and it becomes the reference in the comparisons.

## What it does

| module | |
|---|---|
| `openephys.py` | `structure.oebin` reader: one stream memory-mapped, time = sample numbers / fs, TTL lines of every Record Node of the session, settings.xml processor parameters |
| `probe.py` | A1x32-Poly2 geometry by headstage input (height above the tip, column) |
| `signal.py` | filters, mains-harmonic notches, envelopes, chunked decimation with stimulus artefacts filled before the anti-alias filter |
| `channels.py` | automatic channel check (noise, amplitude, correlation relative to depth neighbours) |
| `online.py` | online detections, stimuli (pulses closer than 50 ms are one stimulus), detection → stimulus latency |
| `detectors.py` | NSS (Buzsáki / FMAToolbox `FindRipples`), consensus trace (Kay et al. 2016), laminar (probe-wide median removed), sharp wave first; locality test |
| `session.py` | one session end to end: load, decimate, channel check, rest / theta states, online loop, all detectors |
| `compare.py` | online ↔ offline matching, pooling of every method's events |
| `responses.py` | event-locked cuts, CSD (local quadratic in depth with a column term) |
| `plots.py` | every figure |
| `browser.py` | self-contained HTML event browser: every contact raw and at 150–250 Hz, the CSD of the 150–250 Hz signal (±40 ms) and the laminar profiles (ripple power, 1–40 Hz deflection, ripple-band CSD RMS) of each detection, verdict buttons and CSV export |

### Choices worth knowing

- **Time axis.** `sample_numbers / fs`, not `timestamps.npy` (GLANCE restarts timestamps every buffer).
  Events of other streams and Record Nodes are placed the same way, so they share the clock.
- **Stimulus artefacts.** Every stimulus shorter than `blank_max_width_ms` is replaced, from `blank_ms[0]`
  before its onset to `blank_ms[1]` after its offset, by a cubic that matches the signal and its slope on both
  sides, on the full-rate signal before the anti-alias filter. A straight line would leave corners on a steep
  sharp wave, and corners put power into the ripple band.
- **Artefacts.** Samples where the median over contacts is more than 10 robust SDs from baseline, and for the
  contacts a detector reads, samples more than 20 robust SDs on that contact, are masked (± 0.5 s): left out of
  every detector's normalisation, and events peaking in them rejected (`artefact`). This departs from the published
  NSS, which normalises over the whole session; there a single 10 mV transient on the detection contact
  (15:21 at 345.7 s) left 1 event where 339 are found with the mask.
- **Mains.** 180 and 240 Hz are notched inside the 150–250 Hz band (a 60 Hz notch upstream leaves them).
  The NSS detector follows the published method and does not notch.
- **Locality.** An event is local when, at the instant of the highest ripple-band z within ±10 ms, that contact
  stands ≥ 5 z above the probe-wide median and the contacts more than 200 µm away are under z 2 *at the same
  instant*. (Taking each far contact's maximum over the window instead reaches z ≈ 2 on noise alone.)
- **Matching.** An online detection matches an offline event when it falls between the event's start − 20 ms
  and end + 20 ms.

## Verification

- The loader reproduces DataAnalyzer's reading of the 2026-11-04 sessions exactly (channel names, samples, time
  axis, every TTL edge).
- With artefact filling off, the NSS detector finds exactly DataAnalyzer's `swr_nss` events (103/103 and 94/94
  on 17:12); the laminar port finds 86 % of DataAnalyzer's `swr_laminar` events on the same layer contact.
- `tests/test_swr_analysis.py` builds a synthetic two-node recording (local ripples with a sharp wave below,
  probe-wide bursts, stimulus artefacts, TTL pulse pairs) and checks every stage.
