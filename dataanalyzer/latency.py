"""Closed-loop latency from three TTL lines, and the stimulus response that closes the loop.

A latency test records three edges per trial on one clock:

- **TTL3, the input**: the event the latency is measured from (the test pulse fed to the headstage,
  also wired to a digital input);
- **TTL1, the detection**: the Ripple Detector's output, i.e. when Open Ephys detected it;
- **TTL2, the stimulation**: when the stimulator was triggered.

``measure`` chains them per trial: the first detection after each input (within ``max_ms``), then
the first stimulation after that detection. ``detection`` = TTL3 → TTL1, ``stimulation`` = TTL1 →
TTL2 and ``full`` = TTL3 → TTL2 (= detection + stimulation, trial by trial). Chaining rather than
matching every pair independently keeps a stray TTL2 pulse from being counted against an input it
did not follow.

When the stimulus itself reached the electrodes, ``stim_response`` finds it in the recording, so the
loop can be timed to the tissue rather than to the trigger line: per trial the median across
electrodes of |first difference| (a stimulus artefact is an edge on every contact at once), in robust
SDs of its own pre-input baseline, searched from the end of the input's own artefact (``guard_ms``,
taken from the trial average when not given) to ``max_ms``. ``onset`` is the first sample over
``threshold_sd``; ``peak`` the largest deflection (median across electrodes of |x - x before onset|)
within ``peak_ms`` of it. When the stimulation falls inside the input's artefact (the trigger fired
before the input pulse had decayed) nothing separates the two and those trials come back NaN, which
``stim_response`` reports as ``hidden``.

The output differs between setups, hence ``lines``: a network trigger is read back on TTL2, an
Arduino on TTL8 (``lines=(3, 1, 8)``). With ``stim_out`` set the Ripple Detector also writes its
stimulation pulse to TTL1, on the same sample as the detection, so the line holds two rising edges
per trial and each detection counts once.

The stimulator may record one stimulus as two short pulses a fraction of a millisecond apart
(``merge_ms`` joins them) and the trigger line carries the occasional glitch narrower than
``min_ms``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .io import TimeSeries

DETECTOR = "Ripple Detector"
STAGES = [("detection", "TTL3 → TTL1 (detection)"),
          ("stimulation", "TTL1 → TTL2 (stimulation)"),
          ("full", "TTL3 → TTL2 (full, TTL)")]
RESPONSE_STAGES = [("response", "TTL3 → stimulus peak (full, measured)"),
                   ("output", "TTL2 → stimulus peak")]


def find_line(ts: TimeSeries, line: int, detector: bool = False) -> dict:
    """The TTL line ``line`` of the open stream, from the Ripple Detector or from the acquisition board."""
    hit = [l for l in ts.ttl if l["line"] == line and (l["source"] == DETECTOR) == detector
           and (l.get("stream") or ts.stream) == ts.stream and not l.get("node")]
    if not hit:
        have = sorted({(l["source"], l["line"]) for l in ts.ttl})
        raise ValueError(f"no {'Ripple Detector' if detector else 'acquisition'} TTL{line} on {ts.stream}: {have}")
    return hit[0]


def rising(l: dict, merge_ms: float = 0.0, min_ms: float = 0.0) -> np.ndarray:
    """Rising edges of a TTL line; pulses narrower than ``min_ms`` dropped, pulses starting within
    ``merge_ms`` of the previous one's falling edge joined to it."""
    on, off = np.sort(np.asarray(l["on"], float)), np.sort(np.asarray(l["off"], float))
    k = np.searchsorted(off, on, "right")
    end = np.where(k < off.size, off[np.minimum(k, max(off.size - 1, 0))] if off.size else on, on)
    wide = (end - on) * 1000.0 >= min_ms
    on, end = on[wide], end[wide]
    if merge_ms <= 0 or on.size < 2:
        return on
    keep = np.r_[True, on[1:] - end[:-1] > merge_ms / 1000.0]
    return on[keep]


def first_after(ref: np.ndarray, ev: np.ndarray, max_ms: float) -> np.ndarray:
    """For each reference time, the first event at or after it within ``max_ms`` (NaN where none)."""
    out = np.full(ref.size, np.nan)
    if not ev.size:
        return out
    ok = np.isfinite(ref)
    k = np.searchsorted(ev, ref[ok], "left")
    t = np.where(k < ev.size, ev[np.minimum(k, ev.size - 1)], np.nan)
    t[(t - ref[ok]) * 1000.0 > max_ms] = np.nan
    out[ok] = t
    return out


def settings(ts: TimeSeries, path: str | Path) -> dict:
    """Operating system, audio device and buffer, and the Ripple Detector's parameters for this stream."""
    out = {"os": None, "audio": None, "buffer_ms": None, "detector": {}}
    xml = next(Path(path).glob("**/Record Node*/settings.xml"), None) if Path(path).is_dir() else None
    if xml:
        text = xml.read_text(errors="replace")
        m = re.search(r"<OS>([^<]*)</OS>", text)
        out["os"] = ("macOS" if "mac" in m.group(1).lower() else "Windows" if "win" in m.group(1).lower() else m.group(1)) if m else None
        m = re.search(r'<AUDIO sampleRate="([\d.]+)" bufferSize="(\d+)" deviceType="([^"]*)"', text)
        if m:
            fs, n = float(m.group(1)), int(m.group(2))
            out["audio"] = f"{m.group(3)} {n} @ {fs / 1000:g}k"
            out["buffer_ms"] = n / fs * 1000.0
    rd = ts.recording_meta.get("processors", {}).get(DETECTOR, {}).get(ts.stream, {})
    out["detector"] = {k: rd.get(k) for k in ("ripple_input", "detect_mode", "pulse_sds", "pulse_thresh") if k in rd}
    return out


def measure(ts: TimeSeries, max_ms: float = 50.0, merge_ms: float = 1.0, min_ms: float = 0.05,
            t_range: tuple[float, float] | None = None, lines: tuple[int, int, int] = (3, 1, 2)) -> dict:
    """Per-trial TTL times and latencies (ms). ``lines`` = (input, detection, stimulation) TTL numbers;
    the detection line is the Ripple Detector's, the other two the acquisition board's."""
    l_in, l_det, l_stim = lines
    t_in = rising(find_line(ts, l_in))
    det = np.unique(rising(find_line(ts, l_det, detector=True)))   # the detector's stim output may share the line
    stim = rising(find_line(ts, l_stim), merge_ms=merge_ms, min_ms=min_ms)
    if t_range is not None:
        t_in, det, stim = (x[(x >= t_range[0]) & (x <= t_range[1])] for x in (t_in, det, stim))
    t_det = first_after(t_in, det, max_ms)
    t_stim = first_after(t_det, stim, max_ms)
    return {"t_in": t_in, "t_det": t_det, "t_stim": t_stim,
            "detection": (t_det - t_in) * 1000.0, "stimulation": (t_stim - t_det) * 1000.0,
            "full": (t_stim - t_in) * 1000.0,
            "n": {"input": int(t_in.size), "detection": int(det.size), "stimulation": int(stim.size),
                  "matched": int(np.isfinite(t_stim).sum())},
            "unmatched_det": int(det.size - np.unique(t_det[np.isfinite(t_det)]).size),
            "unmatched_stim": int(stim.size - np.unique(t_stim[np.isfinite(t_stim)]).size)}


def windows(ts: TimeSeries, times: np.ndarray, pre_ms: float, post_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample index of each finite time and whether its window [-pre, post] lies inside the recording
    without dropped samples."""
    fs = float(ts.fs)
    r0, r1 = int(round(pre_ms / 1000 * fs)), int(round(post_ms / 1000 * fs))
    idx = np.searchsorted(ts.t, np.where(np.isfinite(times), times, ts.t[0]), "left")
    ok = np.isfinite(times) & (idx - r0 >= 0) & (idx + r1 + 1 <= ts.n)
    j = np.flatnonzero(ok)
    span = ts.t[idx[j] + r1] - ts.t[idx[j] - r0]
    ok[j[np.abs(span - (r0 + r1) / fs) >= 0.5 / fs]] = False
    return idx, ok


def cut(ts: TimeSeries, times: np.ndarray, channels: list[str], pre_ms: float = 5.0, post_ms: float = 25.0,
        base_ms: float | None = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows around ``times`` as (t_ms, X, ok): X is (trials, samples, channels) for the trials in ``ok``,
    each minus its mean over the ``base_ms`` before the edge (None = as recorded)."""
    fs = float(ts.fs)
    r0, r1 = int(round(pre_ms / 1000 * fs)), int(round(post_ms / 1000 * fs))
    idx, ok = windows(ts, times, pre_ms, post_ms)
    X = np.array([ts.block(int(i - r0), int(i + r1 + 1), channels) for i in idx[ok]]).reshape(-1, r0 + r1 + 1, len(channels))
    if base_ms:
        nb = max(1, int(round(base_ms / 1000 * fs)))
        X -= X[:, max(r0 - nb, 0):max(r0, 1)].mean(1, keepdims=True)
    return np.arange(-r0, r1 + 1) / fs * 1000.0, X, ok


def stim_response(ts: TimeSeries, t_in: np.ndarray, channels: list[str] | None = None, t_stim: np.ndarray | None = None,
                  max_ms: float = 40.0, pre_ms: float = 5.0, guard_ms: float | None = None, threshold_sd: float = 20.0,
                  peak_ms: float = 0.3, chunk: int = 50) -> dict:
    """Stimulus artefact onset and peak after each input edge (see the module docstring).

    Returns ``onset`` / ``peak`` (absolute times, NaN where none was found), ``amp`` (median peak
    deflection across electrodes), the score traces (``t_ms``, ``score``: trials × samples, robust SDs),
    ``threshold_sd``, ``guard_ms`` and, when ``t_stim`` is given, ``hidden``: trials whose TTL2 fell before
    the guard, where the stimulus cannot be told from the input's artefact."""
    channels = channels or ts.headstage_channels()
    fs = float(ts.fs)
    r0, r1 = int(round(pre_ms / 1000 * fs)), int(round(max_ms / 1000 * fs))
    idx, ok = windows(ts, t_in, pre_ms, max_ms)
    t_ms = np.arange(-r0, r1 + 1) / fs * 1000.0
    n = t_in.size
    score = np.full((n, t_ms.size), np.nan)
    good = np.flatnonzero(ok)
    for c in range(0, good.size, chunk):                     # median |diff| across electrodes, trial by trial
        rows = good[c:c + chunk]
        X = np.array([ts.block(int(idx[i] - r0), int(idx[i] + r1 + 1), channels) for i in rows])
        score[rows, 1:] = np.median(np.abs(np.diff(X, axis=1)), axis=2)
    score[:, 0] = score[:, 1]
    base = score[good][:, 1:max(r0 - int(0.2e-3 * fs), 2)]  # pre-input, clear of the edge
    centre = np.nanmedian(base)
    scale = 1.4826 * np.nanmedian(np.abs(base - centre)) or 1.0
    z = (score - centre) / scale
    if guard_ms is None:                                     # where the input's own artefact has decayed, on the trial median
        mz = np.nanmedian(z[good], axis=0)
        above = t_ms[(t_ms >= 0) & (mz > threshold_sd)]
        guard_ms = 0.5
        if above.size and above[0] < 2.0:                    # the run that starts at the edge, up to its first 1 ms gap
            gaps = np.flatnonzero(np.diff(above) > 1.0)
            guard_ms = float((above[gaps[0]] if gaps.size else above[-1]) + 0.5)
    onset, peak, amp = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    g0 = int(np.searchsorted(t_ms, guard_ms))
    npk, nb = max(1, int(round(peak_ms / 1000 * fs))), max(1, int(round(0.1e-3 * fs)))
    for i in good:
        hit = np.flatnonzero(z[i, g0:] > threshold_sd)
        if not hit.size:
            continue
        j = g0 + int(hit[0])
        s = int(idx[i] - r0 + j)
        X = ts.block(s - nb, s + npk, channels)
        dev = np.median(np.abs(X - X[:nb].mean(0)), axis=1)[nb:]
        k = int(np.argmax(dev))
        onset[i] = ts.t[s - 1]                               # the sample whose difference to the next crossed
        peak[i] = ts.t[s + k]
        amp[i] = dev[k]
    out = {"onset": onset, "peak": peak, "amp": amp, "t_ms": t_ms, "score": z, "ok": ok,
           "threshold_sd": threshold_sd, "guard_ms": guard_ms, "noise": {"centre": centre, "scale": scale}}
    if t_stim is not None:
        out["hidden"] = np.isfinite(t_stim) & ((t_stim - t_in) * 1000.0 < guard_ms)
    return out


def summary(v: np.ndarray) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std()), "median": float(np.median(v)),
            "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max())}


def fmt(v: np.ndarray) -> str:
    s = summary(v)
    if not s["n"]:
        return "n   0"
    return (f"n {s['n']:3d}  {s['mean']:6.2f} ± {s['sd']:5.2f}  med {s['median']:6.2f}  "
            f"5–95 % [{s['p5']:6.2f}, {s['p95']:6.2f}]  range [{s['min']:6.2f}, {s['max']:6.2f}]")
