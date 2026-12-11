"""What the closed loop did: online detections (Ripple Detector TTL) and the stimuli that followed them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .openephys import Recording


@dataclass
class Online:
    detections: np.ndarray        # rising edges of the detector's TTL line (s)
    stim_on: np.ndarray           # first rising edge of each stimulus (pulses closer than train_gap_ms are one stimulus)
    stim_off: np.ndarray          # last falling edge of each stimulus
    pulses_per_stim: np.ndarray
    stim_latency_ms: np.ndarray   # per detection: time to the next stimulus (NaN if none within max_latency_ms)
    stimulated: np.ndarray        # per detection: was it followed by a stimulus
    detector_params: dict

    @property
    def stim_width_ms(self) -> np.ndarray:
        return (self.stim_off - self.stim_on) * 1000


def read_online(rec: Recording, det_source: str = "Ripple Detector", det_line: int = 1,
                stim_source: str = "GLANCE", stim_line: int = 2, train_gap_ms: float = 50.0,
                max_latency_ms: float = 50.0) -> Online:
    dl = rec.line(det_source, det_line)
    det = np.sort(dl.on) if dl is not None else np.array([])
    sl = rec.line(stim_source, stim_line)
    if sl is None or sl.on.size == 0:
        on = off = npul = np.array([])
    else:
        p_on, p_off = np.sort(sl.on), np.sort(sl.off)
        new = np.r_[True, np.diff(p_on) > train_gap_ms / 1000]
        first = np.flatnonzero(new); last = np.r_[first[1:] - 1, p_on.size - 1]
        on = p_on[first]
        off = np.array([p_off[np.searchsorted(p_off, p_on[b], "left")] if np.searchsorted(p_off, p_on[b], "left") < p_off.size
                        else p_on[b] for b in last])
        npul = last - first + 1
    lat = np.full(det.size, np.nan)
    if on.size:
        j = np.searchsorted(on, det)
        ok = j < on.size
        lat[ok] = (on[j[ok]] - det[ok]) * 1000
        lat[lat > max_latency_ms] = np.nan
    params = {k: v for k, v in rec.processors.get(det_source, {}).items()
              if k not in ("name", "insertionPoint", "pluginName", "type", "index", "libraryName", "libraryVersion",
                           "processorType", "nodeId", "enable_stream")}
    return Online(det, on, off, npul, lat, np.isfinite(lat), params)
