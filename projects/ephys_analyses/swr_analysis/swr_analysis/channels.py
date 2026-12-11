"""Channel quality: contacts whose noise, amplitude or correlation with their depth neighbours makes
them outliers. Flags are relative to the neighbours, so the laminar amplitude gradient is not flagged
but a single odd contact is (ported from DataAnalyzer's ``channels.channel_quality``, single shank)."""
from __future__ import annotations

import math

import numpy as np

from .openephys import Recording
from .probe import Layout
from .signal import bandpass


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad or (x.std() or 1.0))


def channel_quality(rec: Recording, lay: Layout, sample_s: float = 30.0, n_samples: int = 3, noise_z: float = 2.5,
                    corr_min: float = 0.35, min_ratio: float = 1.5, corr_drop: float = 0.12) -> dict[str, list[str]]:
    """{contact: [reasons]} for the flagged contacts, from a few stretches spread over the recording.
    hf noise = MAD of the >300 Hz signal; lfp = SD of 1–300 Hz; correlation = the better of the two
    depth neighbours at 1–300 Hz."""
    fs, names = rec.fs, lay.names
    seg = int(min(sample_s * fs, rec.n))
    starts = np.linspace(0, max(0, rec.n - seg), n_samples).astype(int)
    k = len(names)
    hf, lf, corr = np.zeros(k), np.zeros(k), np.zeros(k)
    for s0 in starts:
        blk = rec.block(int(s0), int(s0) + seg, names).T
        low = bandpass(blk, fs, 1.0, 300.0)
        high = blk - low
        hf += np.median(np.abs(high - np.median(high, axis=1, keepdims=True)), axis=1) * 1.4826
        lf += low.std(axis=1)
        c = np.corrcoef(low)
        for j in range(k):
            corr[j] += max(c[j, i] for i in (j - 1, j + 1) if 0 <= i < k)
    hf, lf, corr = hf / len(starts), lf / len(starts), corr / len(starts)

    def local_dev(v):
        lv = np.log(v + 1e-9)
        dev = np.array([lv[j] - np.mean(lv[[i for i in (j - 2, j - 1, j + 1, j + 2) if 0 <= i < k]]) for j in range(k)])
        return dev, _robust_z(dev)

    floor = math.log(min_ratio)
    d_hf, z_hf = local_dev(hf)
    d_lf, z_lf = local_dev(lf)
    good_corr = np.median(corr)
    flags: dict[str, list[str]] = {}
    for j, nm in enumerate(names):
        r = []
        if abs(z_hf[j]) > noise_z and abs(d_hf[j]) > floor:
            r.append("hf noise vs neighbours" if d_hf[j] > 0 else "hf too quiet vs neighbours")
        if abs(z_lf[j]) > noise_z and abs(d_lf[j]) > floor:
            r.append("lfp amplitude vs neighbours" if d_lf[j] > 0 else "lfp flat vs neighbours")
        if good_corr > 0.6 and (corr[j] < corr_min or corr[j] < good_corr - corr_drop):
            r.append("uncorrelated with neighbours")
        if r:
            flags[nm] = r
    return flags
