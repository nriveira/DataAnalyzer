"""Event-locked signals: LFP and CSD around stimuli, ripple-band power around online detections."""
from __future__ import annotations

import numpy as np

from .signal import bandpass

CGRID = np.arange(0.0, 800.0, 25.0)


def local_csd(L: np.ndarray, z: np.ndarray, side: np.ndarray, win_um: float = 125.0, grid: np.ndarray = CGRID) -> np.ndarray:
    """−∂²φ/∂z² (µV/mm², sinks negative) on ``grid``: at each height a quadratic in depth plus a term for the
    two sides of the zigzag, fitted to the contacts within ±win_um. NaN unless contacts reach 0.6 × win_um
    both ways. ``L``: contacts × time (good contacts only)."""
    out = np.full((grid.size,) + L.shape[1:], np.nan)
    for i, h in enumerate(grid):
        m = np.abs(z - h) <= win_um
        if m.sum() < 6 or z[m].min() > h - 0.6 * win_um or z[m].max() < h + 0.6 * win_um:
            continue
        u = (z[m] - h) / 1000
        A = np.c_[np.ones(m.sum()), u, u ** 2, side[m] - 0.5]
        out[i] = -2 * (np.linalg.pinv(A) @ L[m])[2]
    return out


def cut(X: np.ndarray, t: np.ndarray, fs: float, times: np.ndarray, pre_ms: float, post_ms: float,
        baseline_ms: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(trials × rows × samples, time axis in ms) around ``times``; trials too close to an end are dropped.
    ``baseline_ms`` subtracts each trial's mean over that window (relative to the event)."""
    a, b = int(round(pre_ms / 1000 * fs)), int(round(post_ms / 1000 * fs))
    idx = np.searchsorted(t, np.asarray(times))
    idx = idx[(idx - a >= 0) & (idx + b < X.shape[-1])]
    tm = np.arange(-a, b + 1) / fs * 1000
    C = np.stack([X[..., i - a:i + b + 1] for i in idx]) if idx.size else np.zeros((0,) + X.shape[:-1] + (tm.size,))
    if baseline_ms is not None and idx.size:
        m = (tm >= baseline_ms[0]) & (tm < baseline_ms[1])
        C = C - C[..., m].mean(-1, keepdims=True)
    return C, tm


def lfp(X: np.ndarray, fs: float, band=(1.0, 300.0)) -> np.ndarray:
    return bandpass(X.astype(float), fs, *band, axis=-1)
