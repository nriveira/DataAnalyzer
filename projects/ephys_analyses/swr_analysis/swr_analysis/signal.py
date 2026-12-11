"""Filters, envelopes and the decimated whole-session signal every analysis starts from."""
from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import butter, hilbert, iirnotch, sosfiltfilt, filtfilt

from .openephys import Recording


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 3, axis: int = -1) -> np.ndarray:
    return sosfiltfilt(butter(order, (low, high), btype="band", fs=fs, output="sos"), x, axis=axis)


def lowpass(x: np.ndarray, fs: float, high: float, order: int = 8, axis: int = -1) -> np.ndarray:
    return sosfiltfilt(butter(order, high, btype="low", fs=fs, output="sos"), x, axis=axis)


def notch_harmonics(x: np.ndarray, fs: float, low: float, high: float, line_hz: float = 60.0, width_hz: float = 3.0,
                    axis: int = -1) -> np.ndarray:
    """Zero-phase notches (−3 dB width ``width_hz``) at every mains harmonic between ``low`` and ``high``
    (180 and 240 Hz for 150–250). A 60 Hz notch upstream leaves 180 Hz in the middle of the ripple band."""
    if not line_hz:
        return x
    for h in np.arange(line_hz, high + line_hz, line_hz):
        if low - width_hz <= h <= high + width_hz and h < fs / 2 - width_hz:
            b, a = iirnotch(h, h / width_hz, fs)
            x = filtfilt(b, a, x, axis=axis)
    return x


def ripple_band(x: np.ndarray, fs: float, low: float = 150.0, high: float = 250.0, line_hz: float = 60.0,
                axis: int = -1) -> np.ndarray:
    """Ripple band with the mains harmonics inside it notched out first."""
    return bandpass(notch_harmonics(np.asarray(x, float), fs, low, high, line_hz, axis=axis), fs, low, high, axis=axis)


def envelope(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = x.shape[axis]
    return np.abs(np.take(hilbert(x, N=next_fast_len(n), axis=axis), np.arange(n), axis=axis))


def smooth(y: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average over n samples (O(n), edges averaged over what is there)."""
    if n <= 1:
        return y
    c = np.cumsum(np.r_[0.0, y]); h = n // 2
    i = np.arange(y.size); lo = np.clip(i - h, 0, y.size); hi = np.clip(i + h + 1, 0, y.size)
    return (c[hi] - c[lo]) / (hi - lo)


def robust_z(y: np.ndarray, sel: np.ndarray | None = None) -> np.ndarray:
    s = y if sel is None else y[sel]
    m = np.median(s); d = 1.4826 * np.median(np.abs(s - m))
    return (y - m) / (d or 1.0)


def fill_gap(Y: np.ndarray, j0: int, j1: int, fit: int = 30, axis: int = 0) -> None:
    """Replace samples j0..j1 (inclusive, along ``axis``) in place by a cubic that meets the signal and its
    slope on both sides; each side's value and slope come from a straight-line fit over ``fit`` samples,
    so noise does not set them. A straight line instead would leave corners where the gap meets a steep
    wave, and corners put power into the ripple band."""
    Y_ = np.moveaxis(Y, axis, 0)
    n = Y_.shape[0]
    j0, j1 = max(j0, fit), min(j1, n - fit - 1)
    if j1 < j0:
        return
    u = np.arange(fit, dtype=float)
    def line(seg):                     # value at the segment's end nearest the gap, slope per sample
        A = np.c_[np.ones(fit), u]
        return np.linalg.lstsq(A, seg.reshape(fit, -1), rcond=None)[0]
    a = line(Y_[j0 - fit:j0]); b = line(Y_[j1 + 1:j1 + 1 + fit])
    y0, m0 = a[0] + a[1] * (fit - 1), a[1]          # left side, at sample j0 − 1
    y1, m1 = b[0], b[1]                               # right side, at sample j1 + 1
    L = j1 - j0 + 2
    s = (np.arange(1, L) / L)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    fill = h00 * y0 + h10 * L * m0 + h01 * y1 + h11 * L * m1
    Y_[j0:j1 + 1] = fill.reshape((L - 1,) + Y_.shape[1:])


def decimate_session(rec: Recording, names: list[str], target_hz: float = 1250.0, chunk_s: float = 20.0,
                     blank: np.ndarray | None = None, progress=None) -> tuple[np.ndarray, np.ndarray, float]:
    """(t, X, fs): every named channel low-passed (order-8 Butterworth at 0.4 × target, zero phase) and
    decimated by an integer factor, in time chunks with 1 s of overlap. ``blank`` is an (n, 2) array of
    time intervals (s) replaced by a straight line on the full-rate signal *before* the low-pass, so a
    stimulus artefact does not ring into the decimated data."""
    q = max(int(round(rec.fs / target_hz)), 1)
    fs = rec.fs / q
    sos = butter(8, 0.4 * fs, btype="low", fs=rec.fs, output="sos")
    step, pad = int(chunk_s * rec.fs) // q * q, int(rec.fs)
    out = []
    bl = None if blank is None or len(blank) == 0 else rec.index_of(np.asarray(blank))
    for a in range(0, rec.n, step):
        lo, hi = max(a - pad, 0), min(a + step + pad, rec.n)
        Y = rec.block(lo, hi, names)
        if bl is not None:
            for i0, i1 in bl[(bl[:, 1] > lo) & (bl[:, 0] < hi)]:
                fill_gap(Y, int(i0) - lo, int(i1) - lo, int(rec.fs / 1000), axis=0)
        Y = sosfiltfilt(sos, Y, axis=0)
        first = a - lo
        out.append(Y[first:first + min(step, rec.n - a):q])
        if progress:
            progress(min((a + step) / rec.n, 1.0))
    X = np.concatenate(out, 0).T.astype(np.float32)
    t = rec.t[::q][:X.shape[1]]
    return t, X, fs
