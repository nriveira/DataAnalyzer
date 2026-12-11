"""Per-event features of sharp-wave ripples, for comparing sessions: ripple frequency, amplitude and duration,
sharp-wave amplitude, measured before the stimulus could act and after it.

Online detections are measured relative to the detection time; the stimulus follows ~4.4 ms later and its
artefact is filled until ~10 ms, so "pre" windows end at +3 ms and "post" windows start at +10 ms.
"""
from __future__ import annotations

import numpy as np

from .compare import match_online
from .session import Session
from .signal import bandpass, ripple_band

PRE_MS = (-25.0, 3.0)
POST_MS = (10.0, 40.0)
AMP_POST_MS = (10.0, 60.0)
SW_MS = (-10.0, 30.0)


def zc_frequency(y: np.ndarray, fs: float) -> float:
    """Frequency from zero crossings, interpolated between samples: half-cycles counted between the first
    and last crossing. NaN with fewer than three crossings."""
    s = np.signbit(y)
    idx = np.flatnonzero(s[1:] != s[:-1])
    if idx.size < 3:
        return np.nan
    tc = idx + y[idx] / (y[idx] - y[idx + 1])            # crossing positions in samples
    return (idx.size - 1) / 2 / ((tc[-1] - tc[0]) / fs)


def _cache(s: Session) -> dict:
    """Ripple band of the layer contacts and the sharp-wave signal, whole session, computed once."""
    if getattr(s, "_feat_cache", None) is None:
        c = s.cfg["detection"]
        layer, rad = s.rows(c["layer"]), s.rows(c["radiatum"])
        X = s.X.astype(float)
        s._feat_cache = dict(layer=layer, Rb={j: ripple_band(X[j], s.fs, 150, 250) for j in layer},
                             sw=bandpass(X[rad].mean(0) - X[layer].mean(0), s.fs, 1.0, 40.0))
    return s._feat_cache


def nss_confirmed(s: Session) -> np.ndarray:
    """Per online detection: does the NSS 150–250 Hz detector (B) have an event there (start − 20 ms … end + 20 ms)?"""
    if getattr(s, "_nss_ok", None) is None or s._nss_ok.size != s.online.detections.size:
        c = s.cfg["detection"]
        di, _ = match_online(s.online.detections, s.offline["B"], c.get("match_before_ms", 20.0), c.get("match_after_ms", 20.0))
        s._nss_ok = di >= 0
    return s._nss_ok


def det_mask(s: Session, which: str = "auto", nss_only: bool = False) -> np.ndarray:
    """Online detections to use: "stimulated", "unstimulated", "all", or "auto" (stimulated ones in a stimulated
    session, all of them in a control); ``nss_only`` keeps only those NSS 150–250 Hz confirms."""
    o = s.online
    m = {"stimulated": o.stimulated, "unstimulated": ~o.stimulated, "all": np.ones(o.detections.size, bool),
         "auto": o.stimulated if o.stim_on.size else np.ones(o.detections.size, bool)}[which].copy()
    return m & nss_confirmed(s) if nss_only else m


def nss_note(s: Session, which: str = "auto") -> str:
    """'k of n NSS-confirmed' for the detections ``which`` selects."""
    m = det_mask(s, which)
    return f"{int((m & nss_confirmed(s)).sum())} of {int(m.sum())} NSS-confirmed"


def _win(s: Session, i: int, ms: tuple[float, float]) -> slice:
    return slice(max(i + int(round(ms[0] / 1000 * s.fs)), 0), min(i + int(round(ms[1] / 1000 * s.fs)) + 1, s.t.size))


def detection_features(s: Session, which: str = "auto", nss_only: bool = False) -> dict[str, np.ndarray]:
    """Features of the online detections. ``which``: "stimulated", "unstimulated", "all", or "auto"
    (stimulated ones in a stimulated session, all in a control session). Amplitudes are of the 150–250 Hz
    envelope on the layer contact where it is largest at the detection, in µV and × that contact's rest
    median; the sharp wave is the most negative radiatum − layer 1–40 Hz value (µV) from −10 to +30 ms
    (``sw_pre_uV``: −10 to +3 ms, before any stimulus could act);
    the duration comes from the NSS 150–250 Hz event the detection falls in (B), if any."""
    k = _cache(s)
    o = s.online
    sel = det_mask(s, which, nss_only)
    det = o.detections[sel]
    c = s.cfg["detection"]
    di, _ = match_online(det, s.offline["B"], c.get("match_before_ms", 20.0), c.get("match_after_ms", 20.0))
    out = {n: [] for n in ("amp_pre_uV", "amp_pre_x", "amp_post_x", "freq_pre_hz", "freq_post_hz", "sw_uV", "sw_pre_uV",
                           "duration_ms", "tail_ms", "rest")}
    for d, j_ev in zip(det, di):
        i = int(s.at(d))
        pre, post, apost = _win(s, i, PRE_MS), _win(s, i, POST_MS), _win(s, i, AMP_POST_MS)
        j = max(k["layer"], key=lambda r: s.E[r, pre].max())
        out["amp_pre_uV"].append(float(s.E[j, pre].max()))
        out["amp_pre_x"].append(float(s.E[j, pre].max() / s.cen[j]))
        out["amp_post_x"].append(float(s.E[j, apost].mean() / s.cen[j]))
        out["freq_pre_hz"].append(zc_frequency(k["Rb"][j][pre], s.fs))
        out["freq_post_hz"].append(zc_frequency(k["Rb"][j][post], s.fs))
        out["sw_uV"].append(float(k["sw"][_win(s, i, SW_MS)].min()))
        out["sw_pre_uV"].append(float(k["sw"][_win(s, i, (SW_MS[0], PRE_MS[1]))].min()))
        e = s.offline["B"][j_ev] if j_ev >= 0 else None
        out["duration_ms"].append(e["duration_ms"] if e else np.nan)
        out["tail_ms"].append((e["end"] - d) * 1000 if e else np.nan)
        out["rest"].append(bool(s.rest[i]))
    return {n: np.array(v) for n, v in out.items()}


def event_features(s: Session, methods: str = "ABCD", min_methods: int = 3) -> dict[str, np.ndarray]:
    """Features of every SWR found by at least ``min_methods`` of the offline ripple methods, whatever the
    online loop did: aligned on the pooled peak; frequency over the NSS (B) event, else ±15 ms."""
    from .compare import pool
    k = _cache(s)
    out = {n: [] for n in ("amp_x", "freq_hz", "sw_uV", "duration_ms", "rest", "online", "stim_within_20ms")}
    for cl in pool(s.offline, s.online.detections):
        if len(cl["methods"] & set(methods)) < min_methods:
            continue
        i = int(s.at(cl["t"]))
        w = _win(s, i, (-15.0, 15.0))
        j = max(k["layer"], key=lambda r: s.E[r, w].max())
        bs = [e for e in s.offline["B"] if e["start"] - 0.005 <= cl["t"] <= e["end"] + 0.005]
        fw = slice(int(s.at(bs[0]["start"])), int(s.at(bs[0]["end"])) + 1) if bs else w
        out["amp_x"].append(float(s.E[j, w].max() / s.cen[j]))
        out["freq_hz"].append(zc_frequency(k["Rb"][j][fw], s.fs))
        out["sw_uV"].append(float(k["sw"][_win(s, i, SW_MS)].min()))
        out["duration_ms"].append(bs[0]["duration_ms"] if bs else np.nan)
        out["rest"].append(bool(s.rest[i]))
        out["online"].append("online" in cl["methods"])
        out["stim_within_20ms"].append(bool(s.online.stim_on.size and np.min(np.abs(s.online.stim_on - cl["t"])) < 0.02))
    return {n: np.array(v) for n, v in out.items()}


def spectrum(s: Session, times: np.ndarray, ms: tuple[float, float], contact: int, fmax: float = 300.0):
    """Mean power spectrum (Hann window, zero-padded to 1 Hz bins) of one contact over ``ms`` around each time."""
    n = int(round((ms[1] - ms[0]) / 1000 * s.fs))
    nfft = int(s.fs)
    f = np.fft.rfftfreq(nfft, 1 / s.fs)
    P = []
    x = s.X[contact]
    for t0 in times:
        i = int(s.at(t0)) + int(round(ms[0] / 1000 * s.fs))
        if i < 0 or i + n > x.size:
            continue
        y = x[i:i + n].astype(float); y = (y - y.mean()) * np.hanning(n)
        P.append(np.abs(np.fft.rfft(y, nfft)) ** 2 / n / s.fs)
    keep = f <= fmax
    return f[keep], (np.mean(P, 0)[keep] if P else np.full(keep.sum(), np.nan))


def stim_timing(s: Session, search_ms: tuple[float, float] = (-50.0, 50.0), virtual_latency_ms: float | None = None,
                nss_only: bool = False) -> dict:
    """Where in the sharp-wave ripple each stimulus landed. Per stimulated detection: ripple peak (largest
    150–250 Hz envelope on the layer contact where it is largest, within ``search_ms`` of the detection),
    sharp-wave peak (most negative radiatum − layer 1–40 Hz value in the same window) and the NSS 150–250 Hz
    event's start and end, all in ms relative to the stimulus onset (negative = before the stimulus).
    In a control session (no stimuli) a virtual stimulus is placed ``virtual_latency_ms`` after every
    detection, to show where a stimulus would have landed. The envelope is filled from 1 ms before to 5 ms
    after an electrical stimulus, so a ripple peak cannot fall inside that gap. A maximum (minimum) at the
    edge of the search window is not a peak inside it: that trial's value is NaN."""
    k = _cache(s)
    o = s.online
    m = det_mask(s, "auto", nss_only)
    if o.stim_on.size:
        det = o.detections[m]
        stim = det + o.stim_latency_ms[m] / 1000
        virtual = False
    else:
        lat = 4.4 if virtual_latency_ms is None else virtual_latency_ms
        det = o.detections[m]
        stim = det + lat / 1000
        virtual = True
    c = s.cfg["detection"]
    di, _ = match_online(det, s.offline["B"], c.get("match_before_ms", 20.0), c.get("match_after_ms", 20.0))
    out = {n: [] for n in ("detection_s", "stim_s", "det_to_stim_ms", "ripple_peak_ms", "sw_peak_ms", "event_start_ms",
                           "event_end_ms", "ripple_contact", "rest")}
    for d, st, j_ev in zip(det, stim, di):
        i = int(s.at(d))
        w = _win(s, i, search_ms)
        j = max(k["layer"], key=lambda r: s.E[r, w].max())
        ip = w.start + int(np.argmax(s.E[j, w]))
        iw = w.start + int(np.argmin(k["sw"][w]))
        edge = lambda q: q <= w.start or q >= w.stop - 1      # an extreme at the window's edge is no peak inside it
        e = s.offline["B"][j_ev] if j_ev >= 0 else None
        out["detection_s"].append(float(d - s.t[0])); out["stim_s"].append(float(st - s.t[0]))
        out["det_to_stim_ms"].append((st - d) * 1000)
        out["ripple_peak_ms"].append(np.nan if edge(ip) else (s.t[ip] - st) * 1000)
        out["sw_peak_ms"].append(np.nan if edge(iw) else (s.t[iw] - st) * 1000)
        out["event_start_ms"].append((e["start"] - st) * 1000 if e else np.nan)
        out["event_end_ms"].append((e["end"] - st) * 1000 if e else np.nan)
        out["ripple_contact"].append(s.lay.names[j])
        out["rest"].append(bool(s.rest[i]))
    r = {n: np.array(v) for n, v in out.items()}
    r["virtual"] = virtual
    return r
