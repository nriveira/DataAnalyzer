"""One recording session, end to end: load, decimate (stimulus artefacts blanked), check channels,
label states, read the online loop, run every offline detector. The decimated signal is cached."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import detectors as det
from .channels import channel_quality
from .online import Online, read_online
from .openephys import Recording, load
from .probe import Layout, layout
from .signal import bandpass, envelope, ripple_band, robust_z, smooth, decimate_session

METHODS = {
    "A": "NSS 120–200 Hz on the online contact",
    "B": "NSS 150–250 Hz on the online contact",
    "C": "consensus over the layer contacts, 3 SD",
    "D": "laminar (probe-wide median removed)",
    "E": "sharp wave first (radiatum − layer)",
}


@dataclass
class Session:
    label: str
    folder: Path
    notes: str
    rec: Recording
    lay: Layout
    bad: dict[str, list[str]]
    good: np.ndarray
    t: np.ndarray
    X: np.ndarray                     # electrodes shallow → deep, decimated, µV (float32)
    fs: float
    motion_z: np.ndarray
    ratio: np.ndarray                 # theta / delta of the probe-wide median
    rest: np.ndarray
    theta: np.ndarray
    online: Online
    E: np.ndarray                     # ripple-band envelope per good contact (0 elsewhere)
    cen: np.ndarray                   # its median at rest
    mad: np.ndarray                   # its MAD × 1.4826 at rest
    artefact: np.ndarray = None       # True where the recording is unusable (see detectors.artefact_mask)
    control: bool = False             # recorded without the stimulator connected
    command_pulses: np.ndarray = None # stimulation-line pulses of a control session (sent, but nothing attached)
    masks: dict[str, np.ndarray] = field(default_factory=dict)   # per method: where it was not allowed to look
    offline: dict[str, list[dict]] = field(default_factory=dict)
    rejected: dict[str, list[dict]] = field(default_factory=dict)
    laminar_info: dict = field(default_factory=dict)
    cfg: dict = field(default_factory=dict)

    @property
    def gi(self) -> np.ndarray:
        return np.flatnonzero(self.good)

    @property
    def duration(self) -> float:
        return self.rec.duration

    def rows(self, names: list[str]) -> list[int]:
        """Rows of the named contacts that are good."""
        return [self.lay.index(n) for n in names if n in self.lay.names and self.good[self.lay.index(n)]]

    def zr(self) -> np.ndarray:
        """Ripple-band z (envelope over its rest median and MAD) on every good contact."""
        Z = np.zeros_like(self.E)
        g = self.gi
        Z[g] = (self.E[g] - self.cen[g, None]) / self.mad[g, None]
        return Z

    def at(self, times: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.t, np.asarray(times)), 0, self.t.size - 1)

    @property
    def rest_min(self) -> float:
        return self.rest.sum() / self.fs / 60

    @property
    def theta_min(self) -> float:
        return self.theta.sum() / self.fs / 60


CACHE_VERSION = 2          # bump when the decimation or the artefact fill changes


def _cache_key(path: Path, names: list[str], fs: float, blank: np.ndarray) -> str:
    h = hashlib.sha1(json.dumps([CACHE_VERSION, str(path), names, fs, np.round(blank, 6).tolist()]).encode()).hexdigest()[:12]
    return h


def open_session(folder: str | Path, cfg: dict, label: str = "", notes: str = "", cache_dir: Path | None = None,
                 verbose: bool = True, control: bool = False) -> Session:
    """``control``: no stimulator was connected. Any command pulses on the stimulation line are kept in
    ``Session.command_pulses`` but nothing is treated as a stimulus (no blanking, no stimulated detections)."""
    folder = Path(folder)
    c_det, c_stim, c_pr = cfg["detection"], cfg["stimulation"], cfg["probe"]
    rec = load(folder / cfg["data"].get("node", "Record Node 110"), cfg["data"].get("stream"))
    lay = layout(rec)
    online = read_online(rec, c_det.get("online_source", "Ripple Detector"), int(c_det.get("online_line", 1)),
                         c_stim.get("source", "GLANCE"), int(c_stim.get("line", 2)),
                         float(c_stim.get("train_gap_ms", 50.0)), float(c_stim.get("max_latency_ms", 50.0)))
    command = online.stim_on.copy()
    if control:
        e = np.array([])
        online = Online(online.detections, e, e, e.astype(int), np.full(online.detections.size, np.nan),
                        np.zeros(online.detections.size, bool), online.detector_params)
    # stimulus artefacts: blank short (electrical) stimuli on the full-rate signal before decimating
    b0, b1 = c_stim.get("blank_ms", [-1.0, 5.0])
    short = online.stim_width_ms <= float(c_stim.get("blank_max_width_ms", 5.0))
    blank = np.c_[online.stim_on[short] + b0 / 1000, online.stim_off[short] + b1 / 1000] if short.any() else np.zeros((0, 2))
    names = lay.names + rec.aux_channels()
    fs_target = float(cfg["data"].get("fs", 1250.0))
    X = None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        f = cache_dir / f"{folder.name}_{_cache_key(folder, names, fs_target, blank)}.npz"
        if f.exists():
            z = np.load(f); t, X, fs = z["t"], z["X"], float(z["fs"])
    if X is None:
        t, X, fs = decimate_session(rec, names, fs_target, blank=blank)
        if cache_dir:
            np.savez(f, t=t, X=X, fs=fs)
    k = len(lay.names)
    A = X[k:].astype(float); X = X[:k]
    bad = channel_quality(rec, lay) if c_pr.get("auto_check", True) else {}
    for n in c_pr.get("exclude", []):
        bad.setdefault(n, []).append("excluded in the configuration")
    good = ~np.isin(lay.names, list(bad))
    # states: theta / delta of the probe-wide median, accelerometer
    med = np.median(X[good], 0).astype(float)
    w = int(2 * fs)
    ratio = smooth(envelope(bandpass(med, fs, 6, 10)) ** 2, w) / smooth(envelope(bandpass(med, fs, 1, 4)) ** 2, w)
    if A.shape[0]:
        hp = A - smooth_rows(A, int(fs))          # gravity out: 1 s running mean removed
        motion = smooth(np.sqrt((hp ** 2).mean(0)), int(0.5 * fs))
        mz = robust_z(motion)
    else:
        mz = np.zeros(t.size)
    artefact = det.artefact_mask(X, np.flatnonzero(good), fs, float(cfg["detection"].get("artefact_factor", 10.0)))
    theta = (ratio >= np.quantile(ratio[~artefact], 0.8)) & ~artefact
    rest = (ratio < np.median(ratio[~artefact])) & (mz < 1.0) & ~artefact
    # the common yardstick: ripple-band envelope on every good contact
    gi = np.flatnonzero(good)
    E = np.zeros(X.shape, np.float32)
    for j in gi:
        E[j] = smooth(envelope(ripple_band(X[j], fs, 150, 250)), int(0.008 * fs))
    cen = np.median(E[:, rest], 1); mad = 1.4826 * np.median(np.abs(E[:, rest] - cen[:, None]), 1)
    mad[mad == 0] = 1.0
    s = Session(label or folder.name, folder, notes, rec, lay, bad, good, t, X, fs, mz, ratio, rest, theta, online,
                E, cen, mad, artefact=artefact, control=control, command_pulses=command, cfg=cfg)
    run_detectors(s)
    if verbose:
        print(f"{s.label}: {rec.duration:.0f} s; {good.sum()} of {k} contacts used; "
              f"{online.detections.size} online detections, {online.stim_on.size} stimuli; "
              + ", ".join(f"{m} {len(v)}" for m, v in s.offline.items())
              + (f"; {artefact.mean():.1%} of the time unusable (artefacts)" if artefact.any() else ""))
    return s


def smooth_rows(A: np.ndarray, n: int) -> np.ndarray:
    return np.vstack([smooth(a, n) for a in A])


def run_detectors(s: Session) -> None:
    """Every detector, normalised over the usable time only: the probe-wide artefact mask, and for the
    detectors that read particular contacts, those contacts' own masks too. Events peaking in a masked
    stretch are rejected with reason ``artefact``."""
    c = s.cfg["detection"]
    X, t, fs = s.X.astype(float), s.t, s.fs
    cf = float(c.get("contact_artefact_factor", 20.0))
    oc = s.lay.index(c["online_contact"])
    layer = s.rows(c["layer"])
    rad = s.rows(c["radiatum"])
    m_oc = s.artefact | det.contact_mask(X[oc], fs, cf)
    m_layer = s.artefact.copy()
    for j in layer:
        m_layer |= det.contact_mask(X[j], fs, cf)
    m_sw = m_layer.copy()
    for j in rad:
        m_sw |= det.contact_mask(X[j], fs, cf)
    masks = {"A": m_oc, "B": m_oc, "C": m_layer, "D": s.artefact, "E": m_sw}
    s.offline["A"], s.rejected["A"] = det.nss(X[oc], t, fs, 120, 200, sel=~m_oc)
    s.offline["B"], s.rejected["B"] = det.nss(X[oc], t, fs, 150, 250, sel=~m_oc)
    s.offline["C"], s.rejected["C"] = det.consensus(X, t, fs, layer, sd=float(c.get("consensus_sd", 3.0)), sel=~m_layer)
    s.offline["D"], s.rejected["D"], s.laminar_info = det.laminar(X, t, fs, s.lay.z, s.good, sel=~s.artefact)
    s.offline["E"], s.rejected["E"] = det.sharp_wave_first(X, t, fs, rad, layer, sel=s.rest & ~m_sw)
    s.masks = masks
    for m in list(s.offline):
        keep = []
        for e in s.offline[m]:
            if masks[m][s.at(e["peak"])]:
                s.rejected[m].append({**e, "reason": "artefact"})
            else:
                keep.append(e)
        s.offline[m] = keep
