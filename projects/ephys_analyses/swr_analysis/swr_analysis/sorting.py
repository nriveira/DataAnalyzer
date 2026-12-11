"""Spike sorting across sessions: SpikeInterface + MountainSort5 (optional dependencies:
``pip install spikeinterface mountainsort5``).

All sessions of an analysis are sorted *together*, so a unit has one identity from the first session to the
last and its firing can be compared between them. Pipeline, per session then concatenated:

1. the raw branch's ``continuous.dat`` wrapped without copying (the contacts the analysis uses, µV gains,
   probe positions);
2. band-pass 300–6000 Hz;
3. stimulus artefacts zeroed from ``artifact_ms[0]`` before to ``artifact_ms[1]`` after every stimulus;
4. common median reference over the contacts (removes what every contact shares: the reference, mains);
5. the sessions concatenated, whitened, and sorted with MountainSort5 scheme 2, its training stretches taken
   uniformly over the whole recording so every session shapes the clusters.

Quality metrics come from a SpikeInterface ``SortingAnalyzer`` on the unwhitened signal of step 4. The result
is saved as ``units.npz`` (every spike: unit, session, time in the session's own clock) and ``units.csv``.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from .session import Session

DEFAULTS = dict(band=(300.0, 6000.0), artifact_ms=(1.0, 5.0), detect_threshold=5.5, snippet_mask_radius_um=60.0,
                training_duration_sec=600.0, npca_per_channel=3, min_snr=4.0, max_isi_violations_ratio=0.5,
                min_presence_ratio=0.8, exclude=())


def _si_recording(s: Session, exclude=()):
    import probeinterface as pi
    import spikeinterface.core as sc
    names = [n for n, g in zip(s.lay.names, s.good) if g and n not in exclude]
    idx = [s.rec.names.index(n) for n in names]
    dat = next(s.rec.path.rglob("continuous.dat"))
    full = sc.BinaryRecordingExtractor(file_paths=[str(dat)], sampling_frequency=s.rec.fs, dtype="int16",
                                       num_channels=len(s.rec.names), channel_ids=list(s.rec.names),
                                       gain_to_uV=s.rec.bit_volts.tolist(), offset_to_uV=[0.0] * len(s.rec.names))
    rec = full.select_channels(names)
    probe = pi.Probe(ndim=2, si_units="um")
    probe.set_contacts(positions=np.c_[s.lay.col[[s.lay.index(n) for n in names]] * 43.0, s.lay.z[[s.lay.index(n) for n in names]]],
                       shapes="circle", shape_params={"radius": 7.5})
    probe.set_device_channel_indices(np.arange(len(names)))
    probe.set_contact_ids(names)
    return rec.set_probe(probe), names, idx


def preprocess(s: Session, band=(300.0, 6000.0), artifact_ms=(1.0, 5.0), exclude=()):
    """Steps 1–4 for one session: (SpikeInterface recording, contact names). ``exclude``: contacts left out of the
    sort only, on top of the analysis' bad contacts."""
    import spikeinterface.preprocessing as spre
    rec, names, _ = _si_recording(s, tuple(exclude))
    rec = spre.bandpass_filter(rec, freq_min=band[0], freq_max=band[1], dtype="float32")
    if s.online.stim_on.size:
        trig = np.clip(s.rec.index_of(s.online.stim_on), 0, s.rec.n - 1).astype(int).tolist()
        rec = spre.remove_artifacts(rec, [trig], ms_before=artifact_ms[0], ms_after=artifact_ms[1], mode="zeros")
    rec = spre.common_reference(rec, reference="global", operator="median")
    return rec, names


def sort_sessions(sessions: list[Session], out: Path, params: dict | None = None, n_jobs: int = 1, progress=print) -> dict:
    """Sort every session together; write ``out/units.npz``, ``units.csv``, ``meta.json`` and the analyzer."""
    import mountainsort5 as ms5
    from mountainsort5.util import create_cached_recording
    import spikeinterface.core as sc
    import spikeinterface.preprocessing as spre
    p = {**DEFAULTS, **(params or {})}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    recs, names = [], None
    for s in sessions:
        r, nm = preprocess(s, tuple(p["band"]), tuple(p["artifact_ms"]), tuple(p["exclude"]))
        if names is not None and nm != names:
            raise ValueError(f"{s.label} uses different contacts than the first session; sorting needs the same set")
        names = nm; recs.append(r)
    lengths = [r.get_num_samples() for r in recs]
    cat = sc.concatenate_recordings(recs)
    progress(f"{len(sessions)} sessions, {sum(lengths) / sessions[0].rec.fs / 60:.1f} min, {len(names)} contacts: whitening")
    white = spre.whiten(cat, dtype="float32")
    cache = out / "_cache"
    if cache.exists():
        shutil.rmtree(cache)
    cached = create_cached_recording(white, folder=str(cache), n_jobs=n_jobs)
    progress(f"MountainSort5 scheme 2 ({time.perf_counter() - started:.0f} s so far)")
    sorting = ms5.sorting_scheme2(recording=cached, sorting_parameters=ms5.Scheme2SortingParameters(
        phase1_detect_threshold=p["detect_threshold"], detect_threshold=p["detect_threshold"], detect_sign=-1,
        phase1_detect_channel_radius=None, detect_channel_radius=None, phase1_npca_per_channel=p["npca_per_channel"],
        snippet_mask_radius=p["snippet_mask_radius_um"], training_duration_sec=p["training_duration_sec"],
        training_recording_sampling_mode="uniform"))
    sorting = sorting.save(folder=out / "sorting", overwrite=True)
    progress(f"{len(sorting.unit_ids)} units ({time.perf_counter() - started:.0f} s); quality metrics")
    an = sc.create_sorting_analyzer(sorting, cat, sparse=True, format="binary_folder", folder=out / "analyzer", overwrite=True)
    an.compute(["random_spikes", "waveforms", "templates", "noise_levels"], n_jobs=n_jobs)
    an.compute(["spike_amplitudes", "unit_locations"], n_jobs=n_jobs)
    an.compute("quality_metrics", metric_names=["firing_rate", "snr", "isi_violation", "presence_ratio", "amplitude_cutoff"])
    qm = an.get_extension("quality_metrics").get_data()
    loc = an.get_extension("unit_locations").get_data()
    tmpl = an.get_extension("templates").get_data()                       # units × samples × channels
    shutil.rmtree(cache, ignore_errors=True)
    # every spike back on its session's own clock
    bounds = np.r_[0, np.cumsum(lengths)]
    U, SESS, T = [], [], []
    for u in sorting.unit_ids:
        st = sorting.get_unit_spike_train(u)
        k = np.searchsorted(bounds, st, "right") - 1
        for j, s in enumerate(sessions):
            m = k == j
            U.append(np.full(m.sum(), int(u))); SESS.append(np.full(m.sum(), j)); T.append(s.rec.t[st[m] - bounds[j]])
    U, SESS, T = np.concatenate(U), np.concatenate(SESS), np.concatenate(T)
    rows = []
    for n_, u in enumerate(sorting.unit_ids):
        q = qm.loc[u]
        peak = int(np.argmax(np.ptp(tmpl[n_], 0)))
        rate = [float(np.sum((U == int(u)) & (SESS == j)) / s.duration) for j, s in enumerate(sessions)]
        good = bool(q["snr"] >= p["min_snr"] and q["isi_violations_ratio"] <= p["max_isi_violations_ratio"]
                    and q["presence_ratio"] >= p["min_presence_ratio"])
        rows.append(dict(unit=int(u), good=good, peak_contact=names[peak], height_um=float(loc[n_][1]), x_um=float(loc[n_][0]),
                         amplitude_uV=float(np.ptp(tmpl[n_][:, peak])), snr=float(q["snr"]), isi_violations_ratio=float(q["isi_violations_ratio"]),
                         presence_ratio=float(q["presence_ratio"]), amplitude_cutoff=float(q["amplitude_cutoff"]) if np.isfinite(q["amplitude_cutoff"]) else None,
                         firing_rate_hz=float(q["firing_rate"]), **{f"rate_{s.label}": r for s, r in zip(sessions, rate)}))
    np.savez(out / "units.npz", unit=U, session=SESS, time=T, templates=tmpl, contacts=np.array(names),
             sessions=np.array([s.label for s in sessions]), folders=np.array([s.folder.name for s in sessions]),
             fs=sessions[0].rec.fs)
    import csv
    with open(out / "units.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    meta = dict(params={k: list(v) if isinstance(v, tuple) else v for k, v in p.items()}, contacts=names,
                sessions=[s.label for s in sessions], samples=lengths, n_units=len(rows), n_good=sum(r["good"] for r in rows),
                elapsed_s=round(time.perf_counter() - started, 1), sorter="mountainsort5 scheme 2 (uniform training)")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    progress(f"done: {meta['n_units']} units, {meta['n_good']} pass the quality thresholds ({meta['elapsed_s']} s)")
    return dict(meta=meta, units=rows)


def load(out: Path) -> dict:
    """The saved result: every spike (unit, session index, time), the units table and the metadata."""
    import csv
    out = Path(out)
    z = np.load(out / "units.npz")
    with open(out / "units.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:   # per-session rates in session order, so relabelling a session in the config does not break the lookup
        r["rates"] = [float(r[f"rate_{l}"]) for l in z["sessions"]]
    return dict(unit=z["unit"], session=z["session"], time=z["time"], templates=z["templates"], contacts=list(z["contacts"]),
                sessions=list(z["sessions"]), units=rows, meta=json.loads((out / "meta.json").read_text()))
