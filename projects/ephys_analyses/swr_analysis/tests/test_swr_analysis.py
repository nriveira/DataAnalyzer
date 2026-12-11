"""Tests on a synthetic Open Ephys recording with known ripples, sharp waves, stimuli and TTL lines.

    python tests/test_swr_analysis.py          # plain script, no pytest needed
    pytest tests/                              # works too
"""
from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swr_analysis import detectors as det
from swr_analysis.compare import match_online, pool
from swr_analysis.online import read_online
from swr_analysis.openephys import load
from swr_analysis.probe import layout, poly2_inputs
from swr_analysis.session import open_session
from swr_analysis.signal import decimate_session

FS = 30000.0
DUR = 60.0
RIPPLES = np.arange(3.0, 57.0, 3.0)          # ripple centres (s), at the layer (500–550 µm)
GLOBAL = np.array([4.5, 19.5, 34.5])         # probe-wide 180-ish Hz bursts (not local)
STIM_DELAY = 0.009                           # stimulus 9 ms after the ripple centre, as in the 2026-11-04 recordings


def make_recording(root: Path) -> Path:
    """Two Record Nodes of one session: node 110 continuous (32 electrodes in depth order + 3 aux) with
    GLANCE TTL2 (stimulus pulse pairs), node 121 with the Ripple Detector's TTL1 (one per ripple)."""
    rng = np.random.default_rng(0)
    geo = poly2_inputs()
    inputs = sorted(geo, key=lambda i: -geo[i][0])                     # shallow → deep
    z = np.array([geo[i][0] for i in inputs])
    n = int(DUR * FS)
    t = np.arange(n) / FS
    X = rng.normal(0, 15, (32, n))
    X += 80 * np.sin(2 * np.pi * 7.3 * t)[None] * (1 + z[:, None] / 800) # theta (phase differs from ripple to ripple)
    for c in RIPPLES:                                                     # local ripple + sharp wave below it
        w = np.exp(-0.5 * ((t - c) / 0.012) ** 2)
        layer = np.exp(-0.5 * ((z - 525) / 30) ** 2)
        X += 120 * layer[:, None] * (w * np.sin(2 * np.pi * 190 * t))[None]
        sw = np.exp(-0.5 * ((t - c) / 0.025) ** 2)
        rad = np.exp(-0.5 * ((z - 300) / 80) ** 2)
        X -= 600 * rad[:, None] * sw[None]
    for c in GLOBAL:                                                      # same burst on every contact
        w = np.exp(-0.5 * ((t - c) / 0.015) ** 2)
        X += 120 * (w * np.sin(2 * np.pi * 200 * t))[None]
    stim = RIPPLES + STIM_DELAY
    for s in stim:                                                        # 4 mV, 0.4 ms artefact on every contact
        i = int(s * FS)
        X[:, i:i + 12] += 4000
    aux = np.vstack([np.sin(2 * np.pi * 0.1 * t) * 100 + rng.normal(0, 1, n) for _ in range(3)])
    bv = 0.195
    data = np.vstack([X / bv, aux]).T.round().clip(-32767, 32767).astype("<i2")
    sess = root / "2026-01-01_00-00-00"
    sn = np.arange(n, dtype=np.int64) + 123456
    for node, stream in (("Record Node 110", "BroadbandStream-A"), ("Record Node 121", "BroadbandStream-B")):
        rec = sess / node / "experiment1" / "recording1"
        cont = rec / "continuous" / f"GLANCE_Neuro-100.{stream}"
        cont.mkdir(parents=True)
        data.tofile(cont / "continuous.dat"); np.save(cont / "sample_numbers.npy", sn)
        names = [f"A_CH{i}" for i in inputs] + ["A_AUX0_1", "A_AUX0_2", "A_AUX0_3"]
        chans = [dict(channel_name=nm, bit_volts=bv if "CH" in nm and "AUX" not in nm else 1.0,
                      units="uV" if "AUX" not in nm else "a.u.") for nm in names]
        events = []
        if node == "Record Node 110":
            on = np.sort(np.r_[stim, stim + 0.0002]); off = on + 0.0001
            ev = rec / "events" / f"GLANCE_Neuro-100.{stream}" / "TTL"; ev.mkdir(parents=True)
            np.save(ev / "sample_numbers.npy", np.r_[np.round(on * FS), np.round(off * FS)].astype(np.int64) + 123456)
            np.save(ev / "states.npy", np.r_[np.full(on.size, 2), np.full(off.size, -2)].astype(np.int16))
            events.append(dict(folder_name=f"GLANCE_Neuro-100.{stream}/TTL/", source_processor="GLANCE Neuro", stream_name=stream,
                               sample_rate=FS, type="int16"))
        else:
            d = RIPPLES + 0.0002
            ev = rec / "events" / f"Ripple_Detector-134.{stream}" / "TTL"; ev.mkdir(parents=True)
            np.save(ev / "sample_numbers.npy", np.r_[np.round(d * FS), np.round((d + 0.002) * FS)].astype(np.int64) + 123456)
            np.save(ev / "states.npy", np.r_[np.full(d.size, 1), np.full(d.size, -1)].astype(np.int16))
            events.append(dict(folder_name=f"Ripple_Detector-134.{stream}/TTL/", source_processor="Ripple Detector",
                               stream_name=stream, sample_rate=FS, type="int16"))
        (rec / "structure.oebin").write_text(json.dumps(dict(
            continuous=[dict(folder_name=f"GLANCE_Neuro-100.{stream}/", sample_rate=FS, stream_name=stream,
                             num_channels=len(names), channels=chans)], events=events)))
        (sess / node / "settings.xml").write_text(
            '<SETTINGS><SIGNALCHAIN><PROCESSOR name="Ripple Detector" nodeId="134"><STREAM><PARAMETERS ripple_input="22" '
            'ripple_std="5.0" time_thresh="5.0"/></STREAM></PROCESSOR></SIGNALCHAIN></SETTINGS>')
    return sess


CFG = {"data": {"node": "Record Node 110", "fs": 1250.0},
       "probe": {"exclude": []},
       "detection": {"online_contact": "A_CH22", "layer": ["A_CH22", "A_CH11", "A_CH23"],
                     "radiatum": ["A_CH18", "A_CH16", "A_CH17", "A_CH6"], "match_before_ms": 20.0, "match_after_ms": 20.0},
       "stimulation": {"source": "GLANCE", "line": 2, "train_gap_ms": 50.0, "max_latency_ms": 50.0,
                       "blank_ms": [-1.0, 5.0], "blank_max_width_ms": 5.0}}

_tmp = tempfile.TemporaryDirectory()
SESSION = make_recording(Path(_tmp.name))
_S = None


def session():
    global _S
    if _S is None:
        _S = open_session(SESSION, CFG, "test", verbose=False)
    return _S


def near(found, truth, tol=0.03):
    found = np.asarray(found)
    return np.array([found.size > 0 and np.min(np.abs(found - x)) <= tol for x in truth])


def test_loader_reads_both_nodes():
    rec = load(SESSION / "Record Node 110")
    assert rec.fs == FS and rec.n == int(DUR * FS)
    assert len(rec.headstage_channels()) == 32 and len(rec.aux_channels()) == 3
    assert abs(rec.t[0] - 123456 / FS) < 1e-9
    stim, ripple = rec.line("GLANCE", 2), rec.line("Ripple Detector", 1)
    assert stim is not None and ripple is not None and ripple.node == "Record Node 121"
    assert np.allclose(ripple.on, RIPPLES + 0.0002 + 123456 / FS, atol=1 / FS)
    assert rec.processors["Ripple Detector"]["ripple_input"] == "22"
    blk = rec.block(1000, 1010, ["A_CH22", "A_CH5"])
    assert blk.shape == (10, 2)


def test_probe_layout_depth_order():
    lay = layout(load(SESSION / "Record Node 110"))
    assert len(lay.names) == 32 and np.all(np.diff(lay.z) < 0) and lay.z[-1] == 0 and lay.z[0] == 775
    assert lay.z[lay.index("A_CH22")] == 500.0


def test_online_pairs_and_latency():
    o = read_online(load(SESSION / "Record Node 110"))
    assert o.detections.size == RIPPLES.size and o.stim_on.size == RIPPLES.size
    assert np.all(o.pulses_per_stim == 2)
    assert np.allclose(o.stim_latency_ms, (STIM_DELAY - 0.0002) * 1000, atol=0.1)
    assert o.stimulated.all()


def test_blanking_removes_the_artefact():
    rec = load(SESSION / "Record Node 110")
    o = read_online(rec)
    names = ["A_CH22"]
    _, Xa, _ = decimate_session(rec, names, 1250.0)
    _, Xb, _ = decimate_session(rec, names, 1250.0, blank=np.c_[o.stim_on - 0.001, o.stim_off + 0.005])
    assert np.max(np.abs(Xa)) > 500 > np.max(np.abs(Xb))


def test_nss_finds_the_ripples():
    s = session()
    for m in "AB":
        peaks = [e["peak"] - s.t[0] for e in s.offline[m]]
        assert near(peaks, RIPPLES).mean() >= 0.9, (m, len(peaks))


def test_laminar_finds_the_layer_and_rejects_probe_wide_bursts():
    s = session()
    assert abs(s.lay.z[s.laminar_info["channel"]] - 525) <= 25, s.lay.names[s.laminar_info["channel"]]
    peaks = [e["peak"] - s.t[0] for e in s.offline["D"]]
    assert near(peaks, RIPPLES).mean() >= 0.9
    assert not near(peaks, GLOBAL).any()          # a probe-wide burst cancels in the local z: never a candidate


def test_sharp_wave_first():
    s = session()
    peaks = [e["peak"] - s.t[0] for e in s.offline["E"]]
    assert near(peaks, RIPPLES).mean() >= 0.9 and len(peaks) <= RIPPLES.size + 2


def test_locality():
    s = session()
    Z = s.zr()
    loc = det.locality(Z, s.gi, s.lay.z, s.at(np.r_[RIPPLES, GLOBAL] + s.t[0]), s.fs)
    assert loc["local"][:RIPPLES.size].mean() >= 0.8 and not loc["local"][RIPPLES.size:].any()


def test_control_session_has_no_stimuli():
    s = open_session(SESSION, CFG, "control", verbose=False, control=True)
    assert s.control and s.online.stim_on.size == 0 and not s.online.stimulated.any()
    assert s.command_pulses.size == RIPPLES.size            # the command pulses are kept, just not treated as stimuli


def test_features_of_detections():
    from swr_analysis.features import detection_features, zc_frequency
    fs = 1250.0
    assert abs(zc_frequency(np.sin(2 * np.pi * 190 * np.arange(60) / fs), fs) - 190) < 3
    f = detection_features(session(), "all")
    assert f["freq_pre_hz"].size == RIPPLES.size
    assert abs(np.nanmedian(f["freq_pre_hz"]) - 190) < 15         # the synthetic ripples are 190 Hz
    assert np.nanmedian(f["sw_uV"]) < -200                          # and sit on a 600 µV sharp wave


def test_stim_timing():
    from swr_analysis.features import stim_timing
    t = stim_timing(session())
    assert not t["virtual"] and t["ripple_peak_ms"].size == RIPPLES.size
    # ripple and sharp wave are centred on the same instant, STIM_DELAY before the stimulus
    assert abs(np.nanmedian(t["ripple_peak_ms"]) + STIM_DELAY * 1000) < 2, np.nanmedian(t["ripple_peak_ms"])
    assert abs(np.nanmedian(t["sw_peak_ms"]) + STIM_DELAY * 1000) < 3, np.nanmedian(t["sw_peak_ms"])


def test_online_matching_and_pool():
    s = session()
    di, hit = match_online(s.online.detections, s.offline["B"])
    assert (di >= 0).mean() >= 0.9
    p = pool(s.offline, s.online.detections)
    both = [c for c in p if "online" in c["methods"] and {"A", "B", "D"} <= c["methods"]]
    assert len(both) >= 0.8 * RIPPLES.size


if __name__ == "__main__":
    pat = sys.argv[1] if len(sys.argv) > 1 else ""
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and pat in k]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"ok    {name}")
        except Exception:
            failed += 1; print(f"FAIL  {name}"); traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
