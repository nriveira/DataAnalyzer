"""Synthetic Open Ephys sessions for the tests: the binary format as GUI 1.0 writes it, with TTL lines, a stimulus
artefact, ripples and theta at known times, so every analysis can be run end to end without the data drive."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# recorded order of the Channel Map node (A1x32-Poly2 depth order, top first), as in 20261102StimTesting
DEPTH_ORDER = [5, 28, 3, 30, 2, 31, 1, 32, 10, 23, 11, 22, 12, 21, 14, 19, 15, 18, 16, 17, 6, 27, 7, 26, 8, 25, 4, 29, 9, 24, 13, 20]


def pulses(times_s, width_ms):
    return [(t, t + width_ms / 1000.0) for t in times_s]


def make_session(root: Path, name: str = "2026-01-01_00-00-00", fs: float = 30000.0, dur_s: float = 20.0,
                 stim_s=(), stim_uV: float = 800.0, stim_pulse_ms: float = 10.0,
                 ripples_s=(), theta_hz: float = 7.0, theta_uV: float = 80.0, noise_uV: float = 20.0,
                 lines: dict | None = None, detector_lines: dict | None = None, nodes=((102, True), (112, False)),
                 stream: str = "Rhythm Data", ripple_input: int = 1, os_name: str = "Windows 10",
                 audio=(96000.0, 64, "DirectSound"), stim_signs: bool = True, seed: int = 0) -> Path:
    """A session folder with one Record Node per (number, mapped): mapped = Channel Map (depth order, minus the
    channel average), unmapped = headstage order, raw. `lines` = {line number: [(on_s, off_s), ...]} on the source
    stream; `detector_lines` the same for a Ripple Detector on it (with `ripple_input` in settings.xml). The stimulus is a `stim_pulse_ms` step on every contact with a sharp edge at each end, scaled per contact."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * fs)
    t = np.arange(n) / fs
    y_um = {inp: 25.0 * (31 - k) for k, inp in enumerate(DEPTH_ORDER)}            # height above the tip
    X = np.empty((n, 32), np.float32)                                              # headstage order, µV
    for inp in range(1, 33):
        h = y_um[inp] / 775.0
        x = rng.normal(0, noise_uV, n) + theta_uV * np.cos(np.pi * h) * np.sin(2 * np.pi * theta_hz * t)
        X[:, inp - 1] = x
    common = 300 * np.sin(2 * np.pi * 60 * t)                                      # mains, the same on every contact
    for r in ripples_s:                                                            # 150 Hz ripple on a sharp wave, lower half
        i = slice(int((r - 0.05) * fs), int((r + 0.05) * fs))
        env = np.exp(-((t[i] - r) / 0.015) ** 2)
        for inp in range(1, 33):
            h = y_um[inp]
            amp = np.exp(-((h - 250) / 120) ** 2)
            X[i, inp - 1] += (60 * env * np.sin(2 * np.pi * 150 * t[i]) - 300 * env * np.sign(250 - h)) * amp
    gain = (rng.choice([-1, 1], 32) if stim_signs else 1) * rng.uniform(0.5, 1.5, 32)   # artefact size (and sign) differ per contact
    for s in stim_s:                                                               # 10 ms pulse with sharp edges
        i0, i1 = int(s * fs), int((s + stim_pulse_ms / 1000) * fs)
        for inp in range(1, 33):
            g = gain[inp - 1]
            X[i0:i0 + 12, inp - 1] += stim_uV * 2 * g * np.hanning(12)
            X[i0 + 12:i1, inp - 1] += 0.4 * stim_uV * g
            X[i1:i1 + 9, inp - 1] -= stim_uV * g * np.hanning(9)
    start = 123_456
    sess = root / name
    for node, mapped in nodes:
        rec = sess / f"Record Node {node}" / "experiment1" / "recording1"
        folder = f"Intan_RHD_USB-107.{stream}" + ("-A" if mapped else "-B")
        cont = rec / "continuous" / folder
        cont.mkdir(parents=True)
        order = DEPTH_ORDER if mapped else list(range(1, 33))
        D = X[:, [i - 1 for i in order]] + common[:, None]
        if mapped:
            D = D - D.mean(1, keepdims=True)                                       # common average reference
        np.round(D / 0.195).clip(-32768, 32767).astype(np.int16).tofile(cont / "continuous.dat")
        np.save(cont / "sample_numbers.npy", np.arange(start, start + n, dtype=np.int64))
        np.save(cont / "timestamps.npy", np.arange(start, start + n) / fs)
        history = "Intan RHD USB -> Channel Map -> Common Avg Ref -> Record Node" if mapped else "Intan RHD USB -> Record Node"
        meta = {"GUI version": "1.0.2", "continuous": [{
            "folder_name": folder + "/", "sample_rate": fs, "source_processor_name": "Intan RHD USB",
            "source_processor_id": 107, "stream_name": stream + ("-A" if mapped else "-B"),
            "recorded_processor": "Record Node", "recorded_processor_id": node, "num_channels": 32,
            "channels": [{"channel_name": f"CH{i}", "description": "Headstage channel",
                          "identifier": "rhythm-fpga-device.continuous.headstage", "history": history,
                          "bit_volts": 0.195, "units": "uV", "type": 0} for i in order]}],
            "events": [], "spikes": []}
        for src, folder_ev, ls in (("Intan RHD USB", folder, lines), ("Ripple Detector", f"Ripple_Detector-125.{stream}" + ("-A" if mapped else "-B"), detector_lines)):
            if src == "Ripple Detector" and not ls:
                continue
            ev = rec / "events" / folder_ev / "TTL"
            ev.mkdir(parents=True)
            samp, states = [], []
            for line, ps in (ls or {}).items():
                for on, off in ps:
                    samp += [start + int(round(on * fs)), start + int(round(off * fs))]
                    states += [line, -line]
            o = np.argsort(samp, kind="stable")
            np.save(ev / "sample_numbers.npy", np.array(samp, np.int64)[o])
            np.save(ev / "states.npy", np.array(states, np.int16)[o])
            np.save(ev / "timestamps.npy", (np.array(samp, float) / fs)[o])
            np.save(ev / "full_words.npy", np.zeros(len(samp), np.uint64))
            meta["events"].append({"folder_name": folder_ev + "/TTL/", "channel_name": "TTL Input", "description": "TTL",
                                   "identifier": "", "sample_rate": fs, "type": "int16", "num_channels": 1,
                                   "source_processor": src, "stream_name": meta["continuous"][0]["stream_name"]})
        sname = meta["continuous"][0]["stream_name"]
        (sess / f"Record Node {node}" / "settings.xml").write_text(f"""<?xml version="1.0"?>
<SETTINGS><INFO><OS>{os_name}</OS></INFO>
<SIGNALCHAIN>
 <PROCESSOR name="Intan RHD USB" nodeId="107"><STREAM name="{sname}" channel_count="32"><PARAMETERS/></STREAM></PROCESSOR>
 <PROCESSOR name="Ripple Detector" nodeId="125"><STREAM name="{sname}" channel_count="32"><PARAMETERS enable_stream="1" ripple_input="{ripple_input}" pulse_sds="5"/></STREAM></PROCESSOR>
 <PROCESSOR name="Record Node" nodeId="{node}"><STREAM name="{sname}" channel_count="32"><PARAMETERS/></STREAM></PROCESSOR>
</SIGNALCHAIN>
<AUDIO sampleRate="{audio[0]}" bufferSize="{audio[1]}" deviceType="{audio[2]}"/>
</SETTINGS>""")
        (rec / "structure.oebin").write_text(json.dumps(meta, indent=1))
    return sess
