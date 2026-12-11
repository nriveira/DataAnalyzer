"""Every analysis end to end on synthetic sessions (tests/synthetic.py). Plain script, no pytest needed:

    python tests/test_ephys_analyses.py              # all
    python tests/test_ephys_analyses.py latency      # only tests whose name contains 'latency'
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")

import synthetic  # noqa: E402
from ephys_analyses import config  # noqa: E402

config.ensure_dataanalyzer()
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def closed_loop_session(root: Path, n: int = 40, din_to_det_ms: float = 0.3, det_to_trig_ms: float = 2.0) -> tuple[Path, dict]:
    """Digital input (TTL3) every 0.4 s, detection (TTL1) din_to_det_ms later, trigger (TTL2, 178 ms) and a stimulus
    artefact det_to_trig_ms after that."""
    din = 1.0 + 0.4 * np.arange(n) + np.random.default_rng(1).uniform(0, 0.01, n)
    det = din + din_to_det_ms / 1000
    trig = det + det_to_trig_ms / 1000
    sess = synthetic.make_session(root, dur_s=1.0 + 0.4 * n + 1.0, stim_s=trig, stim_pulse_ms=1.0,
                                  lines={3: synthetic.pulses(din, 5.0), 1: synthetic.pulses(det, 10.0), 2: synthetic.pulses(trig, 178.0)})
    return sess, dict(din=din, det=det, trig=trig)


@test
def event_aligned_closed_loop():
    from ephys_analyses import event_aligned as ea
    with tempfile.TemporaryDirectory() as d:
        sess, tt = closed_loop_session(Path(d))
        cfg = {"recording": str(sess), "recording_index": 0, "line_labels": {"0": "detection", "1": "trigger", "2": "digital input"},
               "events": {"ttl_line": 1, "edge": "rising"}, "cut": {"channel": "CH20", "pre_ms": 20.0, "post_ms": 50.0, "base_ms": 10.0},
               "latency": {"ref_line": 0},
               "chain": {"audio_line": 2, "trig_line": 0, "stim_line": 1},
               "detector_input": {"channel": "CH20"}}
        out = Path(d) / "out"
        out.mkdir()
        s = ea.run(cfg, out)
        assert s["n_events"] == len(tt["trig"]), s
        assert abs(s["latency_ms"]["median"] - 2.0) < 0.05, s["latency_ms"]
        stages = list(s["chain_ms"].values())
        assert abs(stages[0]["median"] - 0.3) < 0.05 and abs(stages[2]["median"] - 2.3) < 0.05, stages
        assert s["app_r"] > 0.99, s["app_r"]
        assert len(list(out.glob("*.png"))) >= 7


def saline_session(root: Path, name: str, n: int = 30, det_ms: float = 0.3, trig_ms: float = 2.0, seed: int = 0,
                   os_name: str = "Windows 10", audio=(96000.0, 64, "DirectSound"), trig_line: int = 2) -> Path:
    """A saline latency recording as the Intan board writes it on the raw branch: input TTL3, Ripple Detector TTL1,
    the stimulator's command read back on `trig_line` (two 0.1 ms pulses per stimulus) and the stimulus in the signal."""
    rng = np.random.default_rng(seed)
    din = 1.0 + 0.5 * np.arange(n) + rng.uniform(0, 0.05, n)
    det = din + det_ms / 1000 + rng.uniform(0, 0.1, n) / 1000
    trig = det + trig_ms / 1000 + rng.uniform(0, 1.0, n) / 1000
    pairs = [p for t in trig for p in ((t, t + 0.0001), (t + 0.0002, t + 0.0003))]
    return synthetic.make_session(root, name=name, dur_s=1.0 + 0.5 * n + 1.0, stim_s=trig + 0.0001, stim_pulse_ms=1.0,
                                  lines={3: synthetic.pulses(din, 5.0), trig_line: pairs},
                                  detector_lines={1: synthetic.pulses(det, 10.0)}, nodes=((121, False),),
                                  os_name=os_name, audio=audio, seed=seed)


@test
def latency_comparison_two_sessions():
    from ephys_analyses import latency_comparison as lc
    with tempfile.TemporaryDirectory() as d:
        a = saline_session(Path(d) / "A", "2026-01-01_00-00-00", trig_ms=2.0)
        b = saline_session(Path(d) / "B", "2026-01-01_00-10-00", trig_ms=5.0, seed=1)
        base = dict(stream="Rhythm Data-B", show="CH1", audio=["Intan RHD USB", 3], trigger=["Ripple Detector", 1],
                    stim=["Intan RHD USB", 2])
        cfg = {"stim_merge_ms": 1.0, "group_keys": ["group"], "session_defaults": base,
               "sessions": [dict(label="fast", group="x", path=str(a)), dict(label="slow", group="y", path=str(b))]}
        out = Path(d) / "out"; out.mkdir()
        s = lc.run(cfg, out)
        fast, slow = s["sessions"]["fast"], s["sessions"]["slow"]
        assert abs(fast[lc.STAGES[0][1]]["median"] - 0.35) < 0.06, fast
        assert abs(slow[lc.STAGES[1][1]]["median"] - fast[lc.STAGES[1][1]]["median"] - 3.0) < 0.3, (fast, slow)


@test
def latency_session_finds_the_stimulus():
    from ephys_analyses import latency_session as ls
    with tempfile.TemporaryDirectory() as d:
        sess = saline_session(Path(d), "2026-01-01_00-00-00")
        out = Path(d) / "out"; out.mkdir()
        s = ls.run({"session": str(sess)}, out)
        st = s["stages"]
        full = next(v for k, v in st.items() if "full" in k and "measured" not in k)
        assert full["n"] == 30 and abs(full["median"] - 2.85) < 0.6, st
        assert any("measured" in k for k in st), "stimulus not found in the recording"


@test
def latency_compare_folders():
    from ephys_analyses import latency_compare as lcmp
    with tempfile.TemporaryDirectory() as d:
        saline_session(Path(d) / "F1", "2026-01-01_00-00-00", os_name="Windows 10")
        saline_session(Path(d) / "F2", "2026-01-02_00-00-00", os_name="macOS 14", audio=(48000.0, 160, "CoreAudio"), trig_ms=4.0, seed=2)
        out = Path(d) / "out"; out.mkdir()
        s = lcmp.run({"base": d, "folders": ["F1", "F2"], "stim_folder": "F1", "group_keys": ["os", "folder"]}, out)
        assert len(s["sessions"]) == 2, s
        assert len(list(out.glob("*pooled_os*.png"))) == 1


@test
def latency_head_to_head_and_paper_figures():
    from ephys_analyses import latency_head_to_head as h2h, latency_paper_figures as lpf
    with tempfile.TemporaryDirectory() as d:
        saline_session(Path(d) / "laser", "2026-01-01_00-00-00", trig_ms=2.0)
        saline_session(Path(d) / "arduino", "2026-01-01_00-10-00", trig_ms=6.0, trig_line=8, seed=3)
        conds = {"laser": [3, 1, 2], "arduino": [3, 1, 8]}
        colors = {"laser": "#0072B2", "arduino": "#009E73"}
        out = Path(d) / "out"; out.mkdir()
        s = h2h.run({"base": d, "conditions": conds, "colors": colors, "pairs": [["laser", "arduino"]]}, out)
        assert s["head_to_head"]["arduino − laser · stimulation"].startswith("+4."), s
        out2 = Path(d) / "out2"; out2.mkdir()
        s2 = lpf.run({"base": d, "recordings": conds, "colors": colors, "labels": {"laser": "LASER", "arduino": "ARDUINO"},
                      "figures": [{"name": "fig", "pairs": [["laser", "arduino"]]}]}, out2)
        assert abs(s2["mean_differences_ms"]["arduino − laser"] - 4.0) < 0.3, s2
        assert len(list(out2.glob("fig_*.pdf"))) == 2


@test
def ttl_vs_signal_finds_the_test_pulse():
    from ephys_analyses import ttl_vs_signal as tvs
    with tempfile.TemporaryDirectory() as d:
        din = 1.0 + 0.5 * np.arange(20)
        sess = synthetic.make_session(Path(d), dur_s=12.0, stim_s=din, stim_uV=3000.0, stim_pulse_ms=1.0, stim_signs=False,
                                      lines={3: synthetic.pulses(din, 5.0), 2: synthetic.pulses(din + 0.004, 0.1)},
                                      nodes=((121, False),))
        cfg = {"sessions": [dict(label="synthetic", path=str(sess), stream="Rhythm Data-B", channel="CH1",
                                 din=["Intan RHD USB", 3], trg=["Intan RHD USB", 2])]}
        out = Path(d) / "out"; out.mkdir()
        s = tvs.run(cfg, out)["offsets"]["synthetic"]
        assert s["n"] == 20 and abs(s["onset_ms"]) < 0.1, s


@test
def stim_response_from_artefacts():
    from ephys_analyses import stim_response as sr
    with tempfile.TemporaryDirectory() as d:
        stims = 1.0 + 1.5 * np.arange(12)
        synthetic.make_session(Path(d) / "data", dur_s=20.0, stim_s=stims, stim_pulse_ms=10.0)
        cfg = {"data": str(Path(d) / "data"), "post_ms": 250.0, "n_random": 5,
               "filters": [{"label": "unfiltered"}, {"label": "notch 60 Hz", "notch": 60.0}]}
        out = Path(d) / "out"; out.mkdir()
        s = sr.run(cfg, out)
        assert len(s) == 4 and all(v["n_stim"] == 12 for v in s.values()), s
        sess = out / "2026-01-01_00-00-00"
        assert (sess / "index.html").exists() and (out / "index.html").exists()
        assert "names agree" in (sess / "index.html").read_text()
        assert {p.name for p in (sess / "node112_notch60").glob("*.png")} >= {"csd_col0.png", "csd_col1.png", "depth_mean.png"}
        # the notch removes the mains common mode of the raw node
        sd = {k.split(" · ", 1)[1]: v["trial_sd_uV"] for k, v in s.items()}
        assert sd["node 112 · notch 60 Hz"] < 0.5 * sd["node 112 · unfiltered"], sd


@test
def detection_methods_find_ripples_and_theta():
    from ephys_analyses import detection_methods as dm
    with tempfile.TemporaryDirectory() as d:
        rip = 2.0 + 1.3 * np.arange(20)
        sess = synthetic.make_session(Path(d), dur_s=30.0, ripples_s=rip, nodes=((110, True),))
        out = Path(d) / "out"; out.mkdir()
        s = dm.run({"recording": str(sess / "Record Node 110")}, out)
        assert abs(s["ripples"]["n"] - 20) <= 2, s
        assert s["theta"]["n"] >= 1


@test
def notebook_templates_run():
    """The hand-written notebook templates, filled with a synthetic config and run as scripts (cell by cell, in order)."""
    import os
    import subprocess
    import tomllib  # noqa: F401
    root = HERE.parent
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        loop, _ = closed_loop_session(d / "loop")
        a = saline_session(d / "sal" / "A", "2026-01-01_00-00-00")
        b = saline_session(d / "sal" / "B", "2026-01-01_00-10-00", trig_ms=5.0, seed=1, trig_line=8)
        stims = 1.0 + 1.5 * np.arange(8)
        synthetic.make_session(d / "stim", dur_s=14.0, stim_s=stims, stim_pulse_ms=10.0)
        base = '{stream = "Rhythm Data-B", show = "CH1", audio = ["Intan RHD USB", 3], trigger = ["Ripple Detector", 1], stim = ["Intan RHD USB", 2]}'
        cfgs = {
            "event_aligned": f'recording = "{loop}"\n[events]\nttl_line = 1\n[cut]\nchannel = "CH20"\npre_ms = 20.0\npost_ms = 50.0\n'
                             f'[latency]\nref_line = 0\n[chain]\naudio_line = 2\ntrig_line = 0\nstim_line = 1\n[detector_input]\nchannel = "CH20"\n',
            "latency_comparison": f'group_keys = []\nsessions = [{{label = "a", path = "{a}", stream = "Rhythm Data-B", show = "CH1", '
                                  f'audio = ["Intan RHD USB", 3], trigger = ["Ripple Detector", 1], stim = ["Intan RHD USB", 2]}}]\n',
            "latency_session": f'session = "{a}"\n',
            "latency_compare": f'base = "{d / "sal"}"\nfolders = ["A"]\ngroup_keys = ["os"]\n',
            "latency_head_to_head": f'base = "{d / "sal"}"\npairs = [["A", "B"]]\n[conditions]\nA = [3, 1, 2]\nB = [3, 1, 8]\n[colors]\nA = "C0"\nB = "C1"\n',
            "latency_paper_figures": f'base = "{d / "sal"}"\n[recordings]\nA = [3, 1, 2]\nB = [3, 1, 8]\n[labels]\nA = "a"\nB = "b"\n'
                                     f'[colors]\nA = "C0"\nB = "C1"\n[[figures]]\nname = "f"\npairs = [["A", "B"]]\n',
            "ttl_vs_signal": f'thr_uv = 300.0\nsessions = [{{label = "a", path = "{a}", stream = "Rhythm Data-B", channel = "CH1", '
                             f'din = ["Intan RHD USB", 3], trg = ["Intan RHD USB", 2]}}]\n',
            "stim_response": f'data = "{d / "stim"}"\nnodes = [102]\npost_ms = 200.0\nn_random = 3\n',
            "detection_methods": f'recording = "{d / "stim" / "2026-01-01_00-00-00" / "Record Node 102"}"\n',
        }
        assert base
        env = dict(os.environ, MPLBACKEND="Agg", EPHYS_OUTPUT=str(d / "out"))
        for name, body in cfgs.items():
            cfg_path = d / f"{name}.toml"
            cfg_path.write_text(f'analysis = "{name}"\ntitle = "test"\n' + body)
            src = (root / "notebooks" / "templates" / f"{name}.py").read_text().replace("{{config}}", str(cfg_path))
            src = src.replace("{{title}}", "test").replace("{{notes}}", "")
            script = d / f"run_{name}.py"
            script.write_text(src)
            r = subprocess.run([sys.executable, str(script)], cwd=root, env=env, capture_output=True, text=True, timeout=900)
            assert r.returncode == 0, f"{name} template failed:\n{r.stderr[-3000:]}"


def main(argv):
    pattern = argv[1] if len(argv) > 1 else ""
    failed = 0
    run = [fn for fn in TESTS if pattern in fn.__name__]
    for fn in run:
        try:
            fn()
            print(f"ok    {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(run) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
