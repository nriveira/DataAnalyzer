"""Command line.

    python -m swr_analysis run configs/<name>.toml            # every figure, tables and an index.html in output/<name>/
    python -m swr_analysis browse configs/<name>.toml         # one event-browser page per session in output/<name>/browser/
    python -m swr_analysis run configs/<name>.toml --sessions 16:43 17:37
"""
from __future__ import annotations

import argparse
import csv
import json
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import plots as P
from .browser import write_browser
from .compare import key_of, match_online, pool
from .session import METHODS, open_session

ROOT = Path(__file__).resolve().parent.parent
FEATURES_D = [("freq_pre_hz", "ripple frequency before (Hz)"), ("freq_post_hz", "ripple frequency after (Hz)"),
              ("amp_pre_x", "peak amplitude before (× rest)"), ("amp_post_x", "amplitude 10–60 ms after (× rest)"),
              ("duration_ms", "duration, NSS event (ms)"), ("tail_ms", "detection → event end (ms)"), ("sw_uV", "sharp wave (µV)")]
FEATURES_E = [("freq_hz", "ripple frequency (Hz)"), ("amp_x", "peak amplitude (× rest)"), ("duration_ms", "duration (ms)"), ("sw_uV", "sharp wave (µV)")]


def _sessions(cfg: dict, only: list[str] | None):
    out = []
    for x in cfg["sessions"]:
        if only and x.get("label") not in only and x["folder"] not in only:
            continue
        out.append(open_session(Path(cfg["data"]["root"]) / x["folder"], cfg, x.get("label", ""), x.get("notes", ""),
                                cache_dir=ROOT / "output" / "cache", control=bool(x.get("control", False))))
    return out


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def cmd_run(cfg: dict, out: Path, only):
    S = _sessions(cfg, only)
    out.mkdir(parents=True, exist_ok=True)
    figs = []
    def save(fig, name):
        fig.savefig(out / name, dpi=110); plt.close(fig); figs.append(name)
    save(P.fig_overview(S), "overview.png")
    save(P.fig_stim_response(S), "stim_response.png")
    fig, summ = P.fig_disruption(S); save(fig, "disruption.png")
    save(P.fig_envelope_detection(S), "envelope_detection_channel.png")
    loop_all = np.concatenate([s.online.stim_latency_ms for s in S if s.online.stim_on.size])
    save(P.fig_stim_raw(S, float(np.nanmedian(loop_all)) if loop_all.size else 4.5), "stim_raw_average.png")
    tabs = [P.online_offline_table(s) for s in S]
    save(P.fig_online_offline(S, tabs), "online_vs_offline.png")
    order = ["online", "A", "B", "C", "D", "E"]
    pools = {s.label: pool(s.offline, s.online.detections) for s in S}
    allp = [c for s in S for c in pools[s.label]]
    restf = np.array([s.rest[s.at(c["t"])] for s in S for c in pools[s.label]])
    fig, _ = P.fig_combos(allp, order, restf, 5, "all sessions"); save(fig, "combinations.png")
    from .features import detection_features, event_features
    ctrl = [s.label for s in S if s.control]
    save(P.fig_feature_compare(S, [detection_features(s) for s in S], FEATURES_D, "online detections", ctrl[-1:] or None), "features_detections.png")
    save(P.fig_feature_compare(S, [event_features(s) for s in S], FEATURES_E, "every SWR found by ≥ 3 offline ripple methods", ctrl[-1:] or None), "features_events.png")
    save(P.fig_lfp_compare(S), "lfp_compare.png")
    from .features import stim_timing
    loop = np.concatenate([s.online.stim_latency_ms for s in S if s.online.stim_on.size])
    tims = [stim_timing(s, virtual_latency_ms=float(np.nanmedian(loop)) if loop.size else None) for s in S]
    save(P.fig_stim_timing(S, tims), "stim_timing.png")
    for s, t in zip(S, tims):
        _write_csv(out / f"stim_timing_{s.folder.name}.csv", [
            {"virtual_stimulus": t["virtual"], **{k: (t[k][n].item() if hasattr(t[k][n], "item") else t[k][n]) for k in t if k != "virtual"}}
            for n in range(t["stim_s"].size)])
    c = cfg["detection"]
    summary = []
    for s, tb in zip(S, tabs):
        o = s.online
        found = {m: match_online(o.detections, s.offline[m], c["match_before_ms"], c["match_after_ms"])[0] for m in "ABCDE"}
        _write_csv(out / f"online_{s.folder.name}.csv", [
            dict(n=i + 1, time_s=round(float(d - s.t[0]), 4), stimulated=bool(o.stimulated[i]),
                 latency_ms=None if not o.stimulated[i] else round(float(o.stim_latency_ms[i]), 3),
                 state="rest" if s.rest[s.at(d)] else "theta" if s.theta[s.at(d)] else "other",
                 **{f"found_{m}": bool(found[m][i] >= 0) for m in "ABCDE"}) for i, d in enumerate(o.detections)])
        _write_csv(out / f"offline_{s.folder.name}.csv", [
            dict(method=m, start_s=round(e["start"] - s.t[0], 4), peak_s=round(e["peak"] - s.t[0], 4), end_s=round(e["end"] - s.t[0], 4),
                 duration_ms=round(e["duration_ms"], 1), score=round(e["score"], 2),
                 state="rest" if s.rest[s.at(e["peak"])] else "theta" if s.theta[s.at(e["peak"])] else "other")
            for m in "ABCDE" for e in s.offline[m]])
        summary.append(dict(session=s.label, folder=s.folder.name, notes=s.notes, control=s.control, duration_s=round(s.duration, 1),
                            online=int(o.detections.size), stimuli=int(o.stim_on.size), stimulated_frac=float(o.stimulated.mean()) if o.detections.size else None,
                            latency_ms_median=float(np.nanmedian(o.stim_latency_ms)) if o.stimulated.any() else None,
                            artefact_uV=P.stim_artifact_uV(s), rest_min=round(s.rest_min, 2),
                            layer=s.lay.names[s.laminar_info["channel"]], layer_confidence=round(s.laminar_info["confidence"], 2),
                            left_out=sorted(s.bad), offline={m: dict(n=tb[m]["n"], online_found=tb[m]["online_found"], caught=tb[m]["caught"]) for m in "ABCDE"}))
    (out / "summary.json").write_text(json.dumps(dict(title=cfg.get("title", ""), methods=METHODS, sessions=summary), indent=1, default=float))
    rows = "".join(f"<tr><td>{x['session']}</td><td>{x['online']}</td><td>{x['stimuli']}</td><td>{x['artefact_uV']:.0f}</td>"
                   f"<td>{x['layer']} ({x['layer_confidence']})</td>" + "".join(f"<td>{x['offline'][m]['n']}</td>" for m in "ABCDE") +
                   f"<td><a href='browser/{x['folder']}.html'>browse</a></td></tr>" for x in summary)
    (out / "index.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>{cfg.get('title', 'SWR analysis')}</title>
<style>body{{font:14px system-ui;margin:24px;max-width:1300px}} img{{max-width:100%;border:1px solid #ddd;margin:8px 0}}
table{{border-collapse:collapse}} td,th{{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left}}</style>
<h1>{cfg.get('title', 'SWR analysis')}</h1>
<table><tr><th>session</th><th>online</th><th>stimuli</th><th>artefact µV</th><th>ripple layer</th>{''.join(f'<th>{m}</th>' for m in 'ABCDE')}<th></th></tr>{rows}</table>
<p>{'; '.join(f'{k}: {v}' for k, v in METHODS.items())}. Event browsers are written by <code>python -m swr_analysis browse</code>.</p>
{''.join(f'<h2>{f}</h2><img src="{f}">' for f in figs)}""")
    print(f"wrote {out / 'index.html'}")


def cmd_browse(cfg: dict, out: Path, only, max_events):
    for s in _sessions(cfg, only):
        p = write_browser(s, out / "browser" / f"{s.folder.name}.html", max_events=max_events)
        print(f"{s.label}: {p} ({p.stat().st_size / 1e6:.1f} MB)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="swr_analysis", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "browse"])
    ap.add_argument("config", type=Path)
    ap.add_argument("--sessions", nargs="*", help="labels or folders to include (default: all)")
    ap.add_argument("--out", type=Path, help="output folder (default: output/<config name>)")
    ap.add_argument("--max-events", type=int, default=None, help="browse: at most this many detections per session")
    a = ap.parse_args(argv)
    cfg = tomllib.load(open(a.config, "rb"))
    out = a.out or ROOT / "output" / a.config.stem
    if a.command == "run":
        cmd_run(cfg, out, a.sessions)
    else:
        cmd_browse(cfg, out, a.sessions, a.max_events)


if __name__ == "__main__":
    main()
