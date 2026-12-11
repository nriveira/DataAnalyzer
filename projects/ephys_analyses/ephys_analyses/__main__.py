"""Command line.

    python -m ephys_analyses list                                     # every analysis and its configs
    python -m ephys_analyses run configs/event_aligned/<run>.toml     # figures + summary.json in output/<analysis>/<run>/
    python -m ephys_analyses run event_aligned                        # every config of one analysis
    python -m ephys_analyses run all                                  # everything (needs the data drive)
    python -m ephys_analyses run latency_session ... --formats png svg   # figures in several formats
    python -m ephys_analyses collect latency --to output/latency_figures  # every figure of the analyses whose name starts
                                                                      # with "latency", one folder per format
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from . import config

ANALYSES = ["event_aligned", "latency_session", "latency_compare", "latency_comparison", "latency_head_to_head",
            "latency_paper_figures", "ttl_vs_signal", "detection_methods", "stim_response", "swr_events", "raw_events",
            "swr_methods", "theta_swr", "where_am_i", "where_in_hippocampus", "theta_csd"]


def module_of(analysis: str):
    return importlib.import_module(f"ephys_analyses.{analysis}")


def run_one(path: Path) -> bool:
    cfg = config.load(path)
    out = config.output_dir(cfg)
    print(f"\n=== {cfg['_analysis']} / {cfg['_name']} -> {out}")
    try:
        module_of(cfg["_analysis"]).run(cfg, out)
        return True
    except (Exception, SystemExit):
        traceback.print_exc()
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("what", nargs="+", help="config files, analysis names, or 'all'")
    r.add_argument("--formats", nargs="+", help="figure formats for every saved figure (default png)")
    c = sub.add_parser("collect", help="copy the saved figures of some analyses into <to>/<format>/")
    c.add_argument("prefix", help="analyses whose name starts with this (e.g. latency)")
    c.add_argument("--to", required=True, type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "collect":
        return collect(a.prefix, a.to)
    if getattr(a, "formats", None):
        os.environ["EPHYS_FIG_FORMATS"] = ",".join(a.formats)     # read by common.py when it is first imported

    if a.cmd == "list":
        for name in ANALYSES:
            runs = config.configs_of(name)
            print(f"{name:24s} {len(runs):3d} run(s)" + (f": {', '.join(p.stem for p in runs[:4])}{' …' if len(runs) > 4 else ''}" if runs else ""))
        return 0

    paths = []
    for w in a.what:
        if w == "all":
            paths += [p for n in ANALYSES for p in config.configs_of(n)]
        elif w in ANALYSES:
            paths += config.configs_of(w)
        else:
            paths.append(Path(w))
    failed = [p for p in paths if not run_one(p)]
    print(f"\n{len(paths) - len(failed)} of {len(paths)} run(s) finished" + (f"; failed: {', '.join(p.stem for p in failed)}" if failed else ""))
    return 1 if failed else 0


def collect(prefix: str, to: Path) -> int:
    """<output>/<analysis>/<run>/<file>.<ext> -> <to>/<ext>/<analysis>__<run>__<file>.<ext> for every analysis starting
    with prefix; the folder is emptied first so it holds exactly the current figures."""
    root = config.OUTPUT
    if to.exists():
        shutil.rmtree(to)
    n = 0
    for name in ANALYSES:
        if not name.startswith(prefix) or not (root / name).is_dir():
            continue
        for f in sorted((root / name).glob("*/*")):
            ext = f.suffix.lstrip(".").lower()
            if ext in ("png", "svg", "pdf"):
                d = to / ext
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, d / f"{name}__{f.parent.name}__{f.name}")
                n += 1
    print(f"{n} figure files -> {to}: " + ", ".join(f"{d.name} {len(list(d.iterdir()))}" for d in sorted(to.iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
