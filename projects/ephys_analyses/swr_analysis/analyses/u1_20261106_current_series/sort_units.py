"""Spike sorting of every session in this analysis, together (SpikeInterface + MountainSort5).

    python sort_units.py            # writes output/sorting/: units.npz, units.csv, meta.json, sorting/, analyzer/

Parameters come from the [sorting] table of config.toml when present (see swr_analysis.sorting.DEFAULTS)."""
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
from swr_analysis.session import open_session
from swr_analysis.sorting import sort_sessions

cfg = tomllib.load(open(HERE / "config.toml", "rb"))
S = [open_session(Path(cfg["data"]["root"]) / x["folder"], cfg, x["label"], x.get("notes", ""), cache_dir=PKG / "output" / "cache",
                  control=bool(x.get("control", False))) for x in cfg["sessions"]]
sort_sessions(S, HERE / "output" / "sorting", cfg.get("sorting"), progress=lambda m: print(m, flush=True))
