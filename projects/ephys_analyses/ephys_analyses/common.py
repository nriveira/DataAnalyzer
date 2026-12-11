"""Small helpers every analysis uses: recordings under a folder, figure saving, parameter merging."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import config

config.ensure_dataanalyzer()

import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def params(cfg: dict, defaults: dict, *sections: str) -> SimpleNamespace:
    """Defaults overlaid by the config: top-level keys first, then each named [section] in order."""
    out = dict(defaults)
    out.update({k: v for k, v in cfg.items() if not isinstance(v, dict) and not k.startswith("_")})
    for s in sections:
        out.update(cfg.get(s, {}))
    return SimpleNamespace(**out)


def find_recordings(root: Path, max_depth: int = 6) -> list[dict]:
    """Every structure.oebin under root (or root itself), with its session, Record Node and non-empty streams."""
    root = Path(root)
    found = []
    for oebin in sorted(root.rglob("structure.oebin")):
        rec = oebin.parent
        if len(rec.relative_to(root).parts) > max_depth:
            continue
        meta = json.loads(oebin.read_text())
        streams = []
        for c in meta.get("continuous", []):
            dat = rec / "continuous" / c["folder_name"] / "continuous.dat"
            if dat.exists() and dat.stat().st_size:
                dur = dat.stat().st_size / 2 / int(c["num_channels"]) / float(c["sample_rate"])
                streams.append({"name": c.get("stream_name") or c["folder_name"], "fs": float(c["sample_rate"]),
                                "n_channels": int(c["num_channels"]), "duration_s": dur})
        node = next((p.name for p in rec.parents if p.name.startswith("Record Node")), "")
        session = next((p for p in rec.parents if p.name.startswith("Record Node")), rec).parent
        found.append({"path": rec, "session": str(session.relative_to(root)) if root in session.parents else session.name,
                      "node": node, "streams": streams})
    return found


def print_recordings(recordings: list[dict]) -> None:
    for i, r in enumerate(recordings):
        s = ", ".join(f"{st['name']} ({st['n_channels']} ch, {st['fs'] / 1000:g} kHz, {st['duration_s']:.0f} s)"
                      for st in r["streams"])
        print(f"[{i:2d}] {r['session']:40s} {r['node']:16s} {s}")


# formats every Saver / run_steps figure is written in ($EPHYS_FIG_FORMATS="png,svg", or `run --formats png svg`)
FIG_FORMATS = tuple(f.strip() for f in __import__("os").environ.get("EPHYS_FIG_FORMATS", "png").split(",") if f.strip())


def _savefig(fig, stem: Path, dpi: int = 110) -> None:
    for ext in FIG_FORMATS:
        fig.savefig(stem.with_name(f"{stem.name}.{ext}"), dpi=dpi, bbox_inches="tight")


class Saver:
    """Saves figures as <out>/<nn>_<name>.<fmt> (each of FIG_FORMATS) in the order they are made, and collects a summary."""

    def __init__(self, out: Path | None):
        self.out, self.n, self.summary = out, 0, {}

    def fig(self, fig, name: str):
        if self.out is not None and fig is not None:
            self.n += 1
            _savefig(fig, self.out / f"{self.n:02d}_{name}")
            plt.close(fig)
        return fig

    def write(self):
        if self.out is not None:
            (self.out / "summary.json").write_text(json.dumps(self.summary, indent=1, default=_jsonable))


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


# ------------------------------------------------------------------ analyses converted from notebooks, one step per cell

def decode(v, base: Path | None = None):
    """A config value as the notebook had it: 'data:<rel>' -> a Path under the data root, 'path:<p>' -> a Path (a relative
    one is a folder under `base`, the run's output folder, created; the notebooks named folders relative to themselves),
    'py:<literal>' -> that Python literal (None, a tuple, a dict with tuple keys); lists and tables recursively."""
    if isinstance(v, str):
        if v.startswith("data:"):
            return config.data(v[5:])
        if v.startswith("path:"):
            p = Path(v[5:])
            if not p.is_absolute() and base is not None:
                p = Path(base) / p
                p.mkdir(parents=True, exist_ok=True)
            return p
        if v.startswith("py:"):
            return ast.literal_eval(v[3:])
        return v
    if isinstance(v, list):
        return [decode(x, base) for x in v]
    if isinstance(v, dict):
        return {k: decode(x, base) for k, x in v.items()}
    return v


class State(SimpleNamespace):
    """What a converted notebook's cells share: `_st._params` the decoded [params] of the config, `_st.<name>` every
    variable a step has made so far (`_st.keep(locals())` at the end of each step; `_st` because some notebooks use `S`
    themselves). The run's own attributes start with an underscore so no notebook variable (`p`, `cfg`, `out`) replaces them."""

    def __init__(self, cfg: dict, out: Path | None = None):
        super().__init__(_cfg=cfg, _params={k: decode(v, out) for k, v in cfg.get("params", {}).items()}, _out=out)

    def __getattr__(self, name):
        # a variable an earlier cell only set on some branch: None, as an unset name would have failed in the notebook
        if name.startswith("__"):
            raise AttributeError(name)
        return None

    def keep(self, names: dict) -> None:
        for k, v in names.items():
            if k != "_st" and not k.startswith("_"):
                setattr(self, k, v)


def run_steps(steps, cfg: dict, out: Path | None = None, S: State | None = None) -> dict:
    """Every step in order; after each, the figures it left open are saved as <nn>_<step>_<k>.png and closed."""
    S = S or State(cfg, out)
    saved = 0
    if out is not None:          # an earlier run's figures, numbered differently if it stopped part way
        for old in Path(out).glob("[0-9][0-9][0-9]_s[0-9][0-9]_*.png"):
            old.unlink()
    for f in steps:
        print(f"--- {f.__name__}")
        f(S)
        if out is not None:
            for k, num in enumerate(plt.get_fignums()):
                saved += 1
                _savefig(plt.figure(num), out / f"{saved:03d}_{f.__name__}_{k}")
                plt.close(num)
    return {"steps": [f.__name__ for f in steps], "figures": saved}
