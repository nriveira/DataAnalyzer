"""Closed-loop latency, paper figures (was notebooks/latency_paper_figures_1031.ipynb).

Only the full latency (input TTL pulse → stimulation trigger pulse) per trial. Each figure is a list of comparisons
(first, second) drawn as histograms and as cumulative distributions, saved as PDF, SVG and PNG at printed size
(7 pt text, fonts kept as text so they can be edited when the panels are compiled).

Config keys: `base`, `[recordings]` (name -> [input, detection, trigger] TTL lines, the recording in <base>/<name>/2026-*;
or name -> {path = "<relative to data_root>", lines = [...], and optionally measure()'s t_range, merge_ms, min_ms}
for recordings in different folders), `[labels]`, `[colors]`,
`x_label`, and `[[figures]]` (name, pairs = [[first, second], ...], optional `[figures.labels]` overriding the labels).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import common, config
from .common import plt

from dataanalyzer import io as dio, latency  # noqa: E402

SAMPLE_MS = 1000 / 30000
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "pdf.fonttype": 42, "figure.dpi": 150, "savefig.dpi": 600,
}


def full_latencies(cfg) -> dict:
    """Each input chained to the first detection after it and that to the first trigger; missed inputs left out."""
    base = config.data(cfg["base"]) if cfg.get("base") else None
    FULL = {}
    for name, spec in cfg["recordings"].items():
        if isinstance(spec, dict):       # measure() options (t_range, merge_ms, min_ms) may be given beside path and lines
            path, lines = config.data(spec["path"]), spec["lines"]
            opts = {k: (tuple(v) if isinstance(v, list) else v) for k, v in spec.items() if k in ("t_range", "merge_ms", "min_ms")}
        else:
            path, lines, opts = next(q for q in sorted((base / name).glob("2026-*")) if q.is_dir()), spec, {}
        m = latency.measure(dio.load(path), lines=tuple(lines), **opts)
        FULL[name] = m["full"][np.isfinite(m["full"])]
        print(f"{name:26s} {m['n']['input']:4d} inputs, {FULL[name].size:4d} chained, mean {FULL[name].mean():.2f} ms")
    return FULL


class Panels:
    """hist_panel / cdf_panel: both recordings of a pair in one axis, the x axis cut at the 99.5th percentile with the
    trials beyond counted, the means dashed and their difference (second − first) written in."""

    def __init__(self, FULL, cfg):
        self.FULL, self.labels, self.colors = FULL, cfg["labels"], cfg["colors"]
        self.x_label = cfg.get("x_label", "Input TTL pulse → stimulation trigger pulse (ms)")

    def diff(self, pair):
        return self.FULL[pair[1]].mean() - self.FULL[pair[0]].mean()

    def diff_text(self, pair):
        if len(pair) > 2:                  # three or more recordings in one panel: each mean ± SD instead of one difference
            return "\n".join(f"{self.labels[n]}: {self.FULL[n].mean():.2f} ± {self.FULL[n].std():.2f} ms" for n in pair)
        return f"Δ mean = {round(self.diff(pair), 2) + 0.0:+.2f} ms"

    def legend_label(self, name, labels=None):
        return f"{(labels or self.labels)[name]} (n = {self.FULL[name].size})"

    def x_limit(self, pair):
        return np.percentile(np.concatenate([self.FULL[n] for n in pair]), 99.5) * 1.05

    def beyond_text(self, pair, xmax):
        n = sum(int((self.FULL[name] > xmax).sum()) for name in pair)
        return f"\n{n} trial{'s' * (n != 1)} > {xmax:.1f} ms not shown" if n else ""

    @staticmethod
    def outside_legend(ax):
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)

    def hist_panel(self, ax, pair, labels=None, max_bins=80):
        xmax = self.x_limit(pair)
        step = max(SAMPLE_MS, xmax / max_bins)
        edges = np.arange(0, xmax + step, step)
        for name in pair:
            v = self.FULL[name][self.FULL[name] <= edges[-1]]
            ax.hist(v, bins=edges, histtype="stepfilled", color=self.colors[name], alpha=0.35, lw=0)
            ax.hist(v, bins=edges, histtype="step", color=self.colors[name], lw=0.8, label=self.legend_label(name, labels))
        ax.set_xlim(0, edges[-1])
        top = ax.get_ylim()[1]
        ax.set_ylim(0, top * 1.3)
        for name in pair:
            ax.plot([self.FULL[name].mean()] * 2, [0, top * 1.02], color=self.colors[name], ls="--", lw=0.8)
        ax.set_xlabel(self.x_label)
        ax.set_ylabel("Trials")
        ax.text(0.98, 0.97, self.diff_text(pair) + self.beyond_text(pair, edges[-1]), transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5)
        self.outside_legend(ax)

    def cdf_panel(self, ax, pair, labels=None):
        xmax = self.x_limit(pair)
        for name in pair:
            x = np.sort(self.FULL[name])
            ax.step(np.r_[0, x, xmax], np.r_[0, np.arange(1, x.size + 1) / x.size, 1], where="post",
                    color=self.colors[name], lw=1.1, label=self.legend_label(name, labels))
            ax.axvline(self.FULL[name].mean(), color=self.colors[name], ls="--", lw=0.8)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(self.x_label)
        ax.set_ylabel("Cumulative fraction of trials")
        self.outside_legend(ax)
        ax.text(0.98, 0.04, self.diff_text(pair) + self.beyond_text(pair, xmax), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5)


def panel_letters(axes):
    for letter, ax in zip("abcdefgh", axes):
        ax.text(-0.16, 1.0, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def figure(P: Panels, spec: dict, kind: str):
    """One figure of the config's [[figures]] as histograms (kind='hist') or CDFs (kind='cdf')."""
    pairs = [tuple(x) for x in spec["pairs"]]
    labels = spec.get("labels")
    with plt.rc_context(STYLE):
        size = spec.get("size_in") or ([3.5, 2.6] if len(pairs) == 1 else [7.1, 2.6])     # printed size, inches
        fig, axes = plt.subplots(1, len(pairs), figsize=tuple(size), constrained_layout=True, squeeze=False)
        for ax, pair in zip(axes[0], pairs):
            (P.hist_panel if kind == "hist" else P.cdf_panel)(ax, pair, labels)
        if len(pairs) > 1:
            panel_letters(axes[0])
    return fig


def save_all(fig, out: Path, name: str):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    print("saved", out / name, "(.pdf .svg .png)")


def run(cfg: dict, out: Path | None = None) -> dict:
    FULL = full_latencies(cfg)
    P = Panels(FULL, cfg)
    summary = {}
    for spec in cfg["figures"]:
        for pair in spec["pairs"]:
            if len(pair) != 2:
                continue
            a, b = pair
            d = P.diff((a, b))
            summary[f"{b} − {a}"] = float(d)
            print(f"{b} − {a}: {d:+.2f} ms")
        for kind, suffix in (("hist", "histograms" if len(spec["pairs"]) > 1 else "histogram"),
                             ("cdf", "cdfs" if len(spec["pairs"]) > 1 else "cdf")):
            fig = figure(P, spec, kind)
            if out is not None:
                save_all(fig, out, f"{spec['name']}_{suffix}")
                plt.close(fig)
    save = common.Saver(out)
    save.summary = {"mean_differences_ms": summary}
    save.write()
    return save.summary
