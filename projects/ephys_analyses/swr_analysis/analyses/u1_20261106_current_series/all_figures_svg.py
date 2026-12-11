"""Every figure of current_series.ipynb as SVG, in output/svg/ (same names and subfolders as the PNGs in output/), and every
panel of every figure as its own SVG in output/svg/<figure>_panels/, so the panels can be arranged freely.

Runs the notebook's own code cells (taken from build_notebook.py, so nothing is copied that could drift), with savefig sending
each figure to output/svg/ instead. The PNGs in output/ are left as they are; the per-detection browser pages (section 7) are
skipped. In the SVGs, heat maps and dense traces (single trials, raw traces at 30 kHz) are embedded as 300 dpi images and
everything else (means, axes, text) stays vector; text stays editable text.

    python all_figures_svg.py              # from this folder or anywhere; needs the data drive
"""
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh, PolyCollection
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
SVG = OUT / "svg"
DENSE_POINTS = 4000        # a line with more points than this is drawn as an image (raw 30 kHz traces, single trials)
DENSE_LINES = 60           # ... and so is every line of a panel with more lines than this

_savefig = Figure.savefig


def _rasterize_heavy(fig):
    for ax in fig.axes:
        for art in [*ax.images, *ax.collections]:
            if isinstance(art, (AxesImage, QuadMesh)):
                art.set_rasterized(True)
        lines = ax.get_lines()
        many = len(lines) > DENSE_LINES
        for ln in lines:
            if many or len(ln.get_xdata()) > DENSE_POINTS:
                ln.set_rasterized(True)
        for art in ax.collections:          # fill_between bands of raw traces
            if isinstance(art, PolyCollection) and sum(len(p.vertices) for p in art.get_paths()) > 2 * DENSE_POINTS:
                art.set_rasterized(True)


def _slug(text):
    keep = "".join(c if c.isalnum() else "_" for c in text.split("\n")[0].strip())
    return "_".join(w for w in keep.split("_") if w)[:40]


def save_panels(fig, path: Path):
    """Each panel (axes, with its colour bar) of fig as its own SVG in <stem>_panels/, the other panels hidden."""
    d = path.parent / f"{path.stem}_panels"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.svg"):
        old.unlink()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    cbars = {}
    for ax in fig.axes:
        cb = getattr(ax, "_colorbar", None)
        if cb is not None and getattr(cb.mappable, "axes", None) is not None:
            cbars.setdefault(cb.mappable.axes, []).append(ax)
    panels = [ax for ax in fig.axes if ax.get_visible() and ax.axison and not hasattr(ax, "_colorbar")]
    texts = [t for t in fig.texts if t.get_visible()] + ([fig._suptitle] if fig._suptitle and fig._suptitle.get_visible() else [])
    legends = [lg for lg in fig.legends if lg.get_visible()]
    vis = {a: a.get_visible() for a in fig.axes}
    for t in texts + legends:
        t.set_visible(False)
    xlab = next((a.get_xlabel() for a in panels if a.get_xlabel()), "")
    ylab = next((a.get_ylabel() for a in panels if a.get_ylabel()), "")
    for i, ax in enumerate(panels, 1):
        show = [ax] + cbars.get(ax, [])
        for a in fig.axes:
            a.set_visible(a in show)
        name = ax.get_title() or next((t.get_text() for t in ax.texts if t.get_text().strip()), "") or ax.get_ylabel()
        old = (ax.get_xlabel(), ax.get_ylabel())
        ax.tick_params(labelbottom=True, labelleft=True)       # a panel of a shared-axis grid has none of its own
        if not old[0]:
            ax.set_xlabel(xlab, fontsize=8)
        if not old[1]:
            ax.set_ylabel(ylab, fontsize=8)
        fig.canvas.draw()
        bb = Bbox.union([a.get_tightbbox(r) for a in show]).padded(4)
        _savefig(fig, d / f"{i:02d}_{_slug(name) or 'panel'}.svg", dpi=300,
                 bbox_inches=bb.transformed(fig.dpi_scale_trans.inverted()))
        ax.xaxis.label.set_text(old[0])
        ax.yaxis.label.set_text(old[1])
    for a, v in vis.items():
        a.set_visible(v)
    for t in texts + legends:
        t.set_visible(True)
    fig.canvas.draw()
    if legends:
        _savefig(fig, d / "legend.svg", bbox_inches=Bbox.union([lg.get_window_extent(r) for lg in legends])
                 .padded(4).transformed(fig.dpi_scale_trans.inverted()))


def savefig_svg(fig, fname, *args, **kw):
    """Stands in for Figure.savefig while the notebook code runs: output/<rel>.png -> output/svg/<rel>.svg (+ panels)."""
    p = Path(fname)
    try:
        rel = p.resolve().relative_to(OUT.resolve())
    except ValueError:
        rel = Path(p.name)
    path = (SVG / rel).with_suffix(".svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    _rasterize_heavy(fig)
    kw.pop("dpi", None)
    kw.pop("format", None)
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        _savefig(fig, path, *args, dpi=300, format="svg", **kw)
        save_panels(fig, path)
    print(f"  {path.relative_to(HERE)}  ({path.stat().st_size / 1e6:.1f} MB, "
          f"{len(list(path.parent.joinpath(path.stem + '_panels').glob('*.svg')))} panels)", flush=True)
    plt.close(fig)


def notebook_cells():
    src = (HERE / "build_notebook.py").read_text()
    src = src.split("SRC = r'''", 1)[1].split("'''", 1)[0]
    cells = []
    for block in src.strip().split("# %%")[1:]:
        if block.startswith(" [markdown]"):
            continue
        body = block.split("\n", 1)[1] if "\n" in block else ""
        if "write_browser" in body:                    # section 7: HTML pages, no figures
            continue
        body = body.replace('.glob("ripples_*.png")', '.glob("__keep_the_pngs__")')   # it deletes the old example PNGs
        cells.append(body)
    return cells


def main():
    os.chdir(HERE)                                     # the notebook uses Path.cwd() as its folder
    Figure.savefig = savefig_svg
    plt.show = lambda *a, **k: plt.close("all")
    ns = {"__name__": "__notebook__"}
    for k, code in enumerate(notebook_cells(), 1):
        first = next((l for l in code.splitlines() if l.strip() and not l.startswith("#")), "")
        print(f"\n--- cell {k}: {first[:90]}", flush=True)
        exec(compile(code, f"current_series cell {k}", "exec"), ns)
    Figure.savefig = _savefig
    n = sorted(SVG.rglob("*.svg"))
    print(f"\n{len([p for p in n if '_panels' not in str(p.parent)])} figures, "
          f"{len([p for p in n if '_panels' in str(p.parent)])} panel files in {SVG}")


if __name__ == "__main__":
    main()
