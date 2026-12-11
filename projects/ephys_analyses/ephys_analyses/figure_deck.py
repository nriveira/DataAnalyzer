"""A PowerPoint deck of saved figures on PowerPoint's default template (Office theme and fonts, 16:9): a title slide, a
section header per analysis run, then one slide per figure with only its title, the figure as large as the slide allows
and the run and file in the speaker notes.

    python -m ephys_analyses collect latency --to output/latency_figures
    uv run --with python-pptx --with pillow --with matplotlib --with numpy --with scipy \\
        python -m ephys_analyses.figure_deck --latency output/latency_figures/png --swr -o output/latency_figures/latency_and_swr_figures.pptx

Latency: the <analysis>__<run>__<file>.png names `collect` writes, one section per run, titled from
configs/<analysis>/<run>.toml. SWR: the figures of every swr_analysis/analyses/<run>/output/ (title from its config.toml),
in the order its notebook makes them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import tomllib
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SWR_ROOT = ROOT / "swr_analysis" / "analyses"
LATENCY_ORDER = ["latency_session", "latency_compare", "latency_comparison", "latency_head_to_head", "latency_paper_figures"]

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.5)

# figure names as headlines; anything not listed is the file name, humanised
NAMES = {
    # latency
    "raw_aligned": "Raw traces aligned on the input pulse", "trials": "Every trial, stage by stage",
    "histograms": "Latency histograms", "over_session": "Latency over the session", "against_ttl": "Signal-measured vs TTL latency",
    "distributions": "Latency distributions per session", "cdfs": "Cumulative distributions", "stim_sessions": "Stimulation sessions: raw traces",
    "detector_input": "What the detector's input showed", "stages": "Latency per stage", "detector_saw": "The detector's view of the input",
    "grid": "The stimulator's 10 ms trigger grid", "comparisons": "Head-to-head comparisons", "cdfs_full": "Full latency, cumulative",
    "stability": "Stability across the session", "raw_input": "Raw input pulses",
    "figure1_cdfs": "Figure 1: cumulative distributions", "figure1_histograms": "Figure 1: histograms",
    "figure2_cdf": "Figure 2: cumulative distribution", "figure2_histogram": "Figure 2: histogram",
    "all_three_histogram": "Full latency: all three setups", "all_three_cdf": "Full latency: all three setups, cumulative",
    "pairwise_histograms": "Full latency: each pair of setups", "pairwise_cdfs": "Full latency: each pair of setups, cumulative",
    # SWR
    "detectors_explained": "The offline detection algorithms", "depth_profiles": "Ripple and sharp-wave depth profiles",
    "envelope_detection_channel": "Ripple envelope on the online contact", "envelope_layer": "Ripple envelope in the layer",
    "lfp_compare": "LFP and CSD around the stimulus", "features_vs_current": "Ripple features against the current",
    "offline_swr_vs_current": "Offline SWRs (≥ 3 methods) against the current", "stim_timing": "Ripple and sharp-wave timing vs the stimulus",
    "online_offline_bars": "Online vs offline detections", "online_offline_diagram_B": "Online vs NSS 150–250 Hz",
    "online_offline_diagram_consensus3": "Online vs SWRs found by ≥ 3 methods", "stim_raw_average": "Mean raw signal after the stimulus",
    "stim_response": "Stimulus-evoked response", "poststim_csd_profiles": "What the stimulus added (CSD)",
    "units": "Sorted units", "units_rates_peth": "Unit rates and PETHs", "poststim_summary": "Unit firing after the stimulus, all units",
}
SWR_ORDER = ["detectors_explained", "depth_profiles", "envelope_detection_channel", "envelope_layer", "lfp_compare",
             "features_vs_current", "offline_swr_vs_current", "stim_timing", "online_offline_bars", "online_offline_diagram_B",
             "online_offline_diagram_consensus3", "stim_raw_average", "stim_response", "poststim_csd_profiles", "units",
             "units_rates_peth"]


def headline(stem: str) -> str:
    nss = stem.endswith("_nss")
    base = stem[:-4] if nss else stem
    base = re.sub(r"^\d+_", "", base)
    if base in NAMES:
        s = NAMES[base]
    elif m := re.fullmatch(r"unit_(\d+)_(characteristics|poststim)", base):
        s = f"Unit {m[1]}: " + ("waveform, ISI and rate per session" if m[2] == "characteristics" else "firing around the detections")
    elif m := re.fullmatch(r"ripples_raw_all_sessions_(\d+)", base):
        s = f"Example ripples, raw, every session ({m[1]})"
    elif m := re.fullmatch(r"pooled_(.+)", base):
        s = "Pooled by " + m[1].replace("_", " ").replace("os ", "OS · ").replace("Intan RHD USB", "Intan").replace("buffer size", "buffer size")
    else:
        s = base.replace("_", " ")
        s = re.sub(r"\b(ttl|cdfs?|lfp|swr|os)\b", lambda k: k[1].upper().replace("CDFS", "CDFs"), s, flags=re.I)
        s = s[:1].upper() + s[1:]
    return s + (" (NSS-confirmed only)" if nss else "")


def config_title(p: Path, default: str) -> str:
    try:
        return tomllib.loads(p.read_text()).get("title") or default
    except (OSError, tomllib.TOMLDecodeError):
        return default


# ------------------------------------------------------------------ sections

def latency_sections(folder: Path) -> list[dict]:
    groups: dict[tuple[str, str], list[Path]] = {}
    for f in sorted(folder.glob("*.png")):
        parts = f.stem.split("__")
        if len(parts) == 3:
            groups.setdefault((parts[0], parts[1]), []).append(f)
    out = []
    for a, r in sorted(groups, key=lambda k: (LATENCY_ORDER.index(k[0]) if k[0] in LATENCY_ORDER else 99, k[1])):
        title = config_title(ROOT / "configs" / a / f"{r}.toml", r)
        kind = lambda f: (re.sub(r"_(histograms?|cdfs?)$", "", f.stem), "cdf" in f.stem.rsplit("_", 1)[-1])   # histogram before CDF
        figs = [(f, headline(f.stem.split("__")[2])) for f in sorted(groups[a, r], key=kind)]
        out.append(dict(part="Latency", kicker=f"LATENCY · {r.replace('_', ' ').upper()}", title=title, sub=f"{a} / {r}", figures=figs))
    return out


def swr_sections() -> list[dict]:
    out = []
    for d in sorted(p for p in SWR_ROOT.iterdir() if (p / "output").is_dir()):
        o = d / "output"
        figs = []
        for name in SWR_ORDER:
            for suffix in ("", "_nss"):
                f = o / f"{name}{suffix}.png"
                if f.exists():
                    figs.append(f)
        figs += sorted((o / "examples").glob("ripples_raw_all_sessions_*.png"))
        units = o / "units"
        ids = sorted({int(m[1]) for f in units.glob("unit_*_characteristics.png") if (m := re.match(r"unit_(\d+)_", f.name))})
        for u in ids:
            figs += [f for f in (units / f"unit_{u}_characteristics.png", units / f"unit_{u}_poststim.png") if f.exists()]
        figs += [f for f in (units / "poststim_summary.png",) if f.exists()]
        title = config_title(d / "config.toml", d.name)
        date = re.search(r"(\d{4})(\d{2})(\d{2})", d.name)
        kicker = "SWR · U1 " + (f"{date[2]}-{date[3]}" if date else d.name)
        out.append(dict(part="Sharp-wave ripples", kicker=kicker, title=title, sub=f"swr_analysis/analyses/{d.name}",
                        figures=[(f, headline(f.stem)) for f in figs]))
    return out


# ------------------------------------------------------------------ slides
# PowerPoint's default template (Office theme, its own fonts) at 16:9; slides carry only a title and the figure.

def _place(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = Emu(int(x)), Emu(int(y)), Emu(int(w)), Emu(int(h))


def _title(slide, text, x, y, w, h, size=None):
    t = slide.shapes.title
    _place(t, x, y, w, h)
    t.text = text
    if size:
        for par in t.text_frame.paragraphs:
            for r in par.runs:
                r.font.size = Pt(size)
    return t


def title_slide(prs, title, subtitle):
    s = prs.slides.add_slide(prs.slide_layouts[0])
    _title(s, title, M, Inches(2.2), W - 2 * M, Inches(1.5))
    sub = s.placeholders[1]
    _place(sub, M, Inches(3.9), W - 2 * M, Inches(1.2))
    sub.text = subtitle


def section_slide(prs, sec):
    s = prs.slides.add_slide(prs.slide_layouts[2])          # Section Header
    _title(s, sec["title"], M, Inches(2.6), W - 2 * M, Inches(1.6))
    body = s.placeholders[1]
    _place(body, M, Inches(4.3), W - 2 * M, Inches(0.8))
    body.text = f"{len(sec['figures'])} figures · {sec['sub']}"


def figure_slide(prs, sec, path, head):
    s = prs.slides.add_slide(prs.slide_layouts[5])          # Title Only
    _title(s, head, M, Inches(0.15), W - 2 * M, Inches(0.75), size=26)
    top, bottom = Inches(1.0), H - Inches(0.15)
    bw, bh = W - 2 * Inches(0.25), bottom - top
    with Image.open(path) as im:
        iw, ih = im.size
    k = min(bw / iw, bh / ih)
    pw, ph = int(iw * k), int(ih * k)
    pic = s.shapes.add_picture(str(path), Emu(int((W - pw) / 2)), Emu(int(top + (bh - ph) / 2)), Emu(pw), Emu(ph))
    pic.name = head
    pic._element.nvPicPr.cNvPr.set("descr", f"{head} — {sec['title']}")
    s.notes_slide.notes_text_frame.text = f"{sec['title']}\n{path.name}"


def build(sections: list[dict], out: Path, title: str, subtitle: str) -> int:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    title_slide(prs, title, subtitle)
    n = 0
    for sec in sections:
        section_slide(prs, sec)
        for path, head in sec["figures"]:
            figure_slide(prs, sec, path, head)
            n += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"{out}: {len(prs.slides)} slides, {n} figures in {len(sections)} sections")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latency", type=Path, help="a folder of <analysis>__<run>__<file>.png (from `collect latency`)")
    ap.add_argument("--swr", action="store_true", help="add every swr_analysis/analyses/<run>/output/")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--title", default="Closed-Loop Latency & Sharp-Wave Ripples")
    a = ap.parse_args(argv)
    sections = (latency_sections(a.latency) if a.latency else []) + (swr_sections() if a.swr else [])
    return build(sections, a.out, a.title, f"{len(sections)} analyses · {dt.date.today():%b %-d, %Y}")


if __name__ == "__main__":
    raise SystemExit(main())
