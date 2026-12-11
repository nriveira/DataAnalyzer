"""Section 5 of current_series.ipynb ("What the stimulus adds to the LFP") as SVG, in output/svg/.
Same sessions, config and plotting functions as the notebook. Run from this folder:  python stim_response_svg.py"""
import sys, tomllib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh
from matplotlib.image import AxesImage

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
from swr_analysis import plots as P
from swr_analysis.session import open_session

plt.rcParams.update({"svg.fonttype": "none"})        # text stays editable text in Illustrator / Inkscape
cfg = tomllib.load(open(HERE / "config.toml", "rb"))
OUT = HERE / "output" / "svg"; OUT.mkdir(parents=True, exist_ok=True)
S = [open_session(Path(cfg["data"]["root"]) / x["folder"], cfg, x["label"], x.get("notes", ""), cache_dir=PKG / "output" / "cache",
                  control=bool(x.get("control", False))) for x in cfg["sessions"]]
CUR = [float(x["current_uA"]) for x in cfg["sessions"]]
LOOP = float(np.nanmedian(np.concatenate([s.online.stim_latency_ms for s in S if s.online.stim_on.size])))
print(f"loop latency {LOOP:.2f} ms")


def save(fig, name):
    # heat maps (pcolormesh / imshow) as embedded 300 dpi images, everything else (lines, text, axes) as vectors:
    # stored as vector cells, stim_response.svg alone is 68 MB
    for ax in fig.axes:
        for art in [*ax.collections, *ax.images]:
            if isinstance(art, (QuadMesh, AxesImage)):
                art.set_rasterized(True)
    fig.savefig(OUT / f"{name}.svg", dpi=300)
    plt.close(fig)
    print("  ", OUT / f"{name}.svg")


save(P.fig_stim_raw(S, LOOP), "stim_raw_average")
save(P.fig_stim_response(S), "stim_response")
for nss, suf in ((False, ""), (True, "_nss")):
    save(P.fig_lfp_compare(S, nss_only=nss), f"lfp_compare{suf}")
save(P.fig_poststim_csd_profiles(S, CUR, LOOP), "poststim_csd_profiles")
