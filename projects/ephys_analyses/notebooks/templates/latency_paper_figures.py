# %% [markdown]
# # {{title}}
#
# {{notes}}

# %%
import sys
from pathlib import Path
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "ephys_analyses").is_dir())
sys.path.insert(0, str(ROOT))
from ephys_analyses import config
from ephys_analyses import latency_paper_figures as lpf

cfg = config.load(ROOT / "{{config}}")
OUT = config.output_dir(cfg)          # the PDF / SVG / PNG files go here
FULL = lpf.full_latencies(cfg)
P = lpf.Panels(FULL, cfg)

# %% [markdown]
# ## The figures
#
# Each [[figures]] entry of the config, as histograms (bins of one sample or wider, the x axis cut at the 99.5th percentile with
# the trials beyond counted, the means dashed) and as cumulative distributions, saved as PDF, SVG and PNG at printed size.

# %%
for spec in cfg["figures"]:
    for a, b in spec["pairs"]:
        print(f"{b} − {a}: {P.diff((a, b)):+.2f} ms")
    for kind, suffix in (("hist", "histograms"), ("cdf", "cdfs")):
        fig = lpf.figure(P, spec, kind)
        lpf.save_all(fig, OUT, f"{spec['name']}_{suffix}")
