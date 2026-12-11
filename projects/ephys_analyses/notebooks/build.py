"""Writes one demonstration notebook per config: notebooks/<analysis>/<run>.ipynb.

Each analysis has a template in notebooks/templates/<analysis>.py, cells separated by '# %% [markdown]' and '# %%'.
The placeholders {{config}}, {{title}} and {{notes}} are filled from the config. The notebook calls the analysis'
own functions step by step, so it runs exactly the code `python -m ephys_analyses run` runs.

    python notebooks/build.py                      # every analysis
    python notebooks/build.py event_aligned        # one analysis
    python notebooks/build.py --execute            # and run them (needs the data drive; outputs saved in place)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATES = HERE / "templates"


def cells_of(src: str) -> list[dict]:
    cells, kind, buf = [], None, []

    def flush():
        text = "\n".join(buf).strip("\n")
        if kind is not None and text.strip():
            if kind == "markdown":
                text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
                cells.append({"cell_type": "markdown", "metadata": {}, "source": text})
            else:
                cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text})

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def notebook(template: str, cfg_path: Path) -> dict:
    cfg = tomllib.loads(cfg_path.read_text())
    rel = cfg_path.relative_to(ROOT).as_posix()
    src = (template.replace("{{config}}", rel).replace("{{title}}", cfg.get("title", cfg_path.stem))
           .replace("{{notes}}", "\n# ".join((cfg.get("notes") or "").splitlines())))
    return {"cells": cells_of(src), "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analyses", nargs="*")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args(argv)
    names = a.analyses or sorted(p.stem for p in TEMPLATES.glob("*.py"))
    written = []
    for name in names:
        template = (TEMPLATES / f"{name}.py").read_text()
        for cfg_path in sorted((ROOT / "configs" / name).glob("*.toml")):
            out = HERE / name / f"{cfg_path.stem}.ipynb"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(notebook(template, cfg_path), indent=1, ensure_ascii=False))
            written.append(out)
    print(f"wrote {len(written)} notebook(s)")
    if a.execute:
        for nb in written:
            print("executing", nb.relative_to(ROOT))
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                            "--ExecutePreprocessor.timeout=3600", str(nb)], check=False)


if __name__ == "__main__":
    main()
