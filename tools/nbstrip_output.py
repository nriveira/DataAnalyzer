"""git clean filter: drop notebook outputs and execution counts, so the repository holds the code, not the figures.

    git config filter.nboutput.clean "python3 tools/nbstrip_output.py"
    git config filter.nboutput.smudge cat
(.gitattributes: *.ipynb filter=nboutput). The working copy keeps its outputs."""
import json
import sys

raw = sys.stdin.read()
try:
    nb = json.loads(raw)
except json.JSONDecodeError:
    sys.stdout.write(raw)
    raise SystemExit(0)
for c in nb.get("cells", []):
    if c.get("cell_type") == "code":
        c["outputs"] = []
        c["execution_count"] = None
    c.get("metadata", {}).pop("execution", None)
sys.stdout.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
