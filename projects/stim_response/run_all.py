"""Every figure of stim_response.py for one session, for every node × filter variant, plus an
overview page (output/<session>/index.html) that shows them side by side.

    python projects/stim_response/run_all.py              # session 1 of 20261102StimTesting (14:11)
    python projects/stim_response/run_all.py --index 3
    python projects/stim_response/run_all.py --all        # every session + output/index.html
    python projects/stim_response/run_all.py --all --post-ms 250   # same, -50 to +250 ms, in output_post250ms/

Variants: Record Node 102 (Channel Map + common average reference) and 112 (raw), each unfiltered,
notched at 60 Hz (+ harmonics to 300 Hz) and low-passed at 300 Hz. A session without node 112 gets
only the node 102 rows.
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

import stim_response as sr

FILTERS = [("unfiltered", []), ("notch 60 Hz", ["--notch", "60"]), ("low-pass 300 Hz", ["--lowpass", "300"])]
NODES = [(102, "Channel Map + CAR"), (112, "raw")]
FIGURES = [("depth_mean.png", "mean by depth"), ("csd_col0.png", "CSD, column x = 0 µm"),
           ("csd_col1.png", "CSD, column x = 43 µm"), ("channels.png", "trials per channel"),
           ("trials.png", "trial images")]


def node_naming_check(out: Path) -> str | None:
    """Node 102 should be node 112 minus the average across channels, channel for channel. Match
    each node-102 channel to the raw channel it copies (correlation with raw minus average) and
    report those whose names differ: then the two nodes do not agree on which contact is which."""
    a, b = out / "node102" / "epochs.npz", out / "node112" / "epochs.npz"
    if not (a.exists() and b.exists()):
        return None
    A, B = np.load(a), np.load(b)
    names = list(A["channels"])
    if names != list(B["channels"]):
        return None
    xa = A["epochs_uV"].reshape(-1, len(names))
    xb = B["epochs_uV"] - B["epochs_uV"].mean(2, keepdims=True)
    xb = xb.reshape(-1, len(names))
    xa, xb = (xa - xa.mean(0)) / xa.std(0), (xb - xb.mean(0)) / xb.std(0)
    R = xa.T @ xb / len(xa)
    best = R.argmax(1)
    moved = [(names[i], names[j], R[i, j]) for i, j in enumerate(best) if i != j]
    if not moved:
        return f"<p>Node 102 is node 112 minus the channel average, channel for channel: the names agree.</p>"
    pairs = ", ".join(f"{a}={b}" for a, b, _ in moved)
    return (f"<p style='color:#a33'><b>Channel names disagree between the nodes.</b> {len(moved)} of {len(names)} "
            f"node-102 channels are an exact copy (r ≥ {min(r for *_, r in moved):.3f}) of a <i>differently named</i> "
            f"raw channel (node-102 name = node-112 name): {pairs}. One node's depth order is therefore wrong; "
            f"until it is known which, the depth plots and CSDs of the two nodes are not comparable.</p>")


STYLE = ("<style>body{font:14px system-ui;margin:16px;background:#fff;color:#222}"
         "table{border-collapse:collapse}td,th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:left}"
         "section{margin:28px 0}figure{display:inline-block;margin:0 8px 8px 0;vertical-align:top}"
         "img{width:560px;border:1px solid #ddd}figcaption{font-size:12px;color:#555}"
         "nav a{margin-right:12px}</style>")
NOTE_CHANCE = ("<p style='font-size:12px;color:#555'>channels above chance = the mean after 2 ms has a larger RMS "
               "than 95 % of means of as many trials at random times (expected by chance: ~1.6 of 32).</p>")


def output_root(post_ms: float) -> Path:
    """output/ for the standard window, output_post<N>ms/ for any other, so windows do not overwrite each other."""
    return sr.HERE / ("output" if post_ms == sr.POST_MS else f"output_post{post_ms:g}ms")


def run_session(session: Path, bad: str = "", post_ms: float = sr.POST_MS) -> list:
    """Every node × filter variant of one session, and its overview page. Returns the table rows."""
    rows = []
    for node, what in NODES:
        if not (session / f"Record Node {node}").is_dir():
            continue
        for fname, extra in FILTERS:
            print(f"\n=== {session.name}: node {node} ({what}), {fname} ===")
            r = sr.main([str(session), "--node", str(node), "--bad", bad, "--post-ms", str(post_ms),
                         "--out", str(output_root(post_ms)), *extra])
            rows.append((node, what, fname, r))

    out = output_root(post_ms) / session.name
    page = [f"<!doctype html><meta charset=utf-8><title>{session.name} stimulus response</title>", STYLE,
            f"<p><a href='../index.html'>← all sessions</a></p>",
            f"<h1>{html.escape(session.parent.name)} / {html.escape(session.name)}</h1>",
            "<p>Stimuli from the artefact on Record Node 102 (no TTL was recorded), used on both nodes. "
            f"Window −{sr.PRE_MS:g} to +{post_ms:g} ms, each trial minus its pre-stimulus mean. Click a figure for full size.</p>",
            "<table><tr><th>node</th><th>filter</th><th>stimuli</th><th>trial SD before stimulus</th>"
            "<th>channels above chance</th></tr>"]
    for node, what, fname, r in rows:
        page.append(f"<tr><td><a href='#{r['out'].name}'>{node} ({what})</a></td><td>{fname}</td>"
                    f"<td>{r['n_stim']}</td><td>{r['trial_sd_uV']:.0f} µV</td><td>{above(r)}</td></tr>")
    page.append("</table>" + NOTE_CHANCE)
    check = node_naming_check(out)
    if check:
        page.append(check)
        print("node naming check:", "names DISAGREE" if "disagree" in check else "names agree")
    for node, what, fname, r in rows:
        d = r["out"].name
        page.append(f"<section id='{d}'><h2>Record Node {node} ({what}) — {fname}</h2>")
        for f, cap in FIGURES:
            if (r["out"] / f).exists():
                page.append(f"<figure><a href='{d}/{f}'><img src='{d}/{f}' loading=lazy></a>"
                            f"<figcaption>{cap}</figcaption></figure>")
        page.append("</section>")
    (out / "index.html").write_text("\n".join(page))
    print(f"\noverview: {out / 'index.html'}")
    return rows


def above(r) -> str:
    return "" if r["n_above_chance"] is None else f"{r['n_above_chance']}/{r['n_channels']}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=sr.DATA_DIR)
    ap.add_argument("--index", type=int, default=1, help="which session of --data, 0 = first")
    ap.add_argument("--all", action="store_true", help="every session, plus output/index.html linking them")
    ap.add_argument("--bad", default="", help="passed on to stim_response.py")
    ap.add_argument("--post-ms", type=float, default=sr.POST_MS, help="window end after the stimulus (ms)")
    a = ap.parse_args(argv)
    sessions = sr.sessions(a.data)
    if not a.all:
        run_session(sessions[a.index], a.bad, a.post_ms)
        return

    table = []
    for s in sessions:
        table += [(s.name, *row) for row in run_session(s, a.bad, a.post_ms)]
    page = [f"<!doctype html><meta charset=utf-8><title>{a.data.name} stimulus response</title>", STYLE,
            f"<h1>{html.escape(a.data.name)}: response to stimulation, every session</h1>",
            "<p>Stimuli from the artefact on Record Node 102 (no TTL was recorded). Click a session for its figures.</p>",
            "<table><tr><th>session</th><th>node</th><th>filter</th><th>stimuli</th>"
            "<th>trial SD before stimulus</th><th>channels above chance</th></tr>"]
    for name, node, what, fname, r in table:
        page.append(f"<tr><td><a href='{name}/index.html'>{name}</a></td><td>{node} ({what})</td><td>{fname}</td>"
                    f"<td>{r['n_stim']}</td><td>{r['trial_sd_uV']:.0f} µV</td><td>{above(r)}</td></tr>")
    page.append("</table>" + NOTE_CHANCE)
    (output_root(a.post_ms) / "index.html").write_text("\n".join(page))
    print(f"\nall sessions: {output_root(a.post_ms) / 'index.html'}")


if __name__ == "__main__":
    main()
