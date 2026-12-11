"""Event-aligned responses (was notebooks/event_aligned*.ipynb).

Cuts the signal out around every pulse of one TTL line and averages it, step by step:

1. find the recordings under ``recording`` and open one stream;
2. list its TTL lines (every processor and stream, and lines only a sibling Record Node recorded);
3. turn one line into events, aligned on the rising or the falling edge (pulses that nearly touch can be merged);
4. cut one channel around each event (single trials, mean ± SD, every trial as a row), then every electrode;
5. the latency from a reference line, matched causally and one-to-one;
6. raw traces aligned on the reference line and on the event;
7. optionally the whole loop digital input → OpenEphys detection time → trigger ([chain]) and what the detector's
   input channel showed around each digital-input pulse ([detector_input]);
8. a check against the app's own ``triggered.triggered_average``.

Only the loader comes from DataAnalyzer; pairing edges, cutting and averaging are written out here.
Config keys: see ``DEFAULTS`` (top level or in [events], [cut], [latency], [raw], [chain], [detector_input]).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import common, config
from .common import plt

from dataanalyzer import io as dio  # noqa: E402

DEFAULTS = dict(
    recording="", recording_index=0, stream="",
    line_labels={},                 # display names by index in the TTL list, e.g. {"0" = "trigger"}
    # [events]
    ttl_line=0, edge="rising", merge_ms=0.0, t_range=[], t_range_from_start=False, min_width_ms=0.0,
    # [cut]
    channel="", pre_ms=250.0, post_ms=250.0, band=[], norm="baseline", base_ms=100.0, pad_ms=200.0,
    max_events=2000, scale=0.0,
    # [latency]
    ref_line=-1, ref_edge="rising", ref_merge_ms=0.0, max_lat_ms=50.0, lat_bin_ms=0.5,
    # [raw]
    raw_channel="", raw_pre_ms=5.0, raw_post_ms=25.0, raw_alpha=0.06,
    check_app=True,
)
SECTIONS = ("events", "cut", "latency", "raw")


def params(cfg: dict):
    return common.params(cfg, DEFAULTS, *SECTIONS)


# ------------------------------------------------------------------ 1. recording

def open_recording(p):
    """The recordings under p.recording, the chosen one opened (highest-rate stream unless p.stream)."""
    root = config.data(p.recording)
    recordings = common.find_recordings(root)
    if not recordings:
        raise FileNotFoundError(f"no Open Ephys recording (structure.oebin) under {root}")
    rec = recordings[p.recording_index]
    stream = p.stream or max(rec["streams"], key=lambda s: s["fs"])["name"]
    ts = dio.load(rec["path"], stream=stream)
    return recordings, rec, ts


def describe_recording(rec, ts) -> None:
    electrodes = ts.headstage_channels()
    print(rec["session"], "|", rec["node"], "|", ts.stream)
    print(f"{ts.duration:.1f} s at {ts.fs:g} Hz, t = {ts.t[0]:.3f} … {ts.t[-1]:.3f} s (acquisition clock)")
    print(f"{ts.n_channels} channels: {len(electrodes)} electrodes, aux {ts.aux_channels()}, "
          f"other {[n for n, k in zip(ts.names, ts.kinds()) if k == 'other']}")
    for w in ts.format_notes.get("warnings", []):
        print("warning:", w)
    # acquisition can drop samples: a window cut across the jump would be squeezed in time, so such trials are left out
    gaps = np.flatnonzero(np.diff(ts.t) > 1.5 / ts.fs)
    if gaps.size:
        print(f"dropped samples in {gaps.size} place(s): " + ", ".join(
            f"{ts.t[g]:.3f} s ({(ts.t[g + 1] - ts.t[g]) * 1000:.1f} ms)" for g in gaps))


# ------------------------------------------------------------------ 2. TTL lines

def ttl_lines(ts) -> list[dict]:
    return [l for l in ts.ttl if len(l["on"])]


def describe_line(line: dict) -> str:
    on, off = np.sort(line["on"]), np.sort(line["off"])
    if not on.size:
        return "no rising edges"
    k = np.searchsorted(off, on, "right")
    ok = k < off.size
    w = (off[k[ok]] - on[ok]) * 1000.0
    isi = np.diff(on)
    parts = [f"{on.size} pulses"]
    if w.size:
        parts.append(f"width {np.median(w):.3g} ms (range {w.min():.3g}–{w.max():.3g})")
    if isi.size:
        parts.append(f"interval median {np.median(isi) * 1000:.4g} ms, min {isi.min() * 1000:.3g} ms")
    parts.append(f"first {on[0]:.3f} s, last {on[-1]:.3f} s")
    return " | ".join(parts)


def labeller(lines: list[dict], p):
    """The line's display name: line_labels when it names it, else the name Open Ephys recorded."""
    labels = {int(k): v for k, v in p.line_labels.items()}

    def label(l):
        i = next((k for k, x in enumerate(lines) if x is l), None)
        return labels.get(i, l["name"])
    return label


def print_lines(lines, p) -> None:
    labels = {int(k): v for k, v in p.line_labels.items()}
    for i, l in enumerate(lines):
        shown = f" = {labels[i]}" if i in labels else ""
        print(f"[{i}] {l['name']}{shown}{'  · ' + l['node'] if l['node'] else ''}\n     {describe_line(l)}")


# ------------------------------------------------------------------ 3. events

def pulses_of(line: dict) -> np.ndarray:
    """(n, 2) array of [rising, falling] edge times; a pulse with no falling edge ends where it starts."""
    on, off = np.sort(line["on"]), np.sort(line["off"])
    k = np.searchsorted(off, on, "right")
    end = np.where(k < off.size, off[np.minimum(k, off.size - 1)], on)
    return np.column_stack([on, end])


def merge(p: np.ndarray, merge_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Pulses separated by <= merge_ms become one; returns the merged pulses and how many each holds."""
    if merge_ms <= 0 or len(p) < 2:
        return p, np.ones(len(p), int)
    out, count = [p[0].copy()], [1]
    for a, b in p[1:]:
        if a - out[-1][1] <= merge_ms / 1000.0:
            out[-1][1] = max(out[-1][1], b)
            count[-1] += 1
        else:
            out.append(np.array([a, b]))
            count.append(1)
    return np.array(out), np.array(count)


def t_range(ts, p):
    """(t0, t1) on the recording's clock, or None. An empty bound means that end of the recording."""
    if not p.t_range:
        return None
    t0, t1 = p.t_range
    off = ts.t[0] if p.t_range_from_start else 0.0
    return (ts.t[0] if t0 is None or t0 == "" else t0 + off, ts.t[-1] if t1 is None or t1 == "" else t1 + off)


def events(ts, lines, p) -> dict:
    line = lines[p.ttl_line]
    pulses, n_merged = merge(pulses_of(line), p.merge_ms)
    wide = (pulses[:, 1] - pulses[:, 0]) * 1000.0 >= p.min_width_ms
    pulses, n_merged = pulses[wide], n_merged[wide]
    tr = t_range(ts, p)
    if tr is not None:
        inside = (pulses[:, 0] >= tr[0]) & (pulses[:, 1] <= tr[1])
        pulses, n_merged = pulses[inside], n_merged[inside]
    event_t = pulses[:, 0] if p.edge == "rising" else pulses[:, 1]
    width_ms = (pulses[:, 1] - pulses[:, 0]) * 1000.0
    label = labeller(lines, p)
    print(label(line), "|", f"{len(line['on'])} pulses recorded -> {len(pulses)} events"
          + (f" after merging at {p.merge_ms:g} ms ({(n_merged > 1).sum()} merged)" if p.merge_ms > 0 else "")
          + (f", {(~wide).sum()} narrower than {p.min_width_ms:g} ms dropped" if p.min_width_ms > 0 else "")
          + (f", {len(pulses)} inside the time range" if tr is not None else ""))
    print(f"aligned on the {p.edge} edge; width median {np.median(width_ms):.3g} ms")
    return dict(line=line, pulses=pulses, n_merged=n_merged, event_t=event_t, width_ms=width_ms,
                isi=np.diff(event_t) * 1000.0, t_range=tr, label=label)


def fig_events(ts, ev, p):
    """Where the events fall, how far apart, how wide, and the first five with the pulses they hold."""
    event_t, pulses, isi = ev["event_t"], ev["pulses"], ev["isi"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 5.5), gridspec_kw={"height_ratios": [1, 1.2]})
    a = ax[0, 0]
    a.eventplot(event_t, lineoffsets=0, linelengths=0.8, linewidths=0.6, color="C0")
    a.set_xlim(ts.t[0], ts.t[-1]); a.set_yticks([]); a.set_xlabel("time (s)")
    a.set_title(f"{len(event_t)} events over the session")
    a = ax[0, 1]
    if isi.size:
        a.hist(isi, bins=np.logspace(np.log10(max(isi.min(), 1e-2)), np.log10(isi.max() * 1.01), 60), color="C0")
        a.set_xscale("log")
    a.set_xlabel("interval to next event (ms)"); a.set_ylabel("count"); a.set_title("inter-event intervals")
    a = ax[1, 0]
    a.hist(ev["width_ms"], bins=60, color="C1"); a.set_xlabel("pulse width (ms)"); a.set_ylabel("count")
    a.set_title("pulse width (rising → falling edge)")
    a = ax[1, 1]
    raw = pulses_of(ev["line"])                                   # the line as recorded, before merging
    for j, (start, end) in enumerate(pulses[:5]):
        near = raw[(raw[:, 1] >= start) & (raw[:, 0] <= end)]
        pad = max(0.25 * (end - start), 0.2e-3)
        x = np.concatenate([[start - pad], np.repeat(near.ravel(), 2), [end + pad]])
        y = np.concatenate([[0], np.tile([0, 1, 1, 0], len(near)), [0]]) * 0.8 - j
        a.plot((x - start) * 1000.0, y, color="0.3", lw=1)
        a.plot((event_t[j] - start) * 1000.0, 0.4 - j, "v", color="C3", label=f"{p.edge} edge" if j == 0 else None)
    a.set_yticks(-np.arange(min(5, len(pulses))) + 0.4, [f"#{j} at {t:.3f} s" for j, t in enumerate(pulses[:5, 0])], fontsize=8)
    a.set_xlabel("time from the event's first rising edge (ms)")
    a.legend(loc="upper right", frameon=False)
    a.set_title("first events: recorded pulses and the chosen edge")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 4. cutting

class Cutter:
    """Cuts `pre_ms` before to `post_ms` after each event (nearest sample), optionally band-passed with padding,
    leaving out events too close to an end or whose window spans dropped samples."""

    def __init__(self, ts, p):
        self.ts, self.p = ts, p
        self.fs = float(ts.fs)
        self.n_pre, self.n_post = int(round(p.pre_ms / 1000 * self.fs)), int(round(p.post_ms / 1000 * self.fs))
        self.t_ms = np.arange(-self.n_pre, self.n_post + 1) / self.fs * 1000.0
        self.sos = self.make_filter(p.band, self.fs)

    @staticmethod
    def make_filter(band, fs):
        if not band or not (band[0] or band[1]):
            return None
        lo, hi = band
        if lo and hi:
            return butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        return butter(4, lo or hi, btype="highpass" if lo else "lowpass", fs=fs, output="sos")

    def cut(self, times, names):
        """(n_events, n_channels, n_samples) snippets of `names` around `times`, and the events used."""
        ts, fs, sos = self.ts, self.fs, self.sos
        n_pre, n_post = self.n_pre, self.n_post
        pad = int(round(self.p.pad_ms / 1000 * fs)) if sos is not None else 0
        centre = np.searchsorted(ts.t, times, "left")
        centre = np.where((centre > 0) & (np.abs(ts.t[np.maximum(centre - 1, 0)] - times)
                                          < np.abs(ts.t[np.minimum(centre, ts.n - 1)] - times)),
                          centre - 1, centre)                       # nearest sample, not just the next one
        lo, hi = centre - n_pre - pad, centre + n_post + 1 + pad
        ok = np.flatnonzero((lo >= 0) & (hi <= ts.n))
        span = ts.t[hi[ok] - 1] - ts.t[lo[ok]]
        ok = ok[np.abs(span - (hi[ok] - lo[ok] - 1) / fs) < 0.5 / fs]   # no dropped samples inside the window
        out = np.empty((ok.size, len(names), n_pre + n_post + 1), np.float32)
        for j, i in enumerate(ok):
            y = ts.block(int(lo[i]), int(hi[i]), names).T           # (channels, samples), physical units
            if sos is not None:
                y = sosfiltfilt(sos, y, axis=-1)[:, pad:y.shape[1] - pad]
            out[j] = y
        return out, ok

    def normalise(self, x):
        if self.p.norm == "none":
            return x
        nb = int(min(max(round(self.p.base_ms / 1000 * self.fs), 2), self.n_pre))
        base = x[..., self.n_pre - nb:self.n_pre]
        x = x - base.mean(-1, keepdims=True)
        return x / np.maximum(base.std(-1, keepdims=True), 1e-12) if self.p.norm == "baseline_z" else x


def one_channel(ts, ev, p) -> dict:
    cutter = Cutter(ts, p)
    event_t = ev["event_t"]
    use = event_t if event_t.size <= p.max_events else \
        event_t[np.unique(np.linspace(0, event_t.size - 1, p.max_events).round().astype(int))]
    electrodes = ts.headstage_channels()
    channel = p.channel or (electrodes or ts.names)[0]
    trials, used = cutter.cut(use, [channel])
    trials = cutter.normalise(trials[:, 0])
    unit = {"baseline_z": "z (baseline)"}.get(p.norm, ts.unit(channel))
    print(f"{channel}: {len(used)} of {len(event_t)} events (the rest too near an end or across dropped samples), "
          f"window -{p.pre_ms:g}…+{p.post_ms:g} ms, band {p.band or 'as recorded'}, norm {p.norm}, unit {unit}")
    return dict(cutter=cutter, use=use, channel=channel, trials=trials, used=used, unit=unit,
                mean=trials.mean(0), sd=trials.std(0))


def fig_one_channel(ev, one, p):
    """Single trials with mean ± SD; dotted lines at the median interval to the neighbouring event."""
    trials, mean, sd, t_ms = one["trials"], one["mean"], one["sd"], one["cutter"].t_ms
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    a = ax[0]
    step = max(1, len(trials) // 100)
    a.plot(t_ms, trials[::step].T, color="0.6", lw=0.4, alpha=0.5)
    a.fill_between(t_ms, mean - sd, mean + sd, color="C0", alpha=0.25, lw=0, label="± 1 SD")
    a.plot(t_ms, mean, color="C0", lw=1.6, label=f"mean of {len(trials)}")
    a.axvline(0, color="C3", lw=1)
    if ev["isi"].size:
        for s in (-1, 1):
            a.axvline(s * np.median(ev["isi"]), color="0.3", ls=":", lw=1)
    a.set_ylabel(one["unit"]); a.legend(frameon=False, loc="upper right")
    a.set_title(f"{one['channel']} aligned on the {p.edge} edge of {ev['label'](ev['line'])}")
    a = ax[1]
    lim = np.percentile(np.abs(trials), 99)
    im = a.imshow(trials, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                  extent=[t_ms[0], t_ms[-1], len(trials), 0])
    a.axvline(0, color="k", lw=0.8)
    a.set_xlabel(f"time from {p.edge} edge (ms)"); a.set_ylabel("event #")
    fig.colorbar(im, ax=ax, label=one["unit"], shrink=0.5, pad=0.01)
    return fig


def average_all(ts, one, chunk: int = 64):
    """Every electrode, averaged per channel in running sums (a long train never needs all trials in memory)."""
    cutter = one["cutter"]
    names = ts.headstage_channels() or ts.names
    acc = acc2 = None
    n = 0
    for k in range(0, len(one["use"]), chunk):
        x, ok = cutter.cut(one["use"][k:k + chunk], names)
        if not len(ok):
            continue
        x = cutter.normalise(x).astype(np.float64)
        acc = x.sum(0) if acc is None else acc + x.sum(0)
        acc2 = (x ** 2).sum(0) if acc2 is None else acc2 + (x ** 2).sum(0)
        n += len(ok)
    m = acc / n
    return dict(names=names, avg=m, sd=np.sqrt(np.maximum(acc2 / n - m ** 2, 0)), n=n)


def fig_depth(one, allc, p):
    """Mean of every electrode in recorded (depth) order, one shared lane spacing, and as a heat map."""
    names, avg, t_ms, unit = allc["names"], allc["avg"], one["cutter"].t_ms, one["unit"]
    gap = p.scale or float(np.median(np.ptp(avg, axis=1))) * 1.2 or 1.0
    fig, ax = plt.subplots(1, 2, figsize=(13, max(5, 0.28 * len(names))), gridspec_kw={"width_ratios": [1, 1]})
    a = ax[0]
    for i, nm in enumerate(names):
        a.plot(t_ms, avg[i] - i * gap, color="C0" if nm != one["channel"] else "C3", lw=0.9)
    a.set_yticks(-np.arange(len(names)) * gap, names, fontsize=7)
    a.axvline(0, color="C3", lw=0.8)
    a.set_xlabel(f"time from {p.edge} edge (ms)")
    a.set_title(f"mean of {allc['n']} events, lane spacing {gap:.3g} {unit}")
    a = ax[1]
    lim = np.percentile(np.abs(avg), 99) or 1.0
    im = a.imshow(avg, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                  extent=[t_ms[0], t_ms[-1], len(names) - 0.5, -0.5])
    a.set_yticks(range(len(names)), names, fontsize=7)
    a.axvline(0, color="k", lw=0.8); a.set_xlabel(f"time from {p.edge} edge (ms)")
    a.set_title("same, as a heat map")
    fig.colorbar(im, ax=a, label=unit, shrink=0.6)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 5. latency from a reference line

def latency(lines, ev, p) -> dict | None:
    """Each event paired with the latest reference edge at or before it, at most max_lat_ms earlier; a reference
    edge is used once (by the first event after it). None when ref_line < 0."""
    if p.ref_line is None or p.ref_line < 0:
        return None
    event_t, label = ev["event_t"], ev["label"]
    ref, _ = merge(pulses_of(lines[p.ref_line]), p.ref_merge_ms)
    ref_t = ref[:, 0] if p.ref_edge == "rising" else ref[:, 1]
    k = np.searchsorted(ref_t, event_t, "right") - 1
    lat_ms = np.where(k >= 0, (event_t - ref_t[np.maximum(k, 0)]) * 1000.0, np.nan)
    ok = np.flatnonzero(np.isfinite(lat_ms) & (lat_ms <= p.max_lat_ms))
    ok = ok[np.unique(k[ok], return_index=True)[1]]
    lat = lat_ms[ok]
    print(f"{label(lines[p.ref_line])} ({p.ref_edge}) -> {label(ev['line'])} ({p.edge}): "
          f"{lat.size} matched of {len(event_t)} events and {len(ref_t)} reference edges")
    print(f"latency {lat.mean():.3f} ± {lat.std():.3f} ms (mean ± SD), median {np.median(lat):.3f}, "
          f"range {lat.min():.3f}–{lat.max():.3f} ms")
    return dict(ref_t=ref_t, k=k, ok=ok, lat=lat, ref_label=label(lines[p.ref_line]))


def fig_latency(ev, lat, p):
    l = lat["lat"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    ax[0].plot(ev["event_t"][lat["ok"]], l, ".", ms=4)
    ax[0].axhline(np.median(l), color="C3", lw=1)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("latency (ms)"); ax[0].set_title("latency over the session (line = median)")
    ax[1].hist(l, bins=np.arange(0, l.max() + p.lat_bin_ms, p.lat_bin_ms), color="C0", edgecolor="white", lw=0.5)
    ax[1].axvline(np.median(l), color="C3", lw=1.2, label=f"median {np.median(l):.2f} ms")
    ax[1].axvspan(l.mean() - l.std(), l.mean() + l.std(), color="0.5", alpha=0.15, lw=0,
                  label=f"mean ± SD {l.mean():.2f} ± {l.std():.2f} ms")
    ax[1].yaxis.get_major_locator().set_params(integer=True)
    ax[1].set_xlabel("latency (ms)"); ax[1].set_ylabel("count"); ax[1].legend(frameon=False, loc="upper right")
    ax[1].set_title(f"distribution, {l.size} events, {p.lat_bin_ms:g} ms bins")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 6. raw traces on the reference line

def fig_raw_aligned(ts, ev, one, lat, p):
    """The matched pairs as recorded, cut around the reference edge (left) and around the event edge (right),
    each minus its mean over raw_pre_ms before the edge, all overlaid in one partly transparent colour."""
    ch = p.raw_channel or one["channel"]
    fs = float(ts.fs)
    r0, r1 = int(round(p.raw_pre_ms / 1000 * fs)), int(round(p.raw_post_ms / 1000 * fs))
    raw_ms = np.arange(-r0, r1 + 1) / fs * 1000.0

    def raw_trials(centres):
        idx = np.searchsorted(ts.t, centres, "left")
        out = np.full((len(centres), r0 + r1 + 1), np.nan)
        for j, i in enumerate(idx):
            if i - r0 >= 0 and i + r1 + 1 <= ts.n and abs(ts.t[i + r1] - ts.t[i - r0] - (r0 + r1) / fs) < 0.5 / fs:
                y = ts.block(int(i - r0), int(i + r1 + 1), [ch])[:, 0]
                out[j] = y - y[:r0].mean()
        return out

    ref_of = lat["ref_t"][lat["k"][lat["ok"]]]
    on_ref, on_evt = raw_trials(ref_of), raw_trials(ev["event_t"][lat["ok"]])
    lim = np.nanpercentile(np.abs(on_ref), 99.5)
    fig, (a_ref, a_evt) = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True, layout="constrained")
    a_ref.plot(raw_ms, on_ref.T, color="C0", lw=0.6, alpha=p.raw_alpha)
    a_evt.plot(raw_ms, on_evt.T, color="C0", lw=0.6, alpha=p.raw_alpha)
    a_ref.axvline(0, color="C3", lw=1)
    a_evt.axvline(0, color="k", lw=1)
    for a, what in ((a_ref, f"{lat['ref_label']} ({p.ref_edge})"), (a_evt, f"{ev['label'](ev['line'])} ({p.edge})")):
        a.set_xlim(raw_ms[0], raw_ms[-1]); a.set_ylim(-lim, lim)
        a.set_xlabel(f"time from {what} (ms)")
    a_ref.set_ylabel(ts.unit(ch))
    a_ref.set_title(f"{ch}: {int(np.isfinite(on_ref[:, 0]).sum())} matched trials, aligned on the reference")
    a_evt.set_title("the same trials, aligned on the event edge")
    return fig


# ------------------------------------------------------------------ 7. the full chain ([chain], [detector_input])

DIN, DET, TRG = "digital input", "OpenEphys detection time", "trigger"


def follow(ref_t, ev_t, max_ms):
    """Latency (ms) of the first event after each reference edge, NaN where none follows within max_ms."""
    k = np.searchsorted(ref_t, ev_t, "right") - 1
    lat = np.full(ref_t.size, np.nan)
    for j in np.flatnonzero(k >= 0)[::-1]:              # reversed, so the first event after a reference wins
        d = (ev_t[j] - ref_t[k[j]]) * 1000.0
        if d <= max_ms:
            lat[k[j]] = d
    return lat


def chain(lines, ev, cfg, p) -> dict | None:
    """digital input → OpenEphys detection time → trigger, each stage matched causally and one-to-one."""
    c = cfg.get("chain")
    if not c:
        return None
    stim_min = c.get("stim_min_ms", 0.0)
    audio_t = pulses_of(lines[c["audio_line"]])[:, 0]
    trig_t = pulses_of(lines[c["trig_line"]])[:, 0]
    stim_p = merge(pulses_of(lines[c["stim_line"]]), c.get("stim_merge_ms", 0.0))[0]
    stim_t = stim_p[(stim_p[:, 1] - stim_p[:, 0]) * 1000.0 >= stim_min, 0]
    tr = ev["t_range"]
    if tr is not None:
        keep = lambda t: t[(t >= tr[0]) & (t <= tr[1])]  # noqa: E731
        audio_t, trig_t, stim_t = keep(audio_t), keep(trig_t), keep(stim_t)
    a2t, t2s, a2s = follow(audio_t, trig_t, p.max_lat_ms), follow(trig_t, stim_t, p.max_lat_ms), follow(audio_t, stim_t, p.max_lat_ms)
    stages = [(f"{DIN} → {DET}", a2t), (f"{DET} → {TRG}", t2s), (f"{DIN} → {TRG}", a2s)]
    print(f"{audio_t.size} {DIN} pulses, {trig_t.size} detections, {stim_t.size} {TRG}s")
    for name, d in stages:
        v = d[np.isfinite(d)]
        print(f"{name:42s} {v.size:4d} matched: {v.mean():.3f} ± {v.std():.3f} ms, median {np.median(v):.3f}, "
              f"range {v.min():.3f}–{v.max():.3f}")
    return dict(audio_t=audio_t, trig_t=trig_t, stim_t=stim_t, a2t=a2t, t2s=t2s, a2s=a2s, stages=stages)


def fig_chain(ch, p):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    for a, (name, d) in zip(ax, ch["stages"]):
        v = d[np.isfinite(d)]
        bw = 0.05 if np.ptp(v) < 3 else p.lat_bin_ms
        a.hist(v, bins=np.arange(np.floor(v.min() / bw) * bw, v.max() + bw, bw), color="C0", edgecolor="white", lw=0.5)
        a.axvline(np.median(v), color="C3", lw=1.2)
        a.yaxis.get_major_locator().set_params(integer=True)
        a.set_title(f"{name}\n{v.mean():.2f} ± {v.std():.2f} ms (median {np.median(v):.2f}, red)")
        a.set_xlabel("latency (ms)"); a.set_ylabel("count")
    return fig


def fig_detector_input(rec, ts, ch, cfg, p):
    """The detector's input channel around each digital-input edge, the detection time marked on each trace
    (from `stream` when the detector read the LFP stream, on that stream's own time axis), and detection
    latency against the pulse peak."""
    d = cfg.get("detector_input")
    if not d or ch is None:
        return None
    in_stream, in_channel = d.get("stream") or None, d["channel"]
    pre, post = d.get("pre_ms", 1.0), d.get("post_ms", 6.0)
    din = d.get("din_label", DIN)
    audio_t, a2t = ch["audio_t"], ch["a2t"]
    src = ts if in_stream in (None, ts.stream) else dio.load(rec["path"], stream=in_stream)
    sfs = float(src.fs)
    w0, w1 = int(round(pre / 1000 * sfs)), int(round(post / 1000 * sfs))
    win_ms = np.arange(-w0, w1 + 1) / sfs * 1000.0
    idx = np.searchsorted(src.t, audio_t, "left")
    ok_a = np.flatnonzero((idx - w0 >= 0) & (idx + w1 + 1 <= src.n) & np.isfinite(a2t))
    X = np.array([src.block(int(i - w0), int(i + w1 + 1), [in_channel])[:, 0] for i in idx[ok_a]])
    X -= X[:, :max(w0, 1)].mean(1, keepdims=True)
    X_ms = win_ms[None, :] + (src.t[idx[ok_a]] - audio_t[ok_a])[:, None] * 1000.0
    peak = X[:, w0:].max(1)
    fire = a2t[ok_a]
    y_fire = np.array([np.interp(f, xm, x) for f, xm, x in zip(fire, X_ms, X)])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained", gridspec_kw={"width_ratios": [2, 1]})
    for xm, x in zip(X_ms, X):
        a0.plot(xm, x, color="C0", lw=0.6, alpha=p.raw_alpha)
    a0.plot(fire, y_fire, "o", color="C3", ms=3, alpha=0.6, label=DET)
    a0.axvline(0, color="k", lw=1)
    a0.set_xlim(-pre, post)
    a0.set_xlabel(f"time from {din} rising edge (ms)"); a0.set_ylabel(src.unit(in_channel))
    a0.set_title(f"{in_channel} ({src.stream}, {sfs / 1000:g} kHz) around each {DIN} pulse ({len(ok_a)} trials)")
    a0.legend(frameon=False, loc="upper left")
    a1.plot(peak, fire, ".", ms=5)
    a1.set_xlabel(f"pulse peak on {in_channel} ({src.unit(in_channel)})"); a1.set_ylabel(f"{DIN} → {DET} (ms)")
    a1.set_title(f"r = {np.corrcoef(peak, fire)[0, 1]:.2f}")
    m = np.median(X, 0)
    print(f"{in_channel}: median pulse peaks at {m.max():.0f} {src.unit(in_channel)}, {win_ms[m.argmax()]:.3f} ms after the {DIN} edge; "
          f"reaches 10 % of that at {win_ms[np.argmax(m > 0.1 * m.max())]:.3f} ms, 50 % at {win_ms[np.argmax(m > 0.5 * m.max())]:.3f} ms")
    print(f"the {DET} fell at {np.median(y_fire):.0f} {src.unit(in_channel)} (median; 5–95 %: "
          f"{np.percentile(y_fire, 5):.0f}–{np.percentile(y_fire, 95):.0f})")
    return fig


# ------------------------------------------------------------------ 8. against the app

def check_app(ts, ev, one, p):
    """The viewer's triggered average on the same line, edge, window, band and normalisation."""
    from dataanalyzer import detect, triggered
    line = ev["line"]
    sets = detect.online_detections(ts, merge_ms=p.merge_ms)
    name = next(k for k, v in sets.items()
                if v["line"] == line["line"] and (v["stream"] or ts.stream) == (line["stream"] or ts.stream))
    app_set = sets[name]
    tr = ev["t_range"]
    if tr is not None:
        app_set = dict(app_set, events=[e for e in app_set["events"] if e["start"] >= tr[0] and e["end"] <= tr[1]])
    app = triggered.triggered_average(ts, app_set, one["channel"], pre_ms=p.pre_ms, post_ms=p.post_ms,
                                      align="start" if p.edge == "rising" else "end", band=p.band or None, norm=p.norm,
                                      base_ms=p.base_ms, max_average=p.max_events, max_points=10 ** 7)
    app_t, app_mean = np.asarray(app["t_ms"]), np.asarray(app["mean"])
    t_ms, mean = one["cutter"].t_ms, one["mean"]
    mine = np.interp(app_t, t_ms, mean)
    r = np.corrcoef(mine, app_mean)[0, 1]
    print(f"app: {app['n_averaged']} events, here: {len(one['trials'])} events; correlation of the means r = {r:.4f}, "
          f"max |difference| = {np.max(np.abs(mine - app_mean)):.3g} {one['unit']} (mean peak-to-peak {np.ptp(mean):.3g})")
    fig = plt.figure(figsize=(10, 3))
    plt.plot(t_ms, mean, label="this analysis", lw=1.5)
    plt.plot(app_t, app_mean, "--", label="app (triggered.triggered_average)", lw=1)
    plt.axvline(0, color="C3", lw=0.8); plt.legend(frameon=False); plt.xlabel(f"time from {p.edge} edge (ms)"); plt.ylabel(one["unit"])
    return fig, float(r)


# ------------------------------------------------------------------ everything

def run(cfg: dict, out: Path | None = None) -> dict:
    p = params(cfg)
    save = common.Saver(out)
    recordings, rec, ts = open_recording(p)
    common.print_recordings(recordings)
    describe_recording(rec, ts)
    lines = ttl_lines(ts)
    print_lines(lines, p)
    ev = events(ts, lines, p)
    save.fig(fig_events(ts, ev, p), "events")
    one = one_channel(ts, ev, p)
    save.fig(fig_one_channel(ev, one, p), "one_channel")
    allc = average_all(ts, one)
    save.fig(fig_depth(one, allc, p), "by_depth")
    s = save.summary
    s.update(recording=str(rec["path"]), stream=ts.stream, line=ev["label"](ev["line"]), n_events=int(len(ev["event_t"])),
             n_used=int(len(one["used"])), channel=one["channel"])
    lat = latency(lines, ev, p)
    if lat is not None:
        save.fig(fig_latency(ev, lat, p), "latency")
        save.fig(fig_raw_aligned(ts, ev, one, lat, p), "raw_aligned")
        l = lat["lat"]
        s["latency_ms"] = dict(n=int(l.size), mean=float(l.mean()), sd=float(l.std()), median=float(np.median(l)))
    ch = chain(lines, ev, cfg, p)
    if ch is not None:
        save.fig(fig_chain(ch, p), "chain")
        save.fig(fig_detector_input(rec, ts, ch, cfg, p), "detector_input")
        s["chain_ms"] = {name: dict(n=int(np.isfinite(d).sum()), mean=float(np.nanmean(d)), sd=float(np.nanstd(d)),
                                    median=float(np.nanmedian(d))) for name, d in ch["stages"]}
    if p.check_app:
        fig, r = check_app(ts, ev, one, p)
        save.fig(fig, "check_app")
        s["app_r"] = r
    save.write()
    return s
