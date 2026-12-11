"""Open Ephys binary recordings (GUI 0.6+ / 1.0, ``structure.oebin``), read without copying.

Only what the SWR analysis needs: one continuous stream memory-mapped, its time axis, and the TTL
lines of every processor recorded by *any* Record Node of the same session (a processor's TTL output
is saved only by the node downstream of it, e.g. the Ripple Detector's pulses on the band-passed
branch). All nodes share the acquisition clock, so an event's time is its sample number divided by
its stream's sample rate, the same rule as the continuous time axis.

Time is ``sample_numbers / fs`` rather than ``timestamps.npy``: GLANCE writers restart their
timestamps every buffer, while sample numbers are continuous on every system tested.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HEADSTAGE_UNITS = ("uV", "µV")


@dataclass
class TTLLine:
    source: str            # processor name, e.g. "Ripple Detector"
    stream: str            # stream the events belong to
    line: int              # 1-based line number
    on: np.ndarray         # rising-edge times (s)
    off: np.ndarray        # falling-edge times (s)
    node: str = ""         # Record Node that saved them


@dataclass
class Recording:
    path: Path                       # the Record Node folder
    stream: str
    fs: float
    names: list[str]
    units: list[str]
    bit_volts: np.ndarray
    data: np.ndarray                 # int16 memmap, samples × channels (never touch directly: use block())
    sample_numbers: np.ndarray
    ttl: list[TTLLine] = field(default_factory=list)
    processors: dict[str, dict] = field(default_factory=dict)   # processor name -> merged settings.xml parameters

    @property
    def n(self) -> int:
        return self.data.shape[0]

    @property
    def t(self) -> np.ndarray:
        return self.sample_numbers / self.fs

    @property
    def duration(self) -> float:
        return self.n / self.fs

    def headstage_channels(self) -> list[str]:
        return [n for n, u in zip(self.names, self.units) if u in HEADSTAGE_UNITS]

    def aux_channels(self) -> list[str]:
        return [n for n in self.names if "AUX" in n.upper()]

    def index_of(self, t_s: float | np.ndarray) -> np.ndarray:
        """Sample index of a time (s) on this stream's clock, robust to dropped samples."""
        return np.clip(np.searchsorted(self.sample_numbers, np.round(np.asarray(t_s) * self.fs)), 0, self.n - 1)

    def block(self, i0: int, i1: int, names: list[str]) -> np.ndarray:
        """Samples i0:i1 of the named channels, in the order given, float64 in physical units (µV)."""
        idx = [self.names.index(n) for n in names]
        i0, i1 = max(int(i0), 0), min(int(i1), self.n)
        return self.data[i0:i1][:, idx].astype(np.float64) * self.bit_volts[idx]

    def line(self, source: str, line: int) -> TTLLine | None:
        """The TTL line of a processor (source matched as a substring, case-insensitive)."""
        for l in self.ttl:
            if source.lower() in l.source.lower() and l.line == line:
                return l
        return None


def input_from_name(name: str) -> int | None:
    """Headstage input (1-based) from a channel name such as ``A_CH22`` or ``CH5``."""
    m = re.search(r"CH(\d+)$", name)
    return int(m.group(1)) if m else None


def _oebin(node: Path) -> Path:
    hits = sorted(node.rglob("structure.oebin"))
    if not hits:
        raise FileNotFoundError(f"no structure.oebin under {node}")
    return hits[0]


def _ttl_lines(rec_dir: Path, info: dict, node_name: str) -> list[TTLLine]:
    out = []
    for ev in info.get("events", []):
        if ev.get("type") == "string" or "TTL" not in ev.get("folder_name", ""):
            continue
        d = rec_dir / "events" / ev["folder_name"]
        if not (d / "sample_numbers.npy").exists():
            continue
        sn = np.load(d / "sample_numbers.npy").astype(np.int64)
        st = np.load(d / "states.npy").astype(np.int64)
        fs = float(ev.get("sample_rate") or 30000.0)
        t = sn / fs
        for ln in sorted(set(np.abs(st[st != 0]).tolist())):
            out.append(TTLLine(source=ev.get("source_processor", ""), stream=ev.get("stream_name", ""), line=int(ln),
                               on=t[st == ln], off=t[st == -ln], node=node_name))
    return out


def _processors(settings: Path) -> dict[str, dict]:
    """Every processor's parameters from settings.xml (processor-level, then its streams'), by name."""
    out: dict[str, dict] = {}
    if not settings.exists():
        return out
    root = ET.parse(settings).getroot()
    for p in root.iter("PROCESSOR"):
        params = dict(p.attrib)
        for tag in ("PROCESSOR_PARAMETERS", "PARAMETERS"):
            for e in p.iter(tag):
                params.update(e.attrib)
        name = p.attrib.get("name", "")
        key = name if name not in out else f"{name} ({p.attrib.get('nodeId', '')})"
        out[key] = params
    return out


def load(node: str | Path, stream: str | None = None) -> Recording:
    """One Record Node folder (``…/<session>/Record Node 110``). ``stream`` picks a continuous stream by
    (sub)name; default: the first. TTL lines of every Record Node of the session are attached."""
    node = Path(node)
    oebin = _oebin(node)
    rec_dir = oebin.parent
    info = json.loads(oebin.read_text())
    conts = info["continuous"]
    c = next((x for x in conts if stream is None or stream in x["stream_name"]), None)
    if c is None:
        raise ValueError(f"no stream {stream!r} in {oebin}; streams: {[x['stream_name'] for x in conts]}")
    d = rec_dir / "continuous" / c["folder_name"]
    nch = int(c["num_channels"])
    raw = np.memmap(d / "continuous.dat", dtype=np.int16, mode="r")
    if raw.size == 0:
        raise ValueError(f"{d / 'continuous.dat'} is empty")
    data = raw.reshape(-1, nch)
    sn = np.load(d / "sample_numbers.npy").astype(np.int64)
    rec = Recording(path=node, stream=c["stream_name"], fs=float(c["sample_rate"]),
                    names=[ch["channel_name"] for ch in c["channels"]],
                    units=[ch.get("units", "") for ch in c["channels"]],
                    bit_volts=np.array([ch.get("bit_volts", 1.0) for ch in c["channels"]], float),
                    data=data, sample_numbers=sn[:data.shape[0]])
    # TTL lines: this node first, then its siblings; a line already seen (same source and line) is skipped
    session = node.parent
    nodes = [node] + sorted(p for p in session.glob("Record Node *") if p != node)
    seen = set()
    for nd in nodes:
        try:
            ob = _oebin(nd)
        except FileNotFoundError:
            continue
        for l in _ttl_lines(ob.parent, json.loads(ob.read_text()), nd.name):
            key = (l.source, l.line)
            if key not in seen:
                seen.add(key)
                rec.ttl.append(l)
    rec.processors = _processors(node / "settings.xml")
    return rec
