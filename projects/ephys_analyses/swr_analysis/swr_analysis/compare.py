"""Online against offline: which online detections an offline method also found, and which events every
method (and the online detector) agree on."""
from __future__ import annotations

from collections import Counter

import numpy as np


def match_online(detections: np.ndarray, events: list[dict], before_ms: float = 20.0, after_ms: float = 20.0):
    """(index of the matching event per detection or −1, matched flag per event). A detection matches an
    offline event when it falls between start − before_ms and end + after_ms; the nearest peak wins."""
    det_idx = np.full(len(detections), -1)
    ev_hit = np.zeros(len(events), bool)
    if not events:
        return det_idx, ev_hit
    st = np.array([e["start"] for e in events]) - before_ms / 1000
    en = np.array([e["end"] for e in events]) + after_ms / 1000
    pk = np.array([e["peak"] for e in events])
    for i, d in enumerate(detections):
        c = np.flatnonzero((st <= d) & (d <= en))
        if c.size:
            j = int(c[np.argmin(np.abs(pk[c] - d))])
            det_idx[i] = j; ev_hit[j] = True
    return det_idx, ev_hit


def pool(offline: dict[str, list[dict]], detections: np.ndarray, merge_ms: float = 25.0,
         before_ms: float = 20.0, after_ms: float = 20.0) -> list[dict]:
    """Every event of every method, pooled: peaks within merge_ms are one event (spanning their union);
    online detections join the event they fall in (start − before_ms … end + after_ms), else stand alone.
    Each pooled event: {"t", "start", "end", "methods": set}; the online detector is method "online"."""
    allp = sorted((e["peak"], e["start"], e["end"], m) for m, evs in offline.items() for e in evs)
    cl: list[dict] = []
    for p, a, b, m in allp:
        if cl and p - cl[-1]["t0"] <= merge_ms / 1000:
            c = cl[-1]; c["methods"].add(m); c["peaks"].append(p); c["start"] = min(c["start"], a); c["end"] = max(c["end"], b)
        else:
            cl.append(dict(t0=p, peaks=[p], start=a, end=b, methods={m}))
    for c in cl:
        c["t"] = float(np.median(c["peaks"]))
    st = np.array([c["start"] for c in cl]) - before_ms / 1000 if cl else np.array([])
    en = np.array([c["end"] for c in cl]) + after_ms / 1000 if cl else np.array([])
    for d in detections:
        hit = np.flatnonzero((st <= d) & (d <= en)) if cl else np.array([], int)
        if hit.size:
            c = cl[int(hit[np.argmin(np.abs(np.array([cl[h]["t"] for h in hit]) - d))])]
            c["methods"].add("online"); c.setdefault("online_t", []).append(float(d))
        else:
            cl.append(dict(t0=d, peaks=[d], start=float(d), end=float(d), methods={"online"}, t=float(d), online_t=[float(d)]))
    cl.sort(key=lambda c: c["t"])
    return cl


def key_of(methods: set, order: list[str]) -> str:
    return "+".join(m for m in order if m in methods)


def combos(pooled: list[dict], order: list[str]) -> Counter:
    return Counter(key_of(c["methods"], order) for c in pooled)
