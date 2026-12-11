"""Probe geometry: where each headstage input sits on the shank.

Only the NeuroNexus A1x32-Poly2-5mm-50s-177 on an H32 → Intan RHD2132 connector is built in (site
order from the NeuroNexus H32 map sheet). Two staggered columns, 25 µm apart in depth; the 43 µm
column offset is a working value. Height is measured above the tip: 0 = deepest contact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .openephys import Recording, input_from_name

# NeuroNexus H32 site (1-based, list index = site-1) -> Intan RHD2132 amplifier channel (0-based)
H32_TO_RHD2132 = [16, 17, 18, 20, 21, 22, 31, 30, 29, 27, 26, 25, 24, 28, 23, 19,
                  12, 8, 3, 7, 6, 5, 4, 2, 1, 0, 9, 10, 11, 13, 14, 15]
# A1x32-Poly2: site number at each depth position, tip first
POLY2_DEPTH_SITES = [16, 17, 15, 18, 14, 19, 13, 20, 12, 21, 11, 22,
                     1, 32, 2, 31, 3, 30, 4, 29, 5, 28, 6, 27,
                     7, 26, 8, 25, 9, 24, 10, 23]
POLY2_SPACING_UM = 25.0
POLY2_COLUMN_DX_UM = 43.0


def poly2_inputs() -> dict[int, tuple[float, int]]:
    """headstage input (1-based) -> (height above the tip in µm, column 0/1)."""
    out = {}
    for d, site in enumerate(POLY2_DEPTH_SITES):
        out[H32_TO_RHD2132[site - 1] + 1] = (d * POLY2_SPACING_UM, d % 2)
    return out


@dataclass
class Layout:
    names: list[str]          # electrodes, shallow → deep
    z: np.ndarray             # height above the tip (µm)
    col: np.ndarray           # column 0 / 1

    def index(self, name: str) -> int:
        return self.names.index(name)


def layout(rec: Recording) -> Layout:
    geo = poly2_inputs()
    rows = []
    for n in rec.headstage_channels():
        inp = input_from_name(n)
        if inp in geo:
            rows.append((geo[inp][0], geo[inp][1], n))
    rows.sort(key=lambda r: -r[0])
    return Layout(names=[r[2] for r in rows], z=np.array([r[0] for r in rows]), col=np.array([r[1] for r in rows]))
