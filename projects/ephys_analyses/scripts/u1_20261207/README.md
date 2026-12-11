# U1 12-07: ripple and theta CSD after the full turn down

Standalone scripts (run from `projects/ephys_analyses`, drive mounted); figures go to
`output/where_am_i/U1_20261207/<name>/` (not in git).

| script | what |
|---|---|
| `ripple_csd_1207.py` | NSS ripples during rest; ripple-peak LFP + CSD, ripple-band LFP/CSD by depth, single events; 11-06 17:04 / 12-02 / 12-07 |
| `theta_1207.py` | theta amplitude, phase and phase locking by depth; theta-trough LFP + CSD; raw theta epochs |
| `csd_bands_1207.py` | CSD at ripple peaks and theta troughs in 1–10, 1–40, 6–10, 1–300 Hz (averaged) and 30–80, 80–150, 120–250 Hz (CSD envelope / state baseline) |
| `csd_bands_column_1207.py` | the same from one Poly2 column at a time (16 contacts, 50 µm), which removes the staggered-column artefact |
