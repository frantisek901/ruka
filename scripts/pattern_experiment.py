"""Does the hair pattern change how predictable a drop's fate is?

Runs the same starts under six hair patterns and reports, for each, how many
starts have an unpredictable outcome.  Writes a tidy table for
``R/plots.R patterns``.

    .venv/bin/python scripts/pattern_experiment.py
    Rscript R/plots.R patterns out/fig/patterns/data out/fig/patterns/patterns.png
"""
import numpy as np, collections, json
from pathlib import Path
from csv import writer
from ruka.geometry import load, build
from ruka.hair import generate
from ruka.flow import simulate_batch
from ruka.flow.l0 import FlowParams
from ruka.experiment import basin_grid
from ruka.viz.basins import finger_spans, finger_regions

HAND = "hands/realistic_v1.yaml"
SPACING = 18.0     # mm between starts
REPS = 8           # replicates per start
DENSITY = 25.0     # hairs per cm^2
SEED = 42

spec = load(HAND); g = build(spec)
grav = g.gravity(spec.orientation); fingers = finger_spans(spec)
starts = basin_grid(g, spacing=SPACING, margin=4.0)
print(f"{len(starts)} startů x {REPS} replik = {len(starts)*REPS} kapek na pattern\n")

rows = []
for pattern in ("poisson", "distal", "radial", "vortex", "feather", "aligned"):
    hairs = generate(g, pattern, density=DENSITY, seed=7)
    tr = simulate_batch(g, hairs, np.tile(starts, (REPS, 1)),
                        FlowParams(beta=3.0), grav, seed=SEED)
    ends = np.array([t.end for t in tr]).reshape(REPS, len(starts), 2)
    for k in range(len(starts)):
        labels = list(finger_regions(ends[:, k, :], spec, fingers))
        c = collections.Counter(labels)
        rows.append(dict(
            pattern=pattern, start=k, x=starts[k, 0], y=starts[k, 1],
            purity=max(c.values()) / len(labels),
            spread=float(np.hypot(np.std(ends[:, k, 0]), np.std(ends[:, k, 1]))),
            modal=c.most_common(1)[0][0],
        ))

data = Path("out/fig/patterns/data"); data.mkdir(parents=True, exist_ok=True)
with open(data / "pattern_starts.csv", "w", newline="", encoding="utf-8") as fh:
    w = writer(fh); w.writerow(rows[0].keys())
    for r in rows: w.writerow(r.values())

from ruka.viz import tables
tables.write_grid_csv(g, data / "grid.csv")
tables.write_meta(data, title="vliv patternu chlupů na předvídatelnost",
                  n_starts=len(starts), n_reps=REPS, density=25,
                  resolution=g.resolution)

# summary to stdout
for pattern in ("poisson", "distal", "radial", "vortex", "feather", "aligned"):
    sub = [r for r in rows if r["pattern"] == pattern]
    pur = np.array([r["purity"] for r in sub])
    sp = np.array([r["spread"] for r in sub])
    print(f"{pattern:9s} purity {np.median(pur):.2f}  "
          f"nejistých {np.mean(pur<0.8):5.0%}  rozptyl {np.median(sp):5.1f} mm")
