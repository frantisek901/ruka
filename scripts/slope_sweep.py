"""L1 versus L2 across a range of slopes.

The honest agreement test: L2 cannot represent hairs, so a slope with no hand on
it is the only place the two levels can be compared without an excuse.

    .venv/bin/python scripts/slope_sweep.py
"""
import numpy as np, json
from csv import writer
from pathlib import Path
from ruka.geometry.grid import Grid
from ruka.geometry.spec import Domain
from ruka.flow.l1 import simulate_one_l1, L1Params, DropSpec
from ruka.flow.l2 import simulate_one_l2, L2Params


def plane(size=161, res=0.5):
    xs = np.arange(size) * res
    X, Y = np.meshgrid(xs, xs)
    return Grid(domain=Domain(x=(0, xs[-1]), y=(0, xs[-1]), resolution=res),
                X=X, Y=Y, Z=np.zeros_like(X), mask=np.ones_like(X, bool))


g = plane()
rows = []
for angle_deg in (0, 5, 10, 15, 20, 25, 30, 40, 60):
    s = np.sin(np.radians(angle_deg))
    c = -np.cos(np.radians(angle_deg))
    grav = (s, 0.0, c)
    for R in (3.0, 4.0, 5.0, 6.0):
        t1 = simulate_one_l1(g, None, (20, 40),
                             L1Params(drop=DropSpec(R), max_steps=250,
                                      noise_mn=0.0), grav, np.random.default_rng(1))
        t2 = simulate_one_l2(g, None, (20, 40), L2Params(max_steps=120), grav,
                             None, drop_radius_mm=R)
        rows.append(dict(angle=angle_deg, R=R, l1_len=round(t1.length_mm, 2),
                         l2_len=round(t2.length_mm, 2),
                         l1_reason=t1.reason.value, l2_reason=t2.reason.value,
                         l1_steps=t1.steps, l2_steps=t2.steps))
        print(f"{angle_deg:3d}° R={R:.0f}: L1 {t1.length_mm:6.1f} "
              f"({t1.reason.value[:6]:6s})  L2 {t2.length_mm:6.1f} ({t2.reason.value[:6]})")

d = Path("out/fig/slope_sweep/data")
d.mkdir(parents=True, exist_ok=True)
with open(d / "slopes.csv", "w", newline="", encoding="utf-8") as fh:
    w = writer(fh)
    w.writerow(rows[0].keys())
    for r in rows:
        w.writerow(r.values())

# agreement summary
moved = sum(1 for r in rows if (r["l1_len"] > 0.1) == (r["l2_len"] > 0.1))
print(f"\nshoda v tom, ZDA se kapka pohne: {moved}/{len(rows)} = {moved/len(rows):.0%}")
both_move = [r for r in rows if r["l1_len"] > 0.1 and r["l2_len"] > 0.1]
if both_move:
    ratios = [r["l2_len"] / r["l1_len"] for r in both_move]
    print(f"když se obě pohnou, L2/L1 = {np.median(ratios):.2f} (medián, n={len(ratios)})")
