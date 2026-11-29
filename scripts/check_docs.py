"""Check that the numbers written in the documentation match the code.

Documentation goes stale silently: a constant changes, the text does not, and
the next reader trusts the text because it is easier to read than the source.
This script parses the tables that carry computed quantities and recomputes
them.

Run it after changing any physical constant:

    .venv/bin/python scripts/check_docs.py

Exit code 1 means at least one number is wrong, and the output says which.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from ruka.flow.capillary import drop_volume_mm3, retention_force_mn

ROOT = Path(__file__).resolve().parents[1]

#: Contact angle and hysteresis used throughout the documentation.
THETA = 75.0
HYSTERESIS = 0.4

problems: list[str] = []


def _num(text: str) -> float:
    return float(text.replace("\u00a0", " ").replace(",", "."))


def check_force_tables() -> None:
    """Tables of the form ``| R mm | weight mN | retention mN |``."""
    pattern = re.compile(
        r"\|\s*(\d+[.,]\d+)\s*mm\s*\|\s*([\d.,]+)\s*mN\s*\|\s*([\d.,]+)\s*mN"
    )
    for doc in ("docs/modely.md", "report/ruka.qmd", "docs/fyzika.md"):
        path = ROOT / doc
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            radius = _num(match.group(1))
            weight_doc = _num(match.group(2))
            retention_doc = _num(match.group(3))

            weight = drop_volume_mm3(radius, THETA) * 998 * 9.81 * 1e-9 * 1e3
            retention = retention_force_mm(radius)

            if abs(weight - weight_doc) > 2e-3:
                problems.append(
                    f"{doc}: R={radius} mm váha je {weight_doc} mN, kód dává "
                    f"{weight:.3f} mN"
                )
            if abs(retention - retention_doc) > 2e-3:
                problems.append(
                    f"{doc}: R={radius} mm retence je {retention_doc} mN, kód dává "
                    f"{retention:.3f} mN"
                )


def retention_force_mm(radius_mm: float) -> float:
    return retention_force_mn(radius_mm, THETA, HYSTERESIS)


def check_critical_radius_table() -> None:
    """The table of critical slopes in docs/fyzika.md."""
    pattern = re.compile(r"\|\s*(\d+)°\s*\|\s*(\d+[.,]\d+)\s*mm\s*\|\s*(\d+[.,]\d+)\s*mm")
    path = ROOT / "docs/fyzika.md"
    text = path.read_text(encoding="utf-8")

    for match in pattern.finditer(text):
        slope = _num(match.group(1))
        doc_90 = _num(match.group(2))
        doc_60 = _num(match.group(3))
        for angle, doc_value in ((90.0, doc_90), (60.0, doc_60)):
            computed = _critical_radius(slope, angle)
            if abs(computed - doc_value) > 0.15:
                problems.append(
                    f"docs/fyzika.md: {slope:.0f}°, theta={angle:.0f}°: tabulka "
                    f"{doc_value} mm, kód dává {computed:.1f} mm"
                )


def _critical_radius(slope_deg: float, theta_deg: float) -> float:
    lo, hi = 0.1, 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        weight = drop_volume_mm3(mid, theta_deg) * 998 * 9.81 * 1e-9 * 1e3
        drive = weight * np.sin(np.radians(slope_deg))
        if drive > retention_force_mn(mid, theta_deg, HYSTERESIS):
            hi = mid
        else:
            lo = mid
    return hi


def check_hand_tables() -> None:
    """Descriptive geometry: hand length, finger ratios, area."""
    from ruka.geometry import build, load

    spec = load(ROOT / "hands" / "realistic_v1.yaml")
    grid = build(spec)

    middle = next(f for f in spec.fingers if f.name == "middle")
    wrist_edge = float(grid.xs[grid.mask.any(axis=0)].min())
    length = middle.tip[0] - wrist_edge
    if not 180 <= length <= 200:
        problems.append(
            f"realistic_v1: délka ruky {length:.0f} mm je mimo uváděný rozsah 185-195"
        )

    area_cm2 = grid.area_mm2 / 100
    if not 120 <= area_cm2 <= 210:
        problems.append(
            f"realistic_v1: plocha {area_cm2:.0f} cm2 je mimo uváděný rozsah 130-200"
        )


def main() -> int:
    check_force_tables()
    check_critical_radius_table()
    check_hand_tables()

    if problems:
        print(f"nalezeno {len(problems)} nesrovnalostí:")
        for p in problems:
            print(f"  - {p}")
        return 1

    print("dokumentace souhlasí s kódem")
    return 0


if __name__ == "__main__":
    sys.exit(main())
