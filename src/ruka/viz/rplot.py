"""Bridge from Python to the R plotting script.

Python writes tidy CSVs; ``R/plots.R`` draws them with ggplot2.  This module
holds the one function that runs the script, so the calling code never has to
know about subprocesses or the location of the R files.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

#: Where the R scripts live, relative to the repository root.
R_DIR = Path(__file__).resolve().parents[3] / "R"


class PlotError(RuntimeError):
    """Raised when R is missing or the plot script fails."""


def rscript_available() -> bool:
    return shutil.which("Rscript") is not None


def render(kind: str, data_dir: str | Path, out_path: str | Path,
           r_dir: Path | None = None) -> Path:
    """Run ``R/plots.R`` for one figure.

    Parameters
    ----------
    kind
        Figure type the script knows: ``heatmap``, ``paths``, ``basins``,
        ``section``, ``trajectories``.
    data_dir
        Directory holding the CSVs and ``meta.json`` for this figure.
    out_path
        Where the PNG should be written.
    """
    data_dir = Path(data_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    script = (r_dir or R_DIR) / "plots.R"
    if not script.is_file():
        raise PlotError(f"R skript nenalezen: {script}")
    if not rscript_available():
        raise PlotError(
            "Rscript není v PATH. Grafy kreslí R s ggplot2; nainstruj R, "
            "nebo použij --backend python pro záložní matplotlib verzi."
        )

    result = subprocess.run(
        ["Rscript", str(script), kind, str(data_dir), str(out_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise PlotError(
            f"R skript selhal ({kind}):\n{result.stderr.strip()}"
        )
    if not out_path.is_file():
        raise PlotError(f"R skript nedoběhl k souboru {out_path}")
    return out_path


def render_many(jobs: list[tuple[str, Path, Path]]) -> list[Path]:
    """Render several figures, stopping at the first failure."""
    return [render(kind, data, out) for kind, data, out in jobs]
