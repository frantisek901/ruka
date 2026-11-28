"""Running an experiment and reducing it to a table.

An experiment is deliberately dumb: a hand, a hair pattern, a set of starts and a
set of parameters.  Everything it produces is a table, so the results can be read
in R, in a spreadsheet, or by a person wondering why a number looks wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ruka.flow.l0 import DropTrace, FlowParams, simulate_batch
from ruka.geometry.grid import Grid
from ruka.hair.field import HairField


@dataclass
class Experiment:
    """A named run with everything needed to reproduce it."""

    name: str
    grid: Grid
    hairs: HairField | None
    starts: np.ndarray
    params: FlowParams
    seed: int | None = None
    notes: str = ""
    traces: list[DropTrace] = field(default_factory=list)

    # ---------------------------------------------------------------- running
    def run(self) -> "Experiment":
        gravity = self.gravity
        self.traces = simulate_batch(
            self.grid, self.hairs, self.starts, self.params, gravity, self.seed
        )
        return self

    # ------------------------------------------------------------- derivatives
    @property
    def gravity(self) -> tuple[float, float, float]:
        """Gravity in hand coordinates; subclasses must supply it."""
        raise NotImplementedError

    def table(self) -> dict[str, np.ndarray]:
        """One row per drop: the summary table every downstream tool reads."""
        if not self.traces:
            raise RuntimeError("experiment ještě neběžel; zavolej run()")
        t = self.traces
        return {
            "start_x": np.array([tr.start[0] for tr in t]),
            "start_y": np.array([tr.start[1] for tr in t]),
            "end_x": np.array([tr.end[0] for tr in t]),
            "end_y": np.array([tr.end[1] for tr in t]),
            "start_z": np.array([tr.z[0] for tr in t]),
            "end_z": np.array([tr.z[-1] for tr in t]),
            "steps": np.array([tr.steps for tr in t], dtype=int),
            "length_mm": np.array([tr.length_mm for tr in t]),
            "tortuosity": np.array([tr.tortuosity for tr in t]),
            "drop_mm": np.array([tr.drop_mm for tr in t]),
            "exit": np.array([tr.reason.value for tr in t], dtype=object),
        }

    def summary(self) -> dict[str, Any]:
        """Aggregate numbers, the ones worth printing in a report."""
        table = self.table()
        exit_counts: dict[str, int] = {}
        for e in table["exit"]:
            exit_counts[str(e)] = exit_counts.get(str(e), 0) + 1
        finite_tort = table["tortuosity"][np.isfinite(table["tortuosity"])]
        return {
            "name": self.name,
            "n": len(self.traces),
            "exit_counts": exit_counts,
            "length_median_mm": float(np.median(table["length_mm"])),
            "tortuosity_median": float(np.median(finite_tort)) if len(finite_tort) else None,
            "end_x_sd_mm": float(np.std(table["end_x"])),
            "end_y_sd_mm": float(np.std(table["end_y"])),
            "end_spread_mm": float(
                np.hypot(np.std(table["end_x"]), np.std(table["end_y"]))
            ),
        }


@dataclass
class L0Experiment(Experiment):
    """Concrete experiment for the L0 model."""

    gravity_vector: tuple[float, float, float] = (0.0, 0.0, -1.0)

    @property
    def gravity(self) -> tuple[float, float, float]:
        return self.gravity_vector


def run_experiment(
    name: str,
    grid: Grid,
    hairs: HairField | None,
    starts: np.ndarray,
    params: FlowParams = FlowParams(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    seed: int | None = None,
    notes: str = "",
) -> L0Experiment:
    """Build, run and return an experiment in one call."""
    exp = L0Experiment(
        name=name,
        grid=grid,
        hairs=hairs,
        starts=np.atleast_2d(np.asarray(starts, dtype=float)),
        params=params,
        seed=seed,
        notes=notes,
        gravity_vector=gravity,
    )
    return exp.run()
