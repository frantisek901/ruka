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
    #: Which simulator to use.  Subclasses set it; L0Experiment leaves it as
    #: the random walk.  Keeping it a module attribute rather than a flag means
    #: a new level is one small subclass, not a branch in every method.
    simulator = staticmethod(simulate_batch)

    def run(self) -> "Experiment":
        gravity = self.gravity
        self.traces = self.simulator(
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
    """Experiment run with the random-walk model."""

    gravity_vector: tuple[float, float, float] = (0.0, 0.0, -1.0)

    @property
    def gravity(self) -> tuple[float, float, float]:
        return self.gravity_vector


@dataclass
class L1Experiment(Experiment):
    """Experiment run with the force-balance model.

    ``params`` must be an :class:`~ruka.flow.l1.L1Params`, and ``drop_radius`` is
    carried separately because L2-style simulators need it as a keyword.
    """

    gravity_vector: tuple[float, float, float] = (0.0, 0.0, -1.0)
    drop_radius_mm: float = 4.0

    @property
    def gravity(self) -> tuple[float, float, float]:
        return self.gravity_vector

    def run(self) -> "L1Experiment":
        from ruka.flow.l1 import simulate_batch_l1

        self.traces = simulate_batch_l1(
            self.grid, self.hairs, self.starts, self.params, self.gravity, self.seed
        )
        return self


@dataclass
class L2Experiment(Experiment):
    """Experiment run with the deformable-patch model.

    ``hairs`` must be ``None``: L2 cannot represent a hair, and passing one
    raises rather than silently ignoring it.
    """

    gravity_vector: tuple[float, float, float] = (0.0, 0.0, -1.0)
    drop_radius_mm: float = 4.0

    @property
    def gravity(self) -> tuple[float, float, float]:
        return self.gravity_vector

    def run(self) -> "L2Experiment":
        from ruka.flow.l2 import simulate_batch_l2

        if self.hairs is not None and len(getattr(self.hairs, "x", [])):
            raise ValueError("L2 neumí chlupy; spusť ji s hairs=None")
        self.traces = simulate_batch_l2(
            self.grid, None, self.starts, self.params, self.gravity, self.seed,
            drop_radius_mm=self.drop_radius_mm,
        )
        return self


def run_experiment(
    name: str,
    grid: Grid,
    hairs: HairField | None,
    starts: np.ndarray,
    params: FlowParams = FlowParams(),
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    seed: int | None = None,
    notes: str = "",
    model: str = "L0",
    drop_radius_mm: float = 4.0,
) -> Experiment:
    """Build, run and return an experiment in one call.

    ``model`` picks the level: ``L0`` (default), ``L1`` or ``L2``.  The returned
    object is the matching subclass, but every one of them has the same
    ``table``/``summary``/``traces`` interface, so callers do not have to care.
    """
    cls = {"L0": L0Experiment, "L1": L1Experiment, "L2": L2Experiment}[model]
    extra = {} if model == "L0" else {"drop_radius_mm": drop_radius_mm}
    exp = cls(
        name=name,
        grid=grid,
        hairs=hairs,
        starts=np.atleast_2d(np.asarray(starts, dtype=float)),
        params=params,
        seed=seed,
        notes=notes,
        gravity_vector=gravity,
        **extra,
    )
    return exp.run()
