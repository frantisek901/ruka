"""Compare models on the same hand and the same starts.

The point of having L0, L1 and L2 side by side is not to find out which is
"right"; it is to find out *where they disagree*, because a disagreement is
either a bug in one of them or a physical effect the cheap model cannot see.
Both are worth knowing, and the second is usually the interesting one.

Every comparison produces a table with one row per (model, start) and a summary
that says how often the models agree about where a drop ends up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ruka.experiment.run import run_experiment
from ruka.flow.l0 import FlowParams, simulate_batch
from ruka.geometry.grid import Grid
from ruka.hair.field import HairField, HairTensor


@dataclass
class ModelRun:
    """One model applied to one set of starts."""

    name: str
    traces: list
    params: dict = field(default_factory=dict)

    def ends(self) -> np.ndarray:
        return np.array([t.end for t in self.traces])

    def regions(self, fingers=None) -> np.ndarray:
        from ruka.viz.basins import exit_region

        return np.array(
            [exit_region(float(x), float(y), fingers) for x, y in self.ends()]
        )

    def exit_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self.traces:
            counts[t.reason.value] = counts.get(t.reason.value, 0) + 1
        return counts

    def median_length(self) -> float:
        return float(np.median([t.length_mm for t in self.traces]))


def run_model(
    name: str,
    simulate: Callable,
    grid: Grid,
    hairs: HairField | HairTensor | None,
    starts: np.ndarray,
    params,
    gravity: tuple[float, float, float],
    seed: int | None,
) -> ModelRun:
    """Apply one simulator to a batch of starts."""
    traces = simulate(grid, hairs, starts, params, gravity, seed)
    return ModelRun(name=name, traces=traces, params=dict(vars(params)) if hasattr(params, "__dict__") else {})


def compare_models(
    grid: Grid,
    hairs: HairField | None,
    starts: np.ndarray,
    l0_params: FlowParams,
    l1_params,
    gravity: tuple[float, float, float],
    seed: int = 1,
    models: tuple[str, ...] = ("L0", "L1"),
    l2_params=None,
    drop_radius_mm: float = 4.0,
) -> dict[str, ModelRun]:
    """Run each requested model on identical starts.

    Every level accepts the same call signature, which is what makes this a loop
    rather than three special cases.  L2 needs two extra keyword arguments (the
    drop radius and contact angle) because the film model has to know the size of
    the drop it is initialising.
    """
    from ruka.flow.l1 import simulate_batch_l1
    from ruka.flow.l2 import simulate_batch_l2

    runs: dict[str, ModelRun] = {}

    if "L0" in models:
        runs["L0"] = run_model("L0", simulate_batch, grid, hairs, starts,
                               l0_params, gravity, seed)
    if "L1" in models:
        runs["L1"] = run_model("L1", simulate_batch_l1, grid, hairs, starts,
                               l1_params, gravity, seed)
    if "L2" in models:
        params2 = l2_params if l2_params is not None else _default_l2()
        traces = simulate_batch_l2(grid, None, starts, params2, gravity, seed,
                                   drop_radius_mm=drop_radius_mm)
        runs["L2"] = ModelRun(name="L2", traces=traces)
    return runs


def _default_l2():
    from ruka.flow.l2 import L2Params

    return L2Params()


def agreement_table(
    runs: dict[str, ModelRun],
    fingers=None,
) -> dict[str, np.ndarray]:
    """Per start: where does each model end up, and do they agree?

    Agreement is measured two ways, because they fail independently:

    * by exit region -- did both drops leave through the same part of the hand?
    * by distance -- are the endpoints within one drop diameter of each other?

    A pair that agrees by region but not distance travelled the same way and
    stopped at different places; the reverse is two different routes with a
    coincidental shared destination.
    """
    names = list(runs)
    base = runs[names[0]]
    n = len(base.traces)

    table: dict[str, np.ndarray] = {}
    for name in names:
        ends = runs[name].ends()
        table[f"end_x_{name}"] = ends[:, 0]
        table[f"end_y_{name}"] = ends[:, 1]
        table[f"reason_{name}"] = np.array([t.reason.value for t in runs[name].traces],
                                          dtype=object)
        table[f"length_{name}"] = np.array([t.length_mm for t in runs[name].traces])
        table[f"steps_{name}"] = np.array([t.steps for t in runs[name].traces], dtype=int)
        table[f"region_{name}"] = runs[name].regions(fingers)

    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            ea = runs[na].ends()
            eb = runs[nb].ends()
            table[f"distance_{na}_{nb}"] = np.hypot(ea[:, 0] - eb[:, 0],
                                                    ea[:, 1] - eb[:, 1])
            table[f"same_region_{na}_{nb}"] = (
                table[f"region_{na}"] == table[f"region_{nb}"]
            )
    assert len(table[f"end_x_{names[0]}"]) == n
    return table


def summarise_comparison(runs: dict[str, ModelRun], fingers=None) -> dict:
    """The numbers worth printing after a comparison run."""
    table = agreement_table(runs, fingers)
    names = list(runs)
    out: dict = {"models": {}}
    for name in names:
        out["models"][name] = {
            "exit_counts": runs[name].exit_counts(),
            "median_length_mm": runs[name].median_length(),
            "median_steps": float(np.median(table[f"steps_{name}"])),
        }

    out["pairs"] = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            dist = table[f"distance_{na}_{nb}"]
            same = table[f"same_region_{na}_{nb}"]
            out["pairs"][f"{na}_vs_{nb}"] = {
                "same_region_fraction": float(np.mean(same)),
                "median_endpoint_distance_mm": float(np.median(dist)),
                "max_endpoint_distance_mm": float(np.max(dist)),
            }
    return out
