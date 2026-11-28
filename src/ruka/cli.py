"""Command line entry point: ``ruka <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from ruka.experiment import (
    basin_grid,
    list_experiments,
    load_experiment,
    replicate_starts,
    run_experiment,
    save_experiment,
)
from ruka.flow.l0 import FlowParams
from ruka.geometry import SpecError, build, load
from ruka.geometry.export import export
from ruka.hair import generate


def _cmd_render(args: argparse.Namespace) -> int:
    from ruka.viz import heatmap, section, surface3d

    spec = load(args.spec)
    grid = build(spec)
    out = Path(args.out or f"out/{spec.name}")
    out.mkdir(parents=True, exist_ok=True)

    made = []
    if not args.only or "heatmap" in args.only:
        made.append(heatmap.render(grid, spec, out / "heatmap.png"))
    if not args.only or "section" in args.only:
        made.append(section.render(grid, spec, out / "section.png"))
    if not args.only or "3d" in args.only:
        made.append(surface3d.render(grid, spec, out / "surface3d.png"))

    npz, manifest = export(grid, spec, out)
    print(f"ruka: {spec.name}  maska {grid.area_mm2:.0f} mm2  "
          f"Z max {float(grid.Z.max()):.1f} mm")
    print(f"  -> {npz}")
    print(f"  -> {manifest}")
    for p in made:
        print(f"  -> {p}")
    return 0


def _interior_max(grid, margin: int = 2) -> float:
    """Largest slope away from the silhouette, where the edge is vertical by design."""
    s = grid.slope()
    m = grid.mask.copy()
    for _ in range(margin):
        m &= np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return float(np.nanmax(s[m]))


def _cmd_info(args: argparse.Namespace) -> int:
    spec = load(args.spec)
    grid = build(spec)
    gx, gy, gz = grid.gravity(spec.orientation)
    print(f"name        {spec.name}")
    print(f"domain      x={spec.domain.x} y={spec.domain.y} @ {spec.domain.resolution} mm")
    print(f"grid        {grid.shape[0]} x {grid.shape[1]} bodů")
    print(f"mask area   {grid.area_mm2:.0f} mm2")
    print(f"Z           min {grid.Z[grid.mask].min():.2f}  max {grid.Z.max():.2f} mm")
    print(f"slope       max mimo hranu {_interior_max(grid) * 100:.0f} %")
    print(f"gravity     ({gx:.3f}, {gy:.3f}, {gz:.3f})")
    print(f"fingers     {', '.join(spec.finger_names)}")
    return 0


def _parse_start(value: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"start musí být 'x,y' v milimetrech, například '40,-5'; dostal jsem {value!r}"
        ) from exc
    return x, y


def _cmd_run(args: argparse.Namespace) -> int:
    from ruka.experiment.store import load_traces
    from ruka.viz import basins, paths

    spec = load(args.spec)
    grid = build(spec)
    hairs = generate(grid, args.hairs, density=args.density, seed=args.seed) if args.hairs else None
    gravity = grid.gravity(spec.orientation)

    params = FlowParams(
        beta=args.beta,
        stick_threshold=args.stick,
        hair_barrier=args.barrier,
    )

    if args.mode == "replicate":
        starts = replicate_starts(args.start, args.n, jitter=args.jitter,
                                  seed=args.seed, grid=grid)
        name = args.name or f"replicate_{args.start[0]:g}_{args.start[1]:g}"
    else:
        starts = basin_grid(grid, spacing=args.spacing, margin=3.0)
        name = args.name or "basins"

    print(f"ruka run: {name}  {len(starts)} kapek  beta={params.beta}  "
          f"chlupy={args.hairs or 'žádné'}")
    experiment = run_experiment(name, grid, hairs, starts, params, gravity,
                                seed=args.seed)
    out = save_experiment(experiment, args.out or "out/results")

    summary = experiment.summary()
    print(f"  hotovo: {summary['n']} kapek, konce {summary['exit_counts']}")
    print(f"  medián délky {summary['length_median_mm']:.0f} mm, "
          f"rozptyl konců {summary['end_spread_mm']:.1f} mm")
    print(f"  -> {out}")

    traces = load_traces(out)
    if args.mode == "replicate":
        made = paths.render_paths(
            grid, traces, out / "paths.png",
            title=f"{name}: {len(traces)} kapek z jednoho místa",
        )
        print(f"  -> {made}")
    else:
        ends = np.array([t.end for t in traces])
        made = basins.render_basins(
            grid, starts, ends, out / "basins.png",
            fingers=basins.finger_spans(spec),
            title=f"{name}: {len(starts)} startovních bodů",
        )
        print(f"  -> {made}")
    return 0


def _cmd_experiments(args: argparse.Namespace) -> int:
    rows = list_experiments(args.out or "out/results")
    if not rows:
        print("žádné experimenty")
        return 0
    for row in rows:
        print(f"{row['name']:30s} {row['n_drops']:6} kapek  {row['created_utc']}")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    meta = load_experiment(args.path)
    print(f"{meta['name']}  ({meta['n_drops']} kapek, {meta['created_utc']})")
    if meta.get("notes"):
        print(f"  poznámka: {meta['notes']}")
    print(f"  parametry: {meta['params']}")
    s = meta["summary"]
    print(f"  konce: {s['exit_counts']}")
    print(f"  délka medián {s['length_median_mm']:.0f} mm, "
          f"tortuozita {s['tortuosity_median']:.2f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ruka", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="vykreslí heatmapu, řez a 3D náhled")
    r.add_argument("spec", help="cesta k YAML specu ruky")
    r.add_argument("-o", "--out", help="výstupní adresář (výchozí out/<name>)")
    r.add_argument("--only", nargs="+", choices=["heatmap", "section", "3d"])
    r.set_defaults(func=_cmd_render)

    i = sub.add_parser("info", help="vypíše souhrn modelu")
    i.add_argument("spec")
    i.set_defaults(func=_cmd_info)

    r = sub.add_parser("run", help="spustí dávku kapek")
    r.add_argument("spec", help="cesta k YAML specu ruky")
    r.add_argument("--mode", choices=["replicate", "basins"], default="replicate",
                   help="replicate: N kapek z jednoho místa; basins: mřížka startů")
    r.add_argument("--start", type=_parse_start, default=(40.0, -5.0),
                   help="startovní bod 'x,y' (jen pro --mode replicate)")
    r.add_argument("-n", type=int, default=200, help="počet kapek (replicate)")
    r.add_argument("--spacing", type=float, default=8.0,
                   help="rozestup startů v mm (basins)")
    r.add_argument("--jitter", type=float, default=0.5,
                   help="šum startovní polohy v mm")
    r.add_argument("--hairs", default="distal",
                   help="pattern chlupů, nebo 'none' (výchozí distal)")
    r.add_argument("--density", type=float, default=20.0,
                   help="hustota chlupů na cm2")
    r.add_argument("--beta", type=float, default=3.0,
                   help="inverzní teplota; větší = determinističtější")
    r.add_argument("--stick", type=float, default=0.0,
                   help="práh pinningu v mm spádu")
    r.add_argument("--barrier", type=float, default=1.5,
                   help="cena za přejetí chlupu napříč, v mm")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--name", default=None)
    r.add_argument("-o", "--out", default=None, help="kořen pro výsledky")
    r.set_defaults(func=_cmd_run)

    e = sub.add_parser("experiments", help="vypíše uložené experimenty")
    e.add_argument("-o", "--out", default=None)
    e.set_defaults(func=_cmd_experiments)

    sh = sub.add_parser("show", help="shrnutí jednoho experimentu")
    sh.add_argument("path")
    sh.set_defaults(func=_cmd_show)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except SpecError as exc:
        print(f"chyba ve specu: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"chyba: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
