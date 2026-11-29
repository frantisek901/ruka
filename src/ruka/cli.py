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


def _figure_root(args: argparse.Namespace, name: str) -> Path:
    base = Path(args.fig or "out/fig") / name
    (base / "data").mkdir(parents=True, exist_ok=True)
    return base


def _cmd_render(args: argparse.Namespace) -> int:
    """Write the hand field, then draw its figures with R."""
    from ruka.viz import rplot, tables

    spec = _with_resolution(load(args.spec), args.resolution)
    grid = build(spec)
    out = Path(args.out or f"out/{spec.name}")
    out.mkdir(parents=True, exist_ok=True)

    npz, manifest = export(grid, spec, out)
    print(f"ruka: {spec.name}  maska {grid.area_mm2:.0f} mm2  "
          f"Z max {float(grid.Z.max()):.1f} mm  res {grid.resolution} mm")
    print(f"  -> {npz}")
    print(f"  -> {manifest}")

    figures = []
    if not args.only or "heatmap" in args.only:
        figures.append(("heatmap", out / "heatmap.png"))
    if not args.only or "section" in args.only:
        figures.append(("section", out / "section.png"))

    for kind, png in figures:
        base = Path(args.fig or "out/fig") / f"{spec.name}_{kind}"
        data = base / "data"
        data.mkdir(parents=True, exist_ok=True)
        tables.write_grid_csv(grid, data / "grid.csv")
        tables.write_meta(
            data, name=spec.name, tilt=spec.orientation.tilt_deg,
            resolution=grid.resolution,
        )
        if kind == "section":
            xs = np.array([q[0] for q in spec.palm.outline])
            at_x = float(xs.mean()) + 0.35 * float(xs.max() - xs.min())
            tables.write_section_csv(grid, at_x, data / "section.csv")
            tables.write_meta(
                data, name=spec.name, tilt=spec.orientation.tilt_deg,
                resolution=grid.resolution, at_x=at_x,
            )
        try:
            print(f"  -> {rplot.render(kind, data, png)}")
        except rplot.PlotError as exc:
            print(f"  graf {kind} se nepovedl: {exc}", file=sys.stderr)
            return 3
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


def _with_resolution(spec, resolution: float | None):
    """Return the spec unchanged, or a copy on a finer or coarser grid."""
    if resolution is None:
        return spec
    from ruka.geometry.spec import Domain

    dom = Domain(x=spec.domain.x, y=spec.domain.y, resolution=resolution)
    return type(spec)(**{**spec.__dict__, "domain": dom})


def _cmd_run(args: argparse.Namespace) -> int:
    from ruka.experiment.store import load_traces
    from ruka.viz import basins

    from ruka.viz import rplot, tables

    spec = _with_resolution(load(args.spec), args.resolution)
    grid = build(spec)
    hairs = (
        generate(grid, args.hairs, density=args.density, seed=args.seed)
        if args.hairs else None
    )
    gravity = grid.gravity(spec.orientation)

    if args.model == "L0":
        params = FlowParams(
            beta=args.beta,
            stick_threshold=args.stick,
            hair_barrier=args.barrier,
        )
    elif args.model == "L1":
        from ruka.flow.l1 import DropSpec, L1Params

        params = L1Params(
            drop=DropSpec(radius_mm=args.drop_radius),
            hair_force=args.barrier * 0.008,
        )
    else:
        from ruka.flow.l2 import L2Params

        params = L2Params()
        if hairs is not None:
            print("  poznámka: L2 neumí chlupy, chlupy se ignorují", file=sys.stderr)
            hairs = None

    if args.mode == "replicate":
        starts = replicate_starts(args.start, args.n, jitter=args.jitter,
                                  seed=args.seed, grid=grid)
        groups = [starts]
        name = args.name or f"replicate_{args.start[0]:g}_{args.start[1]:g}"
    else:
        starts = basin_grid(grid, spacing=args.spacing, margin=3.0)
        reps = max(1, args.replicates)
        rng = np.random.default_rng(args.seed)
        groups = [
            starts + rng.normal(0.0, args.jitter, size=starts.shape)
            for _ in range(reps)
        ]
        for g_ in groups:
            g_[:, :] = g_[grid.lookup_mask(g_[:, 0], g_[:, 1])]
        groups = [g_ for g_ in groups if len(g_)]
        name = args.name or ("basins" if reps == 1 else f"basins_r{reps}")

    n_drops = sum(len(g_) for g_ in groups)
    extra = f"beta={params.beta}" if args.model == "L0" else f"R={args.drop_radius:g} mm"
    print(f"ruka run: {name}  {len(starts)} startů x {len(groups)} replik "
          f"= {n_drops} kapek  {args.model}  res {grid.resolution} mm  {extra}  "
          f"chlupy={args.hairs or 'žádné'}")

    experiments = []
    all_traces = []
    for k, group in enumerate(groups):
        exp = run_experiment(
            f"{name}_rep{k}" if len(groups) > 1 else name,
            grid, hairs, group, params, gravity,
            seed=None if args.seed is None else args.seed + k,
            model=args.model,
            drop_radius_mm=args.drop_radius,
        )
        experiments.append(exp)
        all_traces.extend(exp.traces)

    out = save_experiment(experiments[0], args.out or "out/results")
    # a replicate run writes the pooled table and every replicate's paths
    if len(groups) > 1:
        from ruka.experiment.run import L0Experiment
        pooled = L0Experiment(
            name=name, grid=grid, hairs=hairs, starts=starts, params=params,
            seed=args.seed, gravity_vector=gravity, traces=all_traces,
        )
        experiment = pooled
        out = save_experiment(pooled, args.out or "out/results")
        for k, exp in enumerate(experiments):
            save_experiment(exp, args.out or "out/results")
    else:
        experiment = experiments[0]

    summary = experiment.summary()
    print(f"  hotovo: {summary['n']} kapek, konce {summary['exit_counts']}")
    print(f"  medián délky {summary['length_median_mm']:.0f} mm, "
          f"rozptyl konců {summary['end_spread_mm']:.1f} mm")
    print(f"  -> {out}")

    traces = load_traces(out)
    if args.mode == "replicate":
        base = Path(args.fig or "out/fig") / f"{name}_paths"
        data = base / "data"
        data.mkdir(parents=True, exist_ok=True)
        tables.write_grid_csv(grid, data / "grid.csv")
        tables.write_paths_csv(traces, data / "paths.csv")
        tables.write_meta(
            data, title=f"{name}: {len(traces)} kapek z jednoho místa",
            n_drops=len(traces), resolution=grid.resolution,
            model=args.model, drop_radius=args.drop_radius,
        )
        try:
            print(f"  -> {rplot.render('paths', data, out / 'paths.png')}")
        except rplot.PlotError as exc:
            print(f"  graf se nepovedl: {exc}", file=sys.stderr)
            return 3
    else:
        ends_all = np.array([t.end for t in traces])
        ends_by_start = np.array([t.end for t in traces]).reshape(
            len(groups), len(starts), 2
        )
        per_start = [ends_by_start[k] for k in range(len(groups))]
        fingers = basins.finger_spans(spec)

        stats = basins.summarise_replicates(
            [ends_by_start[:, k, :] for k in range(len(starts))], fingers,
            spec=spec, granularity="finger",
        )
        base = Path(args.fig or "out/fig") / f"{name}_basins"
        data = base / "data"
        data.mkdir(parents=True, exist_ok=True)
        tables.write_grid_csv(grid, data / "grid.csv")
        tables.write_basin_csv(starts, stats, data / "basins.csv")
        tables.write_meta(
            data,
            title=f"{name}: {len(starts)} startů, {len(groups)} replik",
            n_starts=len(starts), n_reps=len(groups),
            resolution=grid.resolution, model=args.model,
            drop_radius=args.drop_radius,
        )
        try:
            print(f"  -> {rplot.render('basins', data, out / 'basins.png')}")
        except rplot.PlotError as exc:
            print(f"  graf se nepovedl: {exc}", file=sys.stderr)
            return 3
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Run two or three models on the same starts and report where they diverge."""
    import json as _json

    from ruka.experiment.compare import compare_models, summarise_comparison
    from ruka.flow.l0 import FlowParams
    from ruka.flow.l1 import DropSpec, L1Params
    from ruka.flow.l2 import L2Params
    from ruka.viz import rplot, tables

    spec = _with_resolution(load(args.spec), args.resolution)
    grid = build(spec)
    hairs = (
        generate(grid, args.hairs, density=args.density, seed=args.seed)
        if args.hairs and "L2" not in args.models else
        (generate(grid, args.hairs, density=args.density, seed=args.seed)
         if args.hairs else None)
    )
    gravity = grid.gravity(spec.orientation)

    if args.mode == "replicate":
        starts = replicate_starts(args.start, args.n, jitter=args.jitter,
                                  seed=args.seed, grid=grid)
    else:
        starts = basin_grid(grid, spacing=args.spacing, margin=3.0)
        if len(starts) > args.max_starts:
            rng = np.random.default_rng(args.seed)
            pick = rng.choice(len(starts), args.max_starts, replace=False)
            starts = starts[np.sort(pick)]

    print(f"ruka compare: {len(starts)} startů, modely {', '.join(args.models)}, "
          f"kapka R={args.drop_radius:g} mm, res {grid.resolution} mm")

    runs = compare_models(
        grid, hairs, starts,
        FlowParams(beta=args.beta),
        L1Params(drop=DropSpec(radius_mm=args.drop_radius)),
        gravity,
        seed=args.seed or 1,
        models=tuple(args.models),
        l2_params=L2Params(),
        drop_radius_mm=args.drop_radius,
    )
    summary = summarise_comparison(runs,
                                   fingers=__import__("ruka.viz.basins",
                                                      fromlist=["finger_spans"]
                                                      ).finger_spans(spec))

    out = Path(args.out or "out/results") / f"compare_{args.name or 'default'}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        _json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  -> {out / 'summary.json'}")
    for name, info in summary["models"].items():
        print(f"  {name}: konce {info['exit_counts']}, "
              f"délka {info['median_length_mm']:.0f} mm")
    for pair, info in summary["pairs"].items():
        print(f"  {pair}: shoda oblastí {info['same_region_fraction']*100:.0f} %, "
              f"vzdálenost konců {info['median_endpoint_distance_mm']:.1f} mm")

    base = Path(args.fig or "out/fig") / f"compare_{args.name or 'default'}"
    data = base / "data"
    data.mkdir(parents=True, exist_ok=True)
    tables.write_grid_csv(grid, data / "grid.csv")
    tables.write_starts_csv(starts, data / "starts.csv")
    tables.write_comparison_csv(comparison_table(runs), data / "comparison.csv")
    tables.write_meta(
        data, title=f"srovnání modelů: {args.name or ''}".strip(),
        n_starts=len(starts), models=list(args.models),
        drop_radius=args.drop_radius, resolution=grid.resolution,
    )
    try:
        print(f"  -> {rplot.render('comparison', data, out / 'comparison.png')}")
    except rplot.PlotError as exc:
        print(f"  graf se nepovedl: {exc}", file=sys.stderr)
        return 3
    return 0


def comparison_table(runs):
    from ruka.experiment.compare import agreement_table

    return agreement_table(runs)


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Compare a measured drop path with a simulation on the same geometry."""
    import json as _json

    from ruka.calibrate.compare import compare_track
    from ruka.calibrate.track import Track, track_from_frames
    from ruka.flow.l0 import FlowParams
    from ruka.hair import generate
    from ruka.viz import tables

    if args.track_csv:
        try:
            track = Track.from_csv(args.track_csv)
        except ValueError as exc:
            print(f"chyba: {exc}", file=sys.stderr)
            return 2
    elif args.frames:
        frames = [__import__("matplotlib.image", fromlist=["imread"]).imread(f)
                  for f in args.frames]
        track = track_from_frames(frames, fps=args.fps, px_per_mm=args.px_per_mm)
    else:
        print("chyba: dej --frames s cestami k obrázkům, nebo --track-csv",
              file=sys.stderr)
        return 2

    print(f"měření: {len(track)} vzorků, průměrná jistota {track.mean_confidence:.2f}, "
          f"délka {track.length_mm:.1f} mm")
    if track.flagged:
        print(f"  označené skoky: {len(track.flagged)} snímků", file=sys.stderr)

    spec = _with_resolution(load(args.spec), args.resolution)
    grid = build(spec)
    hairs = generate(grid, args.hairs, density=args.density, seed=args.seed) if args.hairs else None
    gravity = grid.gravity(spec.orientation)

    # the simulation starts where the measurement starts
    start = (float(track.x_mm[0]), float(track.y_mm[0]))
    if not grid.lookup_mask(*start):
        print(f"  pozor: start {start} není na ruce; zkontroluj px_per_mm",
              file=sys.stderr)

    params = FlowParams(beta=args.beta)
    from ruka.flow import simulate_batch
    trace = simulate_batch(grid, hairs, np.array([start]), params, gravity,
                           args.seed)[0]

    result = compare_track(track, trace)
    print(f"  {result.summary()}")
    print(f"  důvěryhodných vzorků {result.trusted_fraction:.0%}")

    out = Path(args.out or "out/calibration")
    out.mkdir(parents=True, exist_ok=True)
    track.to_csv(out / "measured.csv")
    (out / "comparison.json").write_text(
        _json.dumps(
            {
                "frechet_mm": result.frechet_mm,
                "endpoint_mm": result.endpoint_mm,
                "heading_deg": result.heading_deg,
                "length_ratio": result.length_ratio,
                "measured_length_mm": result.measured_length_mm,
                "simulated_length_mm": result.simulated_length_mm,
                "trusted_fraction": result.trusted_fraction,
                "mean_confidence": track.mean_confidence,
                "flagged_frames": track.flagged,
            },
            indent=2, ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # a two-path figure through R
    data = Path(args.fig or "out/fig") / "calibration" / "data"
    data.mkdir(parents=True, exist_ok=True)
    with (data / "paths.csv").open("w", encoding="utf-8", newline="") as fh:
        fh.write("trace,step,x,y\n")
        for k, (x, y) in enumerate(zip(track.x_mm, track.y_mm)):
            if np.isfinite(x) and np.isfinite(y):
                fh.write(f"measured,{k},{x:.3f},{y:.3f}\n")
        for k, (x, y) in enumerate(trace.points):
            fh.write(f"simulated,{k},{x[0]:.3f},{x[1]:.3f}\n")
    tables.write_grid_csv(grid, data / "grid.csv")
    tables.write_meta(data, title="kalibrace: měření vs simulace",
                      frechet_mm=result.frechet_mm,
                      measured_mm=result.measured_length_mm,
                      simulated_mm=result.simulated_length_mm)
    try:
        from ruka.viz import rplot
        print(f"  -> {rplot.render('calibration', data, out / 'calibration.png')}")
    except Exception as exc:  # noqa: BLE001 - the numbers are already saved
        print(f"  graf se nepovedl: {exc}", file=sys.stderr)
    print(f"  -> {out}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    """Read a photo and save the hair pattern it implies."""
    from ruka.hair.extract import extract
    from ruka.viz import rplot, tables

    field = extract(args.image, px_per_mm=args.px_per_mm,
                    min_strength=args.min_strength)
    print(f"obrázek {field.shape[1]} x {field.shape[0]} px, "
          f"průměrná orientace {field.mean_strength:.2f}")

    if field.mean_strength < 0.15:
        print("  pozor: pole je slabé, fotka nejspíš nemá dost kontrastní chlupy",
              file=sys.stderr)

    # write the field as a tidy grid for R, plus a text summary
    out = Path(args.out or "out/hair")
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.fig or "out/fig") / "hair"
    (data / "data").mkdir(parents=True, exist_ok=True)

    rows = []
    step = max(1, args.downsample)
    for j in range(0, field.shape[0], step):
        for i in range(0, field.shape[1], step):
            rows.append(f"{i},{j},{field.angle[j, i]:.4f},"
                        f"{field.strength[j, i]:.4f}")
    (data / "data" / "orientation.csv").write_text(
        "col,row,angle,strength\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )
    tables.write_meta(data / "data", px_per_mm=field.px_per_mm,
                      rows=field.shape[0], cols=field.shape[1],
                      mean_strength=field.mean_strength)
    try:
        print(f"  -> {rplot.render('hair', data / 'data', out / 'field.png')}")
    except rplot.PlotError as exc:
        print(f"  graf se nepovedl: {exc}", file=sys.stderr)
        return 3
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Start the hand editor and print its URL."""
    import time

    from ruka.web.server import serve

    server, port = serve(args.spec, port=args.port)
    url = f"http://127.0.0.1:{port}/"
    print(f"editor ruky: {url}")
    print("  (Ctrl+C ukončí; YAML zůstává zdroj pravdy)")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nkončím")
    finally:
        server.shutdown()
        server.server_close()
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

    r = sub.add_parser("render", help="vykreslí heatmapu a řez (ggplot2 přes R)")
    r.add_argument("spec", help="cesta k YAML specu ruky")
    r.add_argument("-o", "--out", help="výstupní adresář (výchozí out/<name>)")
    r.add_argument("--fig", default=None, help="kořen pro datové tabulky grafů")
    r.add_argument("--resolution", type=float, default=None)
    r.add_argument("--only", nargs="+", choices=["heatmap", "section"])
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
    r.add_argument("--model", choices=["L0", "L1", "L2"], default="L0",
                   help="která úroveň modelu počítá tok")
    r.add_argument("--drop-radius", type=float, default=4.0,
                   help="poloměr kapky v mm (L1, L2)")
    r.add_argument("--replicates", type=int, default=1,
                   help="kolik kapek na každý start v režimu basins")
    r.add_argument("--resolution", type=float, default=None,
                   help="rozlišení mřížky v mm; přebije hodnotu ze specu")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--name", default=None)
    r.add_argument("-o", "--out", default=None, help="kořen pro výsledky")
    r.add_argument("--fig", default=None, help="kořen pro datové tabulky grafů")
    r.set_defaults(func=_cmd_run)

    c = sub.add_parser("compare", help="srovná modely na stejných startech")
    c.add_argument("spec", help="cesta k YAML specu ruky")
    c.add_argument("--models", nargs="+", default=["L0", "L1"],
                   choices=["L0", "L1", "L2"])
    c.add_argument("--mode", choices=["replicate", "basins"], default="replicate")
    c.add_argument("--start", type=_parse_start, default=(120.0, -8.0))
    c.add_argument("-n", type=int, default=12)
    c.add_argument("--spacing", type=float, default=15.0)
    c.add_argument("--max-starts", type=int, default=20)
    c.add_argument("--jitter", type=float, default=0.5)
    c.add_argument("--drop-radius", type=float, default=4.0)
    c.add_argument("--hairs", default="distal")
    c.add_argument("--density", type=float, default=20.0)
    c.add_argument("--beta", type=float, default=3.0)
    c.add_argument("--resolution", type=float, default=None)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--name", default=None)
    c.add_argument("-o", "--out", default=None)
    c.add_argument("--fig", default=None)
    c.set_defaults(func=_cmd_compare)

    cb = sub.add_parser("calibrate", help="porovná měřenou dráhu se simulací")
    cb.add_argument("spec", help="cesta k YAML specu ruky")
    cb.add_argument("--frames", nargs="+", help="snímky videa v časovém pořadí")
    cb.add_argument("--track-csv", help="už hotová trajektorie (t,x,y,confidence)")
    cb.add_argument("--fps", type=float, default=30.0)
    cb.add_argument("--px-per-mm", type=float, default=10.0)
    cb.add_argument("--hairs", default="distal")
    cb.add_argument("--density", type=float, default=20.0)
    cb.add_argument("--beta", type=float, default=3.0)
    cb.add_argument("--resolution", type=float, default=None)
    cb.add_argument("--seed", type=int, default=1)
    cb.add_argument("-o", "--out", default=None)
    cb.add_argument("--fig", default=None)
    cb.set_defaults(func=_cmd_calibrate)

    ex = sub.add_parser("extract", help="vytáhne pattern chlupů z fotky")
    ex.add_argument("image", help="cesta k obrázku")
    ex.add_argument("--px-per-mm", type=float, default=None,
                    help="kolik pixelů je jeden milimetr kůže")
    ex.add_argument("--min-strength", type=float, default=0.25)
    ex.add_argument("--downsample", type=int, default=4)
    ex.add_argument("-o", "--out", default=None)
    ex.add_argument("--fig", default=None)
    ex.set_defaults(func=_cmd_extract)

    sv = sub.add_parser("serve", help="spustí webový editor ruky")
    sv.add_argument("spec", help="cesta k YAML specu ruky")
    sv.add_argument("--port", type=int, default=8765)
    sv.set_defaults(func=_cmd_serve)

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
