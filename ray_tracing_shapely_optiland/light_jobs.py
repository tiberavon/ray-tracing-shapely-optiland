"""
Python-specific module: light jobs -- the long steps of designing on the light, as stored sweeps
Copyright 2026 ray-tracing-shapely authors and contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

===============================================================================
A block's long step sent to workers, its result stored, read back the next time
===============================================================================
A block whose step takes minutes (the field measured until resolved) does not
run it in the kernel. It writes its inputs as JSON configurations, one a job,
and sends them as a sweep (`flows.sweep.run_sweep`) to workers on this machine.
Each configuration is stored as it ends, in the run folder the block is given;
the next run with the same inputs reads them back and traces nothing.

The jobs rebuild what they trace from JSON alone: the parts as the light block
made them solid (`LightTrace.entries`: each part's profile and index), the
source by its fields, and the axis by its point and direction.

    light_field_job       one group of rays: traced, its pieces summed on grids
    LightFieldSweepSpec   the sweep's spec: one job a configuration
    design_job            a design searched on the light: the blocks run by the worker
    DesignSweepOnLight    its spec: one job a search
    lenses_job            lenses shaped on the light at a plane: the thin layout, then real singlets
    LensesSweepOnLight    its spec: one job
    stored_sweep          send what is not stored, wait, read every one back
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.flows.sweep import SweepSpec

LIGHT_FIELD_PROCEDURE = "ray_tracing_shapely_optiland.light_jobs:light_field_job"


def _to_local(trace: Any, point: Sequence[float], direction: Sequence[float]) -> Any:
    """The trace's records seen from the chip: its point at the origin, its axis along +b (the records' points are
    (a, c, b)). Only what `segments_3d` reads is kept."""
    ux, uy = float(direction[0]), float(direction[1])
    rot = np.array([[uy, ux], [-ux, uy]])                 # local (a, b) to the scene's, as `placed_rays` turns
    shift = np.asarray(point, float)
    records = []
    for r in trace.records:
        pts = np.array(r.points, float)
        dirs = np.array(r.directions, float) if len(r.directions) else np.zeros((0, 3))
        if len(pts):
            pts[:, [0, 2]] = (pts[:, [0, 2]] - shift) @ rot
        if len(dirs):
            dirs[:, [0, 2]] = dirs[:, [0, 2]] @ rot
        records.append(SimpleNamespace(points=pts, directions=dirs, flux=r.flux, end=r.end))
    return SimpleNamespace(records=records)


def _source(led: Dict[str, Any]) -> Any:
    from .light_blocks import LED_SOURCE  # noqa: PLC0415
    return LED_SOURCE.parse(led)


def light_field_job(inputs: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """One independent group of rays of a measured field (an executor's procedure).

    ``parts`` (the parts made solid, as `LightTrace.entries`) traced in 3D with ``rays`` rays of ``led`` drawn with
    ``seed`` and placed at ``point`` shining along ``direction``; every piece of every ray (`segments_3d`, carried on to
    ``until_mm`` along the axis) summed on each of ``grids`` (``{"rho_edges", "z_edges"}``: the distance from the
    axis and along it, from the chip). ``spots`` (``[[distance_mm, radius_mm], ...]``) are read from the same rays
    (`delivered_3d`). Returns the sums (one (3, nz, nr) list per grid), the power in each spot, the rays, their power,
    how they ended and the seconds of the trace and of the sums.
    """
    from ray_tracing_shapely.analysis.measured_field_3d import RZGrid, track_sums_rz  # noqa: PLC0415

    from .compare_jobs import components_3d  # noqa: PLC0415
    from .light_blocks import placed_rays  # noqa: PLC0415
    from .setup_trace import delivered_3d, segments_3d, trace_setup_3d  # noqa: PLC0415

    point, direction = tuple(inputs["point"]), tuple(inputs["direction"])
    rays = int(inputs["rays"])
    t0 = time.perf_counter()
    source = placed_rays(_source(inputs["led"]).rays(rays, int(inputs.get("seed", 1))), point, direction)
    trace = trace_setup_3d(components_3d(list(inputs["parts"])), source, max_depth=int(inputs.get("max_bounces", 40)),
                           seed=int(inputs.get("seed", 1)))
    t1 = time.perf_counter()
    if ctx is not None:
        ctx.progress(1, 2, "traced")
    p0, p1, w = segments_3d(_to_local(trace, point, direction), float(inputs["until_mm"]))
    sums = [track_sums_rz(p0, p1, w, RZGrid(tuple(g["rho_edges"]), tuple(g["z_edges"]))).tolist()
            for g in inputs["grids"]]
    deg = float(np.degrees(np.arctan2(direction[1], direction[0])))
    spots = [delivered_3d(trace, (point[0] + float(d) * direction[0], point[1] + float(d) * direction[1]), deg,
                          2.0 * float(r)).power_w for d, r in inputs.get("spots", [])]
    return {"sums": sums, "spots": spots, "rays": rays, "power_w": float(trace.rays.power_w), "ends": trace.ends(),
            "pieces": int(len(w)), "trace_s": t1 - t0, "field_s": time.perf_counter() - t1}


class LightFieldSweepSpec(SweepSpec):  # type: ignore[misc,valid-type]
    """A `flows.sweep` spec of measured fields on the light blocks' parts: a configuration is `light_field_job`'s
    inputs, one seed each, so a field gains rays by adding configurations (the stored ones are not traced again).
    The metrics are the seconds and the pieces; the data is the job's whole answer."""

    name = "light_field"

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        from .nonimaging_on_light import FIELD_S_PER_RAY, trial_s  # noqa: PLC0415
        rays = int(config["rays"])
        return trial_s(rays) + FIELD_S_PER_RAY * rays * len(config["grids"])

    def jobs(self, config: Dict[str, Any], folder: Any, executor_kind: str) -> List[Any]:
        from ray_tracing_shapely.flows.executors import Job  # noqa: PLC0415
        return [Job(LIGHT_FIELD_PROCEDURE, dict(config), budget_s=self.work_s(config, executor_kind),
                    label=f"{config.get('label', 'field')}, seed {config.get('seed', 1)}")]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        r = results[0]
        return {"metrics": {"trace_s": r["trace_s"], "field_s": r["field_s"], "pieces": r["pieces"],
                            "rays": r["rays"]}, "curves": {}, "data": r}


def sweep_estimate_s(spec: SweepSpec, configs: Sequence[Dict[str, Any]], runs: Path, workers: int) -> Tuple[int, float]:
    """How many of ``configs`` are not stored in ``runs``, and the wall seconds they would take on ``workers``."""
    from ray_tracing_shapely.flows.sweep import SweepStore, config_id  # noqa: PLC0415
    with SweepStore(Path(runs) / f"{spec.name}.sqlite") as store:
        todo = [c for c in configs if not store.has(config_id(c))]
    core = sum(spec.work_s(c, "local_process") for c in todo)
    return len(todo), core / max(1, min(workers, len(todo) or 1))


def stored_sweep(spec: SweepSpec, configs: Sequence[Dict[str, Any]], runs: Path, *, workers: int = 4,
                 timeout_s: float = 3600.0) -> Tuple[List[Any], Dict[str, Any]]:
    """Every configuration's stored data, in order: those not stored in ``runs`` sent first to ``workers`` local
    workers and waited for. Returns the data and what ran (``traced``, ``stored_before``, ``wall_s``, ``failed``,
    ``warnings``).

    Raises:
        RuntimeError: A configuration that did not end stored (the run's failures named).
    """
    from ray_tracing_shapely.flows.executors import LocalProcessExecutor  # noqa: PLC0415
    from ray_tracing_shapely.flows.sweep import SweepStore, config_id, run_sweep  # noqa: PLC0415
    runs = Path(runs)
    runs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with SweepStore(runs / f"{spec.name}.sqlite") as store:
        todo = [c for c in configs if not store.has(config_id(c))]
        out: Dict[str, Any] = {"todo": 0, "skipped": len(configs), "failed": [], "warnings": []}
        if todo:
            executor = LocalProcessExecutor(runs / "jobs", max_workers=int(workers))
            out = run_sweep(spec, list(configs), executor, store, runs / "runs", go=True, timeout_s=timeout_s,
                            poll_s=2.0)
        missing = [config_id(c) for c in configs if not store.has(config_id(c))]
        if missing:
            raise RuntimeError(f"{len(missing)} of {len(configs)} configurations did not end stored; failed: "
                               f"{out.get('failed')}")
        data = [store.data(config_id(c)) for c in configs]
    return data, {"traced": int(out.get("todo", 0)), "stored_before": int(out.get("skipped", 0)),
                  "wall_s": time.time() - t0, "failed": out.get("failed", []), "warnings": out.get("warnings", [])}


def field_groups(base: Dict[str, Any], grids: Sequence[Any], runs: Path, *, start: int = 8, most: int = 48,
                 tolerance: Optional[float] = None, workers: int = 4, timeout_s: float = 3600.0
                 ) -> Tuple[List[Any], List[Dict[str, Any]], Dict[str, Any]]:
    """A field measured until its first grid is resolved: ``start`` groups (seeds 1, 2, ...), then the groups the
    first grid's worst cell needs, up to ``most`` (C-FIELD-15). Returns the fields (one `FieldRZ` a grid), each
    group's data, and what ran (the rounds, the groups, the rays, traced and stored before, the wall seconds)."""
    from ray_tracing_shapely.analysis.measured_field_3d import TOLERANCE, field_from_sums  # noqa: PLC0415
    tol = TOLERANCE if tolerance is None else float(tolerance)
    spec, groups, rounds = LightFieldSweepSpec(), int(start), []
    while True:
        configs = [dict(base, seed=s) for s in range(1, groups + 1)]
        data, ran = stored_sweep(spec, configs, runs, workers=workers, timeout_s=timeout_s)
        rays = sum(int(d["rays"]) for d in data)
        fields = [field_from_sums(g, np.array([d["sums"][i] for d in data]), rays) for i, g in enumerate(grids)]
        res = fields[0].resolution(tol)
        rounds.append({"groups": groups, **ran})
        if res.resolved or groups >= most:
            break
        groups = min(int(most), max(groups + 1, res.groups_needed() + 2))
    return fields, data, {"rounds": rounds, "groups": groups, "rays": rays, "tolerance": tol,
                          "traced": sum(r["traced"] for r in rounds),
                          "wall_s": sum(r["wall_s"] for r in rounds),
                          "core_s": sum(d["trace_s"] + d["field_s"] for d in data)}


# --- a design searched on the light: one job, the blocks run by the worker ------------------------------------

DESIGN_PROCEDURE = "ray_tracing_shapely_optiland.light_jobs:design_job"


def design_entry(entry: Dict[str, Any], values: Dict[str, float]) -> Dict[str, Any]:
    """The design ``entry`` with ``values`` in place of its own: a cup by its free proportions (an entry of
    `tir_cup_free`, which carries them) is made again from them; any other entry has its arguments replaced."""
    from ray_tracing_shapely.blocks import call_block  # noqa: PLC0415
    free = entry.get("free_proportions")
    if free is not None:
        given = {**free, **{k: float(v) for k, v in values.items()}}
        return call_block("tir_cup_free", {"name": entry["name"]} if entry.get("name") else {},
                          {k: v for k, v in given.items() if v is not None})["entry"]
    return {**entry, "args": {**entry.get("args", {}), **{k: float(v) for k, v in values.items()}}}


def design_light(inputs: Dict[str, Any], values: Dict[str, float], rays: int) -> Tuple[Dict[str, Any], Any]:
    """The design with ``values``, traced on the light and read as the blocks read it (`assemble`, `trace_on_light`,
    `light_reading`): the reading, and the entry."""
    from ray_tracing_shapely.blocks import call_block  # noqa: PLC0415
    entry = design_entry(inputs["entry"], values)
    axis = inputs["axis"]
    after = lenses_after(inputs["lenses"]) if inputs.get("lenses") else None
    if after is not None:
        top = top_along(entry, axis)
        if top > after.room_mm:
            raise ValueError(f"the design reaches {top:.2f} mm along the axis, past the {after.room_mm:.2f} mm the "
                             f"first lens leaves it ({after.min_air:g} mm of air kept)")
    scene = call_block("assemble", {"entries": [entry], "axes": [axis]})["scene"]
    light = call_block("trace_on_light", {"rays": int(rays), "seed": int(inputs.get("ray_seed", 1)),
                                          "max_bounces": int(inputs.get("max_bounces", 40)), "axis": axis,
                                          "led": inputs["led"]}, {"scene": scene})["light"]
    if after is None:
        read = call_block("light_reading", {"task": inputs["task"], "receiver": inputs.get("receiver", "air"),
                                            "against": bool(inputs.get("against", False))}, {"light": light})
        return read, entry
    return through_lenses(light, after), entry


def lenses_after(chain: Dict[str, Any]) -> Any:
    """`lenses_on_light`'s chain (the block's output) as lenses standing fixed above the source (`LensesAfter`):
    each position's gaps and spot counted from the source's plane."""
    from ray_tracing_shapely.analysis.light_merit import LightMerit  # noqa: PLC0415

    from .light_lenses import ConicSinglet, LensesAfter, LensesOnLight  # noqa: PLC0415
    d = chain["design"]
    design = LensesOnLight(**{**d, "singlets": tuple(ConicSinglet(**x) for x in d["singlets"]),
                              "gaps": tuple(tuple(g) for g in d["gaps"]),
                              "targets": tuple(LightMerit(**{**m, "distances_mm": tuple(m["distances_mm"])})
                                               for m in d["targets"])})
    return LensesAfter.from_design(design, float(chain["at_mm"]))


def top_along(entry: Dict[str, Any], axis: Any) -> float:
    """How far an entry's glass reaches along the axis from the axis's point (mm)."""
    from ray_tracing_shapely.analysis import scene_file as sf  # noqa: PLC0415
    from ray_tracing_shapely.analysis.glass_overlap import glass_outline  # noqa: PLC0415
    a = axis.as_dict() if hasattr(axis, "as_dict") else axis
    p, d = np.asarray(a["point"], float), np.asarray(a["direction"], float)
    d = d / np.linalg.norm(d)
    xy = np.asarray(glass_outline(sf.assemble([entry]).objs[0]).exterior.coords, float)
    return float(((xy - p) @ d).max())


def through_lenses(light: Any, after: Any) -> Dict[str, Any]:
    """The light that left the parts, on the source's plane, carried through each position's lenses to its spot
    (sequential, as the lenses were shaped): the share of the source's light in each, and their mean."""
    from ray_tracing_shapely.blocks import call_block  # noqa: PLC0415
    plane = call_block("plane_light", {}, {"light": light, "at": 0.0})["plane_light"]
    each = after.inside(plane.points, plane.directions) * plane.power         # (positions, rays)
    rows, k = each.sum(axis=1), each.shape[1]
    sigma = np.sqrt(np.maximum((each ** 2).sum(axis=1) - rows ** 2 / max(k, 1), 0.0))
    return {"share": float(np.mean(rows)), "sigma": float(np.sqrt((sigma ** 2).sum()) / len(rows)),
            "through": "lenses, sequential",
            "delivered": [{"distance_mm": float(m.distances_mm[0]), "fraction": float(r), "sigma": float(e)}
                          for m, r, e in zip(after.targets, rows, sigma)]}


def design_job(inputs: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """A design shaped on the light (an executor's procedure): ``vary`` (argument → [low, high]) searched from the
    entry's own values by `optimise_on_light` ("local", Powell; or "global"), each trial ``rays`` rays read as
    `light_reading` reads them (the share in the task: the score); the best and the start read again with
    ``report_rays``. A trial that cannot be built or traced is refused, its reason kept. Returns the values, the
    reports, every trial and the seconds."""
    from ray_tracing_shapely.analysis.light_merit import optimise_on_light  # noqa: PLC0415
    t0 = time.time()
    names = list(inputs["vary"])
    start = {k: float(v) for k, v in inputs["start"].items()}
    bounds = [tuple(float(x) for x in inputs["vary"][k]) for k in names]
    trials: List[List[Any]] = []
    total = int(inputs.get("maxfev", 60))

    def score(x: np.ndarray) -> float:
        values = dict(zip(names, (float(v) for v in x)))
        try:
            read, _ = design_light(inputs, values, int(inputs["rays"]))
            trials.append([values, float(read["share"]), None])
        except Exception as exc:  # noqa: BLE001 -- a design that cannot be built or traced is a refused trial
            trials.append([values, None, f"{type(exc).__name__}: {exc}"[:200]])
            return -1.0
        if ctx is not None:
            ctx.progress(len(trials), total, "trials")
        return float(read["share"])

    r = optimise_on_light(score, np.array([start[k] for k in names]), bounds, method=inputs.get("method", "local"),
                          maxfev=total, maxiter=int(inputs.get("maxiter", 10)), popsize=int(inputs.get("popsize", 6)),
                          seed=int(inputs.get("seed", 1)))
    best = dict(zip(names, (float(v) for v in r.x)))
    report, entry = design_light(inputs, best, int(inputs["report_rays"]))
    begun, _ = design_light(inputs, start, int(inputs["report_rays"]))
    return {"values": best, "entry": entry, "report": report, "start": begun, "kept_start": bool(r.kept_start),
            "trials": trials, "evaluations": int(r.evaluations), "seconds": time.time() - t0,
            "method": inputs.get("method", "local")}


class DesignSweepOnLight(SweepSpec):  # type: ignore[misc,valid-type]
    """A `flows.sweep` spec of designs searched on the light, one job each: a configuration is `design_job`'s
    inputs. The metrics are the best's share and the start's, the trials and the seconds; the data is the job's
    whole answer."""

    name = "design_on_light"

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        from .nonimaging_on_light import trial_s  # noqa: PLC0415
        k = len(config["vary"])
        trials = (int(config.get("popsize", 6)) * k * (int(config.get("maxiter", 10)) + 1)
                  if config.get("method", "local") == "global" else int(config.get("maxfev", 60)))
        return trials * trial_s(int(config["rays"])) + 2 * trial_s(int(config["report_rays"]))

    def jobs(self, config: Dict[str, Any], folder: Any, executor_kind: str) -> List[Any]:
        from ray_tracing_shapely.flows.executors import Job  # noqa: PLC0415
        return [Job(DESIGN_PROCEDURE, dict(config), budget_s=self.work_s(config, executor_kind),
                    label=f"{config.get('method', 'local')} search on the light")]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        r = results[0]
        return {"metrics": {"share": r["report"]["share"], "start_share": r["start"]["share"],
                            "kept_start": float(r["kept_start"]), "evaluations": r["evaluations"],
                            "seconds": r["seconds"]},
                "curves": {"trials": [[i, t[1]] for i, t in enumerate(r["trials"]) if t[1] is not None]}, "data": r}


# --- lenses shaped on the light at a plane: one job ------------------------------------------------------------

LENSES_PROCEDURE = "ray_tracing_shapely_optiland.light_jobs:lenses_job"


def lenses_job(inputs: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """Lenses shaped on the light at a plane (an executor's procedure): the thin layout (`light_zoom_layout`,
    differential evolution, the focal lengths shared by the positions and the gaps one set each), then real conic
    singlets on it (`lenses_on_light`, Powell from five bendings). ``plane``: the light's points, directions, power and
    index, as `PlaneLight` keeps them; ``targets``: one `LightMerit`'s fields a position (a spot's distances from the
    plane), or ``beams_deg``. Returns the thin layout and the lenses (`LensesOnLight`, as JSON) and the seconds."""
    from dataclasses import asdict  # noqa: PLC0415

    from ray_tracing_shapely.analysis.light_merit import LightMerit, light_zoom_layout  # noqa: PLC0415
    from ray_tracing_shapely.analysis.plane_light import PlaneLight  # noqa: PLC0415

    from .light_lenses import lenses_on_light  # noqa: PLC0415
    t0 = time.time()
    pl = inputs["plane"]
    light = PlaneLight(np.asarray(pl["points"], float), np.asarray(pl["directions"], float),
                       np.asarray(pl["power"], float), n=float(pl.get("n", 1.0)))
    targets = tuple(LightMerit(**{**m, "distances_mm": tuple(m.get("distances_mm", ()))})
                    for m in inputs.get("targets", []))
    beams = tuple(float(b) for b in inputs.get("beams_deg", []))
    radii = [float(r) for r in inputs["radii"]]
    z = light_zoom_layout(light, beams, [int(x) for x in inputs["signs"]], lens_radius=radii,
                          max_length=float(inputs["max_length"]), gap_range=tuple(inputs["gap_range"]),
                          targets=targets, maxiter=int(inputs["generations"]), rays=int(inputs["layout_rays"]))
    if ctx is not None:
        ctx.progress(1, 2, "thin layout")
    r = lenses_on_light(light, z, radii=radii, n=float(inputs["n"]), max_length=float(inputs["max_length"]),
                        rays=int(inputs["rays"]), maxfev=int(inputs["trials"]))
    return {"thin": {"f": list(z.focal_lengths), "gaps": [list(g) for g in z.gaps], "shares": list(z.shares)},
            "real": json.loads(json.dumps(asdict(r), default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))), "seconds": time.time() - t0}


class LensesSweepOnLight(SweepSpec):  # type: ignore[misc,valid-type]
    """A `flows.sweep` spec of lenses shaped on the light, one job each: a configuration is `lenses_job`'s inputs."""

    name = "lenses_on_light"

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        k, m = len(config["signs"]), max(1, len(config.get("targets") or config.get("beams_deg") or [1]))
        layout = 15.0 * k * (1 + m) * (int(config["generations"]) + 1) * int(config["layout_rays"]) * 2.0e-7
        return layout + 5 * int(config["trials"]) * m * int(config["rays"]) * 3.0e-6 + 5.0

    def jobs(self, config: Dict[str, Any], folder: Any, executor_kind: str) -> List[Any]:
        from ray_tracing_shapely.flows.executors import Job  # noqa: PLC0415
        return [Job(LENSES_PROCEDURE, dict(config), budget_s=self.work_s(config, executor_kind),
                    label="lenses on the light")]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        r = results[0]
        return {"metrics": {"value": r["real"]["value"], "start_value": r["real"]["start_value"],
                            "seconds": r["seconds"]}, "curves": {}, "data": r}


__all__ = ["DESIGN_PROCEDURE", "DesignSweepOnLight", "LENSES_PROCEDURE", "LIGHT_FIELD_PROCEDURE", "LensesSweepOnLight",
           "LightFieldSweepSpec", "design_entry", "design_job", "design_light", "field_groups", "lenses_after", "lenses_job",
           "light_field_job", "stored_sweep", "sweep_estimate_s", "through_lenses", "top_along"]
