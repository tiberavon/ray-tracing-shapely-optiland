"""
Python-specific module: sweep_jobs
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
SWEEP JOBS -- one chunk of a revolved scene, traced to a far-field tally (C-BRIDGE-23)
===============================================================================
`revolved_chunk_job` is the job a sweep sends for each chunk of each
configuration (`ray_tracing_shapely.flows.sweep`): profile files and a source
in, a seeded chunk of rays traced through the scene in Optiland's
non-sequential engine, a `FarFieldTally` out. Plain data both ways, so it runs
in this process, in a worker or in a container holding the two packages: a
sweep needs no package of its own there.

Its inputs:

    profiles   the optics, as `compare_jobs.components_3d` builds them: a
               list of {"path", "name", "n"} (a solid: a lens) or {"path",
               "name", "reflectance"} (a sheet: mirrors)
    absorbers  sheet profiles (revolve) whose every span absorbs: {"path", "name"}
    source     {"kind": "disc" | "dome", "diameter_mm", "z_mm", "x_mm", "flux_w",
                "wavelength_um", "base_absorber_mm"}: a lambertian disc facing
               +z, or an emitting hemisphere on that disc, lambertian about each
               point's outward normal (claim 8 of US 8,075,162); its base plane
               at z_mm, its centre on the axis or ``x_mm`` (default 0) off it
               along x (an emitter placed off the axis: the scene is then no
               longer symmetric about it). ``base_absorber_mm``, if given, is a
               black disc of that radius just under the base plane (the die
               and the board): light sent back across it ends there.
               Or {"spec": a source specification} for any `sources.add_source_3d` source.
    n          the chunk's rays; ``rays_total`` the configuration's (the chunk
               launches flux_w * n / rays_total, so the chunks sum to flux_w)
    seed, chunk  the chunk's rays are drawn with `chunk_seed(seed, chunk)`:
               the same chunk is the same rays here and in a container
    plates     optional, free-form plates (`freeform.FreeformPlateSolid`): {"name", "top": a surface dict,
               "bottom": a height or a surface dict, "n", "cs": {"x", "y", "z", "rx", "ry", "rz"} in mm
               and radians (default all 0), "fresnel": bool (default True)}
    map        optional, an irradiance map on a plane beside the far field: {"origin": [a, b, c],
               "direction_deg", "half_size_mm", "pixels"}, in the 2D scene's frame as
               `analysis.irradiance.ExitPlane`. The plane records a ray and lets it pass; the job then
               returns ``"map_w"``, the watts on each pixel (row v, column u)
    bin_deg, phi_bins, max_depth, far_field_z_mm
    record_paths  optional: this many of the chunk's rays (a hashed sample, drawn
               the same wherever the chunk runs) are recorded as they are traced
               and returned as ``"paths"`` (`ray_paths`): pictures of the sweep's own trace

The world's z is the revolve axis (the scene bridge's mapping of a 2D scene
whose axis is its b axis). A far-field detector, a plane far above the scene,
bins every ray that crosses it going up by its angle from +z; light leaving
at 90 deg or more misses it and is booked as escaped. Its bins are converted
back to flux with the detector's own solid angles, so the tally holds watts.

The emitting surface itself is not a body in the scene: light the optics send
back onto the dome passes through it (as the Motorlight's filament). The base
absorber catches what comes back across the base plane.
===============================================================================
"""

from __future__ import annotations

import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

from ray_tracing_shapely.analysis.far_field import (
    PHI_BINS,
    THETA_BIN_DEG,
    FarFieldTally,
    beam_metrics,
    chunk_noise,
    mw_cm2_at_1m,
)
from ray_tracing_shapely.flows.budgets import JOB_START_S, estimate_memory_mb
from ray_tracing_shapely.flows.executors import Job
from ray_tracing_shapely.flows.sweep import SweepSpec, config_id

from .compare_jobs import components_3d, read_profile

#: The far-field plane's height above the scene's origin, mm: far enough that any scene of a few
#: centimetres is below it (the detector bins directions, not positions).
FAR_FIELD_Z_MM = 1000.0
MAX_DEPTH = 50
WAVELENGTH_UM = 0.55
#: The base absorber sits this far under the base plane, so a ray starting on the plane going
#: down meets it at a positive distance.
BASE_GAP_MM = 1e-6
#: The job's procedure, for a `flows.Job`.
PROCEDURE = "ray_tracing_shapely_optiland.sweep_jobs:revolved_chunk_job"
#: The rays the engine launches at a time (Optiland's non-sequential default batch): a chunk reports its
#: progress once a batch (`report_launches`).
LAUNCH_BATCH = 16_384
#: A chunk's stall limit (C-FLOW-04): this many batches' budget without a progress report, and at least
#: `STALL_MIN_S`.
STALL_BATCHES = 10
STALL_MIN_S = 60.0


def chunk_seed(seed: int, chunk: int) -> int:
    """The seed of chunk ``chunk`` of a configuration seeded ``seed``: a fixed hash, so a chunk is the
    same rays wherever it is traced, and chunks differ."""
    z = (int(seed) * 0x9E3779B97F4A7C15 + int(chunk) * 0xBF58476D1CE4E5B9 + 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return int((z ^ (z >> 31)) & 0x7FFFFFFF)


def _source_class() -> type:
    """`LambertianSource`, built on first use so that importing this module does not import Optiland's sources."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential.rng import EventSlot
    from optiland.nonsequential.sources.base import Spectrum
    from optiland.nonsequential.sources.extended import ExtendedSource

    class LambertianSource(ExtendedSource):
        """A lambertian disc facing +z, or a lambertian hemisphere on it, centred on the axis at ``z``."""

        def __init__(self, kind: str, diameter_mm: float, z_mm: float, *, total_flux: float,
                     wavelength_um: float = WAVELENGTH_UM, x_mm: float = 0.0) -> None:
            if kind not in ("disc", "dome"):
                raise ValueError(f"the source's kind is 'disc' or 'dome', got {kind!r}")
            if not diameter_mm > 0:
                raise ValueError(f"the source's diameter must be positive, got {diameter_mm}")
            super().__init__(CoordinateSystem(z=float(z_mm)), Spectrum.monochromatic(wavelength_um),
                             total_flux=total_flux, aperture_radius=diameter_mm / 2.0, half_angle_deg=90.0)
            self.kind, self.radius, self.z0, self.x0 = kind, diameter_mm / 2.0, float(z_mm), float(x_mm)

        def generate(self, ray_id: np.ndarray, rng: Any) -> Any:
            bundle = super().generate(ray_id, rng)                 # the disc; wavelengths and bookkeeping
            if self.kind == "disc":
                if self.x0:
                    bundle.x = bundle.x + self.x0
                return bundle
            ray_id = np.asarray(ray_id, dtype=np.int64)
            b0 = np.zeros(len(ray_id), dtype=np.int32)
            u1, u2, u3, u4 = (np.asarray(rng.uniform(ray_id, b0, s)) for s in (
                EventSlot.SOURCE_U1, EventSlot.SOURCE_U2, EventSlot.SOURCE_U3, EventSlot.SOURCE_U4))
            ca = u1                                                 # uniform by area on the hemisphere
            sa = np.sqrt(np.maximum(1.0 - ca * ca, 0.0))
            ph = 2.0 * np.pi * u2
            n = np.c_[sa * np.cos(ph), sa * np.sin(ph), ca]
            t1 = np.c_[ca * np.cos(ph), ca * np.sin(ph), -sa]
            t2 = np.c_[-np.sin(ph), np.cos(ph), np.zeros_like(ph)]
            cb = np.sqrt(u3)                                        # cosine-weighted about the normal
            sb = np.sqrt(np.maximum(1.0 - u3, 0.0))
            be = 2.0 * np.pi * u4
            d = cb[:, None] * n + (sb * np.cos(be))[:, None] * t1 + (sb * np.sin(be))[:, None] * t2
            p = self.radius * n
            bundle.x, bundle.y, bundle.z = p[:, 0] + self.x0, p[:, 1].copy(), p[:, 2] + self.z0
            bundle.L, bundle.M, bundle.N = (d[:, i].copy() for i in range(3))
            return bundle

    return LambertianSource


def lambertian_source(kind: str, diameter_mm: float, z_mm: float = 0.0, *, total_flux: float = 1.0,
                      wavelength_um: float = WAVELENGTH_UM, x_mm: float = 0.0) -> Any:
    """A lambertian disc (``"disc"``) or hemisphere (``"dome"``) facing +z, as an Optiland source, centred
    ``x_mm`` off the axis along x."""
    return _source_class()(kind, diameter_mm, z_mm, total_flux=total_flux, wavelength_um=wavelength_um,
                           x_mm=x_mm)


def absorber_components(entries: List[Mapping[str, Any]]) -> List[Any]:
    """Each sheet profile's spans as Optiland absorbing faces, placed as the sheet would be."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential.components import AbsorbingComponent

    from .revolve import scene_placement, surface_from_span

    out = []
    for e in entries:
        profile = read_profile(e["path"]) if "profile" not in e else e["profile"]
        if profile.get("body") != "sheet" or profile["symmetry"]["kind"] != "revolve":
            raise ValueError(f"absorber {e['name']!r}: a revolved sheet profile, got body {profile.get('body')!r}")
        place = scene_placement(profile)
        for span in profile["spans"]:
            s = surface_from_span(span, profile)
            out.append(AbsorbingComponent(CoordinateSystem(z=s.cs.z, reference_cs=place), s.geometry,
                                          name=f"{e['name']}.{span['short_label']}"))
    return out


def _with_profile(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """A part's entry with its profile: given whole (``"profile"``), or read from its ``"path"``."""
    return {**entry, "profile": entry["profile"] if "profile" in entry else read_profile(entry["path"])}


def build_scene(inputs: Mapping[str, Any], n: int) -> Any:
    """The NSQScene of a job's inputs: optics, absorbers, source (launching its share of flux_w) and far field."""
    from optiland.coordinate_system import CoordinateSystem
    from optiland.nonsequential import NSQScene
    from optiland.nonsequential.components import AbsorbingComponent
    from optiland.nonsequential.components.geometry.analytic.plane import FinitePlaneGeometry
    from optiland.nonsequential.detectors.configs import FarFieldDetectorConfig

    from .sources import add_source_3d

    bin_deg = float(inputs.get("bin_deg", THETA_BIN_DEG))
    scene = NSQScene()
    for c in components_3d([_with_profile(p) for p in inputs.get("profiles", [])]):
        scene.component_registry.add(c.name, c)
    for a in absorber_components(inputs.get("absorbers", [])):
        scene.add_component(a.name, a)
    for p in plate_components(inputs.get("plates", [])):
        scene.component_registry.add(p.name, p)
    src = dict(inputs["source"])
    if "spec" in src:
        add_source_3d(scene, {**src["spec"], "flux": float(src["spec"].get("flux", 1.0)) * n
                              / int(inputs.get("rays_total", n))})
    else:
        flux = float(src.get("flux_w", 1.0)) * n / int(inputs.get("rays_total", n))
        s = lambertian_source(src["kind"], float(src["diameter_mm"]), float(src.get("z_mm", 0.0)), total_flux=flux,
                              wavelength_um=float(src.get("wavelength_um", WAVELENGTH_UM)),
                              x_mm=float(src.get("x_mm", 0.0)))
        s.name = "source"
        scene.source_registry.add(s.name, s)
        if src.get("base_absorber_mm"):
            base = AbsorbingComponent(CoordinateSystem(z=float(src.get("z_mm", 0.0)) - BASE_GAP_MM),
                                      FinitePlaneGeometry(aperture_radius=float(src["base_absorber_mm"])),
                                      name="base")
            scene.add_component(base.name, base)
    scene.add_detector("far", CoordinateSystem(z=float(inputs.get("far_field_z_mm", FAR_FIELD_Z_MM))),
                       FarFieldDetectorConfig(num_theta=round(90.0 / bin_deg),
                                              num_phi=int(inputs.get("phi_bins", PHI_BINS))))
    if inputs.get("map"):
        add_map_detector(scene, inputs["map"])
    return scene


def plate_components(entries: List[Mapping[str, Any]]) -> List[Any]:
    """Each plate entry (the module's docstring) as a `FreeformPlateSolid`, its faces named ``<name>.TOP``..."""
    from optiland.coatings import SimpleCoating
    from optiland.coordinate_system import CoordinateSystem
    from optiland.materials.ideal import IdealMaterial
    from optiland.nonsequential import NSQMaterial

    from .freeform import FreeformPlateSolid

    return [FreeformPlateSolid(p["name"], p["top"], p["bottom"], NSQMaterial(IdealMaterial(n=float(p["n"]))),
                               cs=CoordinateSystem(**{k: float(v) for k, v in p.get("cs", {}).items()}),
                               name_prefix=f"{p['name']}.", edge_samples=2,
                               coating=None if p.get("fresnel", True) else SimpleCoating(1.0, 0.0))
            for p in entries]


def add_map_detector(scene: Any, spec: Mapping[str, Any]) -> None:
    """The irradiance map's detector ``"map"``: local x the plane's u, local y its v (z then runs against the
    axis), hard pixels, letting every ray pass."""
    from optiland.nonsequential.detectors.configs import IrradianceDetectorConfig

    from ray_tracing_shapely.analysis.irradiance import ExitPlane

    from .revolve import cs_from_axes
    from .sources import scene_to_world

    plane = ExitPlane.at(spec["origin"], float(spec["direction_deg"]))
    n, u, v = (scene_to_world(a) for a in plane.axes)
    size, pixels = 2.0 * float(spec["half_size_mm"]), int(spec["pixels"])
    if not size > 0.0 or pixels < 1:
        raise ValueError(f"a map's half_size_mm must be > 0 and its pixels >= 1, got {size / 2}, {pixels}")
    scene.add_detector("map", cs_from_axes(scene_to_world(plane.origin), np.column_stack([u, v, -n])),
                       IrradianceDetectorConfig(width=size, height=size, num_pixels_x=pixels, num_pixels_y=pixels,
                                                splat="hard", absorb=False))


def trace_tally(inputs: Mapping[str, Any]) -> FarFieldTally:
    """Trace one chunk of the inputs (see the module's docstring) into a far-field tally."""
    return _trace(inputs)[0]


def ray_paths(events: Any, decimals: int = 4) -> List[Dict[str, Any]]:
    """A recorded trace's rays as plain polylines: each ray's world points (one per event), how it ended
    (``"detector"``: it reached the far field; ``"escaped"``; ``"absorbed at <face>"``), the direction it
    arrived at its last event with, and the watts it carried at the end."""
    from .events import split_rays

    return [{"points": np.round(r.points, decimals).tolist(), "end": r.end, "flux_w": float(r.flux[-1]),
             "last_dir": np.round(r.directions[-1], 6).tolist()}
            for r in split_rays(events)]


def report_launches(scene: Any, n: int, on_progress: Callable[[int, int], None]) -> None:
    """Have the scene's sources report, before each batch they launch, how many of the ``n`` rays the
    trace has finished: ``on_progress(done, n)``.

    The engine launches its rays in batches and traces each batch to its end before it asks a source for
    the next, so the rays launched before a batch are traced. The trace itself is unchanged: its random
    numbers are keyed by each ray's id, not drawn from a shared stream. A ``JobCancelled`` raised by
    ``on_progress`` stops the trace there.
    """
    done = [0]
    for src in list(scene.sources):
        generate = src.generate

        def counted(ray_id: Any, rng: Any, _generate: Callable[..., Any] = generate) -> Any:
            on_progress(done[0], n)
            bundle = _generate(ray_id, rng)
            done[0] += len(ray_id)
            return bundle

        src.generate = counted


def _trace(inputs: Mapping[str, Any], on_progress: Optional[Callable[[int, int], None]] = None) -> Any:
    from optiland.nonsequential.backends.numpy_backend import NumpyBackend

    n = int(inputs["n"])
    seed = chunk_seed(int(inputs.get("seed", 0)), int(inputs.get("chunk", 0)))
    scene = build_scene(inputs, n)
    if on_progress is not None:
        report_launches(scene, n, on_progress)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = scene.trace(num_rays=n, seed=seed, max_depth=int(inputs.get("max_depth", MAX_DEPTH)),
                          backend=NumpyBackend(seed=seed), record_paths=int(inputs.get("record_paths", 0)) or False)
    sim_s = time.perf_counter() - t0
    det = scene.detector_registry.get("far")
    ff = det.get_result()
    theta_e = np.radians(det._theta_edges)
    d_theta, d_phi = theta_e[1] - theta_e[0], math.radians(det._phi_edges[1] - det._phi_edges[0])
    sin_c = np.sin((theta_e[:-1] + theta_e[1:]) / 2.0)
    flux = np.asarray(ff.intensity, dtype=float) * sin_c[:, None] * d_theta * d_phi   # the detector's W/sr back to W
    losses = {"escaped": float(res.total_flux_escaped), "absorbed": float(res.total_flux_absorbed),
              "coating": 0.0, "bulk_absorbed": float(res.total_flux_bulk_absorbed),
              "dropped": float(res.total_flux_lost)}
    losses["coating"] = _coating_loss(res, float(flux.sum()), losses)
    tally = FarFieldTally(flux, float(inputs.get("bin_deg", THETA_BIN_DEG)), float(res.total_flux_in), losses, n, sim_s)
    extra: Dict[str, Any] = {}
    if inputs.get("record_paths") and res.ray_paths:
        extra["paths"] = ray_paths(res.ray_paths["events"])
    if inputs.get("map"):
        m = inputs["map"]
        pixel = (2.0 * float(m["half_size_mm"]) / int(m["pixels"])) ** 2
        extra["map_w"] = (np.asarray(scene.detector_registry.get("map").get_result().irradiance, dtype=float)
                          * pixel).tolist()
    return tally, extra


def _coating_loss(res: Any, forward_w: float, losses: Dict[str, float]) -> float:
    """The watts the mirrors and coatings took. Optiland 0.6.3 does not count them: there they are what the
    other destinations do not account for."""
    if hasattr(res, "total_flux_coating"):
        return float(res.total_flux_coating)
    rest = float(res.total_flux_in) - forward_w - sum(v for k, v in losses.items() if k != "coating")
    return rest if rest > 1e-9 * float(res.total_flux_in) else 0.0      # a sum's rounding is no loss


def revolved_chunk_job(inputs: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
    """One chunk, as a `flows` job: the tally's dict, the chunk's index and the packages' commit where it ran.
    It reports its progress in rays traced (`report_launches`), so a job that stops advancing can be told
    from one that is only slow, and a cancel stops it between batches."""
    n = int(inputs["n"])
    report = None if ctx is None else (lambda done, total: ctx.progress(done, total, "rays traced"))
    t, extra = _trace(inputs, report)
    if ctx is not None:
        ctx.progress(n, n, "rays traced")
    out = {**t.to_dict(), "chunk": int(inputs.get("chunk", 0)), "seed": int(inputs.get("seed", 0)),
           "commit": os.environ.get("RTS_COMMIT")}
    return {**out, **extra}


# --- a sweep of revolved scenes ---------------------------------------------------------------


class RevolvedSweepSpec(SweepSpec):
    """A `flows.sweep.SweepSpec` whose configurations are revolved scenes traced to a far field.

    A subclass gives `scene`: the configuration's optics, absorbers and source, as
    `revolved_chunk_job` takes them, with any profile files written into the run's folder. The
    configuration holds ``rays`` and, optionally, ``seed``. Each chunk is a job of at most
    ``chunk_rays`` rays; the merge is the tally summed, `beam_metrics` and `chunk_noise` as the
    metrics, the irradiance at 1 m as the curve ``"irradiance_mw_cm2_1m"`` (phi-averaged), and the
    tally whole as the data.

    Attributes:
        chunk_rays: The rays a chunk traces at most.
        s_per_ray: The seconds a ray takes, by executor kind (a pilot measures them; a kind not
            given takes ``"local_process"``'s).
        within_deg: The angle the efficiency within is read at.
        bin_deg, phi_bins, max_depth: As the job takes them.
        record_paths: If set, the first chunk of each configuration records this many of its rays as
            it traces them; the merge keeps them in the data as ``"paths"`` (`render_paths_3d` draws them).
    """

    name = "revolved_far_field"
    chunk_rays = 250_000
    s_per_ray: Dict[str, float] = {"local_process": 0.15e-3}
    within_deg = 40.0
    bin_deg = THETA_BIN_DEG
    phi_bins = PHI_BINS
    max_depth = MAX_DEPTH
    record_paths = 0

    def scene(self, config: Dict[str, Any], folder: Path) -> Dict[str, Any]:
        """``{"profiles": [...], "absorbers": [...], "source": {...}}`` for the configuration (see the
        module's docstring), the profiles written into ``folder``."""
        raise NotImplementedError

    def chunk_sizes(self, config: Mapping[str, Any]) -> List[int]:
        rays = int(config["rays"])
        k = math.ceil(rays / self.chunk_rays)
        return [min(self.chunk_rays, rays - i * self.chunk_rays) for i in range(k)]

    def chunks(self, config: Dict[str, Any]) -> int:
        return len(self.chunk_sizes(config))

    def rate(self, executor_kind: str, config: Optional[Mapping[str, Any]] = None) -> float:
        """The seconds a ray takes where ``executor_kind`` runs. A spec whose configurations differ in cost
        (scenes of several kinds) overrides this to give each configuration its own rate: a chunk's budget,
        and the hard limit and stall limit built on it, are only as honest as this number."""
        return float(self.s_per_ray.get(executor_kind, self.s_per_ray["local_process"]))

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        return int(config["rays"]) * self.rate(executor_kind, config)

    def jobs(self, config: Dict[str, Any], folder: Path, executor_kind: str) -> List[Job]:
        sc = self.scene(config, Path(folder))
        files = {f"profile{i}": p["path"] for i, p in enumerate(sc.get("profiles", []))}
        files.update({f"absorber{i}": a["path"] for i, a in enumerate(sc.get("absorbers", []))})
        sizes = self.chunk_sizes(config)
        common = {**sc, "rays_total": int(config["rays"]), "seed": int(config.get("seed", 0)),
                  "bin_deg": self.bin_deg, "phi_bins": self.phi_bins, "max_depth": self.max_depth}
        return [Job(PROCEDURE, {**common, "n": n, "chunk": k,
                                **({"record_paths": int(self.record_paths)} if self.record_paths and k == 0 else {})},
                    files=files,
                    budget_s=n * self.rate(executor_kind, config) + JOB_START_S.get(executor_kind, 0.0),
                    memory_mb=estimate_memory_mb("revolved_chunk_job", n),
                    stall_limit_s=max(STALL_MIN_S, STALL_BATCHES * min(n, LAUNCH_BATCH) * self.rate(executor_kind, config)),
                    label=f"{config_id(config)} chunk {k + 1} of {len(sizes)}")
                for k, n in enumerate(sizes)]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        tallies = [FarFieldTally.from_dict(r) for r in results]
        t = FarFieldTally.merge(tallies)
        metrics = {**beam_metrics(t, self.within_deg), **chunk_noise(tallies), "rays": t.rays, "sim_s": t.sim_s}
        theta, cut = t.cut_w_sr()
        data = t.to_dict()
        paths = [p for r in results for p in r.get("paths") or []]
        if paths:
            data["paths"] = paths
        if any("map_w" in r for r in results):
            data["map_chunks_w"] = [r["map_w"] for r in results]
            data["map_chunks_rays"] = [int(r["rays"]) for r in results]
        return {"metrics": metrics,
                "curves": {"irradiance_mw_cm2_1m": [[float(a), float(b)] for a, b in zip(theta, mw_cm2_at_1m(cut))]},
                "data": data}


def trace_here(spec: RevolvedSweepSpec, config: Dict[str, Any], folder: Path) -> Dict[str, Any]:
    """A configuration traced in this process, chunk after chunk, and merged as the sweep merges it:
    for checks, and for the reference a remote run is compared with bin for bin."""
    from ray_tracing_shapely.flows.executors import JobContext

    Path(folder).mkdir(parents=True, exist_ok=True)
    jobs = spec.jobs(config, Path(folder), "in_process")
    ctx = JobContext(Path(folder), {}, lambda _p: None, lambda: False)
    return spec.merge(config, [revolved_chunk_job(j.inputs, ctx) for j in jobs])


def render_paths_3d(scene: Mapping[str, Any], paths: List[Mapping[str, Any]], *, reach_mm: Optional[float] = None,
                    n_show: int = 150, title: str = "", views: Any = ("oblique", "side"), seed: int = 0) -> Any:
    """A sweep's recorded rays drawn over its parts, in 3D: the rays that reached the far field orange,
    the rest (absorbed on the base or in a coating, or lost sideways) grey; the emitter a red disc.

    Args:
        scene: The configuration's scene, as ``RevolvedSweepSpec.scene`` gives it (its profile files).
        paths: The recorded rays (a merged result's ``data["paths"]``, `ray_paths`).
        reach_mm: Each ray is drawn within this distance of the emitter (the far field is a metre
            away); default twice the parts' height.
        n_show: How many of the rays to draw.

    Returns:
        A matplotlib figure, one panel a view (`setup_trace.render_setup_3d`).
    """
    from types import SimpleNamespace

    from .events import DETECTOR, RayRecord
    from .setup_trace import render_setup_3d

    comps = components_3d([_with_profile(p) for p in scene.get("profiles", [])])
    records = []
    for k, p in enumerate(paths):
        pts = np.asarray(p["points"], dtype=float)
        dirs = np.zeros_like(pts)
        dirs[-1] = p["last_dir"]
        records.append(RayRecord(k, "source", (), (), p["end"], pts, dirs, np.full(len(pts), p["flux_w"])))
    if reach_mm is None:
        tops = [float(np.max(np.asarray(r.points)[:-1, 2])) for r in records if len(r.points) > 1]
        reach_mm = 2.0 * max(tops) if tops else 50.0
    src = scene.get("source", {})
    discs = (((0.0, float(src.get("z_mm", 0.0))), 90.0, float(src["diameter_mm"])),) if "diameter_mm" in src else ()
    arrived = np.array([r.end == DETECTOR for r in records])
    return render_setup_3d(SimpleNamespace(components=comps, records=records), arrived=arrived, n_show=n_show,
                           end_length=reach_mm, cut_mm=reach_mm, discs=discs, title=title, views=views, seed=seed)


__all__ = ["FAR_FIELD_Z_MM", "LAUNCH_BATCH", "PROCEDURE", "STALL_BATCHES", "STALL_MIN_S", "RevolvedSweepSpec",
           "absorber_components", "build_scene", "chunk_seed", "lambertian_source", "ray_paths", "render_paths_3d",
           "report_launches", "revolved_chunk_job", "trace_here", "trace_tally"]
