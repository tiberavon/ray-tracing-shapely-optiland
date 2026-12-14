"""
Python-specific module: eye_jobs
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
An eye's exposure as a sweep: a revolved part traced in chunks, each reduced
to what a pupil collects
===============================================================================
The job of one chunk of one configuration (`ray_tracing_shapely.flows.sweep`):
a revolved solid and a lambertian disc or square in, a seeded chunk of rays traced in
Optiland's non-sequential engine with every path recorded, and the chunk
reduced to its `PupilImages` (`C-EYE-08`), which chunks merge by adding. The
paths are dropped as soon as the chunk is reduced, so a chunk's memory is its
own rays' and a configuration of any size is a number of chunks.

Plain data both ways, so a chunk runs in this process, in a worker or in a
container. Its inputs, in the 2D scene's frame (a, b, c), the part's axis +a:

    profile    a revolve profile.json's content (`export_profile`); every span
               refracts (``"mechanism": "refract"``)
    n_index    the solid's refractive index
    diffuse    optional, {"from_a_mm", "fraction", "transmissive_fraction"}: every
               face wholly beyond ``from_a_mm`` scatters ``fraction`` of the light
               that meets it into a lambertian lobe, ``transmissive_fraction`` of
               it forward (a frosted end set on the built part; a profile may
               declare it instead, as a span's ``scatter``, which the part keeps)
    source     {"radius_mm", "theta_max_deg", "a_mm", "power_w"}: a lambertian disc
               square to the axis at ``a_mm``, emitting along +a within
               ``theta_max_deg``; the chunk launches power_w * n / rays_total.
               With ``"square_mm"`` in place of ``"radius_mm"``: a lambertian
               square of that side, its sides along b and c
    eye        `exposure_from_rays.pupil_images`' keywords: {"centre": [a, b, c],
               "axis": [1, 0, 0], "distance_mm", "pupil_mm", "collect_mm",
               "thetas_deg", "pixel_mrad", "half_mrad", "symmetry"}
    missed     optional, "kept" (the default) or "absorbed": what becomes of light
               that meets no face of the part. Kept, it travels on and the pupil
               may collect it; absorbed, it stops (an ideal black housing round
               the source, which touches no light that meets the part)
    n, rays_total, seed, chunk, max_depth

It returns the images in their compact form, and the light's bookkeeping in
watts: ``launched_w``; ``missed_w``, met no face of the part; ``never_w``, reflected at the input face without
entering; ``back_w``, out again through the input face; ``out_w``, out through
any other face, and ``out_by_face_w``, the same by the face's short label (a
light pipe's ``TIP`` and its walls apart); ``lost_w``, the rest (ended inside:
absorbed, or past ``max_depth``). "Per watt entered" divides by
``launched_w - missed_w - never_w``. The input face is the span labelled ``IN`` (a light
pipe's, whatever its shape and wherever it is placed), else the span lying on
a = 0.
===============================================================================
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from ray_tracing_shapely.flows.budgets import JOB_START_S, estimate_memory_mb
from ray_tracing_shapely.flows.executors import Job
from ray_tracing_shapely.flows.sweep import SweepSpec, config_id

from .sweep_jobs import chunk_seed

#: The job's procedure, for a `flows.Job`.
PROCEDURE = "ray_tracing_shapely_optiland.eye_jobs:eye_chunk_job"
MAX_DEPTH = 200


def lambertian_disc_rays(n: int, radius_mm: float, theta_max_deg: float, seed: int, *, a_mm: float = -0.01,
                         power_w: float = 1.0) -> Any:
    """A lambertian disc square to the a axis at ``a_mm``, emitting along +a within ``theta_max_deg`` (cosine-
    weighted in the cone), as a 3D `RaySet` in the scene's frame carrying ``power_w``."""
    from ray_tracing_shapely.analysis.common_setups import RaySet  # noqa: PLC0415
    rng = np.random.default_rng(seed)
    r = radius_mm * np.sqrt(rng.random(n))
    ph = 2.0 * np.pi * rng.random(n)
    pos = np.c_[np.full(n, float(a_mm)), r * np.cos(ph), r * np.sin(ph)]
    s2 = rng.random(n) * math.sin(math.radians(theta_max_deg)) ** 2
    st, ct, ps = np.sqrt(s2), np.sqrt(1.0 - s2), 2.0 * np.pi * rng.random(n)
    d = np.c_[ct, st * np.cos(ps), st * np.sin(ps)]
    return RaySet(pos, d, np.full(n, power_w / n), 3, "disc", power_w)


def lambertian_square_rays(n: int, side_mm: float, theta_max_deg: float, seed: int, *, a_mm: float = -0.01,
                           power_w: float = 1.0) -> Any:
    """A lambertian square ``side_mm`` across, square to the a axis at ``a_mm`` with its sides along b and c,
    emitting along +a within ``theta_max_deg`` (cosine-weighted in the cone), as a 3D `RaySet` in the scene's
    frame carrying ``power_w``."""
    from ray_tracing_shapely.analysis.common_setups import RaySet  # noqa: PLC0415
    rng = np.random.default_rng(seed)
    pos = np.c_[np.full(n, float(a_mm)), (rng.random(n) - 0.5) * side_mm, (rng.random(n) - 0.5) * side_mm]
    s2 = rng.random(n) * math.sin(math.radians(theta_max_deg)) ** 2
    st, ct, ps = np.sqrt(s2), np.sqrt(1.0 - s2), 2.0 * np.pi * rng.random(n)
    d = np.c_[ct, st * np.cos(ps), st * np.sin(ps)]
    return RaySet(pos, d, np.full(n, power_w / n), 3, "square", power_w)


def diffuse_faces(solid: Any, from_a_mm: float, fraction: float, transmissive_fraction: float = 0.5) -> List[str]:
    """Make every face of a revolved solid wholly beyond ``from_a_mm`` along its axis scatter ``fraction`` of the
    light into a lambertian lobe; the faces' short labels."""
    from optiland.nonsequential.bsdf.lambertian import LambertianBSDF  # noqa: PLC0415
    prof, out = solid.profile, []
    for sp in prof["spans"]:
        pts = np.asarray(prof["points"][sp["index_start"]:sp["index_end"]], dtype=float)
        if pts[:, 0].min() >= from_a_mm - 1e-9:
            face = solid.face(sp["short_label"])
            face.bsdf = LambertianBSDF(reflectance_value=1.0, transmissive_fraction=transmissive_fraction)
            face.scatter_fraction = fraction
            out.append(sp["short_label"])
    return out


def build_part(inputs: Mapping[str, Any]) -> Any:
    """The revolved solid of a job's inputs, and the name of its input face (the span labelled ``IN``, else the
    span lying on a = 0)."""
    from optiland.materials import IdealMaterial  # noqa: PLC0415
    from optiland.nonsequential.materials.nsq_material import NSQMaterial  # noqa: PLC0415
    from .revolve import RevolvedProfileSolid, scene_placement  # noqa: PLC0415
    prof = {**inputs["profile"], "spans": [dict(sp, mechanism="refract") for sp in inputs["profile"]["spans"]]}
    face_in = next((sp["short_label"] for sp in prof["spans"] if sp["short_label"] == "IN"), None)
    for sp in prof["spans"] if face_in is None else ():
        p0, p1 = prof["points"][sp["index_start"]], prof["points"][sp["index_end"] - 1]
        if abs(p0[0]) < 1e-9 and abs(p1[0]) < 1e-9:
            face_in = sp["short_label"]
    solid = RevolvedProfileSolid("part", prof, NSQMaterial(optiland_material=IdealMaterial(n=float(inputs["n_index"]))),
                                 cs=scene_placement(prof))
    if inputs.get("diffuse"):
        f = inputs["diffuse"]
        diffuse_faces(solid, float(f["from_a_mm"]), float(f["fraction"]), float(f.get("transmissive_fraction", 0.5)))
    return solid, (f"part.{face_in}" if face_in else None)


def _bookkeeping(records: Any, face_in: Optional[str]) -> Dict[str, float]:
    from .invariants import guide_end  # noqa: PLC0415
    out = {"missed": 0.0, "never": 0.0, "back": 0.0, "out": 0.0}
    by_face: Dict[str, float] = {}
    for r in records:
        end = guide_end(r, face_in)
        if end == "out" and not any(r.faces):
            end = "missed"
        if end in out:
            out[end] += float(r.flux[-1])
        if end == "out":
            face = [f for f in r.faces if f][-1].split(".")[-1]
            by_face[face] = by_face.get(face, 0.0) + float(r.flux[-1])
    return {**{f"{k}_w": v for k, v in out.items()}, "out_by_face_w": by_face}


def eye_chunk_job(inputs: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
    """One chunk (the module's docstring): its pupil images, compact, and its light's bookkeeping."""
    from .setup_trace import pupil_images_3d, trace_setup_3d  # noqa: PLC0415
    n, total = int(inputs["n"]), int(inputs.get("rays_total", inputs["n"]))
    seed = chunk_seed(int(inputs.get("seed", 0)), int(inputs.get("chunk", 0)))
    src = inputs["source"]
    power = float(src.get("power_w", 1.0)) * n / total
    if ctx is not None:
        ctx.progress(0, n, "rays traced")
    solid, face_in = build_part(inputs)
    if "square_mm" in src:
        rays = lambertian_square_rays(n, float(src["square_mm"]), float(src["theta_max_deg"]), seed,
                                      a_mm=float(src.get("a_mm", -0.01)), power_w=power)
    else:
        rays = lambertian_disc_rays(n, float(src["radius_mm"]), float(src["theta_max_deg"]), seed,
                                    a_mm=float(src.get("a_mm", -0.01)), power_w=power)
    t0 = time.perf_counter()
    trace = trace_setup_3d([solid], rays, max_depth=int(inputs.get("max_depth", MAX_DEPTH)), seed=seed)
    sim_s = time.perf_counter() - t0
    eye = dict(inputs["eye"])
    missed = inputs.get("missed", "kept")
    if missed not in ("kept", "absorbed"):
        raise ValueError(f"missed is 'kept' or 'absorbed', got {missed!r}")
    seen = trace if missed == "kept" else dataclasses.replace(trace, records=[r for r in trace.records if any(r.faces)])
    images = pupil_images_3d(seen, centre=eye.pop("centre"), axis=eye.pop("axis"), **eye)
    books = _bookkeeping(trace.records, face_in)
    books["lost_w"] = max(power - sum(v for k, v in books.items() if k != "out_by_face_w"), 0.0)   # absorbed, or out of depth
    del trace
    if ctx is not None:
        ctx.progress(n, n, "rays traced")
    return {"images": images.to_dict(compact=True), "launched_w": power, **books, "rays": n, "sim_s": sim_s,
            "chunk": int(inputs.get("chunk", 0)), "seed": int(inputs.get("seed", 0)),
            "commit": os.environ.get("RTS_COMMIT")}


def merge_chunks(results: List[Mapping[str, Any]], fields_mrad: Any = None) -> Dict[str, Any]:
    """Chunks' results as one: the images merged and measured (`eye_exposure`), the bookkeeping summed."""
    from ray_tracing_shapely.optical_elements.eye_safety.exposure_from_rays import (  # noqa: PLC0415
        FIELDS_MRAD, PupilImages, eye_exposure,
    )
    images = PupilImages.merge([PupilImages.from_dict(r["images"]) for r in results])
    books: Dict[str, Any] = {k: sum(float(r.get(k, 0.0)) for r in results)
                             for k in ("launched_w", "missed_w", "never_w", "back_w", "out_w", "lost_w")}
    books["out_by_face_w"] = {}
    for r in results:
        for face, w in r.get("out_by_face_w", {}).items():
            books["out_by_face_w"][face] = books["out_by_face_w"].get(face, 0.0) + float(w)
    return {"images": images, "exposure": eye_exposure(images, fields_mrad=fields_mrad or FIELDS_MRAD), **books,
            "rays": sum(int(r["rays"]) for r in results), "sim_s": sum(float(r["sim_s"]) for r in results)}


class EyeSweepSpec(SweepSpec):
    """A `flows.sweep.SweepSpec` whose configurations are revolved parts lit by a lambertian disc, each measured
    as an eye sees it (`C-EYE-08`).

    A subclass gives `part`: the configuration's ``{"profile", "n_index", "diffuse", "source", "eye"}``
    (the module's docstring). The configuration holds ``rays`` and, optionally, ``seed``. Each chunk is a job
    of at most ``chunk_rays`` rays. The merge gives, as metrics, the worst irradiance and each field's
    worst radiance (scanned and unbiased), their angles, alpha, the light's shares, all per watt launched
    and per watt entered; as curves, E and each field's L against the viewing angle; as data, the
    exposure whole.

    Attributes:
        chunk_rays: The rays a chunk traces at most (its paths are held until it is reduced).
        s_per_ray: The seconds a ray takes, by executor kind.
    """

    name = "eye_exposure"
    chunk_rays = 100_000
    s_per_ray: Dict[str, float] = {"local_process": 0.2e-3}

    def part(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """The configuration's part, light and eye (the module's docstring)."""
        raise NotImplementedError

    def chunk_sizes(self, config: Mapping[str, Any]) -> List[int]:
        rays = int(config["rays"])
        k = math.ceil(rays / self.chunk_rays)
        return [min(self.chunk_rays, rays - i * self.chunk_rays) for i in range(k)]

    def chunks(self, config: Dict[str, Any]) -> int:
        return len(self.chunk_sizes(config))

    def rate(self, executor_kind: str) -> float:
        return float(self.s_per_ray.get(executor_kind, self.s_per_ray["local_process"]))

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        return int(config["rays"]) * self.rate(executor_kind)

    def jobs(self, config: Dict[str, Any], folder: Path, executor_kind: str) -> List[Job]:
        common = {**self.part(config), "rays_total": int(config["rays"]), "seed": int(config.get("seed", 0)),
                  "max_depth": MAX_DEPTH}
        sizes = self.chunk_sizes(config)
        return [Job(PROCEDURE, {**common, "n": n, "chunk": k},
                    budget_s=n * self.rate(executor_kind) + JOB_START_S.get(executor_kind, 0.0),
                    memory_mb=estimate_memory_mb("eye_chunk_job", n),
                    stall_limit_s=max(120.0, 2.0 * n * self.rate(executor_kind)),
                    label=f"{config_id(config)} chunk {k + 1} of {len(sizes)}")
                for k, n in enumerate(sizes)]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        m = merge_chunks(results)
        exp = m["exposure"]
        entered = m["launched_w"] - m["missed_w"] - m["never_w"]
        metrics: Dict[str, Any] = {"rays": m["rays"], "sim_s": m["sim_s"], "launched_w": m["launched_w"],
                                   "entered_share": entered / m["launched_w"] if m["launched_w"] else float("nan"),
                                   "missed_share": m["missed_w"] / m["launched_w"] if m["launched_w"] else float("nan"),
                                   "back_share": m["back_w"] / entered if entered else float("nan"),
                                   "out_share": m["out_w"] / entered if entered else float("nan"),
                                   "lost_share": m["lost_w"] / entered if entered else float("nan"),
                                   **{f"out_share_{face}": w / entered if entered else float("nan")
                                      for face, w in sorted(m["out_by_face_w"].items())},
                                   "E": exp.worst_E["E"], "E_theta_deg": exp.worst_E["theta_deg"],
                                   "E_rel_noise": exp.worst_E["rel_noise"]}
        for f, w in exp.worst.items():
            tag = f"{f:g}"
            metrics.update({f"L{tag}": w["L"], f"L{tag}_unbiased": w["L_unbiased"], f"L{tag}_theta_deg": w["theta_deg"],
                            f"L{tag}_rel_noise": w["rel_noise"], f"alpha{tag}_rad": w["alpha_rad"]})
        for k in [k for k in metrics if k == "E" or (k.startswith("L") and "_" not in k)]:
            metrics[f"{k}_per_w_entered"] = metrics[k] * m["launched_w"] / entered if entered else float("nan")
        curves = {"E": [[a.theta_deg, a.E] for a in exp.angles]}
        for f in exp.worst:
            curves[f"L{f:g}"] = [[a.theta_deg, a.radiance[f].L] for a in exp.angles]
            curves[f"L{f:g}_unbiased"] = [[a.theta_deg, a.radiance[f].L_unbiased] for a in exp.angles]
        return {"metrics": metrics, "curves": curves, "data": exp.to_dict()}


def trace_here(spec: EyeSweepSpec, config: Dict[str, Any], folder: Path) -> Dict[str, Any]:
    """A configuration traced in this process, chunk after chunk, and merged as the sweep merges it."""
    from ray_tracing_shapely.flows.executors import JobContext  # noqa: PLC0415
    Path(folder).mkdir(parents=True, exist_ok=True)
    ctx = JobContext(Path(folder), {}, lambda _p: None, lambda: False)
    return spec.merge(config, [eye_chunk_job(j.inputs, ctx) for j in spec.jobs(config, Path(folder), "in_process")])


__all__ = ["MAX_DEPTH", "PROCEDURE", "EyeSweepSpec", "build_part", "diffuse_faces", "eye_chunk_job",
           "lambertian_disc_rays", "lambertian_square_rays", "merge_chunks", "trace_here"]
