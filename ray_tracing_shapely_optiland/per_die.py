"""
Python-specific module: per die -- each die of a source traced in 3D to its own irradiance map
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
PER DIE -- each die of a source traced in 3D to its own irradiance map (C-KOH-09)
===============================================================================
The 3D side of `ray_tracing_shapely.analysis.per_die`. Each die is a source specification, traced alone
with rays of its own (as many rays as one trace of them all split by source would give it), in the
chunks of `sweep_jobs.revolved_chunk_job`, whose ``map`` tallies the watts on each pixel as they cross
the plane: nothing is recorded per ray, so a map of millions of rays costs the trace alone.

`per_die_maps_3d` traces here, in this process: for small maps and checks. A long one is a sweep, its
configurations one a die, on any executor:

    class Dies(RevolvedSweepSpec):
        name = "dies"
        def scene(self, config, folder):
            return {"profiles": [...], "plates": [...], "source": {"spec": DIES[config["die"]]}, "map": MAP}

    run_sweep(Dies(), [{"die": name, "rays": 2_000_000, "seed": k} ...], executor, store, ...)
    PerDieMaps.from_tallies(MAP["half_size_mm"], {name: store.data(config_id(config)) ...})

with a seed of its own for each die (the dies' noises are then independent) and two chunks or more.
===============================================================================
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from ray_tracing_shapely.analysis.per_die import PerDieError, PerDieMaps
from ray_tracing_shapely.optical_elements.sources.source_spec import validate_source_spec

from .sweep_jobs import revolved_chunk_job


def per_die_maps_3d(scene: Mapping[str, Any], dies: Sequence[Mapping[str, Any]], map_spec: Mapping[str, Any], *,
                    rays: int, chunks: int = 4, seed: int = 1,
                    emitters: Optional[Mapping[str, Mapping[str, Any]]] = None) -> PerDieMaps:
    """Each die's irradiance map behind the scene's optics, traced in this process.

    Args:
        scene: The optics, as `sweep_jobs.revolved_chunk_job` takes them (``profiles``, ``plates``,
            ``absorbers``, ``max_depth``; a profile may be given whole, as ``"profile"``). Empty: the bare dies.
        dies: Source specifications, their flux in W, each with a name of its own.
        map_spec: The plane and its pixels, the job's ``map``.
        rays: The rays each die launches.
        chunks: The chunks they are traced in, two at least: the noise is their spread.
        seed: The first die's seed; the k-th die after it takes seed + k.
        emitters: Per die, what to pass through.

    Raises:
        PerDieError: No dies, a name twice, a flux not in W, fewer than two chunks, or fewer rays than chunks.
    """
    specs = [validate_source_spec(d) for d in dies]
    if not specs or len({s["name"] for s in specs}) < len(specs):
        raise PerDieError("the dies: one at least, each with a name of its own")
    lumens = [s["name"] for s in specs if s["flux_unit"] != "W"]
    if lumens:
        raise PerDieError(f"the dies' flux in W: {', '.join(lumens)}")
    if chunks < 2 or rays < chunks:
        raise PerDieError(f"two chunks at least, each of one ray or more; got {chunks} chunks of {rays} rays")
    sizes = [rays // chunks + (k < rays % chunks) for k in range(chunks)]
    tallies = {}
    for i, s in enumerate(specs):
        done = [revolved_chunk_job({**scene, "source": {"spec": s}, "map": dict(map_spec), "n": n, "rays_total": rays,
                                    "seed": seed + i, "chunk": k}, None) for k, n in enumerate(sizes)]
        tallies[s["name"]] = {"map_chunks_w": [d["map_w"] for d in done], "map_chunks_rays": sizes,
                              "source_w": sum(float(d["source_w"]) for d in done)}
    return PerDieMaps.from_tallies(float(map_spec["half_size_mm"]), tallies, emitters)


__all__ = ["per_die_maps_3d"]
