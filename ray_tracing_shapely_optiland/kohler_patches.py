"""
Python-specific module: kohler patches -- a separable Köhler plate traced, beside the sum of its cells' lit patches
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
KÖHLER PATCHES -- the 3D patch sum and its trace (C-K3D-05)
===============================================================================
`trace_plate` lights a `SeparableKohlerArray` with a far rectangular source and
traces it in Optiland; `patch_prediction_3d` puts the traced irradiance on a
plane beside the patch sum's (`analysis.kohler_patches_3d`).

The source is as bright in every direction of its rectangle, at every point of
the plate: directions uniform in their direction cosines. Fresnel reflections
are off, as the patch sum knows none.
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from ray_tracing_shapely.analysis.kohler_patches_3d import PatchIrradiance, Range, cell_patches, patch_irradiance
from ray_tracing_shapely.optical_elements.sources.rayfile import Rayfile

from .events import split_rays
from .freeform import FreeformPlateSolid
from .sources import RayfileSource


@dataclass(frozen=True)
class PlateTrace:
    """A plate's rays, those that left its exit face (``out``), and the source's basic radiance.

    Attributes:
        entry: (N, 2) where each ray met the top.
        exit: (N, 2) where it left the bottom; NaN if it did not.
        point, direction: (N, 3) the ray below the plate; NaN likewise.
        path: (N, 3, 3) its points: at the source, on the top, on the bottom.
        lstar: Power over étendue, for a total power of ``power``.
        power: The power on the plate.
    """
    entry: np.ndarray
    exit: np.ndarray
    point: np.ndarray
    direction: np.ndarray
    path: np.ndarray
    lstar: float
    power: float

    def at(self, z: float) -> np.ndarray:
        """(N, 2): where each ray crosses the plane at ``z``."""
        t = (z - self.point[:, 2]) / self.direction[:, 2]
        return self.point[:, :2] + t[:, None] * self.direction[:, :2]

    def irradiance(self, x_edges: Any, y_edges: Any, z: float) -> Tuple[np.ndarray, np.ndarray]:
        """The irradiance on the plane at ``z`` and its standard error, (y bins, x bins)."""
        p = self.at(z)
        p = p[np.all(np.isfinite(p), axis=1)]
        count = np.histogram2d(p[:, 1], p[:, 0], bins=(y_edges, x_edges))[0]
        area = np.diff(y_edges)[:, None] * np.diff(x_edges)[None, :]
        unit = self.power / len(self.entry) / area
        return count * unit, np.sqrt(count) * unit

    def loss_by_distance(self, array: Any, bins: int = 5) -> Dict[str, np.ndarray]:
        """The light that does not leave by its own cell, against how far it entered from its cell's two
        centre planes: ``loss[b, a]``, a the distance in x and b in y, in bins of half a cell."""
        ti, tj = array.cell_of(self.entry[:, 0], self.entry[:, 1], "top")
        ok = np.all(np.isfinite(self.exit), axis=1)
        out = np.where(ok[:, None], self.exit, np.inf)
        bi, bj = array.cell_of(out[:, 0], out[:, 1], "bottom")
        lost = ~(ok & (ti == bi) & (tj == bj))
        dist = []
        for v, k, edges in ((self.entry[:, 0], ti, array.cells_x["top"]), (self.entry[:, 1], tj, array.cells_y["top"])):
            mid, half = 0.5 * (edges[k] + edges[k + 1]), 0.5 * (edges[k + 1] - edges[k])
            dist.append(np.abs(v - mid) / half)
        e = np.linspace(0.0, 1.0 + 1e-9, bins + 1)
        n = np.histogram2d(dist[1], dist[0], bins=(e, e))[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"edges": e, "loss": np.histogram2d(dist[1], dist[0], bins=(e, e), weights=lost.astype(float))[0] / n,
                    "total": float(lost.mean())}


def plate_solid(array: Any, n: float = 1.5, name: str = "plate") -> FreeformPlateSolid:
    """The plate in glass of index ``n``, with no reflection at its faces but a total one."""
    from optiland.coatings import SimpleCoating  # noqa: PLC0415
    from optiland.materials.ideal import IdealMaterial  # noqa: PLC0415
    from optiland.nonsequential import NSQMaterial  # noqa: PLC0415
    return FreeformPlateSolid(name, array.top.to_dict(), array.bottom.to_dict(), NSQMaterial(IdealMaterial(n=n)),
                              name_prefix=f"{name}.", edge_samples=2, coating=SimpleCoating(1.0, 0.0))


def trace_plate(array: Any, angles_x: Range, angles_y: Range, rays: int = 20_000, *, n: float = 1.5, power: float = 1.0,
                seed: int = 1, start: float = 1.0) -> PlateTrace:
    """``rays`` rays of a far rectangular source through the plate (module docstring).

    Args:
        array: The `SeparableKohlerArray`.
        angles_x, angles_y: As `cell_patches`.
        n: The glass.
        power: The power on the plate.
        start: The rays start this far above the plate's origin.

    Raises:
        ValueError: Angles that no direction has.
    """
    from optiland.coordinate_system import CoordinateSystem  # noqa: PLC0415
    from optiland.nonsequential import IrradianceDetectorConfig, NSQScene  # noqa: PLC0415
    from optiland.nonsequential.backends.numpy_backend import NumpyBackend  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    margin = 1e-6
    (x0, x1), (y0, y1) = array.domain["x"], array.domain["y"]
    where = rng.uniform((x0 + margin, y0 + margin), (x1 - margin, y1 - margin), (rays, 2))
    s = np.sin(np.radians(np.array([angles_x, angles_y], dtype=float)))
    cosines = rng.uniform(s[:, 0], s[:, 1], (rays, 2))
    if np.any((cosines ** 2).sum(axis=1) >= 1.0):
        raise ValueError("the source's angles are too wide: some corner of its rectangle is no direction")
    d = np.column_stack([cosines, -np.sqrt(1.0 - (cosines ** 2).sum(axis=1))])
    # aimed at z = 0, a little above the curved top; where each meets it comes from the trace
    p = np.column_stack([where, np.zeros(rays)]) - d * (start / -d[:, 2])[:, None]
    scene = NSQScene()
    plate = plate_solid(array, n)
    scene.component_registry.add(plate.name, plate)
    scene.source_registry.add("far", RayfileSource(CoordinateSystem(), Rayfile(p, d, np.ones(rays)), wavelength_um=0.55))
    scene.add_detector("parked", CoordinateSystem(z=-1e6), IrradianceDetectorConfig(width=1e-6, height=1e-6,
                                                                                     num_pixels_x=1, num_pixels_y=1))
    result = scene.trace(num_rays=rays, seed=seed, max_depth=40, backend=NumpyBackend(seed=seed), record_paths=True)
    entry, path = np.full((rays, 2), np.nan), np.full((rays, 3, 3), np.nan)
    point, direction = np.full((rays, 3), np.nan), np.full((rays, 3), np.nan)
    records = split_rays(result.ray_paths["events"])
    inside = 0
    for r in records:
        if not r.faces or r.faces[0] != "plate.TOP":
            continue                                          # past the rim
        k = inside
        inside += 1
        entry[k] = r.points[1, :2]
        path[k, :2] = r.points[:2]
        if r.faces == ("plate.TOP", "plate.BOTTOM") and r.end == "escaped":
            path[k, 2] = point[k] = r.points[2]
            direction[k] = r.directions[-1]
    solid = float(np.prod(s[:, 1] - s[:, 0]))                 # the rectangle, in direction cosines
    area = (x1 - x0) * (y1 - y0)
    on = power * inside / rays
    return PlateTrace(entry[:inside], point[:inside, :2], point[:inside], direction[:inside], path[:inside],
                      power / (area * solid), on)


def patch_prediction_3d(array: Any, angles_x: Range, angles_y: Range, x_edges: Any, y_edges: Any, z: float, *,
                        rays: int = 20_000, n: float = 1.5, power: float = 1.0, seed: int = 1) -> PatchIrradiance:
    """The patch sum on the plane at ``z`` with its trace (`C-K3D-05`). The arguments are `trace_plate`'s,
    and the plane's bins."""
    t = trace_plate(array, angles_x, angles_y, rays, n=n, power=power, seed=seed)
    traced, noise = t.irradiance(x_edges, y_edges, z)
    return patch_irradiance(cell_patches(array, angles_x, angles_y), x_edges, y_edges, z, t.lstar, traced, noise)


__all__ = ["PlateTrace", "patch_prediction_3d", "plate_solid", "trace_plate"]
