"""
Python-specific module: lens_decentred -- a decentred listing as an Optiland lens, and its focus by two close real rays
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
PYTHON-SPECIFIC MODULE: decentred systems (Kidger, *Intermediate Optical Design*, chapter 10)
===============================================================================
A decentred system has no axis, so neither a paraxial trace nor Optiland's first-order solves apply to it.
This module places each surface from the listing and finds the focus by real rays, as SIGMA does:

- `decentred_optic(surfaces)`: the listing (the core's `decentred.DecentredSurface`s, the last one the image
  surface) as an Optiland lens in absolute coordinates. Each surface takes its vertex and frame from the core's
  `surface_frames`, turned into Optiland's fixed-axis angles. Mirrors reflect, a medium with a dispersion is an Abbe
  glass, and one without is an index alone. Planes that only re-point the axis (no power, no change of medium, not
  the stop or the image) are left out. The result is a `DecentredLens`: the lens, every surface's frame, and which
  lens surface each listed surface became.
- `trace_rays(lens, starts, directions)`: rays started where the caller puts them, so that no pupil or field is
  assumed. Each lens surface's hits and directions are in global coordinates.
- `two_ray_focus(lens, start, direction, offset)`: a ray and a second one beside it, parallel to it (an object at
  infinity). They cross after the last surface before the image. The result gives where they cross and how far
  along the first ray, and the focal length |offset| / sin(angle between them).
  - An offset in the plane of the tilts finds the tangential focus; one across it finds the sagittal.
  - SIGMA's printed image positions come from a second ray at a finite offset, so its coma moves the focus. Its
    printed focal lengths are the limit as the offset goes to zero.
===============================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.decentred import (DecentredSurface, SurfaceFrame, closest_approach,
                                                                    fixed_axis_angles, surface_frames)


@dataclass
class DecentredLens:
    """A decentred listing built in Optiland.

    Attributes:
        optic: the Optiland lens.
        frames: each listed surface's vertex and frame (the core's `SurfaceFrame`).
        index_of: for each listed surface (from 1), the lens surface it became, or None (left out).
        surfaces: the listing.
    """

    optic: Any
    frames: List[SurfaceFrame]
    index_of: Dict[int, Optional[int]]
    surfaces: Tuple[DecentredSurface, ...]

    @property
    def image_frame(self) -> SurfaceFrame:
        return self.frames[-1]


def _dummy(surfaces: Sequence[DecentredSurface], i: int, stop: int) -> bool:
    s = surfaces[i]
    last = i == len(surfaces) - 1
    after = surfaces[i + 1].index if not last else s.index
    return (s.curvature == 0.0 and not s.mirror and not last and i + 1 != stop and float(after) == float(s.index)
            and s.conic == 0.0)


def decentred_optic(surfaces: Sequence[DecentredSurface], *, epd: float, stop: int = 1,
                    wavelengths_um: Sequence[float] = (0.5876,), field_angles_deg: Sequence[float] = (0.0,),
                    keep_dummies: bool = False) -> DecentredLens:
    """The listing as an Optiland lens in absolute coordinates, the object at infinity; the last surface is the
    image surface, where the listing puts it.

    Args:
        epd: the entrance pupil's diameter (Optiland needs one; `trace_rays` does not use it).
        stop: the stop surface, counted from 1.
        wavelengths_um: the first is the primary.
        keep_dummies: keep the planes that only re-point the axis.

    Raises:
        ValueError: fewer than two surfaces, or a stop outside the listing (the stop is never left out).
    """
    from optiland.materials import AbbeMaterial, IdealMaterial  # noqa: PLC0415
    from optiland.optic import Optic  # noqa: PLC0415
    if len(surfaces) < 2:
        raise ValueError("a listing needs a surface and an image surface")
    if not 1 <= stop <= len(surfaces):
        raise ValueError(f"the stop is surface {stop}, outside 1..{len(surfaces)}")
    frames = surface_frames(surfaces)
    o = Optic()
    o.surfaces.add(index=0, z=-np.inf)
    index_of: Dict[int, Optional[int]] = {}
    k = 0
    for i, (s, f) in enumerate(zip(surfaces, frames)):
        if not keep_dummies and _dummy(surfaces, i, stop):
            index_of[i + 1] = None
            continue
        k += 1
        index_of[i + 1] = k
        rx, ry, rz = fixed_axis_angles(f.rotation)
        kw: Dict[str, Any] = dict(index=k, x=float(f.vertex[0]), y=float(f.vertex[1]), z=float(f.vertex[2]), rx=rx,
                                  ry=ry, rz=rz, radius=(math.inf if s.curvature == 0.0 else 1.0 / s.curvature),
                                  is_stop=(i + 1 == stop))
        if s.conic:
            kw["conic"] = float(s.conic)
        if s.mirror:
            kw["material"] = "mirror"
        elif i < len(surfaces) - 1:
            nxt = surfaces[i + 1]
            n = float(nxt.index)
            if nxt.dispersion:
                kw["material"] = AbbeMaterial(n=n, abbe=(n - 1.0) / float(nxt.dispersion), model="buchdahl")
            elif n != 1.0:
                kw["material"] = IdealMaterial(n=n)
        o.surfaces.add(**kw)
    o.set_aperture(aperture_type="EPD", value=float(epd))
    o.fields.set_type(field_type="angle")
    for a in field_angles_deg:
        o.fields.add(y=float(a))
    for j, w in enumerate(wavelengths_um):
        o.wavelengths.add(value=float(w), is_primary=(j == 0))
    return DecentredLens(o, frames, index_of, tuple(surfaces))


def _arr(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.asarray(be.to_numpy(x), dtype=float).ravel()


def trace_rays(lens: DecentredLens, starts, directions, wavelength_um: Optional[float] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Rays from the given global points and directions through every lens surface: the hits and the directions
    after each surface, arrays of shape (lens surfaces, rays, 3), global coordinates."""
    from optiland.rays import RealRays  # noqa: PLC0415
    o = lens.optic
    w = float(o.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    p = np.atleast_2d(np.asarray(starts, dtype=float))
    d = np.atleast_2d(np.asarray(directions, dtype=float))
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    rays = RealRays(p[:, 0], p[:, 1], p[:, 2], d[:, 0], d[:, 1], d[:, 2], np.ones(len(p)), np.full(len(p), w))
    o.surfaces.trace(rays, skip=1)
    surfs = o.surfaces.surfaces[1:]                               # each surface's own record of the rays
    pts = np.stack([np.stack([_arr(s.x), _arr(s.y), _arr(s.z)], axis=1) for s in surfs])
    dirs = np.stack([np.stack([_arr(s.L), _arr(s.M), _arr(s.N)], axis=1) for s in surfs])
    return pts, dirs


@dataclass(frozen=True)
class TwoRayFocus:
    """Where two close parallel rays cross after the last surface before the image.

    Attributes:
        point: the crossing (the middle of the shortest segment), global.
        gap: that segment's length (0 for rays in one plane).
        distance: from the first ray's hit on the last surface before the image to the crossing, along it.
        efl: |offset| / sin(angle between the two rays after it).
        direction: the first ray's direction after that surface.
    """

    point: np.ndarray
    gap: float
    distance: float
    efl: float
    direction: np.ndarray


def two_ray_focus(lens: DecentredLens, start, direction, offset, *, wavelength_um: Optional[float] = None
                  ) -> TwoRayFocus:
    """The focus of two parallel rays, from ``start`` and from ``start + offset`` along ``direction``.

    Raises:
        ValueError: rays that leave parallel (an afocal system) or that the lens does not pass.
    """
    p0 = np.asarray(start, dtype=float)
    pts, dirs = trace_rays(lens, [p0, p0 + np.asarray(offset, dtype=float)], [direction, direction], wavelength_um)
    k = len(pts) - 2                                             # the last surface before the image
    if not np.all(np.isfinite(pts[k])) or not np.all(np.isfinite(dirs[k])):
        raise ValueError("a ray did not pass the lens")
    point, gap, t = closest_approach(pts[k][0], dirs[k][0], pts[k][1], dirs[k][1])
    angle = math.asin(min(1.0, float(np.linalg.norm(np.cross(dirs[k][0], dirs[k][1])))))
    if angle == 0.0:
        raise ValueError("the rays leave parallel")
    return TwoRayFocus(point, gap, t, float(np.linalg.norm(offset)) / math.sin(angle), dirs[k][0])


__all__ = ["DecentredLens", "TwoRayFocus", "decentred_optic", "trace_rays", "two_ray_focus"]
