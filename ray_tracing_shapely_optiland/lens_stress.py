"""
Python-specific module: lens_stress -- a sequential lens's stress and symmetry (W, S, R), its Petzval radius and its elements' focal lengths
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
PYTHON-SPECIFIC MODULE: lens stress (Sasián, *Introduction to Lens Design*, chapter 12)
===============================================================================
The core's `optical_elements.imaging.stress` holds the algebra; this reads an
Optiland ``Optic``'s paraxial and real rays into it:

- `paraxial_surfaces(optic)`: each surface's curvature, indices, and marginal
  and chief rays, as the core's `ParaxialSurface`, and the stop's place.
- `lens_stress(optic)`: W (power distribution), S (symmetry about the stop),
  the Petzval radius from the surfaces (eq. 12.1) and its ratio to the focal
  length, and the focal length of each element.
- `element_focal_lengths(optic)`: each glass element, or cemented group's
  single glasses, as a thick lens in air.
- `n_sin_i(optic, Hy, Py)`: a real meridional ray's n sin I at each surface
  that refracts; `ray_stress_of(optic)`: R (eq. 12.8) for the marginal ray,
  the chief ray and the two rim rays of the full field (Figure 12.3's four).

For an object at infinity, a lens on its axis, spheres and conics. Readings at
the primary wavelength.
===============================================================================
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.stress import (ParaxialSurface, petzval_radius_thick,
                                                                 power_distribution, ray_stress, stop_symmetry)

#: Figure 12.3's rays, (Hy, Py): the marginal ray, the chief ray, and the full field's upper and lower rim rays.
FIGURE_RAYS: Tuple[Tuple[float, float], ...] = ((0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (1.0, -1.0))


def _flat(x: Any) -> np.ndarray:
    return np.ravel(np.asarray(x, dtype=float))


def _primary(optic: Any, wavelength_um: Optional[float]) -> float:
    return float(optic.primary_wavelength if wavelength_um is None else wavelength_um)


def _surfaces(optic: Any) -> List[Any]:
    return list(optic.surfaces.surfaces)


def _curvature(surface: Any) -> float:
    r = float(_flat(surface.geometry.radius)[0])
    return 0.0 if not math.isfinite(r) or r == 0.0 else 1.0 / r


def _on_axis(optic: Any, finite_object: bool = False) -> None:
    if not finite_object and not optic.object_surface.is_infinite:
        raise ValueError("lens stress: the object must be at infinity")
    for i, s in enumerate(_surfaces(optic)):
        cs = s.geometry.cs
        moved = [abs(float(_flat(getattr(cs, a, 0.0))[0])) for a in ("x", "y", "rx", "ry", "rz")]
        if max(moved) > 1e-12:
            raise ValueError(f"lens stress: surface {i} is moved off the axis")


def paraxial_surfaces(optic: Any, wavelength_um: Optional[float] = None, *,
                      finite_object: bool = False) -> Tuple[List[ParaxialSurface], int]:
    """Each surface of the lens (not the object or the image) as the core's `ParaxialSurface`, and the stop's index
    in that list. ``finite_object``: accept an object at a finite distance (the Seidel and pupil sums hold at any
    conjugate; W and S are read for an object at infinity).

    Raises:
        ValueError: an object at a finite distance (unless accepted), or a surface moved off the axis.
    """
    _on_axis(optic, finite_object)
    w = _primary(optic, wavelength_um)
    y, u = (_flat(a) for a in optic.paraxial.marginal_ray())
    yb, ub = (_flat(a) for a in optic.paraxial.chief_ray())
    n = _flat(optic.surfaces.n(w))
    surfaces = _surfaces(optic)
    out = []
    stop = -1
    for i in range(1, len(surfaces) - 1):
        out.append(ParaxialSurface(c=_curvature(surfaces[i]), n=float(n[i - 1]), n_prime=float(n[i]),
                                   y=float(y[i]), u=float(u[i - 1]), u_prime=float(u[i]),
                                   ybar=float(yb[i]), ubar=float(ub[i - 1])))
        if surfaces[i].is_stop:
            stop = i - 1
    return out, stop


def element_focal_lengths(optic: Any, wavelength_um: Optional[float] = None) -> List[float]:
    """Each run of glass between air spaces, as a thick lens in air: its focal length, mm (a cemented group is one
    entry). An element with no power reads ``math.inf``."""
    w = _primary(optic, wavelength_um)
    n = _flat(optic.surfaces.n(w))
    surfaces = _surfaces(optic)
    out = []
    i = 1
    while i < len(surfaces) - 1:
        if abs(n[i] - 1.0) > 1e-9 and abs(n[i - 1] - 1.0) <= 1e-9:
            m = np.eye(2)
            j = i
            while True:
                power = (n[j] - n[j - 1]) * _curvature(surfaces[j])
                m = np.array([[1.0, 0.0], [-power, 1.0]]) @ m
                if abs(n[j] - 1.0) <= 1e-9 or j == len(surfaces) - 2:
                    break
                m = np.array([[1.0, float(_flat(surfaces[j].thickness)[0]) / n[j]], [0.0, 1.0]]) @ m
                j += 1
            out.append(math.inf if m[1, 0] == 0.0 else float(-1.0 / m[1, 0]))
            i = j + 1
        else:
            i += 1
    return out


def lens_stress(optic: Any, wavelength_um: Optional[float] = None) -> Dict[str, Any]:
    """W, S, the Petzval radius and its ratio to the focal length, and the elements' focal lengths.

    Returns:
        ``W``, ``S``, ``k`` (the surfaces counted), ``petzval_radius`` (mm), ``focal_length`` (mm),
        ``petzval_ratio`` (ρ/f), ``elements`` (each element's focal length, mm).
    """
    surfaces, stop = paraxial_surfaces(optic, wavelength_um)
    if stop < 0:
        raise ValueError("lens stress: the lens has no stop among its surfaces")
    f = float(_flat(optic.paraxial.f2())[0])
    rho = petzval_radius_thick(surfaces)
    return {"W": power_distribution(surfaces), "S": stop_symmetry(surfaces, stop),
            "k": sum(1 for s in surfaces if s.refracts), "petzval_radius": rho, "focal_length": f,
            "petzval_ratio": rho / f, "elements": element_focal_lengths(optic, wavelength_um)}


def _slope_dz_dr(c: float, k: float, r: float) -> float:
    if c == 0.0:
        return 0.0
    root = 1.0 - (1.0 + k) * c * c * r * r
    if root <= 0.0:
        return math.nan
    return c * r / math.sqrt(root)


def n_sin_i(optic: Any, Hy: float, Py: float, wavelength_um: Optional[float] = None) -> List[float]:
    """A real meridional ray's n sin I at each surface that refracts (I its angle of incidence, n the index it
    arrives in), front to back. The sign is the sense of the ray's turn from the normal, in the meridional plane.

    Raises:
        ValueError: as `paraxial_surfaces`; a surface that is not a sphere, a conic or a plane; a ray that does
            not reach a surface.
    """
    _on_axis(optic)
    w = _primary(optic, wavelength_um)
    surfaces = _surfaces(optic)
    for i, s in enumerate(surfaces[1:-1], start=1):
        if type(s.geometry).__name__ not in ("StandardGeometry", "Plane"):
            raise ValueError(f"n_sin_i: surface {i} is a {type(s.geometry).__name__}, not a sphere, conic or plane")
    n = _flat(optic.surfaces.n(w))
    optic.trace_generic(0.0, float(Hy), 0.0, float(Py), w)
    sg = optic.surfaces
    ys, Ms, Ns = (_flat(getattr(sg, a)) for a in ("y", "M", "N"))
    out = []
    for i in range(1, len(surfaces) - 1):
        if n[i] == n[i - 1]:
            continue
        s = surfaces[i]
        k = float(_flat(getattr(s.geometry, "k", 0.0))[0])
        slope = _slope_dz_dr(_curvature(s), k, ys[i])
        if not (math.isfinite(slope) and math.isfinite(ys[i]) and math.isfinite(Ms[i - 1])):
            raise ValueError(f"n_sin_i: the ray (Hy {Hy:g}, Py {Py:g}) does not reach surface {i}")
        norm = math.hypot(slope, 1.0)
        ny, nz = -slope / norm, 1.0 / norm             # the normal in the meridional plane, along +z
        out.append(float(n[i - 1] * (Ms[i - 1] * nz - Ns[i - 1] * ny)))
    return out


def ray_stress_of(optic: Any, rays: Sequence[Tuple[float, float]] = FIGURE_RAYS,
                  wavelength_um: Optional[float] = None) -> Dict[Tuple[float, float], float]:
    """R (eq. 12.8) for each ray (Hy, Py): by default the marginal ray, the chief ray, and the full field's two
    rim rays. A ray the lens's apertures stop (a vignetted rim ray) reads ``math.nan``."""
    out: Dict[Tuple[float, float], float] = {}
    for hy, py in rays:
        try:
            out[(hy, py)] = ray_stress(n_sin_i(optic, hy, py, wavelength_um))
        except ValueError as e:
            if "does not reach" not in str(e):
                raise
            out[(hy, py)] = math.nan
    return out


__all__ = ["FIGURE_RAYS", "element_focal_lengths", "lens_stress", "n_sin_i", "paraxial_surfaces", "ray_stress_of"]
