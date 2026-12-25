"""
Python-specific module: lens vignetting -- a lens's vignetting measured from its clear apertures, two ways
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
Vignetting from the clear apertures
===============================================================================
A lens's clear apertures are what is built; vignetting is what they do to an
oblique bundle. A lens-design program reports it as factors: the fraction of
the entrance pupil's radius cut away above the chief ray (``VUY``), below it
(``VLY``) and across it (``VUX``). Optiland's own factors are one per axis, so
the bundle is cut equally above and below (`FieldGroup`: ``Py·(1 − vy)``);
a vignetted lens's factors are not. Here the factors are measured, not set:

- `with_apertures(optic, radii)`: a copy of the lens with a circular aperture
  of the given radius on each surface, its own vignetting factors cleared;
- `pupil_centre(optic, Hy)`: the pupil coordinate of the ray that crosses the
  stop's centre. With paraxial ray aiming (the coordinates linear across the
  paraxial entrance pupil), the bundle's centre is this ray, not ``Py = 0``:
  the difference is the pupil's aberration;
- `vignetting_factors(optic, radii)`: each field's factors from Optiland's real
  rays clipped by the apertures, measured from that centre in units of the
  paraxial entrance pupil's radius;
- `section_vignetting(optic, radii)`: the meridional factors again, from the
  2D section with the same radii as its rims and stop (`LensSection.trace`),
  each ray launched where Optiland's unclipped ray stands;
- `compare_vignetting(...)`: both, beside printed factors where given.

Measured this way, a 1995 CODE V listing's factors are reproduced to a few
10⁻⁴ (the centre of the bundle as above, its edges by bisection). The
pass is assumed to be one interval about the centre; a field where it is not
(a bundle split by two apertures) is flagged, not measured.
===============================================================================
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .lens_section import _np, _primary, _trace, nominal_vertices, section_of

#: Pupil coordinates sampled before the edges are bisected, and the bisection's resolution (in the lens's pupil).
GRID, TOLERANCE = 401, 1e-5
#: The traced pupil over the lens's own: rays reach past the nominal pupil's edge, so only the apertures clip.
WIDE = 2.0


def _bare(optic: Any) -> Any:
    """A copy with no vignetting factors of its own and paraxial ray aiming."""
    out = copy.deepcopy(optic)
    for f in out.fields.fields:
        f.vx, f.vy = 0.0, 0.0
    out.ray_tracer.set_aiming("paraxial")
    return out


def _check(optic: Any, radii: Sequence[float]) -> None:
    n = optic.surfaces.num_surfaces - 2
    if len(radii) != n:
        raise ValueError(f"the lens has {n} surfaces, got {len(radii)} radii")
    if not all(math.isfinite(r) and r > 0 for r in radii):
        raise ValueError(f"each clear aperture is a positive radius, got {list(radii)}")


def with_apertures(optic: Any, radii: Sequence[float]) -> Any:
    """A copy of ``optic`` with a circular clear aperture of ``radii[k-1]`` on surface ``k`` (from 1), paraxial
    ray aiming, and no vignetting factors of its own.

    Raises:
        ValueError: not one radius per surface, or a radius not positive and finite.
    """
    from optiland.physical_apertures import RadialAperture  # noqa: PLC0415
    _check(optic, radii)
    out = _bare(optic)
    for k, r in enumerate(radii, start=1):
        out.surfaces[k].aperture = RadialAperture(r_max=float(r))
    return out


def _widened(optic: Any) -> Any:
    """The same lens traced over a pupil `WIDE` times the lens's: pupil coordinate ``P`` here is ``WIDE * P`` in
    the lens's own pupil."""
    out = copy.deepcopy(optic)
    out.set_aperture("EPD", float(optic.paraxial.EPD()) * WIDE)
    return out


def _fields(optic: Any, fields: Optional[Sequence[float]]) -> List[float]:
    if fields is not None:
        return [float(h) for h in fields]
    top = max(abs(float(f.y)) for f in optic.fields.fields) or 1.0
    return [float(f.y) / top for f in optic.fields.fields]


def _stop_height(optic: Any, Hy: float, Py: float, w: float) -> float:
    return float(_trace(optic, Hy, Py, w)["y"][int(optic.surfaces.stop_index)])


def _centre(wide: Any, Hy: float, w: float) -> float:
    """In ``wide``'s own pupil coordinates, the ray of field ``Hy`` through the stop's centre."""
    for half in (0.5 / WIDE, 1.0 / WIDE, 1.0):              # within the lens's pupil first
        lo, hi = -half, half
        f_lo, f_hi = _stop_height(wide, Hy, lo, w), _stop_height(wide, Hy, hi, w)
        if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi <= 0:
            break
    else:
        raise ValueError(f"no ray of field {Hy:g} crosses the stop's centre")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = _stop_height(wide, Hy, mid, w)
        if f_mid == 0.0 or hi - lo < 1e-13:
            return mid
        if (f_mid > 0) == (f_hi > 0):
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def pupil_centre(optic: Any, Hy: float, *, wavelength_um: Optional[float] = None) -> float:
    """The pupil coordinate ``Py`` (paraxial aiming, the lens's own pupil) of the field ``Hy``'s ray through the
    stop's centre.

    Raises:
        ValueError: no ray of the field within twice the pupil crosses the stop's centre.
    """
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    wide = _widened(_bare(optic))
    for k in range(1, wide.surfaces.num_surfaces - 1):
        wide.surfaces[k].aperture = None
    return WIDE * _centre(wide, Hy, w)


def _edge(passes, inside: float, outside: float) -> float:
    """The last passing coordinate between a passing ``inside`` and a stopped ``outside``."""
    while abs(outside - inside) > TOLERANCE / WIDE:
        mid = 0.5 * (inside + outside)
        if passes(mid):
            inside = mid
        else:
            outside = mid
    return inside


def _extent(passes_many, passes_one, centre: float, end: float, points: int) -> Dict[str, Any]:
    """From ``centre`` towards ``end`` (traced pupil): the last passing coordinate (None if the centre is stopped,
    ``end`` if nothing stops), and whether the pass is one interval."""
    grid = np.linspace(centre, end, points)
    ok = np.asarray(passes_many(grid), bool)
    if not ok[0]:
        return {"edge": None, "contiguous": False}
    if ok.all():
        return {"edge": end, "contiguous": True}
    first = int(np.argmin(ok))
    return {"edge": _edge(passes_one, float(grid[first - 1]), float(grid[first])),
            "contiguous": not ok[first:].any()}


def _factors(up: Dict[str, Any], down: Dict[str, Any], c: float) -> Dict[str, Any]:
    """Factors in the lens's own pupil from edges in the traced one; an edge at the traced pupil's end is not a
    clip, and its factor is None."""
    def cut(edge, end, sign):
        if edge is None or edge == end:
            return None
        return 1.0 - sign * WIDE * (edge - c)
    return {"VUY": cut(up["edge"], 1.0, 1.0), "VLY": cut(down["edge"], -1.0, -1.0)}


def vignetting_factors(optic: Any, radii: Sequence[float], *, fields: Optional[Sequence[float]] = None,
                       wavelength_um: Optional[float] = None) -> List[Dict[str, Any]]:
    """Each field's vignetting factors, from Optiland's real rays clipped by the clear apertures ``radii``.

    Args:
        optic: The lens, without apertures (they are set on a copy).
        radii: One clear-aperture radius per surface, from the first; the stop's included, for it is what
            clips the axial bundle.
        fields: Normalised field heights; the lens's own fields by default.
        wavelength_um: The wavelength; the primary by default.

    Returns:
        One ``{"Hy", "pupil_centre", "VUY", "VLY", "VUX", "contiguous", "route": "optiland"}`` per field. A factor
        is the fraction of the paraxial entrance pupil's radius cut away, from the bundle's centre (`pupil_centre`)
        to its edge: 0 is none, 1 is the whole half, negative is a bundle wider than the pupil. None where the
        centre itself is stopped, or nothing within twice the pupil stops the rays.
    """
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    wide = _widened(with_apertures(optic, radii))
    plain = _widened(_bare(optic))
    out = []
    for Hy in _fields(optic, fields):
        c = _centre(plain, Hy, w)

        def many(P, axis="y", Hy=Hy, c=c):
            P = np.asarray(P, float)
            z = np.zeros_like(P)
            if axis == "y":
                rays = wide.trace_generic(z, np.full_like(P, Hy), z, P, w)
            else:
                rays = wide.trace_generic(z, np.full_like(P, Hy), P, np.full_like(P, c), w)
            return _np(rays.i) > 0

        def one(p, axis="y"):
            return bool(many(np.array([p]), axis)[0])

        up = _extent(many, one, c, 1.0, GRID)
        down = _extent(many, one, c, -1.0, GRID)
        across = _extent(lambda P: many(P, "x"), lambda p: one(p, "x"), 0.0, 1.0, GRID)
        row = {"Hy": Hy, "pupil_centre": WIDE * c, **_factors(up, down, c),
               "VUX": None if across["edge"] in (None, 1.0) else 1.0 - WIDE * across["edge"],
               "contiguous": up["contiguous"] and down["contiguous"] and across["contiguous"], "route": "optiland"}
        out.append(row)
    return out


def section_vignetting(optic: Any, radii: Sequence[float], *, fields: Optional[Sequence[float]] = None,
                       wavelength_um: Optional[float] = None, lead_mm: float = 10.0,
                       points: int = 41) -> List[Dict[str, Any]]:
    """Each field's meridional factors (``VUY``, ``VLY``) from the 2D section, each face reaching its own clear
    aperture ``radii`` (`LensSection.per_face`), the stop's too: each ray launched where Optiland's unclipped ray
    stands ``lead_mm`` before the first surface, passing if it reaches the image plane. The centre is
    Optiland's (`pupil_centre`).

    Raises:
        ValueError: not one radius per surface, or a section the radii cannot make (an edge they cut through).
    """
    _check(optic, radii)
    w = _primary(optic) if wavelength_um is None else float(wavelength_um)
    sec = replace(section_of(optic, wavelength_um=w), semi_diameters=tuple(float(r) for r in radii),
                  per_face=True)
    plain = _widened(_bare(optic))
    z1 = nominal_vertices(plain)[1]
    out = []
    for Hy in _fields(optic, fields):
        c = _centre(plain, Hy, w)

        def one(p, Hy=Hy):
            r = _trace(plain, Hy, float(p), w)
            if not np.all(np.isfinite(r["y"][1:])):
                return False
            n0, m0 = float(r["N"][0]), float(r["M"][0])
            start = (float(r["z"][1]) - z1 - lead_mm * n0, float(r["y"][1]) - lead_mm * m0)
            return math.isfinite(sec.trace(start, (n0, m0)).height)

        up = _extent(lambda P: [one(p) for p in P], one, c, 1.0, points)
        down = _extent(lambda P: [one(p) for p in P], one, c, -1.0, points)
        out.append({"Hy": Hy, "pupil_centre": WIDE * c, **_factors(up, down, c), "route": "section"})
    return out


def compare_vignetting(optic: Any, radii: Sequence[float], *, printed: Optional[Sequence[Dict[str, float]]] = None,
                       fields: Optional[Sequence[float]] = None,
                       wavelength_um: Optional[float] = None) -> Dict[str, Any]:
    """Both routes' factors, and printed ones beside them.

    Args:
        printed: One ``{"VUY", "VLY"[, "VUX"]}`` per field, as a listing gives them; optional.

    Returns:
        ``{"optiland", "section", "routes_worst", "printed", "printed_worst"}``: the worst difference between the
        two routes' meridional factors, and between Optiland's and the printed ones (every factor given).
    """
    a = vignetting_factors(optic, radii, fields=fields, wavelength_um=wavelength_um)
    b = section_vignetting(optic, radii, fields=fields, wavelength_um=wavelength_um)
    diffs = [abs(x[k] - y[k]) for x, y in zip(a, b) for k in ("VUY", "VLY") if x[k] is not None and y[k] is not None]
    out: Dict[str, Any] = {"optiland": a, "section": b, "routes_worst": max(diffs) if diffs else None,
                           "printed": list(printed) if printed else None, "printed_worst": None}
    if printed:
        if len(printed) != len(a):
            raise ValueError(f"{len(a)} fields, {len(printed)} printed rows")
        pd = [abs(x[k] - p[k]) for x, p in zip(a, printed) for k in ("VUY", "VLY", "VUX")
              if k in p and x[k] is not None]
        out["printed_worst"] = max(pd) if pd else None
    return out


__all__ = ["GRID", "TOLERANCE", "WIDE", "compare_vignetting", "pupil_centre", "section_vignetting", "vignetting_factors",
           "with_apertures"]
