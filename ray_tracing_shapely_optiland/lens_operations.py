"""
Python-specific module: lens_operations -- the mechanical lens operations on an Optiland Optic: scale, reverse, split, bend, re-aim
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
Adjusting and modifying a lens (Sasián, *Introduction to Lens Design*, §11.5–11.6)
===============================================================================
The core's prescription arithmetic (`ray_tracing_shapely.optical_elements.imaging.operations`)
on an Optiland ``Optic`` of spheres and planes, any glass. Each returns a new
``Optic`` and leaves the one it was given alone.

- `scaled`: every length times k (Optiland's ``scale_system``): the F-number
  and the field kept, the wave coefficients times k, the distortion in per cent
  unchanged.
- `reversed_lens`: the lens turned round. With the object at infinity the
  turned lens keeps the pupil and the fields, its image at its paraxial focus.
  At a finite distance the object and the image exchange places and the
  bundle is the same one run backwards: the exit pupil becomes the entrance
  pupil, the image heights the object heights; spherical aberration, the
  Petzval sum and the focal length are the same.
- `split_element`, `bent_element`: one singlet split in two of its glass and
  shape, or bent to another shape factor, its thick focal length kept; the
  image refocused (paraxially) when asked.
- `reaimed`: the lens set to another field and F-number and re-optimised for
  its RMS spot (§11.5: "a Cooke triplet lens can be nominally designed for a
  half-field of view of 26° at F/5.6, and later adjusted for ... 31° at F/8,
  16° at F/4, or 7° at F/2.8, while maintaining the same image quality").
- `optic_rows`, `rebuilt`: an ``Optic``'s rows with its own materials, and an
  ``Optic`` from such rows with the original's pupil, fields and wavelengths.
- `operation_check`: what an operation kept: focal length, F-number, wave
  coefficients, Petzval sum and distortion before and after.
===============================================================================
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging import operations as ops

from .imaging import _n_at, paraxial_summary, prescription_optic, wave_coefficients


def _num(x: Any) -> float:
    import optiland.backend as be  # noqa: PLC0415
    return float(np.ravel(np.asarray(be.to_numpy(x), dtype=float))[0])


def _is_air(material: Any) -> bool:
    # Air by its index at 0.55 µm; a material with no data there (an infrared one held at its band) is not air.
    try:
        return abs(_n_at(material, 0.55) - 1.0) < 1e-3
    except ValueError:
        return False


def optic_rows(optic: Any) -> Tuple[List[ops.Row], int, float]:
    """The surfaces between object and image as rows ``(radius, thickness after, material)`` with the ``Optic``'s
    own material objects (None for air), the stop's row number (from 1), and the object distance.

    Raises:
        ValueError: a surface that is not a sphere or a plane, or a mirror.
    """
    import optiland.backend as be  # noqa: PLC0415
    z = np.ravel(be.to_numpy(optic.surfaces.positions))
    rows: List[ops.Row] = []
    for k in range(1, optic.surfaces.num_surfaces - 1):
        s = optic.surfaces[k]
        kind = type(s.geometry).__name__
        if kind not in ("StandardGeometry", "Plane") or float(getattr(s.geometry, "k", 0.0) or 0.0) != 0.0:
            raise ValueError(f"surface {k} is a {kind}: the operations take spheres and planes")
        if getattr(s, "is_reflective", False):
            raise ValueError(f"surface {k} is a mirror: the operations take refracting lenses")
        radius = _num(s.geometry.radius) if kind == "StandardGeometry" else math.inf
        m = s.material_post
        rows.append((radius, float(z[k + 1] - z[k]), None if _is_air(m) else m))
    return rows, int(optic.surfaces.stop_index), float(z[1] - z[0]) if _finite(optic) else math.inf


def _finite(optic: Any) -> bool:
    return optic.object_surface is not None and not optic.object_surface.is_infinite


def _fields(optic: Any) -> Tuple[List[float], List[float]]:
    return ([float(f.y) for f in optic.fields.fields], [float(f.vy) for f in optic.fields.fields])


def _wavelengths(optic: Any) -> Tuple[List[float], float]:
    return [float(w.value) for w in optic.wavelengths.wavelengths], float(optic.primary_wavelength)


def rebuilt(optic: Any, rows: List[ops.Row], stop: int, *, object_distance: float = math.inf,
            epd: Optional[float] = None, fields: Optional[List[float]] = None) -> Any:
    """An ``Optic`` from rows with material objects, with ``optic``'s pupil (or ``epd``), fields (or ``fields``:
    angles at infinity, heights at a finite distance), vignetting factors and wavelengths."""
    ys, vys = _fields(optic)
    waves, primary = _wavelengths(optic)
    ys = ys if fields is None else list(fields)
    pupil = _num(optic.paraxial.EPD()) if epd is None else float(epd)
    finite = math.isfinite(object_distance)
    new = prescription_optic([(r, t, m) for r, t, m in rows], epd=pupil,
                             field_angles_deg=[] if finite else ys, field_heights=ys if finite else [],
                             wavelengths_um=waves, primary_um=primary, stop=stop, object_distance=object_distance)
    for f, vy in zip(new.fields.fields, vys):
        f.vy = vy
    return new


def _n_of(optic: Any):
    primary = float(optic.primary_wavelength)
    return lambda m: 1.0 if m is None else _n_at(m, primary)


def scaled(optic: Any, k: float) -> Any:
    """A copy with every length (radii, thicknesses, pupil, apertures) times ``k``; a finite object's heights too.

    Raises:
        ValueError: k not positive.
    """
    if not k > 0.0:
        raise ValueError(f"the scale must be positive, got {k:g}")
    out = copy.deepcopy(optic)
    out.updater.scale_system(float(k))
    if _finite(out):
        for f in out.fields.fields:
            f.y = f.y * k
    return out


def reversed_lens(optic: Any) -> Any:
    """The lens turned round (`operations.reverse_rows`).

    At infinity: the same pupil diameter and field angles, the image at the turned lens's paraxial focus. At a
    finite distance: the object where the image was, the entrance pupil the original's exit pupil, the object
    heights the original's image heights, so that the same rays run backwards.
    """
    rows, stop, object_distance = optic_rows(optic)
    if not _finite(optic):
        out, new_stop, _ = ops.reverse_rows(rows, stop=stop, n_of=_n_of(optic))
        return rebuilt(optic, out, new_stop)
    out, new_stop, new_object = ops.reverse_rows(rows, stop=stop, object_distance=object_distance)
    m = _num(optic.paraxial.magnification())
    heights = [abs(m) * y for y in _fields(optic)[0]]
    return rebuilt(optic, out, new_stop, object_distance=new_object, epd=_num(optic.paraxial.XPD()), fields=heights)


def _element_first(rows: List[ops.Row], element: int) -> int:
    found = ops.elements(rows)
    if not 1 <= element <= len(found):
        raise ValueError(f"element {element}: the lens has elements 1..{len(found)}")
    first, last = found[element - 1]
    if last != first + 1:
        raise ValueError(f"element {element} is a group of {last - first + 1} surfaces: only a singlet is split or bent")
    return first


def _refocused(new: Any, refocus: bool) -> Any:
    if refocus:
        new.updater.image_solve()
    return new


def split_element(optic: Any, element: int, *, share: float = 0.5, gap: float = 0.5, refocus: bool = True) -> Any:
    """Singlet ``element`` (from 1) split in two of its glass, shape and thickness (`operations.split_element`),
    ``gap`` mm of air between them; the stop keeps its surface; the image refocused paraxially when asked."""
    rows, stop, od = optic_rows(optic)
    first = _element_first(rows, element)
    out = ops.split_element(rows, first, _n_of(optic), share=share, gap=gap)
    new_stop = stop + 2 if stop > first + 1 else stop
    return _refocused(rebuilt(optic, out, new_stop, object_distance=od), refocus)


def bent_element(optic: Any, element: int, shape: float, *, refocus: bool = True) -> Any:
    """Singlet ``element`` (from 1) bent to the shape factor ``shape``, its thickness and thick focal length kept
    (`operations.bend_element`); the image refocused paraxially when asked."""
    rows, stop, od = optic_rows(optic)
    first = _element_first(rows, element)
    out = ops.bend_element(rows, first, float(shape), _n_of(optic))
    return _refocused(rebuilt(optic, out, stop, object_distance=od), refocus)


def reaimed(optic: Any, spec: Any, *, half_field_deg: float, f_number: float, optimise: bool = True,
            **optimise_kwargs: Any) -> Tuple[Any, Any, Dict[str, float]]:
    """The lens set to another half field and F-number (the field points scaled with it, the vignetting cleared),
    and, when ``optimise``, re-optimised for its RMS spot (`lens_design.optimise_rms`, its keyword arguments
    passed on).

    Returns:
        ``(optic, specification, timing)``: the new lens, its specification, and the optimisation's time and
        evaluations (empty when not optimised).

    Raises:
        ValueError: a field outside (0°, 90°) or an F-number not positive, or an object at a finite distance.
    """
    from .lens_design import optimise_rms  # noqa: PLC0415
    if not 0.0 < half_field_deg < 90.0 or not f_number > 0.0:
        raise ValueError(f"a half field in (0, 90) deg and a positive F-number, got {half_field_deg:g} and {f_number:g}")
    if _finite(optic):
        raise ValueError("re-aiming takes a lens with its object at infinity")
    new_spec = dataclasses.replace(spec, half_field_deg=float(half_field_deg), f_number=float(f_number))
    out = copy.deepcopy(optic)
    ys = _fields(out)[0]
    edge = max(abs(y) for y in ys) or 1.0
    out.set_aperture(aperture_type="EPD", value=new_spec.epd)
    for f, y in zip(out.fields.fields, ys):
        f.y = y / edge * float(half_field_deg)
        f.vy = 0.0
    timing = optimise_rms(out, new_spec, **optimise_kwargs) if optimise else {}
    return out, new_spec, timing


def operation_check(before: Any, after: Any, *, half_field_deg: Optional[float] = None) -> Dict[str, Any]:
    """What an operation kept: EFL, F-number, total track, the wave coefficients (waves), the Petzval sum (1/mm)
    and, given the half field, the distortion (%), before and after, with their ratios."""
    from .lens_design import distortion_percent  # noqa: PLC0415

    def read(o: Any) -> Dict[str, float]:
        rows, _, _ = optic_rows(o)
        p = paraxial_summary(o)
        out = {"efl": p["efl"], "fno": p["fno"], "total_track": p["total_track"], **wave_coefficients(o),
               "petzval_sum": ops.petzval_sum(rows, _n_of(o))}
        if half_field_deg is not None:
            out["distortion_pct"] = distortion_percent(o, half_field_deg)
        return out

    a, b = read(before), read(after)
    return {"before": a, "after": b,
            "ratio": {k: (b[k] / a[k] if a[k] != 0.0 else math.nan) for k in a}}


__all__ = ["bent_element", "operation_check", "optic_rows", "reaimed", "rebuilt", "reversed_lens", "scaled",
           "split_element"]
