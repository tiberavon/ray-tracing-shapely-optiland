"""
Python-specific module: lens_afocal -- angular aberrations of an image at infinity, by the exit direction cosines and by a perfect lens behind, the vergence they stand for in diopters, an afocal lens's wavefront from a plane and its sine-condition height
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
Angular aberrations (Kidger, *Fundamental Optical Design*, §11.3)
===============================================================================
A telescope, an eyepiece seen from the eye, a magnifier: the image is at
infinity, and an aberration is an angle, the ray's direction in image space
less its field's chief ray's, in radians. Two routes, from Optiland's real
rays:

- `angular_fan(optic, field_hy, pupil)`: from the rays' direction cosines
  after the last surface: atan(M/N) in the meridional section, atan(L/N) in
  the sagittal, with each ray's height at the stop (the exit pupil, where the
  eye is) from the chief ray's.
- `perfect_lens_fan(optic, field_hy, pupil, focal_mm=)`: a perfect lens
  (Optiland's paraxial surface) of focal length F put where the image was and
  its focal plane behind it. Optiland's perfect lens takes a direction tan θ to
  the height F·tan θ exactly, so atan(Y/F) is the same angle, by another
  trace.
- Both also give each ray's ``slope``: tan of its direction less the chief
  ray's. When the image is near but not at infinity (u′ ≠ 0), a perfect
  spherical wave's angles already carry a cubic term in h (atan(h/R)), so the
  third order compares with slopes, not angles.
- `vergence(optic, field_hy, axis=)`: the vergence at the pupil's centre in
  diopters, −dθ/dh with h in metres (core `vergence_diopters`): the
  astigmatic image's distance from the eye, negative in front of it.

**A trap of Optiland's.** For an object at infinity Optiland starts each ray
one entrance-pupil diameter in front of the first surface and aims it at the
entrance pupil. When the pupil is virtual and lies further in front of the
lens than that (a telescope whose stop is the eye, far behind), the start
falls behind the pupil and every ray is traced backwards. The fans refuse
such a lens and say so: a plane of air well in front of the first surface
moves the start.

The third-order counterpart, from the Seidel sums, is the core's
`lens_forms.angular_aberrations`.

An afocal lens judged as a whole (Kidger, *Intermediate Optical Design*,
§6.2):

- `afocal_wavefront(optic, field_hy, px, py)`: the wavefront after the last
  surface from a plane at right angles to the chief ray, the chief ray's
  optical path less the ray's, in lengths. The rays' optical paths start on a
  plane at right angles to the incoming beam, so a field's tilt is not counted.
- `sine_condition_height(optic, surface=)`: the real marginal ray's height on
  a surface against the paraxial expansion times its entrance height. An
  afocal lens is free of coma when the two agree (eq. 6.2); their ratio less
  one is the offence against the sine condition.
===============================================================================
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.lens_forms import vergence_diopters

__all__ = ["SineHeight", "afocal_wavefront", "angular_fan", "perfect_lens_fan", "sine_condition_height", "vergence"]


def _np(x: Any) -> np.ndarray:
    return np.asarray(getattr(x, "numpy", lambda: x)() if hasattr(x, "numpy") else x, dtype=float).ravel()


def _w(optic: Any, wavelength_um: Optional[float]) -> float:
    return float(optic.primary_wavelength if wavelength_um is None else wavelength_um)


def _pupil(axis: str, pupil: Sequence[float]):
    if axis not in ("x", "y"):
        raise ValueError(f"the section is 'y' (meridional) or 'x' (sagittal), got {axis!r}")
    p = np.atleast_1d(np.asarray(pupil, dtype=float))
    z = np.zeros_like(p)
    return (z, p) if axis == "y" else (p, z)


def _forward(optic: Any) -> None:
    n1 = _np(optic.surfaces.N[1])
    if np.any(n1[np.isfinite(n1)] < 0):
        raise ValueError("Optiland traced the rays backwards: the entrance pupil lies further in front of the lens "
                         "than the rays' start; put a plane of air well in front of the first surface")


def _trace(optic: Any, field_hy: float, px, py, w: float):
    return optic.trace_generic(np.zeros_like(px), np.full_like(px, float(field_hy)), px, py, w)


def angular_fan(optic: Any, field_hy: float, pupil: Sequence[float], *, axis: str = "y",
                wavelength_um: Optional[float] = None) -> Dict[str, np.ndarray]:
    """The angular aberrations along one section of the pupil, from the rays' direction cosines after the last
    surface: each ray's angle less the chief ray's of the primary wavelength, at the field ``field_hy`` (0 … 1).

    Returns:
        ``pupil`` (the relative pupil coordinates), ``angle`` (radians), ``slope`` (tan of the ray's direction less
        the chief ray's), ``height`` (each ray's height at the stop surface from the chief ray's, mm, in the
        section), ``passes`` (not stopped by the optic's apertures; NaN angles and slopes where stopped).

    Raises:
        ValueError: a section other than ``"x"`` or ``"y"``, rays traced backwards (see the module), or a chief
            ray the apertures stop.
    """
    px, py = _pupil(axis, pupil)
    w = _w(optic, wavelength_um)
    s = int(optic.surfaces.stop_index)
    zero = np.zeros(1)
    chief = _trace(optic, field_hy, zero, zero, float(optic.primary_wavelength))
    _forward(optic)
    if _np(chief.i)[0] <= 0.0:
        raise ValueError(f"the chief ray of field {field_hy} is stopped by the apertures")
    ch_x, ch_y = _np(optic.surfaces.x[s])[0], _np(optic.surfaces.y[s])[0]
    c_angle = math.atan2(_np(chief.L if axis == "x" else chief.M)[0], _np(chief.N)[0])
    rays = _trace(optic, field_hy, px, py, w)
    _forward(optic)
    across = _np(rays.L if axis == "x" else rays.M)
    n = _np(rays.N)
    angle = np.arctan2(across, n) - c_angle
    height = (_np(optic.surfaces.x[s]) - ch_x) if axis == "x" else (_np(optic.surfaces.y[s]) - ch_y)
    passes = _np(rays.i) > 0.0
    slope = np.where(passes, across / n - math.tan(c_angle), np.nan)
    angle = np.where(passes, angle, np.nan)
    return {"pupil": px if axis == "x" else py, "angle": angle, "slope": slope, "height": height, "passes": passes}


def perfect_lens_fan(optic: Any, field_hy: float, pupil: Sequence[float], *, axis: str = "y",
                     wavelength_um: Optional[float] = None, focal_mm: float = 1000.0) -> Dict[str, np.ndarray]:
    """The angular aberrations by a second route: a perfect lens of focal length ``focal_mm`` put at the image
    surface's place and its focal plane behind; each ray's atan(height/F) there less the chief ray's.

    Returns:
        ``pupil``, ``angle`` (radians), ``slope`` (height/F less the chief ray's), ``passes``.

    Raises:
        ValueError: as `angular_fan`, or a focal length not positive.
    """
    if not focal_mm > 0.0:
        raise ValueError(f"the perfect lens needs a positive focal length, got {focal_mm}")
    px, py = _pupil(axis, pupil)
    w = _w(optic, wavelength_um)
    op = copy.deepcopy(optic)
    op.add_surface(index=op.surfaces.num_surfaces - 1, surface_type="paraxial", f=float(focal_mm),
                   thickness=float(focal_mm))
    zero = np.zeros(1)
    chief = _trace(op, field_hy, zero, zero, float(op.primary_wavelength))
    _forward(op)
    if _np(chief.i)[0] <= 0.0:
        raise ValueError(f"the chief ray of field {field_hy} is stopped by the apertures")
    c = _np(chief.x if axis == "x" else chief.y)[0]
    rays = _trace(op, field_hy, px, py, w)
    _forward(op)
    at = _np(rays.x if axis == "x" else rays.y)
    passes = _np(rays.i) > 0.0
    angle = np.where(passes, np.arctan(at / focal_mm) - math.atan(c / focal_mm), np.nan)
    slope = np.where(passes, (at - c) / focal_mm, np.nan)
    return {"pupil": px if axis == "x" else py, "angle": angle, "slope": slope, "passes": passes}


def vergence(optic: Any, field_hy: float, *, axis: str = "y", wavelength_um: Optional[float] = None,
             step: float = 0.02) -> float:
    """The vergence at the pupil's centre, diopters: −dθ/dh (h in metres) from two rays at ±``step`` of the pupil
    about the chief ray, in the section ``axis``: the tangential (``"y"``) or sagittal (``"x"``) image's
    vergence, negative when it lies in front of the eye.

    Raises:
        ValueError: as `angular_fan`, or a ray of the pair stopped.
    """
    f = angular_fan(optic, field_hy, [-step, step], axis=axis, wavelength_um=wavelength_um)
    if not np.all(f["passes"]):
        raise ValueError(f"a ray at ±{step} of the pupil is stopped at field {field_hy}")
    return vergence_diopters(f["angle"][1] - f["angle"][0], f["height"][1] - f["height"][0])


def afocal_wavefront(optic: Any, field_hy: float, px: Sequence[float], py: Sequence[float], *,
                     wavelength_um: Optional[float] = None) -> np.ndarray:
    """An afocal lens's wavefront after its last surface at the relative pupil points (px, py), from a plane at
    right angles to the chief ray: the chief ray's optical path less the ray's, in lengths (mm). Both paths start on
    a plane at right angles to the incoming beam. A ray stopped by an aperture is NaN.

    Raises:
        ValueError: as `angular_fan`.
    """
    w = _w(optic, wavelength_um)
    px = np.atleast_1d(np.asarray(px, dtype=float))
    py = np.atleast_1d(np.asarray(py, dtype=float))
    k = optic.surfaces.num_surfaces

    def run(qx, qy):
        r = optic.trace_generic(np.zeros_like(qx), np.full_like(qx, float(field_hy)), qx, qy, w)
        _forward(optic)
        sg = optic.surfaces
        get = lambda a: _np(getattr(sg, a)).reshape(k, -1)  # noqa: E731
        return (get("x"), get("y"), get("z"), get("L"), get("M"), get("N"), _np(r.opd), _np(r.i))

    zero = np.zeros(1)
    cx, cy, cz, cL, cM, cN, copl, ci = run(zero, zero)
    if ci[0] <= 0.0:
        raise ValueError(f"the chief ray of field {field_hy} is stopped by the apertures")
    x, y, z, L, M, N, opl, inten = run(px, py)
    n_out = float(_np(optic.surfaces[k - 1].material_post.n(w))[0]) if hasattr(optic.surfaces[k - 1],
                                                                               "material_post") else 1.0
    n_in = 1.0
    k_in = np.array([cL[0, 0], cM[0, 0], cN[0, 0]])
    start = (x[0] - cx[0, 0]) * k_in[0] + (y[0] - cy[0, 0]) * k_in[1] + (z[0] - cz[0, 0]) * k_in[2]
    k_out = np.array([cL[-1, 0], cM[-1, 0], cN[-1, 0]])
    d = L[-1] * k_out[0] + M[-1] * k_out[1] + N[-1] * k_out[2]
    s = ((cx[-1, 0] - x[-1]) * k_out[0] + (cy[-1, 0] - y[-1]) * k_out[1] + (cz[-1, 0] - z[-1]) * k_out[2]) / d
    total = opl + n_in * start + n_out * s
    out = copl[0] - total
    return np.where(inten > 0.0, out, np.nan)


@dataclass(frozen=True)
class SineHeight:
    """The marginal ray's height on a surface: ``real``, by a real ray from the pupil's edge; ``paraxial``, the
    paraxial expansion times that ray's entrance height; ``offence``, real/paraxial − 1 (0 for no coma)."""
    real: float
    paraxial: float
    offence: float


def sine_condition_height(optic: Any, *, surface: int = -1, pupil: float = 1.0,
                          wavelength_um: Optional[float] = None) -> SineHeight:
    """The real marginal ray's height on ``surface`` (an index into Optiland's surfaces, the image surface by
    default) against the paraxial height there, scaled from a ray at 1e-5 of the pupil: an afocal lens is free of
    coma when they agree (Kidger, Intermediate, eq. 6.2).

    Raises:
        ValueError: as `angular_fan`, or the marginal ray stopped.
    """
    w = _w(optic, wavelength_um)
    k = optic.surfaces.num_surfaces
    small = 1e-5
    r = optic.trace_generic(np.zeros(2), np.zeros(2), np.zeros(2), np.array([float(pupil), small]), w)
    _forward(optic)
    if _np(r.i)[0] <= 0.0:
        raise ValueError("the marginal ray is stopped by the apertures")
    y = _np(optic.surfaces.y).reshape(k, -1)[surface]
    real, par = float(y[0]), float(y[1]) * float(pupil) / small
    return SineHeight(real=real, paraxial=par, offence=real / par - 1.0)
