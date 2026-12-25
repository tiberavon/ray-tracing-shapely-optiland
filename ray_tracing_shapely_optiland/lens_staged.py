"""
Python-specific module: lens staged -- a merit function grown in stages on an Optiland lens and minimised by the core's damped least squares: variables with solves, named rays, the minimum ray set, RMS spot and wavefront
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
A merit function grown in stages (Shannon, ch. 5 and §7.1.1)
===============================================================================
`lens_design.optimise_rms` hands one merit function to Optiland's optimiser.
Here the merit function is built by the designer a stage at a time, and the
step is the core's `least_squares.damped_least_squares`, which records every
iteration and the damping it chose:

- `LensVariables`: the variables of a lens (curvatures, thicknesses, the
  defocus from the paraxial image), with the solves a program applies after
  each change: a curvature that holds the marginal ray's exit angle (the focal
  length) and the image at the paraxial focus.
- the defects:
  - `ray_error`: a real ray's transverse error in the image plane, from the
    chief ray of the primary wavelength;
  - `axial_rays`: Shannon's three rays, the edge ray at the reference
    wavelength and the difference of the two extreme wavelengths at a zone;
  - `minimum_ray_set` and `ray_set_errors`: chief, upper, lower and sagittal
    rays at each field, and the same at 0.7 of the aperture;
  - `axial_rms_spot`: the RMS spot on the axis by Gauss quadrature over the
    pupil radius (exact for a rotationally symmetric image);
  - `rms_wavefront_errors`: the wavefront at each wavelength, piston removed,
    weighted so that their root sum square is the polychromatic RMS.
- `optimise_stage`: a stage, its defects and constraints minimised.
- `fit_test_plates`: test-plate fitting as Kidger describes it (*Intermediate
  Optical Design*, §11.8): the surface nearest to a plate is put on it, the
  rest are reoptimised, and so on until every curved surface is on a plate.
  The surface that holds the focal length goes last, and the focal length is
  then let go.

The third-order defects are `lens_orders.third_order_sums`; a stage is any
function of the lens that returns defects.
===============================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.least_squares import LeastSquaresResult, damped_least_squares

__all__ = ["Variable", "LensVariables", "ray_error", "axial_rays", "MINIMUM_RAYS", "ZONE_RAYS", "minimum_ray_set",
           "ray_set_errors", "axial_rms_spot", "rms_wavefront_errors", "optimise_stage", "PlateStep", "PlateFit",
           "fit_test_plates"]

KINDS = ("curvature", "thickness", "defocus")


@dataclass(frozen=True)
class Variable:
    """One variable: a surface's ``"curvature"`` or the ``"thickness"`` after it, or the ``"defocus"`` of the image
    from the paraxial focus (no surface)."""

    kind: str
    surface: Optional[int] = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"a variable is one of {KINDS}, got {self.kind!r}")
        if (self.surface is None) != (self.kind == "defocus"):
            raise ValueError("a curvature or a thickness names its surface; the defocus does not")


def _num(x: Any) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


class LensVariables:
    """The variables of an Optiland lens and the solves that follow each change.

    Args:
        optic: the lens, changed in place.
        variables: `Variable` s, in the order of the vector.
        angle_solve: ``(surface, u')``: after each change that surface's curvature is set so the paraxial marginal ray
            leaves it at slope u' (Optiland's ``MarginalRayAngleCurvatureSolve``): for an object at infinity it holds
            the focal length, −EPD/(2u').
        image: ``"paraxial"`` puts the image at the paraxial focus after each change, then adds the ``"defocus"``
            variable (or ``defocus``); ``"fixed"`` leaves the image where it is.
        defocus: the defocus when it is not a variable, mm.
    """

    def __init__(self, optic: Any, variables: Sequence[Variable], *, angle_solve: Optional[Tuple[int, float]] = None,
                 image: str = "paraxial", defocus: float = 0.0) -> None:
        if image not in ("paraxial", "fixed"):
            raise ValueError(f"the image is 'paraxial' or 'fixed', got {image!r}")
        n = optic.surfaces.num_surfaces
        for v in variables:
            if v.surface is not None and not 1 <= v.surface <= n - 2:
                raise ValueError(f"surface {v.surface} is not a lens surface (1 … {n - 2})")
            if v.kind == "defocus" and image != "paraxial":
                raise ValueError("a defocus variable needs the image at the paraxial focus")
        if angle_solve is not None and any(v.kind == "curvature" and v.surface == angle_solve[0] for v in variables):
            raise ValueError(f"surface {angle_solve[0]} is held by the angle solve: it cannot also be a variable")
        self.optic, self.variables, self.angle_solve = optic, list(variables), angle_solve
        self.image, self.defocus = image, float(defocus)
        self._dz = float(defocus)

    def get(self) -> np.ndarray:
        """The variables' present values (curvatures in 1/mm)."""
        out = []
        for v in self.variables:
            if v.kind == "curvature":
                r = _num(self.optic.surfaces[v.surface].geometry.radius)
                out.append(0.0 if math.isinf(r) else 1.0 / r)
            elif v.kind == "thickness":
                out.append(_num(self.optic.surfaces[v.surface].thickness))
            else:
                out.append(self._dz)
        return np.array(out, dtype=float)

    def set(self, x: Sequence[float]) -> None:
        """Set the variables, then apply the solves: the angle solve, the paraxial image, the defocus."""
        x = np.asarray(x, dtype=float).ravel()
        if x.size != len(self.variables):
            raise ValueError(f"{len(self.variables)} variables, {x.size} values")
        up = self.optic.updater
        dz = self.defocus
        for v, value in zip(self.variables, x):
            if v.kind == "curvature":
                up.set_radius(1.0 / value if value != 0.0 else math.inf, v.surface)
            elif v.kind == "thickness":
                up.set_thickness(float(value), v.surface)
            else:
                dz = float(value)
        if self.angle_solve is not None:
            from optiland.solves import MarginalRayAngleCurvatureSolve  # noqa: PLC0415
            MarginalRayAngleCurvatureSolve(self.optic, int(self.angle_solve[0]), float(self.angle_solve[1])).apply()
        if self.image == "paraxial":
            up.image_solve()
            if dz:
                k = self.optic.surfaces.num_surfaces - 2
                up.set_thickness(_num(self.optic.surfaces[k].thickness) + dz, k)
        self._dz = dz

    def radii(self) -> List[float]:
        """Every lens surface's radius, in order (inf for a plane)."""
        n = self.optic.surfaces.num_surfaces
        return [_num(self.optic.surfaces[k].geometry.radius) for k in range(1, n - 1)]


def _wavelengths(optic: Any) -> Tuple[List[float], float]:
    ws = [float(w.value) for w in optic.wavelengths.wavelengths]
    return ws, float(optic.primary_wavelength)


def _image_xy(optic: Any, Hx, Hy, Px, Py, wavelength: float) -> Tuple[np.ndarray, np.ndarray]:
    optic.trace_generic(np.atleast_1d(np.asarray(Hx, float)), np.atleast_1d(np.asarray(Hy, float)),
                        np.atleast_1d(np.asarray(Px, float)), np.atleast_1d(np.asarray(Py, float)), float(wavelength))
    s = optic.surfaces
    return np.asarray(s.x, float)[-1].ravel(), np.asarray(s.y, float)[-1].ravel()


def ray_error(optic: Any, Py: float, wavelength_um: Optional[float] = None, *, Hy: float = 0.0, Px: float = 0.0,
              axis: str = "y") -> float:
    """A real ray's transverse error in the image plane, mm: its ``axis`` coordinate less the chief ray's of the
    primary wavelength at the same field. Pupil coordinates are relative to the entrance pupil's radius."""
    if axis not in ("x", "y"):
        raise ValueError(f"the axis is 'x' or 'y', got {axis!r}")
    _, primary = _wavelengths(optic)
    w = primary if wavelength_um is None else float(wavelength_um)
    cx, cy = _image_xy(optic, 0.0, Hy, 0.0, 0.0, primary)
    x, y = _image_xy(optic, 0.0, Hy, Px, Py, w)
    return float((x - cx)[0] if axis == "x" else (y - cy)[0])


def axial_rays(optic: Any, zone: float = 0.707) -> np.ndarray:
    """Shannon's three rays on the axis (§7.1.1): the edge ray's error at the primary wavelength, and the
    difference between the errors of the longest and shortest wavelengths at ``zone`` of the aperture. Zero for
    both balances the high-order spherical aberration against the third, and the spherochromatism about a common
    focus."""
    if not 0.0 < zone < 1.0:
        raise ValueError(f"the zone is a fraction of the aperture in (0, 1), got {zone}")
    ws, primary = _wavelengths(optic)
    return np.array([ray_error(optic, 1.0, primary),
                     ray_error(optic, zone, max(ws)) - ray_error(optic, zone, min(ws))])


#: The minimum ray set at a field off the axis (Shannon §5.3): (name, Px, Py).
MINIMUM_RAYS: Tuple[Tuple[str, float, float], ...] = (("upper", 0.0, 1.0), ("lower", 0.0, -1.0),
                                                      ("sagittal", 1.0, 0.0))
#: The three added at 0.7 of the aperture.
ZONE_RAYS: Tuple[Tuple[str, float, float], ...] = (("upper 0.7", 0.0, 0.7), ("lower 0.7", 0.0, -0.7),
                                                   ("sagittal 0.7", 0.7, 0.0))


def minimum_ray_set(fields: Sequence[float] = (0.0, 0.7, 1.0), *, zone: bool = True
                    ) -> List[Tuple[str, float, float, float]]:
    """Shannon's minimum ray set: at each relative field the chief ray (the reference) and the upper, lower and
    sagittal rays, with ``zone`` the same three at 0.7 of the aperture. On the axis the lower ray repeats the
    upper and the sagittal ray is the upper turned, so only the upper ray (and its zone) are kept.

    Returns:
        (name, Hy, Px, Py) per ray, the chief rays left out: they are where the errors are measured from.
    """
    rays = []
    for H in fields:
        for name, Px, Py in MINIMUM_RAYS + (ZONE_RAYS if zone else ()):
            if float(H) == 0.0 and not name.startswith("upper"):
                continue
            rays.append((f"{name} at {H:g}", float(H), Px, Py))
    return rays


def ray_set_errors(optic: Any, rays: Sequence[Tuple[str, float, float, float]], *,
                   wavelengths: Optional[Sequence[float]] = None,
                   field_weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """The rays' transverse errors from their field's chief ray (primary wavelength), at each wavelength:
    the y error of every ray and the x error of the sagittal ones, in that order per wavelength. ``field_weights``:
    a weight per distinct field, in the order the fields first appear."""
    ws, primary = _wavelengths(optic)
    ws = ws if wavelengths is None else [float(w) for w in wavelengths]
    fields = list(dict.fromkeys(r[1] for r in rays))
    fw = dict(zip(fields, [1.0] * len(fields) if field_weights is None else [float(x) for x in field_weights]))
    if field_weights is not None and len(field_weights) != len(fields):
        raise ValueError(f"one weight per field ({len(fields)}), got {len(field_weights)}")
    chief = {H: _image_xy(optic, 0.0, H, 0.0, 0.0, primary) for H in fields}
    out = []
    for w in ws:
        H, Px, Py = (np.array([r[k] for r in rays]) for k in (1, 2, 3))
        x, y = _image_xy(optic, np.zeros_like(H), H, Px, Py, w)
        cx = np.array([chief[h][0][0] for h in H])
        cy = np.array([chief[h][1][0] for h in H])
        wt = np.array([fw[h] for h in H])
        out.append(wt * (y - cy))
        sag = Px != 0.0
        out.append((wt * (x - cx))[sag])
    return np.concatenate(out)


def axial_rms_spot(optic: Any, *, wavelengths: Optional[Sequence[float]] = None, nodes: int = 10,
                   weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """The RMS spot on the axis as defects: errors of meridional rays at Gauss-Legendre nodes in ρ², each scaled by
    the root of its weight, so that the root sum square of the defects is the RMS spot radius over the pupil and
    the wavelengths (``weights`` per wavelength, default equal), mm. Exact to the quadrature for a rotationally
    symmetric image."""
    if nodes < 2:
        raise ValueError(f"at least 2 nodes, got {nodes}")
    ws, _ = _wavelengths(optic)
    ws = ws if wavelengths is None else [float(w) for w in wavelengths]
    ww = np.ones(len(ws)) if weights is None else np.asarray(weights, dtype=float)
    if ww.size != len(ws):
        raise ValueError(f"one weight per wavelength ({len(ws)}), got {ww.size}")
    ww = ww / ww.sum()
    t, q = np.polynomial.legendre.leggauss(nodes)
    rho, q = np.sqrt((t + 1.0) / 2.0), q / 2.0
    out = []
    for w, wt in zip(ws, ww):
        _, y = _image_xy(optic, np.zeros(nodes), np.zeros(nodes), np.zeros(nodes), rho, w)
        out.append(np.sqrt(q * wt) * y)
    return np.concatenate(out)


def rms_wavefront_errors(optic: Any, *, field: Tuple[float, float] = (0.0, 0.0),
                         wavelengths: Optional[Sequence[float]] = None, samples: int = 24) -> np.ndarray:
    """Optiland's wavefront (OPD in waves, its ``"uniform"`` square grid of ``samples`` across the pupil, so each
    ray stands for the same area) at each wavelength with its own piston removed, weighted so that the root sum
    square of the defects is the polychromatic RMS wavefront error. (A hexapolar grid weights the edge: it reads a
    defocus about 5 % high.)"""
    from optiland.wavefront import Wavefront  # noqa: PLC0415
    ws, _ = _wavelengths(optic)
    ws = ws if wavelengths is None else [float(w) for w in wavelengths]
    parts = []
    for w in ws:
        d = Wavefront(optic, fields=[tuple(field)], wavelengths=[w], num_rays=samples,
                      distribution="uniform").get_data(tuple(field), w)
        a = np.asarray(d.opd, dtype=float).ravel()
        parts.append(a - a.mean())
    total = sum(p.size for p in parts)
    return np.concatenate(parts) / math.sqrt(total)


def optimise_stage(lens: LensVariables, defects: Callable[[Any], Sequence[float]], *,
                   constraints: Optional[Callable[[Any], Sequence[float]]] = None,
                   steps: Optional[Sequence[float]] = None, bounds: Optional[Sequence[Tuple[Any, Any]]] = None,
                   **options: Any) -> LeastSquaresResult:
    """One stage: minimise ``defects(optic)`` (and meet ``constraints(optic)`` exactly) over the lens's variables by
    the core's damped least squares, leaving the lens at the answer.

    ``steps`` default: 1e-6 /mm for a curvature, 1e-4 mm for a thickness or the defocus. ``options`` go to
    `damped_least_squares` (``maxiter``, ``dampings``, ``tol``, ``rtol``).
    """
    if steps is None:
        steps = [1e-6 if v.kind == "curvature" else 1e-4 for v in lens.variables]

    def f(x):
        lens.set(x)
        return defects(lens.optic)

    def c(x):
        lens.set(x)
        return constraints(lens.optic)

    return damped_least_squares(f, lens.get(), constraints=c if constraints is not None else None, steps=steps,
                                bounds=bounds, **options)


def _nearness(optic: Any, k: int, plate: Any, by_rings: bool) -> float:
    if by_rings:
        return float(plate.rings)
    return 1.0 - _num(optic.surfaces[k].geometry.radius) / plate.radius      # the curvature's relative change


@dataclass(frozen=True)
class PlateStep:
    """One step of test-plate fitting.

    Attributes:
        surface: the surface put on a plate.
        radius: its radius before, mm.
        plate: the plate's radius (signed as the surface), mm.
        rings: the Newton rings between them over the surface's semi-diameter (None without semi-diameters).
        merit: the root sum square of the defects after the reoptimisation that followed.
        efl: the paraxial focal length after it.
    """

    surface: int
    radius: float
    plate: float
    rings: Optional[float]
    merit: float
    efl: float


@dataclass(frozen=True)
class PlateFit:
    """A test-plate fit: the merit and focal length before it, and its steps in order."""

    merit: float
    efl: float
    steps: Tuple[PlateStep, ...]


def fit_test_plates(optic: Any, defects: Callable[[Any], Sequence[float]], plates: Sequence[float], *,
                    surfaces: Optional[Sequence[int]] = None, thicknesses: Sequence[int] = (),
                    angle_solve: Optional[Tuple[int, float]] = None, defocus: bool = False,
                    semi_diameters: Optional[dict] = None, **options: Any) -> PlateFit:
    """Put a lens's curved surfaces on test plates one at a time, reoptimising the rest after each.

    At each step the free surface whose nearest plate is nearest (in Newton rings when ``semi_diameters`` gives
    each surface's, else in relative radius: `tolerancing.nearest_test_plate`) is set to that plate. Then the
    remaining free curvatures, the ``thicknesses`` (the gaps after those surfaces) and the defocus, if asked, are
    reoptimised by `optimise_stage` with the ``angle_solve`` holding the focal length. The angle-solve surface is
    fitted last. The focal length is then let go and only the thicknesses and defocus are reoptimised. The lens is
    changed in place.

    Args:
        surfaces: the surfaces to fit (default: every curved lens surface).
        options: for `optimise_stage` (``maxiter``, ``dampings``…).

    Raises:
        ValueError: no plates, a surface to fit that is plane, or the angle-solve surface not among those fitted.
    """
    from ray_tracing_shapely.optical_elements.imaging.tolerancing import nearest_test_plate  # noqa: PLC0415
    if not plates:
        raise ValueError("no test plates")
    n = optic.surfaces.num_surfaces
    radius = {k: _num(optic.surfaces[k].geometry.radius) for k in range(1, n - 1)}
    todo = [k for k in radius if math.isfinite(radius[k])] if surfaces is None else [int(k) for k in surfaces]
    for k in todo:
        if not math.isfinite(radius.get(k, math.inf)):
            raise ValueError(f"surface {k} is plane or not a lens surface: it needs no plate")
    held = None if angle_solve is None else int(angle_solve[0])
    if held is not None and held not in todo:
        raise ValueError(f"the angle-solve surface {held} must be among the surfaces fitted")
    free = [k for k in todo if k != held]
    sd = semi_diameters or {}

    def plate_for(k: int):
        return nearest_test_plate(_num(optic.surfaces[k].geometry.radius), plates, sd.get(k))

    def reoptimise(solve: Optional[Tuple[int, float]]) -> None:
        variables = ([Variable("curvature", k) for k in free] + [Variable("thickness", k) for k in thicknesses]
                     + ([Variable("defocus")] if defocus else []))
        lens = LensVariables(optic, variables, angle_solve=solve)
        lens.set(lens.get())
        if variables:
            optimise_stage(lens, defects, **options)

    def merit() -> float:
        return float(np.sqrt(np.sum(np.square(np.asarray(defects(optic), dtype=float)))))

    reoptimise(angle_solve)
    start = PlateFit(merit(), float(optic.paraxial.f2()), ())
    steps: List[PlateStep] = []
    while free or held is not None:
        if free:
            ranked = sorted(free, key=lambda k: abs(_nearness(optic, k, plate_for(k), k in sd)))
            k, solve = ranked[0], angle_solve
            free.remove(k)
        else:
            k, solve, held = held, None, None
        before = _num(optic.surfaces[k].geometry.radius)
        p = plate_for(k)
        optic.updater.set_radius(math.inf if math.isinf(p.radius) else p.radius, k)
        reoptimise(solve)
        steps.append(PlateStep(k, before, p.radius, p.rings, merit(), float(optic.paraxial.f2())))
    return PlateFit(start.merit, start.efl, tuple(steps))
