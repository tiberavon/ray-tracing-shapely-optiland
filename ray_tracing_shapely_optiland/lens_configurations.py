"""
Python-specific module: lens_configurations -- one lens optimised in several configurations at once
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
PYTHON-SPECIFIC MODULE: optimisation over configurations (Sasián, §10.11, chapter 18)
===============================================================================
Optiland keeps a lens in several configurations (`MultiConfiguration`) but does
not optimise over them. Here one lens, its variables shared, is derived into
each configuration by a function, and every configuration's residuals are
minimised together (scipy's least squares):

- `ConfigurationProblem(optic, variables, configurations)`: ``variables`` are
  ``(surface, "radius" | "thickness")`` of the shared lens; each
  configuration is a function from the lens to one ``Optic`` (a zoom
  position, a lens with one element moved) with its residual functions.
  `solve` returns the lens and the merit before and after.
- `element_moved(kind, element, value)`: a configuration function, one
  element decentred (mm, along y) or tilted (degrees, about x) by Optiland's
  own rigid-element move, the one its tolerancing uses.
- `wavefront_residuals(fields)`: the RMS wavefront at each field point (Hx,
  Hy) and wavelength, in waves, as the tolerancing criterion reads it.
- `desensitising(optic, ...)`: Table 10.8's seven configurations (the
  nominal, each element decentred, each tilted) with the nominal's focal
  length held, ready to solve; `nominal_only` the same lens's problem with the
  nominal configuration alone, for the standard solution to compare with.
===============================================================================
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Variable = Tuple[int, str]
Residuals = Callable[[Any], Sequence[float]]

#: Plane-symmetric field sampling for a lens perturbed in y (§10.11): the centre, and ±0.7 and ±1 in y.
PLANE_FIELDS: Tuple[Tuple[float, float], ...] = ((0.0, 0.0), (0.0, 0.7), (0.0, -0.7), (0.0, 1.0), (0.0, -1.0))
KINDS = ("decenter", "tilt")


def _f(x: Any) -> float:
    import optiland.backend as be  # noqa: PLC0415
    return float(np.asarray(be.to_numpy(x), dtype=float).ravel()[0])


def get_variable(optic: Any, v: Variable) -> float:
    s, kind = v
    surface = optic.surfaces.surfaces[s]
    if kind == "radius":
        return _f(surface.geometry.radius)
    if kind == "thickness":
        return _f(surface.thickness)
    raise ValueError(f"a variable is a surface's radius or thickness, got {kind!r}")


def set_variable(optic: Any, v: Variable, value: float) -> None:
    s, kind = v
    if kind == "radius":
        optic.updater.set_radius(float(value), s)
    elif kind == "thickness":
        optic.updater.set_thickness(float(value), s)
    else:
        raise ValueError(f"a variable is a surface's radius or thickness, got {kind!r}")


def wavefront_residuals(fields: Sequence[Tuple[float, float]] = PLANE_FIELDS, *, num_rays: int = 6,
                        wavelengths_um: Optional[Sequence[float]] = None) -> Residuals:
    """The RMS wavefront (waves, piston removed) at each field point and wavelength (the lens's own by
    default): Optiland's ``rms_wavefront`` operand, as `lens_tolerance.build_tolerancing` reads it. A lens it
    cannot be read for (its exit pupil at infinity, on a step of the optimiser) reads NaN, which the problem
    counts as a large residual."""
    from optiland.optimization.operand.image_quality import ImageQualityOperand  # noqa: PLC0415

    def residuals(optic: Any) -> List[float]:
        waves = ([float(w.value) for w in optic.wavelengths.wavelengths] if wavelengths_um is None
                 else [float(w) for w in wavelengths_um])
        out = []
        for hx, hy in fields:
            for w in waves:
                try:
                    out.append(_f(ImageQualityOperand.rms_wavefront(optic, float(hx), float(hy), int(num_rays), w)))
                except ValueError:                     # a lens the wavefront cannot be read for (a step too far)
                    out.append(math.nan)
        return out
    return residuals


def focal_length_residual(target: float, weight: float = 1.0) -> Residuals:
    """The focal length's miss, relative (weighted)."""
    def residuals(optic: Any) -> List[float]:
        return [weight * (_f(optic.paraxial.f2()) - target) / target]
    return residuals


def element_moved(kind: str, element: Sequence[int], value: float, axis: str = "y") -> Callable[[Any], Any]:
    """A configuration: a copy of the lens with the element of surfaces ``element`` (first, last) decentred by
    ``value`` mm or tilted by ``value`` degrees, by Optiland's rigid-element move (its tolerancing's). A tilt is
    about the axis across ``axis`` (a y-tilt turns the element in the y-z plane: about x)."""
    from optiland.tolerancing.types import ElementDecenterTolerance, ElementTiltTolerance  # noqa: PLC0415
    if kind not in KINDS:
        raise ValueError(f"an element is moved by one of {KINDS}, got {kind!r}")
    first, last = int(element[0]), int(element[-1])

    def make(optic: Any) -> Any:
        out = copy.deepcopy(optic)
        if kind == "decenter":
            ElementDecenterTolerance(out, first, last, axis).apply(float(value))
        else:
            ElementTiltTolerance(out, first, last, "x" if axis == "y" else "y").apply(float(value))
        return out
    make.label = f"element S{first}-{last} {kind} {value:g}"  # type: ignore[attr-defined]
    return make


def nominal(optic: Any) -> Any:
    """The nominal configuration: the lens itself."""
    return optic


nominal.label = "nominal"  # type: ignore[attr-defined]


@dataclass
class Configuration:
    """One configuration: how it is made from the shared lens, and what it is to minimise."""

    make: Callable[[Any], Any]
    residuals: List[Residuals]
    label: str = ""

    def evaluate(self, optic: Any) -> np.ndarray:
        o = self.make(optic)
        return np.concatenate([np.asarray(list(r(o)), dtype=float) for r in self.residuals])


@dataclass
class ConfigurationProblem:
    """A lens's shared variables and its configurations' residuals, minimised together.

    Attributes:
        optic: the shared lens (changed by `solve`).
        variables: ``(surface, "radius" | "thickness")``.
        configurations: each with its ``make`` and ``residuals``.
        image_solve: set the image at paraxial focus after each change (the back focus a free compensator)
            instead of a variable.
    """

    optic: Any
    variables: List[Variable]
    configurations: List[Configuration]
    image_solve: bool = False
    evaluations: int = field(default=0, init=False)

    def _set(self, x: Sequence[float]) -> None:
        for v, value in zip(self.variables, x):
            set_variable(self.optic, v, value)
        if self.image_solve:
            self.optic.updater.image_solve()

    def x(self) -> np.ndarray:
        return np.array([get_variable(self.optic, v) for v in self.variables])

    def residuals(self, x: Optional[Sequence[float]] = None) -> np.ndarray:
        if x is not None:
            self._set(x)
        self.evaluations += 1
        r = np.concatenate([c.evaluate(self.optic) for c in self.configurations])
        return np.where(np.isfinite(r), r, 1e3)

    def merit(self) -> float:
        """The sum of squared residuals."""
        r = self.residuals()
        return float(r @ r)

    def by_configuration(self) -> Dict[str, float]:
        """Each configuration's sum of squared residuals."""
        out = {}
        for c in self.configurations:
            r = c.evaluate(self.optic)
            out[c.label] = float(r @ r)
        return out

    def solve(self, *, max_nfev: int = 200, rel_step: float = 1e-4) -> Dict[str, Any]:
        """Least squares over the variables (scipy, finite differences). Returns the merit before and after, the
        variables' values before and after, and the evaluations used; the lens is left at the solution."""
        from scipy.optimize import least_squares  # noqa: PLC0415
        x0 = self.x()
        before = self.merit()
        res = least_squares(self.residuals, x0, method="trf", x_scale="jac", diff_step=rel_step, max_nfev=max_nfev)
        self._set(res.x)
        return {"merit_before": before, "merit_after": self.merit(), "x_before": x0.tolist(),
                "x_after": [float(v) for v in res.x], "evaluations": self.evaluations, "status": int(res.status)}


def elements(optic: Any) -> List[Tuple[int, int]]:
    """The lens's elements as (first, last) surfaces: each run of glass between air spaces."""
    from .lens_section import glass_groups  # noqa: PLC0415
    return [(g[0], g[-1]) for g in glass_groups(optic)]


def desensitising(optic: Any, variables: Sequence[Variable], *, decenter_mm: float = 0.025, tilt_deg: float = 0.05,
                  fields: Sequence[Tuple[float, float]] = PLANE_FIELDS, focal_length: Optional[float] = None,
                  focal_weight: float = 1000.0, num_rays: int = 6) -> ConfigurationProblem:
    """Table 10.8's problem: the nominal lens (its focal length held, and its wavefront), and each element
    decentred by ``decenter_mm`` and tilted by ``tilt_deg`` in turn (their wavefronts only), every configuration
    sampled at the plane-symmetric ``fields``. The image distance is a variable too (the back focus, shared by
    the configurations), added when ``variables`` lack it.

    The lens is copied; the problem's ``optic`` is the copy.
    """
    lens = copy.deepcopy(optic)
    f = _f(lens.paraxial.f2()) if focal_length is None else float(focal_length)
    wf = wavefront_residuals(fields, num_rays=num_rays)
    configs = [Configuration(nominal, [focal_length_residual(f, focal_weight), wf], "nominal")]
    for kind, value in (("decenter", decenter_mm), ("tilt", tilt_deg)):
        for e in elements(lens):
            m = element_moved(kind, e, value)
            configs.append(Configuration(m, [wf], m.label))
    back = (lens.surfaces.num_surfaces - 2, "thickness")
    return ConfigurationProblem(lens, list(variables) + ([back] if back not in variables else []), configs)


def nominal_only(problem: ConfigurationProblem) -> ConfigurationProblem:
    """The same lens, variables and nominal configuration, the perturbed ones left out: the standard solution."""
    return ConfigurationProblem(copy.deepcopy(problem.optic), list(problem.variables), problem.configurations[:1],
                                image_solve=problem.image_solve)


__all__ = ["Configuration", "ConfigurationProblem", "KINDS", "PLANE_FIELDS", "desensitising", "element_moved",
           "elements", "focal_length_residual", "get_variable", "nominal", "nominal_only", "set_variable",
           "wavefront_residuals"]
