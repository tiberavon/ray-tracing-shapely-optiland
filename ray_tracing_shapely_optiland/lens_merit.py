"""
Python-specific module: lens_merit -- a lens design program's merit function item by item, from real rays: named rays, Conrady colour, focal lines, distortion and the size limits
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
A merit function as a list of aberrations (Kidger, Intermediate, ch. 1)
===============================================================================
Kidger's program prints its merit function as a list: each aberration, its
target, its weight, its contribution (weight times aberration less target,
squared) and the running sum. This module builds that list from an Optiland
lens, so that a printed merit function can be recomputed item by item and
then minimised by the core's damped least squares.

- `MeritItem`, `merit_table`, `merit_value`: the list, its running sum, its
  total (a sum of squares, not its root).
- `FieldRays`: one field's rays, given by their relative pupil coordinates,
  with a weight for each ray's transverse error and its colour, and weights
  for the focal lines and the distortion.
- `pupil_for_cosines`: the relative pupil point of the ray that leaves the
  lens with given direction cosines (L, M): how a printed ray table, which
  gives the rays' image-space directions, is turned into rays to trace.
- `focal_lines`: the sagittal and tangential foci of the chief ray from close
  rays, measured along the axis from the image plane (Kidger's S and T).
- `ray_heights`, `edge_thicknesses`: the largest height of a set of rays on
  each surface, and each space's thickness at that height.
- `kidger_items`: the list in Kidger's order, the rays numbered as his are
  (each field's chief ray, on axis too, takes a number). For each field: S, T and the
  distortion (off axis), then for each ray DX (skew rays), DY (from the chief
  ray) and COLOR, Conrady's sum with `lens_measures.conrady_fan`'s sign.
- `limit_items`: the limits as one-sided aberrations, which count only when
  broken: an edge thinner than its limit, a clear radius above its limit.

A field is the lens's own kind: an angle in degrees, or an object height.
Distortion is (Y_chief / (f tan theta)) - 1, so `kidger_items` wants angles.
===============================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.ray_measures import conrady_delta_w

from .lens_measures import conrady_fan


@dataclass(frozen=True)
class MeritItem:
    """One aberration of the merit function: its value, target and weight."""

    name: str
    value: float
    target: float = 0.0
    weight: float = 1.0

    @property
    def contribution(self) -> float:
        return (self.weight * (self.value - self.target)) ** 2


def merit_table(items: Sequence[MeritItem]) -> List[Tuple[MeritItem, float, float]]:
    """Each item with its contribution and the running sum, as Kidger's program prints them."""
    out, total = [], 0.0
    for it in items:
        total += it.contribution
        out.append((it, it.contribution, total))
    return out


def merit_value(items: Sequence[MeritItem]) -> float:
    """The merit function: the sum of the contributions."""
    return float(sum(it.contribution for it in items))


@dataclass(frozen=True)
class FieldRays:
    """One field's rays: relative pupil points (px, py), a weight for each ray's DY (and DX) and for its colour, and
    the weights of the focal lines and of the distortion (off axis). ``angle_deg``: the field, in degrees (or the
    object height, for a lens whose fields are heights; `kidger_items` wants angles)."""

    angle_deg: float
    points: Tuple[Tuple[float, float], ...]
    ray_weights: Tuple[float, ...]
    colour_weights: Tuple[float, ...]
    focus_weight: float = 0.0
    distortion_weight: float = 0.0


def _np(x: Any) -> np.ndarray:
    return np.asarray(getattr(x, "numpy", lambda: x)() if hasattr(x, "numpy") else x, dtype=float)


def _w(optic: Any, wavelength_um: Optional[float]) -> float:
    return float(optic.primary_wavelength if wavelength_um is None else wavelength_um)


def _hy(optic: Any, field: float) -> float:
    kind = type(optic.fields.require_definition()).__name__
    if kind not in ("AngleField", "ObjectHeightField"):
        raise ValueError(f"fields are read as angles or object heights here, got {kind!r}")
    hmax = float(optic.fields.max_field)
    if field == 0.0:
        return 0.0
    if hmax <= 0 or abs(field) > hmax * (1 + 1e-12):
        raise ValueError(f"field {field} is beyond the lens's largest field {hmax}")
    return field / hmax


def _trace(optic: Any, hy: float, px, py, w: float) -> Dict[str, np.ndarray]:
    px = np.atleast_1d(np.asarray(px, dtype=float))
    py = np.atleast_1d(np.asarray(py, dtype=float))
    optic.trace_generic(np.zeros_like(px), np.full_like(px, hy), px, py, w)
    sg = optic.surfaces
    k = len(optic.surfaces)
    return {a: _np(getattr(sg, a)).reshape(k, -1) for a in "xyzLMN"}


def pupil_for_cosines(optic: Any, field: float, L: float, M: float, *, start: Tuple[float, float] = (0.0, 0.0),
                      wavelength_um: Optional[float] = None, tol: float = 1e-12, maxiter: int = 30,
                      rim: float = 1e-3) -> Tuple[float, float]:
    """The relative pupil point (px, py) of the ray at ``field`` (the lens's kind: degrees or an object height) that leaves the last surface with direction
    cosines (L, M). With L = 0 only py is solved (px = 0). Newton's method from ``start``. A point beyond the pupil's
    edge by less than ``rim`` (a rounded printed cosine of a marginal ray) is put on the edge.

    Raises:
        ValueError: no convergence, or a point outside the pupil.
    """
    w, hy = _w(optic, wavelength_um), _hy(optic, field)
    p = np.array(start, dtype=float)
    was_clipped = False
    for _ in range(maxiter):
        hx, hy_ = (-1e-6 if q > 0 else 1e-6 for q in p)          # difference steps that stay inside the pupil
        if L == 0.0:
            s = _trace(optic, hy, [0.0, 0.0], [p[1], p[1] + hy_], w)
            f = s["M"][-1, 0] - M
            p[1] -= f / ((s["M"][-1, 1] - s["M"][-1, 0]) / hy_)
            p[0] = 0.0
            done = abs(f) < tol
        else:
            s = _trace(optic, hy, [p[0], p[0] + hx, p[0]], [p[1], p[1], p[1] + hy_], w)
            f = np.array([s["L"][-1, 0] - L, s["M"][-1, 0] - M])
            J = np.array([[(s["L"][-1, 1] - s["L"][-1, 0]) / hx, (s["L"][-1, 2] - s["L"][-1, 0]) / hy_],
                          [(s["M"][-1, 1] - s["M"][-1, 0]) / hx, (s["M"][-1, 2] - s["M"][-1, 0]) / hy_]])
            p -= np.linalg.solve(J, f)
            done = float(np.max(np.abs(f))) < tol
        if not np.all(np.abs(p) <= 1.0 + rim):
            raise ValueError(f"the ray leaving with ({L}, {M}) starts outside the pupil: {p}")
        clipped = bool(np.any(np.abs(p) > 1.0))
        p = np.clip(p, -1.0, 1.0)
        if done or (clipped and was_clipped):           # converging beyond the edge: the edge ray
            return float(p[0]), float(p[1])
        was_clipped = clipped
    raise ValueError(f"no ray found leaving with ({L}, {M})")


def focal_lines(optic: Any, field: float, *, eps: float = 1e-4, wavelength_um: Optional[float] = None
                ) -> Tuple[float, float]:
    """The chief ray's sagittal and tangential foci (S, T) at ``field`` (degrees or an object height, the lens's
    kind), each measured along the axis from the image plane.

    S: where a ray displaced by ``eps`` across the pupil (px) crosses the meridional plane; T: where two rays
    displaced by ±``eps`` along it (py) cross each other. Both from the rays after the last surface.
    """
    w, hy = _w(optic, wavelength_um), _hy(optic, field)
    if hy == 0.0:
        raise ValueError("the focal lines are found off axis")
    s = _trace(optic, hy, [0.0, eps, 0.0, 0.0], [0.0, 0.0, eps, -eps], w)
    x, y, z, L, M, N = (s[a][-1] for a in "xyzLMN")
    zs = z[1] - x[1] * N[1] / L[1]
    zt = z[2] + (y[3] - y[2]) / (M[2] / N[2] - M[3] / N[3])
    return float(zs - z[0]), float(zt - z[0])


def ray_heights(optic: Any, fields: Sequence[FieldRays], *, chief: bool = True,
                wavelength_um: Optional[float] = None) -> np.ndarray:
    """The largest distance from the axis of the given rays (and each field's chief ray) on every surface."""
    w = _w(optic, wavelength_um)
    out = np.zeros(len(optic.surfaces))
    for f in fields:
        pts = list(f.points) + ([(0.0, 0.0)] if chief else [])
        s = _trace(optic, _hy(optic, f.angle_deg), [p[0] for p in pts], [p[1] for p in pts], w)
        out = np.maximum(out, np.hypot(s["x"], s["y"]).max(axis=1))
    return out


def _sag(surf: Any, h: float) -> float:
    return float(np.ravel(_np(surf.geometry.sag(0.0, h)))[0])


def edge_thicknesses(optic: Any, heights: Sequence[float]) -> Dict[int, float]:
    """Each space's thickness at the larger of its two surfaces' heights: {k: thickness after surface k}, for the
    spaces from the first surface to the image (the last at the last surface's height)."""
    pos = np.ravel(_np(optic.surfaces.positions))
    out = {}
    last = len(optic.surfaces) - 2
    for k in range(1, last + 1):
        h = max(float(heights[k]), float(heights[k + 1])) if k < last else float(heights[k])
        t = float(pos[k + 1] - pos[k])
        out[k] = t + _sag(optic.surfaces[k + 1], h) - _sag(optic.surfaces[k], h)
    return out


def limit_items(optic: Any, heights: Sequence[float], *, edges: Optional[Dict[int, float]] = None,
                radii: Optional[Dict[int, float]] = None, weight: float = 1.0) -> List[MeritItem]:
    """The limits as one-sided aberrations: ``edges`` {space: least edge thickness}, ``radii`` {surface: largest
    clear radius}. Each item is the amount by which its limit is broken, 0 when it is kept."""
    out = []
    et = edge_thicknesses(optic, heights)
    for k, least in (edges or {}).items():
        out.append(MeritItem(f"EDGE, SPACE {k}", max(0.0, least - et[k]), 0.0, weight))
    for k, most in (radii or {}).items():
        out.append(MeritItem(f"HT, SURF {k}", max(0.0, float(heights[k]) - most), 0.0, weight))
    return out


def kidger_items(optic: Any, fields: Sequence[FieldRays], *, efl: float, short_um: float = 0.4861,
                 long_um: float = 0.6563, dispersions: Optional[Sequence[float]] = None,
                 wavelength_um: Optional[float] = None) -> List[MeritItem]:
    """The merit function's ray aberrations in Kidger's order (see the module notes).

    ``dispersions``: the index change between the colour wavelengths in each space after surfaces 1 to the last
    before the image (a listing's DISPN column), used in Conrady's sum in place of the materials' indices at
    ``short_um`` and ``long_um``.

    Raises:
        ValueError: weights that do not match the rays, an axial field with focus or distortion weights, dispersions
            of the wrong length.
    """
    k = len(optic.surfaces)
    if dispersions is not None and len(dispersions) != k - 2:
        raise ValueError(f"one dispersion per space after surfaces 1 to {k - 2}, got {len(dispersions)}")
    w = _w(optic, wavelength_um)
    items: List[MeritItem] = []
    n = 0
    for f in fields:
        if len(f.ray_weights) != len(f.points) or len(f.colour_weights) != len(f.points):
            raise ValueError("one ray weight and one colour weight per ray")
        hy = _hy(optic, f.angle_deg)
        px = [p[0] for p in f.points]
        py = [p[1] for p in f.points]
        s = _trace(optic, hy, [0.0] + px, [0.0] + py, w)
        x, y = s["x"][-1], s["y"][-1]
        if dispersions is None:
            colour = conrady_fan(optic, hy, px, py, short_um=short_um, long_um=long_um, wavelength_um=w)
        else:
            P = np.stack([s["x"], s["y"], s["z"]], axis=-1)
            lengths = np.linalg.norm(P[2:] - P[1:-1], axis=-1).T          # one row per ray, a column per space
            colour = conrady_delta_w(dispersions, lengths[0], lengths[1:])
        n += 1                                    # the field's chief ray is numbered, on axis too
        if hy != 0.0:
            if type(optic.fields.require_definition()).__name__ != "AngleField":
                raise ValueError("the distortion is read for fields in angle")
            S, T = focal_lines(optic, f.angle_deg, wavelength_um=w)
            dist = y[0] / (efl * math.tan(math.radians(f.angle_deg))) - 1.0
            items += [MeritItem(f"SAGITTAL {n}", S, 0.0, f.focus_weight),
                      MeritItem(f"TANGENTIAL {n}", T, 0.0, f.focus_weight),
                      MeritItem("DISTORTION", dist, 0.0, f.distortion_weight)]
        elif f.focus_weight or f.distortion_weight:
            raise ValueError("an axial field has no focal lines or distortion")
        for i, (pp, wr, wc) in enumerate(zip(f.points, f.ray_weights, f.colour_weights)):
            n += 1
            if pp[0] != 0.0:
                items.append(MeritItem(f"DX, RAY {n}", float(x[1 + i] - x[0]), 0.0, wr))
            items.append(MeritItem(f"DY, RAY {n}", float(y[1 + i] - y[0]), 0.0, wr))
            items.append(MeritItem("COLOR", float(colour[i]), 0.0, wc))
    return items


__all__ = ["FieldRays", "MeritItem", "edge_thicknesses", "focal_lines", "kidger_items", "limit_items", "merit_table",
           "merit_value", "pupil_for_cosines", "ray_heights"]
