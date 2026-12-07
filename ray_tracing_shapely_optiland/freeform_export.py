"""
Python-specific module: freeform_export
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
FREEFORM EXPORT -- a designed face as a Forbes surface, through Optiland
===============================================================================
Beside ``export_surface``'s even asphere (C-MFG-05), the two Forbes forms
Optiland's sequential engine holds:

- ``export_forbes_q2d``: a free-form face (a ``BSplineSurface`` height field)
  as a Forbes Q2D surface, a base sphere plus the departure
  u^2 (1 - u^2) sum a_n^0 Q_n^0(u^2) + sum_m u^m sum_n (a_n^m cos m theta +
  b_n^m sin m theta) Q_n^m(u^2), over sigma(rho), u = rho / rho_max.
- ``export_forbes_q``: a 2D face of revolution (a designed glass's labelled
  face, as ``export_surface`` takes it) as a Forbes Q (normal-slope) surface,
  the radial terms only, its vertex and axis those of the even-asphere scan
  fit of the same points, its base sphere through the vertex and the rim
  (the departure vanishes at u = 1).

The sag is linear in the coefficients for a fixed base sphere and
normalisation radius, so each fit is a linear least squares on sag and slope
together (slope rows weighted by rho_max), its columns Optiland's own sag with
one coefficient set to 1 (the basis is never re-implemented here); the slopes
by central differences. rho_max is a little beyond the farthest point: past
u = 1 Optiland's sag is not smooth (a difference step there gave a slope of
800). The base sphere is the vertex sphere fitted to the
sag. Orders are tried from a ladder, the fewest that pass chosen.

The fit is then **read back**: the geometry Optiland builds from the exported
coefficients is evaluated on the check points (more than the fit's, between
them), and its sag (along z, µm) and normal (µrad) residuals against the
design are what is reported and held to the tolerance (by default
``export_surface``'s 1 µm and 200 µrad), refused above it unless ``accept``
(C-MFG-19). A face with a fold or a jump (``freeform.creases``) is not a
polynomial: its refusal names them; a NURBS holds it exactly
(``freeform.nurbs_net``).

Coefficients are fitted in design units and handed out in either: every
length (radius, normalisation radius, coefficients) scales with the face.
===============================================================================
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries.forbes.geometry import (ForbesQ2dGeometry, ForbesQNormalSlopeGeometry,
                                                 ForbesSurfaceConfig)
from ray_tracing_shapely.optical_elements.freeform import BSplineSurface, creases
from ray_tracing_shapely.optical_elements.lenses.profile_scan import (EXPORT_SAG_UM, EXPORT_SLOPE_URAD,
                                                                      ExportError, face_samples,
                                                                      fit_scan_asphere)
from ray_tracing_shapely.optical_elements.manufacturing.scale import require_scale

__all__ = ["ForbesExport", "Q2D_LADDER", "export_forbes_q", "export_forbes_q2d"]

Q2D_LADDER: Tuple[Tuple[int, int], ...] = ((2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14))
"""(M, N) tried in turn: azimuthal orders m = 0..M, radial n = 0..N-1."""

_H = 1e-5          # the central difference's step, as a fraction of rho_max
_RHO_MARGIN = 1e-4  # rho_max beyond the farthest point: Optiland's Forbes sag is not smooth past u = 1, and a
                    # difference step at the farthest point must not reach it


def _q2d_keys(orders: Tuple[int, int]):
    M, N = orders
    return [("a", 0, n) for n in range(N)] + [(ab, m, n) for m in range(1, M + 1) for n in range(N)
                                              for ab in ("a", "b")]


def _q2d(radius: float, rho: float, terms: Dict[Any, float]):
    return ForbesQ2dGeometry(CoordinateSystem(), ForbesSurfaceConfig(radius=radius, conic=0.0, norm_radius=rho,
                                                                     terms=dict(terms)))


def _q(radius: float, rho: float, terms: Dict[int, float]):
    return ForbesQNormalSlopeGeometry(CoordinateSystem(), ForbesSurfaceConfig(radius=radius, conic=0.0,
                                                                              norm_radius=rho,
                                                                              terms=dict(terms)))


@dataclass(frozen=True)
class ForbesExport:
    """A designed face as a Forbes surface, and how well (read back through Optiland's geometry).

    Attributes:
        kind: "q2d" (a free-form face) or "q" (a face of revolution).
        face: Its label. mm_per_unit: The scale it was exported at.
        radius, norm_radius: The base sphere's vertex radius (inf: flat) and the normalisation radius, in
            design units.
        coefficients: In design units: Q2D keys ``(a|b, m, n)``, Q keys n.
        vertex: Where the surface's vertex is, design units: (x, y, z) for "q2d" (the face's point there);
            for "q" the scan fit's (x, y) in the 2D section.
        axis: For "q", the scan fit's axis (into the lens, sag increasing); for "q2d", (0, 0, 1).
        orders: (M, N) for "q2d", (N,) for "q". terms: How many coefficients.
        sag_rms_um, sag_max_um, slope_rms_urad, slope_max_urad: The read-back's residuals on the check points.
        tolerance, within: What it was held to, and whether both hold.
        creases: The face's folds and jumps ("q2d").
        fit_points, check_points: How many points it was fitted on and checked on.
        candidates: Each rung tried: (orders, terms, sag_max_um, slope_max_urad).
    """

    kind: str
    face: str
    mm_per_unit: float
    radius: float
    norm_radius: float
    coefficients: Dict[Any, float]
    vertex: Tuple[float, ...]
    axis: Tuple[float, ...]
    orders: Tuple[int, ...]
    terms: int
    sag_rms_um: float
    sag_max_um: float
    slope_rms_urad: float
    slope_max_urad: float
    tolerance: Dict[str, float]
    within: bool
    creases: Tuple[Dict[str, Any], ...]
    fit_points: int
    check_points: int
    candidates: Tuple[Tuple[Any, ...], ...] = field(default=())

    def _scaled(self, units: str) -> Tuple[float, float, Dict[Any, float]]:
        if units not in ("design", "mm"):
            raise ValueError(f"units are 'design' or 'mm', got {units!r}.")
        k = self.mm_per_unit if units == "mm" else 1.0
        return self.radius * k, self.norm_radius * k, {key: c * k for key, c in self.coefficients.items()}

    def geometry(self, cs: Optional[CoordinateSystem] = None, units: str = "design"):
        """The Optiland geometry (``ForbesQ2dGeometry`` or ``ForbesQNormalSlopeGeometry``) at ``cs``."""
        radius, rho, terms = self._scaled(units)
        cls = ForbesQ2dGeometry if self.kind == "q2d" else ForbesQNormalSlopeGeometry
        return cls(cs or CoordinateSystem(), ForbesSurfaceConfig(radius=radius, conic=0.0, norm_radius=rho,
                                                                 terms=dict(terms)))

    def surface_kwargs(self, units: str = "design", flip: bool = False) -> Dict[str, Any]:
        """The arguments of ``Optic.surfaces.add`` for this surface (``surface_type`` included); ``flip`` turns
        it over (its sag negated: the light against the export's axis)."""
        radius, rho, terms = self._scaled(units)
        s = -1.0 if flip else 1.0
        terms = {key: s * c for key, c in terms.items()}
        if self.kind == "q2d":
            return {"surface_type": "forbes_q2d", "radius": s * radius, "conic": 0.0, "norm_radius": rho,
                    "freeform_coeffs": terms}
        return {"surface_type": "forbes_qbfs", "radius": s * radius, "conic": 0.0, "norm_radius": rho,
                "radial_terms": terms}

    def to_dict(self, units: str = "mm") -> Dict[str, Any]:
        """The surface as plain data, in mm by default (the toolmaker's)."""
        radius, rho, terms = self._scaled(units)
        k = self.mm_per_unit if units == "mm" else 1.0
        keys = [list(key) if isinstance(key, tuple) else key for key in terms]
        return {"type": f"forbes_{self.kind}", "face": self.face, "units": units,
                "radius": None if not np.isfinite(radius) else radius, "conic": 0.0, "norm_radius": rho,
                "coefficients": [[key, c] for key, c in zip(keys, terms.values())],
                "vertex": [v * k for v in self.vertex], "axis": list(self.axis),
                "residual": {"sag_rms_um": self.sag_rms_um, "sag_max_um": self.sag_max_um,
                             "slope_rms_urad": self.slope_rms_urad, "slope_max_urad": self.slope_max_urad},
                "tolerance": dict(self.tolerance), "within": self.within}

    def describe(self) -> str:
        r = "flat" if not np.isfinite(self.radius) else f"R {self.radius * self.mm_per_unit:.6g} mm"
        verdict = "within" if self.within else "OUTSIDE"
        return (f"face {self.face}: Forbes {self.kind.upper()} {self.orders}, {self.terms} terms, {r}, "
                f"norm radius {self.norm_radius * self.mm_per_unit:.6g} mm\n"
                f"  on {self.check_points} points: sag {self.sag_rms_um:.3g} µm rms, {self.sag_max_um:.3g} µm max; "
                f"normal {self.slope_rms_urad:.3g} µrad rms, {self.slope_max_urad:.3g} µrad max: {verdict} "
                f"{self.tolerance['sag_um']:g} µm, {self.tolerance['slope_urad']:g} µrad"
                + (f"\n  creases: {', '.join(c['kind'] + ' at ' + c['axis'] + ' = ' + format(c['at'], 'g') for c in self.creases)}"
                   if self.creases else ""))


# --- the shared least squares -------------------------------------------------------------------

def _sag_and_slopes(geom, x: np.ndarray, y: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A geometry's sag at (x, y) and its slopes by central differences, in one call."""
    n = len(x)
    xs = np.concatenate([x, x + h, x - h, x, x])
    ys = np.concatenate([y, y, y, y + h, y - h])
    z = np.asarray(geom.sag(xs, ys), dtype=float)
    return z[:n], (z[n:2 * n] - z[2 * n:3 * n]) / (2 * h), (z[3 * n:4 * n] - z[4 * n:]) / (2 * h)


def _vertex_radius(r2: np.ndarray, z: np.ndarray, rho: float) -> float:
    """The vertex sphere z = c r² / (1 + √(1 − c² r²)) nearest the sag, by Gauss-Newton from the paraxial c;
    inf if flat, and held to |c| rho < 0.95."""
    c = float(2.0 * (r2 @ z) / max(r2 @ r2, 1e-300))
    for _ in range(20):
        c = float(np.clip(c, -0.95 / rho, 0.95 / rho))
        root = np.sqrt(1.0 - c * c * r2)
        f = c * r2 / (1.0 + root)
        df = r2 / (root * (1.0 + root))           # d/dc of c r² / (1 + √(1 − c² r²))
        step = float(df @ (z - f) / max(df @ df, 1e-300))
        c += step
        if abs(step) < 1e-14 * max(abs(c), 1.0 / rho):
            break
    c = float(np.clip(c, -0.95 / rho, 0.95 / rho))
    return float("inf") if abs(c) * rho < 1e-12 else 1.0 / c


def _rim_radius(s: np.ndarray, z: np.ndarray, slope: np.ndarray, rho: float) -> float:
    """The sphere through the vertex and the face's rim carried on along its slope to rho (both rims'
    mean): a Forbes Q departure vanishes at u = 1, so its base must meet the face there."""
    ends = [int(np.argmin(s)), int(np.argmax(s))]
    zr = float(np.mean([z[i] + slope[i] * (np.sign(s[i]) * rho - s[i]) for i in ends]))
    c = 2.0 * zr / (rho * rho + zr * zr)
    return float("inf") if abs(c) * rho < 1e-12 else 1.0 / c


def _residuals(sag, sx, sy, z, zx, zy, k: float) -> Tuple[np.ndarray, np.ndarray]:
    """The sag residual (µm, along z) and the angle between the normals (µrad)."""
    na = np.stack([-sx, -sy, np.ones_like(sx)], axis=-1)
    nb = np.stack([-zx, -zy, np.ones_like(zx)], axis=-1)
    na /= np.linalg.norm(na, axis=-1, keepdims=True)
    nb /= np.linalg.norm(nb, axis=-1, keepdims=True)
    angle = np.arctan2(np.linalg.norm(np.cross(na, nb), axis=-1), np.sum(na * nb, axis=-1))
    return np.abs(sag - z) * k * 1e3, np.abs(angle) * 1e6


def _choose(rungs, tol, accept: bool, face: str, kind: str, crease_list) -> Any:
    """The first rung within tolerance, else (``accept``) the best, else ``ExportError``."""
    for rung in rungs:
        if rung["sag_um"].max() <= tol["sag_um"] and rung["slope_urad"].max() <= tol["slope_urad"]:
            return rung, True
    best = min(rungs, key=lambda r: (r["sag_um"].max() / tol["sag_um"]) + (r["slope_urad"].max() / tol["slope_urad"]))
    if accept:
        return best, False
    why = ""
    if crease_list:
        why = (" The face is not a polynomial: it has " + ", ".join(f"a {c['kind']} at {c['axis']} = {c['at']:g}"
                                                                   for c in crease_list)
               + ", which a NURBS holds exactly (freeform.nurbs_net).")
    raise ExportError(f"face {face!r}: the Forbes {kind.upper()} departs from the design by "
                      f"{best['sag_um'].max():.3g} µm (tolerance {tol['sag_um']:g}) and its normal by "
                      f"{best['slope_urad'].max():.3g} µrad (tolerance {tol['slope_urad']:g}) at best "
                      f"({best['orders']}, {best['terms']} terms), between the fitted points: higher orders, or "
                      f"accept=True.{why}")


# --- a free-form face: Q2D ----------------------------------------------------------------------

def _grid(surface: BSplineSurface, counts: Tuple[int, int], region):
    (x0, x1), (y0, y1) = surface.domain
    gx, gy = np.meshgrid(np.linspace(x0, x1, int(counts[0])), np.linspace(y0, y1, int(counts[1])), indexing="ij")
    x, y = gx.ravel(), gy.ravel()
    keep = np.ones(x.shape, bool) if region is None else np.asarray(region(x, y), bool)
    return x[keep], y[keep]


def export_forbes_q2d(surface: BSplineSurface, scale: Any, *, face: str = "", region: Optional[Callable] = None,
                      orders: Optional[Tuple[int, int]] = None, ladder: Sequence[Tuple[int, int]] = Q2D_LADDER,
                      vertex: Tuple[float, float] = (0.0, 0.0), fit_points: Tuple[int, int] = (41, 41),
                      check_points: Tuple[int, int] = (101, 101), sag_tolerance_um: float = EXPORT_SAG_UM,
                      slope_tolerance_urad: float = EXPORT_SLOPE_URAD, accept: bool = False) -> ForbesExport:
    """A free-form face fitted with a Forbes Q2D surface, read back through Optiland and checked between its
    fitted points (module docstring).

    Args:
        surface: The face, a height field over its rectangle (design units).
        scale: mm per design unit (a ``PhysicalScale``).
        face: Its name, for the report.
        region: ``region(x, y) -> bool``: the part of the rectangle that is the face (a trimmed lens's
            outline); all of it by default.
        orders: (M, N) to fit at; None to take the first of ``ladder`` within tolerance.
        vertex: (x, y) of the surface's vertex, inside the rectangle; its height is the face's there.
        fit_points, check_points: The grids (over the rectangle, then cut to ``region``) fitted on and checked
            on: the check's at least as fine in each direction.
        sag_tolerance_um, slope_tolerance_urad: What the read-back must hold on the check points.
        accept: Return the best fit outside its tolerance (marked) instead of refusing it.

    Raises:
        ExportError: A check coarser than the fit, a vertex outside the face, too few points for the orders, or
            the fit outside its tolerance (unless ``accept``; the face's folds and jumps named).
    """
    scale = require_scale(scale, what="export_forbes_q2d")
    if check_points[0] < fit_points[0] or check_points[1] < fit_points[1]:
        raise ExportError("export_forbes_q2d: the check is on a grid at least as fine as the fit's")
    (x0, x1), (y0, y1) = surface.domain
    vx, vy = (float(c) for c in vertex)
    if not (x0 <= vx <= x1 and y0 <= vy <= y1):
        raise ExportError(f"the vertex ({vx}, {vy}) is outside the face's domain {surface.domain}")
    k = float(scale.mm(1.0))
    vz = float(surface.sag(vx, vy)[0])
    xf, yf = _grid(surface, fit_points, region)
    xc, yc = _grid(surface, check_points, region)
    rho = float(np.sqrt(np.max((xc - vx) ** 2 + (yc - vy) ** 2))) * (1.0 + _RHO_MARGIN)
    h = _H * rho
    zf = surface.sag(xf, yf) - vz
    zfx, zfy = surface.sag(xf, yf, 1, 0), surface.sag(xf, yf, 0, 1)
    zc = surface.sag(xc, yc) - vz
    zcx, zcy = surface.sag(xc, yc, 1, 0), surface.sag(xc, yc, 0, 1)
    ux, uy = xf - vx, yf - vy
    radius = _vertex_radius(ux * ux + uy * uy, zf, rho)
    rungs_orders = [tuple(orders)] if orders is not None else [tuple(o) for o in ladder]
    keys = _q2d_keys(max(rungs_orders, key=lambda o: len(_q2d_keys(o))))
    base = _sag_and_slopes(_q2d(radius, rho, {}), ux, uy, h)
    columns = {}
    for key in keys:
        s, sx, sy = _sag_and_slopes(_q2d(radius, rho, {key: 1.0}), ux, uy, h)
        columns[key] = (s - base[0], sx - base[1], sy - base[2])
    rungs = []
    for o in rungs_orders:
        ks = _q2d_keys(o)
        if 3 * len(xf) < 2 * len(ks):
            raise ExportError(f"{len(xf)} fit points cannot hold {len(ks)} Q2D terms ({o})")
        A = np.vstack([np.stack([columns[q][0] for q in ks], 1),
                       rho * np.stack([columns[q][1] for q in ks], 1),
                       rho * np.stack([columns[q][2] for q in ks], 1)])
        b = np.concatenate([zf - base[0], rho * (zfx - base[1]), rho * (zfy - base[2])])
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        terms = {q: float(c) for q, c in zip(ks, coef)}
        back = _sag_and_slopes(_q2d(radius, rho, terms), xc - vx, yc - vy, h)
        sag_um, slope_urad = _residuals(*back, zc, zcx, zcy, k)
        rungs.append({"orders": o, "terms": len(ks), "coefficients": terms, "sag_um": sag_um,
                      "slope_urad": slope_urad})
    tol = {"sag_um": float(sag_tolerance_um), "slope_urad": float(slope_tolerance_urad)}
    crease_list = tuple(creases(surface))
    rung, within = _choose(rungs, tol, accept, face, "q2d", crease_list)
    return ForbesExport("q2d", face, k, radius, rho, rung["coefficients"], (vx, vy, vz), (0.0, 0.0, 1.0),
                        rung["orders"], rung["terms"], float(np.sqrt(np.mean(rung["sag_um"] ** 2))),
                        float(rung["sag_um"].max()), float(np.sqrt(np.mean(rung["slope_urad"] ** 2))),
                        float(rung["slope_urad"].max()), tol, within, crease_list, int(len(xf)), int(len(xc)),
                        tuple((r["orders"], r["terms"], float(r["sag_um"].max()), float(r["slope_urad"].max()))
                              for r in rungs))


# --- a face of revolution: Q --------------------------------------------------------------------

def export_forbes_q(element: Any, face: str, scale: Any, *, terms: Optional[int] = None, max_terms: int = 12,
                    fit_points: int = 41, check_points: int = 401, sag_tolerance_um: float = EXPORT_SAG_UM,
                    slope_tolerance_urad: float = EXPORT_SLOPE_URAD, accept: bool = False) -> ForbesExport:
    """A designed glass's face of revolution fitted with a Forbes Q (normal-slope) surface, its vertex and axis
    the even-asphere scan fit's (``fit_scan_asphere``, as ``export_surface``), read back through Optiland and
    checked between its fitted points.

    Args:
        element: The designed glass. face: The face's label (``S1``, ``N``...).
        scale: mm per design unit (a ``PhysicalScale``).
        terms: Radial terms to fit; None for the fewest, up to ``max_terms``, within tolerance.
        fit_points, check_points: Points of the face's own curve fitted on, and checked on.
        sag_tolerance_um, slope_tolerance_urad, accept: As ``export_surface``.

    Raises:
        ExportError: The face cannot be sampled, a check on fewer points than the fit, or the fit outside its
            tolerance (unless ``accept``).
    """
    scale = require_scale(scale, what="export_forbes_q")
    if check_points < fit_points:
        raise ExportError("export_forbes_q: the check is on at least as many points as the fit")
    k = float(scale.mm(1.0))
    Pf, Tf = face_samples(element, face, fit_points)
    Pc, Tc = face_samples(element, face, check_points)
    scan = fit_scan_asphere(Pf * k)
    a = np.asarray(scan.axis, dtype=float)
    v = np.asarray(scan.vertex, dtype=float) / k
    left = np.array([-a[1], a[0]])

    def frame(P, T):
        s, z = (P - v) @ left, (P - v) @ a
        ts, tz = T @ left, T @ a
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(np.abs(ts) > 0, tz / ts, np.inf)
        return s, z, slope

    sf, zf, slf = frame(Pf, Tf)
    sc, zc, slc = frame(Pc, Tc)
    if not (np.all(np.isfinite(slf)) and np.all(np.isfinite(slc))):
        raise ExportError(f"face {face!r} turns parallel to its axis: not a sag z(r)")
    rho = float(np.abs(sc).max()) * (1.0 + _RHO_MARGIN)
    h = _H * rho
    radius = _rim_radius(sc, zc, slc, rho)
    counts = [int(terms)] if terms is not None else list(range(0, int(max_terms) + 1))

    def q_sag(geom, s):
        n = len(s)
        z = np.asarray(geom.sag(np.concatenate([s, s + h, s - h]), np.zeros(3 * n)), dtype=float)
        return z[:n], (z[n:2 * n] - z[2 * n:]) / (2 * h)

    base = q_sag(_q(radius, rho, {}), sf)
    columns = [tuple(np.subtract(c, b) for c, b in zip(q_sag(_q(radius, rho, {n: 1.0}), sf), base))
               for n in range(max(counts))]
    rungs = []
    for m in counts:
        if m:
            A = np.vstack([np.stack([c[0] for c in columns[:m]], 1), rho * np.stack([c[1] for c in columns[:m]], 1)])
            b = np.concatenate([zf - base[0], rho * (slf - base[1])])
            coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        else:
            coef = np.zeros(0)
        q_terms = {n: float(c) for n, c in enumerate(coef)}
        back_z, back_s = q_sag(_q(radius, rho, q_terms), sc)
        sag_um = np.abs(back_z - zc) * k * 1e3
        slope_urad = np.abs(np.arctan(slc) - np.arctan(back_s)) * 1e6
        rungs.append({"orders": (m,), "terms": m, "coefficients": q_terms, "sag_um": sag_um,
                      "slope_urad": slope_urad})
    tol = {"sag_um": float(sag_tolerance_um), "slope_urad": float(slope_tolerance_urad)}
    rung, within = _choose(rungs, tol, accept, face, "q", ())
    return ForbesExport("q", face, k, radius, rho, rung["coefficients"], tuple(float(c) for c in v),
                        tuple(float(c) for c in a), rung["orders"], rung["terms"],
                        float(np.sqrt(np.mean(rung["sag_um"] ** 2))), float(rung["sag_um"].max()),
                        float(np.sqrt(np.mean(rung["slope_urad"] ** 2))), float(rung["slope_urad"].max()), tol,
                        within, (), int(fit_points), int(check_points),
                        tuple((r["orders"], r["terms"], float(r["sag_um"].max()), float(r["slope_urad"].max()))
                              for r in rungs))
