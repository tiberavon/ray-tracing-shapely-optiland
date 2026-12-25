"""
Python-specific module: geometry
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
GEOMETRY -- for Optiland NSQ: a flat polygon, a cut conic, a spline and an asphere of revolution,
an extruded spline,
a B-spline height field, a torus section
===============================================================================
Seven geometries Optiland lacks. Two are subclasses of the nearest Optiland
one that narrow only the aperture test: PolygonPlaneGeometry (below) and
CutConicGeometry (a conic of revolution with a central hole and/or cut to
an azimuth range; see its class docstring). The third,
SplineRevolutionGeometry, is a surface of revolution whose
meridian is a spline: its own intersection and normals throughout, a
ConicGeometry subclass only so that the backends' lowering accepts it (see
its class docstring). The fourth, AsphereRevolutionGeometry, is the even
asphere of revolution, built the same way. The fifth, ExtrudedSplineGeometry,
is a spline curve swept along a straight line: the curved face of an
extruded profile, with its own intersection and normals, a
FinitePlaneGeometry subclass for the lowering only. The sixth,
BSplineSurfaceGeometry, is a free-form height field z = S(x, y), a
tensor-product B-spline, whose hit point and normal are differentiable in its
control heights under Optiland's TorchBackend. The seventh, TorusSectionGeometry,
is a section of a torus, the wall of a bend in a round pipe: its quartic solved
exactly for every ray at once, a ConicGeometry subclass for the lowering only.

PolygonPlaneGeometry is a flat surface bounded by an arbitrary simple polygon:
the end cap an extruded profile needs, which none of Optiland's analytic
geometries provides (FinitePlaneGeometry is a rectangle or a disc). It is
analytic, so it traces on both NSQ backends and keeps gradients flowing
through the hit point under TorchBackend, unlike a triangulated
MeshGeometry cap, which is forward-only.

Why it subclasses FinitePlaneGeometry. NSQ's backends lower every scene to a
SceneIR before each trace, and that lowering recognises geometry by class: an
unknown class raises TypeError before any ray moves. Intersection itself
never reads the lowered parameters -- both backends call each live
component's own intersect(), which calls this class's ray_intersect(). So
the subclass is lowered as a "plane" whose width and height are the
polygon's bounding rectangle (a superset of the polygon, never a subset),
while every ray is tested against the true polygon. No Optiland source edit
is involved.

What still sees only the rectangle. Anything in Optiland that inspects the
geometry's parameters instead of calling ray_intersect: NSQScene.to_json
serialisation, and Volume's watertightness and ray-parity checks
(_rim_points samples a rectangle perimeter; _detached_geometry clones a
plain FinitePlaneGeometry). Do not serialise a scene containing this
geometry, and do not wrap it in a Volume: both would describe the bounding
rectangle, not the polygon. ExtrudedPolygonSolid does neither.
===============================================================================
"""

from __future__ import annotations

import inspect
import math
from typing import Optional, Sequence, Tuple

import numpy as np

import optiland.backend as be
from optiland.nonsequential.components.geometry.analytic.conic import ConicGeometry
from optiland.nonsequential.components.geometry.analytic.plane import FinitePlaneGeometry

# Whether this Optiland's plane intersection takes the self-intersection
# threshold. Releases up to 0.6.3 do not: the engine calls
# ray_intersect(origins, directions) and applies its own fixed guard after.
# Later ones pass a threshold, which a subclass must hand on.
_PLANE_TAKES_EPS = "eps" in inspect.signature(FinitePlaneGeometry.ray_intersect).parameters


#: The point-edge pairs `PolygonPlaneGeometry.contains` tests at a time (its memory: about 25 bytes a pair).
POLYGON_BLOCK = 2_000_000


class PolygonPlaneGeometry(FinitePlaneGeometry):
    """Flat surface at local z=0, bounded by a simple polygon in local (x, y).

    The polygon may be convex or not; containment uses the even-odd rule, so
    the vertices may be given in either winding. Only intersection is
    polygon-aware; bounding_box() is the inherited rectangle's, a superset,
    which is what an AABB only needs to be. See the module docstring for
    what else sees the rectangle instead.

    Attributes:
        vertices: The polygon's vertices in the local frame, as an (N, 2)
            float array, N >= 3. The local origin need not be inside it.
    """

    def __init__(self, vertices: Sequence[Tuple[float, float]]) -> None:
        """Initialize from the polygon's local-frame vertices.

        Args:
            vertices: At least three (x, y) pairs in the local frame, not
                repeating the first vertex at the end.

        Raises:
            ValueError: If fewer than three vertices are given, any
                coordinate is not finite, or the polygon has zero area.
        """
        verts = np.asarray(vertices, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
            raise ValueError(
                f"PolygonPlaneGeometry needs at least three (x, y) vertices, got shape {verts.shape}."
            )
        if not np.all(np.isfinite(verts)):
            raise ValueError("PolygonPlaneGeometry vertices must be finite.")
        x, y = verts[:, 0], verts[:, 1]
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if abs(area) <= 1e-15:
            raise ValueError("PolygonPlaneGeometry polygon has zero area.")

        # A bounding rectangle centred on the local origin, so the parent's
        # aperture test is a superset of the polygon whatever the origin is.
        super().__init__(
            width=2.0 * float(np.max(np.abs(x))),
            height=2.0 * float(np.max(np.abs(y))),
        )
        self.vertices = verts

    def contains(self, hx, hy):
        """Even-odd point-in-polygon test, vectorised over backend arrays.

        Args:
            hx: Local x coordinates, shape (N,), a NumPy array or a torch
                tensor according to the active backend.
            hy: Local y coordinates, same shape.

        Returns:
            Boolean array, shape (N,): True where (hx, hy) is inside.
        """
        if isinstance(hx, np.ndarray) and isinstance(hy, np.ndarray):
            return self._contains_np(hx, hy)
        crossings = be.zeros_like(hx)
        ones = be.ones_like(hx)
        zeros = be.zeros_like(hx)
        count = len(self.vertices)
        for i in range(count):
            x1, y1 = (float(v) for v in self.vertices[i])
            x2, y2 = (float(v) for v in self.vertices[(i + 1) % count])
            if y1 == y2:
                continue  # a horizontal edge never straddles a horizontal ray
            straddles = (hy < y1) != (hy < y2)
            x_cross = x1 + (hy - y1) * ((x2 - x1) / (y2 - y1))
            crossings = crossings + be.where(straddles & (hx < x_cross), ones, zeros)
        return (crossings % 2) == 1

    def _contains_np(self, hx: np.ndarray, hy: np.ndarray) -> np.ndarray:
        """`contains` in NumPy: the same test, edge by edge the same arithmetic, on the points inside the
        polygon's bounds (no other is inside it), all the edges at once."""
        (x1, y1), (x2, y2) = self.vertices.T, np.roll(self.vertices, -1, axis=0).T
        slanted = y1 != y2                                  # a horizontal edge never straddles a horizontal ray
        x1, y1, x2, y2 = x1[slanted], y1[slanted], x2[slanted], y2[slanted]
        slope = (x2 - x1) / (y2 - y1)
        lo, hi = self.vertices.min(axis=0), self.vertices.max(axis=0)
        near = np.nonzero((hx >= lo[0]) & (hx <= hi[0]) & (hy >= lo[1]) & (hy <= hi[1]))[0]
        inside = np.zeros(hx.shape, dtype=bool)
        block = max(1, POLYGON_BLOCK // max(1, len(x1)))
        for start in range(0, len(near), block):
            idx = near[start:start + block]
            px, py = hx[idx, None], hy[idx, None]
            crossed = ((py < y1) != (py < y2)) & (px < x1 + (py - y1) * slope)
            inside[idx] = np.count_nonzero(crossed, axis=1) % 2 == 1
        return inside

    def ray_intersect(
        self,
        origins,
        directions,
        eps: Optional[float] = None,
    ):
        """Intersect rays with the polygon.

        The plane solve, normals and n_geom (local +z, the material_back side)
        are FinitePlaneGeometry's own; only the aperture test is narrowed from
        the bounding rectangle to the polygon.

        Args:
            origins: Ray origins in the local frame, shape (N, 3).
            directions: Ray directions in the local frame, shape (N, 3).
            eps: See ComponentGeometry.ray_intersect.

        Returns:
            (t, normals, hit_mask, n_geom), as FinitePlaneGeometry returns them.
        """
        if _PLANE_TAKES_EPS:
            t, normals, hit_mask, n_geom = super().ray_intersect(origins, directions, eps)
        else:
            t, normals, hit_mask, n_geom = super().ray_intersect(origins, directions)
        safe_t = be.where(hit_mask, t, be.zeros_like(t))
        hx = origins[:, 0] + safe_t * directions[:, 0]
        hy = origins[:, 1] + safe_t * directions[:, 1]
        if isinstance(hx, np.ndarray):
            hit_mask = np.array(hit_mask)
            hit_mask[hit_mask] = self.contains(hx[hit_mask], hy[hit_mask])
        else:
            hit_mask = hit_mask & self.contains(hx, hy)
        t = be.where(hit_mask, t, be.ones_like(t) * be.inf)
        return t, normals, hit_mask, n_geom


def _snap(v: float) -> float:
    """``v`` with rounding noise around 0 and +-1 removed (|error| < 1e-15)."""
    for exact in (0.0, 1.0, -1.0):
        if abs(v - exact) < 1e-15:
            return exact
    return v


class CutConicGeometry(ConicGeometry):
    """A conic of revolution cut to a zone ``inner_radius <= r <= aperture_radius``
    and, optionally, to an azimuth range about its axis.

    The reflector of a projector headlamp needs both cuts: past its
    ellipsoid's equator it is a ring of the far vertex's sheet (a hole in the
    middle), and it covers only the upper half (an azimuth range). Optiland's
    ConicGeometry has a full disc aperture only.

    Only the per-root aperture test is narrowed (``_root_valid``), so each
    root of the quadric is judged on its own: a ray whose nearer root falls
    in a removed part still meets the kept part at its farther root. The
    quadric solve, the normals and n_geom are ConicGeometry's own.

    NSQ's lowering recognises geometry by class, so this lowers as a plain
    conic with the same outer aperture (a superset); intersection always
    calls this class's ray_intersect (see the module docstring for what
    still sees the uncut conic: serialisation and Volume's rim sampling;
    the bridge uses it only in sheets, which build no Volume).

    Azimuth is measured in the local frame from +x towards +y. The range
    includes its edges, and the axis point itself (where the azimuth is
    undefined) counts as inside.

    Attributes:
        inner_radius: Radius of the central hole (0: none).
        azimuth_deg: ``(start, end)`` in degrees, ``0 < end - start <= 360``,
            or None for the full turn.
    """

    def __init__(
        self,
        radius: float,
        conic: float,
        aperture_radius: float,
        *,
        inner_radius: float = 0.0,
        azimuth_deg: Optional[Tuple[float, float]] = None,
    ) -> None:
        """Initialize the conic and its cuts.

        Args:
            radius: Vertex radius of curvature, as for ConicGeometry.
            conic: Conic constant K.
            aperture_radius: Outer radius of the kept zone.
            inner_radius: Inner radius of the kept zone.
            azimuth_deg: Kept azimuth range ``(start, end)`` in degrees.

        Raises:
            ValueError: If ``0 <= inner_radius < aperture_radius`` fails, or
                the azimuth range is empty or exceeds a full turn.
        """
        super().__init__(radius, conic, aperture_radius)
        inner_radius = float(inner_radius)
        if not (0.0 <= inner_radius < float(aperture_radius)):
            raise ValueError(
                f"CutConicGeometry needs 0 <= inner_radius < aperture_radius, got "
                f"{inner_radius!r} and {aperture_radius!r}."
            )
        self.inner_radius = inner_radius
        self.azimuth_deg: Optional[Tuple[float, float]] = None
        if azimuth_deg is not None:
            start, end = (float(a) for a in azimuth_deg)
            if not (math.isfinite(start) and math.isfinite(end) and 0.0 < end - start <= 360.0):
                raise ValueError(
                    f"azimuth_deg must be (start, end) with 0 < end - start <= 360, got {azimuth_deg!r}."
                )
            if end - start < 360.0:
                self.azimuth_deg = (start, end)
                a0, a1 = math.radians(start), math.radians(end)
                # exact zeros at multiples of 90 deg: cos(90 deg) is 6e-17 in
                # floating point, which would put the y axis outside (-90, 90)
                self._u0 = tuple(_snap(v) for v in (math.cos(a0), math.sin(a0)))
                self._u1 = tuple(_snap(v) for v in (math.cos(a1), math.sin(a1)))
                self._reflex = end - start > 180.0

    def in_azimuth(self, x, y):
        """Whether local points (x, y) lie in the kept azimuth range.

        Uses half-plane tests (cross products), not angles, so it needs no
        arctan2 on either backend and has no branch cut. A range of at most
        180 deg is the intersection of two half-planes; a wider one is the
        complement of the (narrower) removed range.

        Args:
            x: Local x, shape (N,), a NumPy array or torch tensor.
            y: Local y, same shape.

        Returns:
            Boolean array, shape (N,).
        """
        if self.azimuth_deg is None:
            return be.ones_like(x) > 0.0
        (c0, s0), (c1, s1) = self._u0, self._u1
        after_start = c0 * y - s0 * x  # cross(u0, p): > 0 counter-clockwise of start
        before_end = x * s1 - y * c1  # cross(p, u1): > 0 clockwise of end
        if not self._reflex:
            return (after_start >= 0.0) & (before_end >= 0.0)
        return ~((after_start < 0.0) & (before_end < 0.0))

    def _root_valid(self, t, solvable, origins, directions, eps):
        """ConicGeometry's root test, narrowed to the kept zone and azimuth range.

        Args:
            t, solvable, origins, directions, eps: As ConicGeometry._root_valid.

        Returns:
            (valid, px, py), as ConicGeometry._root_valid.
        """
        valid, px, py = super()._root_valid(t, solvable, origins, directions, eps)
        kept = self.in_azimuth(px, py)
        if self.inner_radius > 0.0:
            kept = kept & ((px**2 + py**2) >= self.inner_radius**2)
        return valid & kept, px, py

    def ray_intersect(self, origins, directions, eps=None):
        """ConicGeometry's intersection, the self-hit threshold raised to `SPLINE_SELF_HIT` of the origin's scale.

        A ray reflected by a long-radius conic near its vertex (a telescope's holed primary) can find the root of
        the face it has just left a few ulps ahead of it, past Optiland's own threshold; it would then cross the
        mirror unreflected.
        """
        def host(x):
            return x.detach().cpu().numpy() if _is_tensor(x) else np.asarray(x, dtype=float)

        o = host(origins)
        count = o.shape[0]
        eps_arr = np.broadcast_to(host(1e-9 if eps is None else eps).astype(float), (count,)).copy()
        eps_arr = np.maximum(eps_arr, SPLINE_SELF_HIT * np.maximum(1.0, np.abs(o).max(axis=1) if count else 1.0))
        return super().ray_intersect(origins, directions, _like(eps_arr, origins))


#: Sub-intervals per spline segment on which a root is bracketed (see
#: SplineRevolutionGeometry.ray_intersect).
SPLINE_BRACKETS = 16
#: Halvings refining a bracketed root (past double precision on [0, 1]).
SPLINE_HALVINGS = 64
#: The nearest a ray can meet a spline surface (or an asphere, or an extruded spline) again, as a share of its origin's largest coordinate (at least
#: 1 mm): a root's rounding, divided by the cosine of a grazing incidence, puts the surface a ray has just left a
#: few ulps ahead of it, past Optiland's self-hit threshold (`_tol.accept_t_min`, a few ulps), and a ray reflected
#: there would bounce on the spot until it was given up. A smooth surface is not met again within 1e-11 of its
#: scale; that is 3e-10 mm on a 30 mm part.
SPLINE_SELF_HIT = 1e-11


class SplineRevolutionGeometry(ConicGeometry):
    """A surface of revolution about the local z axis whose meridian is a spline.

    The meridian is the 2D spline glass edge's cubic Hermite spline
    (core.glass_curves.SplineCurve): through ``points`` (r, z) with unit
    ``tangents``, each segment's tangents scaled by its chord, over the
    parameter range ``domain`` (default: the whole spline). Its radius must
    be monotonic along it, so the surface is single-valued as z(r), and
    non-negative: it covers ``inner_radius <= r <= outer_radius`` (a zone
    when ``inner_radius > 0``).

    Intersection. A ray o + t d meets the surface where its meridional trace
    meets the spline. Per spline segment, with the segment's parameter u:

    - **a ray mostly across the axis** (|d_perp|^2 >= d_z^2): at the radius
      r(u) the ray is at two distances t±(u) (the roots of
      |o_perp + t d_perp|^2 = r(u)^2); a hit is a root of
      f±(u) = o_z + t±(u) d_z - z(u). Where r(u) is less than the ray's
      distance from the axis, t± do not exist; the edge of that range is
      found and used as a bracket end, where f+ = f-.
    - **a ray mostly along the axis**: t(u) = (z(u) - o_z) / d_z, and a hit
      is a root of r(u)^2 - |o_perp + t(u) d_perp|^2.

    Both forms are well conditioned on their side (a ray square to the axis
    is the first form's simplest case, and the hard case of the second).
    Roots are bracketed by sign changes on SPLINE_BRACKETS equal
    sub-intervals of each segment, after a test of the segment's bounding
    box, and refined by SPLINE_HALVINGS bisections. Two roots inside one
    sub-interval (a ray grazing the surface, tangent to it within 1/16 of a
    segment) are not seen: a grazing ray passes. The normal is exact: the
    spline's tangent turned in the meridional plane.

    Why a ConicGeometry subclass. Both NSQ backends lower a scene before each
    trace, by class, and an unknown class raises TypeError; intersection
    never reads the lowered parameters (each component's own intersect()
    calls this class's ray_intersect()). The conic parameters are therefore
    placeholders: a flat disc of the outer radius. Serialising a scene
    (NSQScene.to_json) or Optiland's Volume checks would see that disc; the
    bridge does neither (RevolvedProfileSolid runs its own checks).
    NumPy only, forward only: no gradients flow through the spline.

    Attributes:
        inner_radius, outer_radius: The radii the surface covers.
        z_inner, z_outer: The meridian's z at those radii.
    """

    def __init__(self, points: Sequence[Tuple[float, float]], tangents: Sequence[Tuple[float, float]],
                 domain: Optional[Tuple[float, float]] = None) -> None:
        pts = np.asarray(points, dtype=float)
        tans = np.asarray(tangents, dtype=float)
        n = pts.shape[0]
        if pts.ndim != 2 or pts.shape[1] != 2 or n < 2 or tans.shape != pts.shape:
            raise ValueError("a spline meridian needs at least 2 (r, z) points and one tangent per point.")
        tans = tans / np.linalg.norm(tans, axis=1, keepdims=True)
        lo, hi = (0.0, float(n - 1)) if domain is None else (float(domain[0]), float(domain[1]))
        lo, hi = min(lo, hi), max(lo, hi)
        if not (0.0 <= lo < hi <= n - 1):
            raise ValueError(f"spline domain must lie in [0, {n - 1}] and not be empty, got {domain!r}.")
        self._pts, self._tans = pts, tans
        if self._point(hi)[0] < self._point(lo)[0]:   # run it outwards: r grows with the parameter
            pts, tans = pts[::-1].copy(), -tans[::-1]
            lo, hi = (n - 1) - hi, (n - 1) - lo
            self._pts, self._tans = pts, tans
        self._lo, self._hi = lo, hi
        self._segments = []                           # (k, u0, u1, r-coef, z-coef, hull)
        for k in range(int(math.floor(lo)), int(math.ceil(hi))):
            u0, u1 = max(lo - k, 0.0), min(hi - k, 1.0)
            if u1 <= u0:
                continue
            a, b, c, d = self._coefficients(k)
            bez = np.array([pts[k], pts[k] + b / 3.0, pts[k + 1] - self._m1(k) / 3.0, pts[k + 1]])
            self._segments.append((k, u0, u1, (a, b, c, d), bez))
        for k, u0, u1, (a, b, c, d), _ in self._segments:   # r'(u) >= 0 on [u0, u1]
            us = [u0, u1]
            if d[0] != 0.0 and u0 < -c[0] / (3.0 * d[0]) < u1:
                us.append(-c[0] / (3.0 * d[0]))
            if min(b[0] + 2.0 * c[0] * u + 3.0 * d[0] * u * u for u in us) < -1e-12 * max(1.0, abs(b[0])):
                raise ValueError("the spline meridian is not monotonic in r: its surface of revolution "
                                 "is not single-valued as z(r).")
        (r_in, z_in), (r_out, z_out) = self._point(lo), self._point(hi)
        if r_in < -1e-9 * max(1.0, r_out):
            raise ValueError("the spline meridian crosses the axis (r < 0); cut it there first.")
        self.inner_radius, self.outer_radius = max(r_in, 0.0), r_out
        self.z_inner, self.z_outer = z_in, z_out
        super().__init__(math.inf, 0.0, r_out)

    # --- the meridian -------------------------------------------------------------

    def _m1(self, k: int) -> np.ndarray:
        h = float(np.linalg.norm(self._pts[k + 1] - self._pts[k]))
        return self._tans[k + 1] * h

    def _coefficients(self, k: int):
        p0, p1 = self._pts[k], self._pts[k + 1]
        h = float(np.linalg.norm(p1 - p0))
        if h == 0.0:
            raise ValueError(f"spline points {k} and {k + 1} coincide.")
        m0, m1 = self._tans[k] * h, self._tans[k + 1] * h
        return p0, m0, -3 * p0 - 2 * m0 + 3 * p1 - m1, 2 * p0 + m0 - 2 * p1 + m1

    def _point(self, p: float) -> np.ndarray:
        k = min(max(int(math.floor(p)), 0), self._pts.shape[0] - 2)
        a, b, c, d = self._coefficients(k)
        u = p - k
        return a + u * (b + u * (c + u * d))

    @staticmethod
    def _eval(coef, u):
        """(r, z, dr/du, dz/du) of one segment at parameters ``u`` (any shape)."""
        a, b, c, d = coef
        u = np.asarray(u, dtype=float)
        r = a[0] + u * (b[0] + u * (c[0] + u * d[0]))
        z = a[1] + u * (b[1] + u * (c[1] + u * d[1]))
        dr = b[0] + u * (2 * c[0] + 3 * u * d[0])
        dz = b[1] + u * (2 * c[1] + 3 * u * d[1])
        return r, z, dr, dz

    def meridian_at(self, r):
        """The meridian at radii ``r`` (within the covered range): (z, unit normal
        (n_r, n_z)), the normal oriented as n_geom (towards +z where the surface
        faces the axis direction)."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        z = np.empty_like(r)
        nrm = np.empty((r.shape[0], 2))
        done = np.zeros(r.shape, dtype=bool)
        for i, (_, u0, u1, coef, _) in enumerate(self._segments):
            r0 = self._eval(coef, u0)[0]
            r1 = self._eval(coef, u1)[0]
            last = i == len(self._segments) - 1
            sel = ~done & (r >= r0 - 1e-12 * max(1.0, abs(r0))) & ((r <= r1) | last)
            if not np.any(sel):
                continue
            lo_u, hi_u = np.full(sel.sum(), u0), np.full(sel.sum(), u1)
            target = r[sel]
            for _ in range(SPLINE_HALVINGS):
                mid = 0.5 * (lo_u + hi_u)
                below = self._eval(coef, mid)[0] < target
                lo_u, hi_u = np.where(below, mid, lo_u), np.where(below, hi_u, mid)
            _, zz, dr, dz = self._eval(coef, 0.5 * (lo_u + hi_u))
            length = np.hypot(dr, dz)
            z[sel], nrm[sel, 0], nrm[sel, 1] = zz, -dz / length, dr / length
            done |= sel
        return z, nrm

    # --- Optiland's geometry interface -----------------------------------------

    def _sag(self, x, y):
        return self.meridian_at(np.hypot(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))[0]

    def _normal_local(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        rho = np.hypot(x, y)
        _, nrm = self.meridian_at(rho)
        safe = np.where(rho > 0.0, rho, 1.0)
        ex, ey = np.where(rho > 0.0, x / safe, 1.0), np.where(rho > 0.0, y / safe, 0.0)
        return np.stack([nrm[:, 0] * ex, nrm[:, 0] * ey, nrm[:, 1]], axis=1)

    def bounding_box(self, transform):
        from optiland.nonsequential.components.geometry.base import AABB  # noqa: PLC0415

        t_vec = np.array(transform[0], dtype=float)
        rot = np.array(transform[1], dtype=float)
        zs = np.concatenate([seg[4][:, 1] for seg in self._segments])
        r = self.outer_radius
        corners = np.array([[sx * r, sy * r, z] for sx in (-1, 1) for sy in (-1, 1)
                            for z in (zs.min(), zs.max())])
        world = corners @ rot.T + t_vec
        return AABB(world.min(axis=0), world.max(axis=0))

    def rims(self):
        """The surface's edge circles, (r, z) with r > 0."""
        out = [(self.outer_radius, self.z_outer)]
        if self.inner_radius > 0.0:
            out.append((self.inner_radius, self.z_inner))
        return out

    def ray_intersect(self, origins, directions, eps=None):
        o = np.asarray(origins, dtype=float)
        d = np.asarray(directions, dtype=float)
        count = o.shape[0]
        eps_arr = np.broadcast_to(np.asarray(1e-9 if eps is None else eps, dtype=float), (count,))
        eps_arr = np.maximum(eps_arr, SPLINE_SELF_HIT * np.maximum(1.0, np.abs(o).max(axis=1) if count else 1.0))
        ox, oy, oz = o[:, 0], o[:, 1], o[:, 2]
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        A = dx * dx + dy * dy
        B = ox * dx + oy * dy
        C = ox * ox + oy * oy
        across = A >= dz * dz
        safe_a = np.where(A > 0.0, A, 1.0)
        rho_min2 = np.where(across, np.maximum(C - B * B / safe_a, 0.0), 0.0)
        best_t = np.full(count, np.inf)
        best_seg = np.full(count, -1)
        best_u = np.zeros(count)
        steps = np.arange(SPLINE_BRACKETS + 1) / SPLINE_BRACKETS

        def keep(rays, seg_i, u, t):
            ok = np.isfinite(t) & (t > eps_arr[rays])
            rays, u, t = rays[ok], u[ok], t[ok]
            order = np.lexsort((t, rays))              # each ray's nearest root first
            rays, u, t = rays[order], u[order], t[order]
            first = np.r_[True, rays[1:] != rays[:-1]] if rays.size else np.zeros(0, dtype=bool)
            rays, u, t = rays[first], u[first], t[first]
            better = t < best_t[rays]
            rays, u, t = rays[better], u[better], t[better]
            best_t[rays], best_seg[rays], best_u[rays] = t, seg_i, u

        for seg_i, (_, u0, u1, coef, bez) in enumerate(self._segments):
            r_lo, r_hi = self._eval(coef, u0)[0], self._eval(coef, u1)[0]
            z_lo, z_hi = bez[:, 1].min(), bez[:, 1].max()
            # The bounding test: some t > eps with z in [z_lo, z_hi] and rho in [r_lo, r_hi].
            with np.errstate(divide="ignore", invalid="ignore"):
                ta, tb = (z_lo - oz) / dz, (z_hi - oz) / dz
            flat = np.abs(dz) < 1e-300
            t_from = np.where(flat, np.where((oz >= z_lo) & (oz <= z_hi), -np.inf, np.inf), np.minimum(ta, tb))
            t_to = np.where(flat, np.where((oz >= z_lo) & (oz <= z_hi), np.inf, -np.inf), np.maximum(ta, tb))
            t_from = np.maximum(t_from, eps_arr)
            vertex = np.clip(-B / safe_a, t_from, t_to)
            q_min = np.where(A > 0.0, A * vertex * vertex + 2 * B * vertex + C, C)
            with np.errstate(invalid="ignore", over="ignore"):
                q_ends = np.maximum(A * t_from * t_from + 2 * B * t_from + C, A * t_to * t_to + 2 * B * t_to + C)
            q_ends = np.where(np.isnan(q_ends), np.inf, q_ends)
            pad = 1e-9 * max(1.0, r_hi * r_hi)
            cand = (t_from <= t_to) & (q_min <= r_hi * r_hi + pad) & (q_ends >= r_lo * r_lo - pad)
            if not np.any(cand):
                continue
            us = u0 + (u1 - u0) * steps
            r_s, z_s, _, _ = self._eval(coef, us)
            # The knots themselves at a segment's ends, as for the extruded spline: neighbouring segments then
            # agree on a knot's sign, and a ray through it is bracketed.
            if u0 == 0.0:
                r_s[0], z_s[0] = bez[0]
            if u1 == 1.0:
                r_s[-1], z_s[-1] = bez[3]

            # Rays mostly along the axis: g(u) = r(u)^2 - rho(t(u))^2.
            ia = np.nonzero(cand & ~across)[0]
            if ia.size:
                def g(rays, u):
                    r, z, _, _ = self._eval(coef, u)
                    t = (z - oz[rays]) / dz[rays]
                    return r * r - (A[rays] * t * t + 2 * B[rays] * t + C[rays]), t
                vals = r_s[None, :] ** 2 - (A[ia, None] * ((z_s[None, :] - oz[ia, None]) / dz[ia, None]) ** 2
                                            + 2 * B[ia, None] * (z_s[None, :] - oz[ia, None]) / dz[ia, None]
                                            + C[ia, None])
                rays, lo_u, hi_u = _brackets(ia, vals, us)
                if rays.size:
                    u = _bisect(lambda rr, uu: g(rr, uu)[0], rays, lo_u, hi_u)
                    keep(rays, seg_i, u, g(rays, u)[1])

            # Rays mostly across the axis: f±(u) = o_z + t±(u) d_z - z(u).
            it = np.nonzero(cand & across)[0]
            if it.size:
                rho_min = np.sqrt(rho_min2[it])
                # where the ray's distance from the axis equals r(u): the edge of t±'s range
                u_edge = np.full(it.size, np.nan)
                inside = (rho_min > r_lo) & (rho_min < r_hi)
                if np.any(inside):
                    lo_e, hi_e = np.full(inside.sum(), u0), np.full(inside.sum(), u1)
                    target = rho_min[inside]
                    for _ in range(SPLINE_HALVINGS):
                        mid = 0.5 * (lo_e + hi_e)
                        below = self._eval(coef, mid)[0] < target
                        lo_e, hi_e = np.where(below, mid, lo_e), np.where(below, hi_e, mid)
                    u_edge[inside] = 0.5 * (lo_e + hi_e)
                for sign in (1.0, -1.0):
                    def f(rays, u, sign=sign):
                        r, z, _, _ = self._eval(coef, u)
                        disc = np.maximum(B[rays] ** 2 - A[rays] * (C[rays] - r * r), 0.0)
                        t = (-B[rays] + sign * np.sqrt(disc)) / A[rays]
                        return oz[rays] + t * dz[rays] - z, t
                    disc = B[it, None] ** 2 - A[it, None] * (C[it, None] - r_s[None, :] ** 2)
                    valid = disc >= 0.0
                    t_s = (-B[it, None] + sign * np.sqrt(np.maximum(disc, 0.0))) / A[it, None]
                    vals = oz[it, None] + t_s * dz[it, None] - z_s[None, :]
                    vals = np.where(valid, vals, np.nan)
                    # an interval with one end out of range: replace that end by the edge
                    lo_list, hi_list, ray_list = [], [], []
                    part = valid[:, :-1] != valid[:, 1:]
                    rows, cols = np.nonzero(part)
                    if rows.size:
                        ue = u_edge[rows]
                        ok = np.isfinite(ue)
                        rows, cols, ue = rows[ok], cols[ok], ue[ok]
                        right_valid = valid[rows, cols + 1]
                        other = np.where(right_valid, us[cols + 1], us[cols])
                        f_edge = f(it[rows], ue)[0]
                        f_other = np.where(right_valid, vals[rows, cols + 1], vals[rows, cols])
                        change = f_edge * f_other <= 0.0
                        ray_list.append(it[rows[change]])
                        lo_list.append(np.minimum(ue, other)[change])
                        hi_list.append(np.maximum(ue, other)[change])
                    rays, lo_u, hi_u = _brackets(it, vals, us)
                    rays = np.concatenate([rays] + ray_list)
                    lo_u = np.concatenate([lo_u] + lo_list)
                    hi_u = np.concatenate([hi_u] + hi_list)
                    if rays.size:
                        u = _bisect(lambda rr, uu: f(rr, uu)[0], rays, lo_u, hi_u)
                        keep(rays, seg_i, u, f(rays, u)[1])

        hit = np.isfinite(best_t)
        normals_geom = np.zeros((count, 3))
        normals_geom[:, 2] = 1.0
        for seg_i, (_, _, _, coef, _) in enumerate(self._segments):
            sel = best_seg == seg_i
            if not np.any(sel):
                continue
            _, _, dr, dz_u = self._eval(coef, best_u[sel])
            p = o[sel] + best_t[sel, None] * d[sel]
            rho = np.hypot(p[:, 0], p[:, 1])
            safe = np.where(rho > 0.0, rho, 1.0)
            ex, ey = np.where(rho > 0.0, p[:, 0] / safe, 1.0), np.where(rho > 0.0, p[:, 1] / safe, 0.0)
            n = np.stack([-dz_u * ex, -dz_u * ey, dr], axis=1)
            normals_geom[sel] = n / np.linalg.norm(n, axis=1, keepdims=True)
        facing = np.sum(d * normals_geom, axis=1, keepdims=True) > 0.0
        normals = np.where(facing, -normals_geom, normals_geom)
        return np.where(hit, best_t, np.inf), normals, hit, normals_geom


#: Samples along a ray's candidate stretch on which an asphere's roots are bracketed.
ASPHERE_SAMPLES = 32


class AsphereRevolutionGeometry(ConicGeometry):
    """The even asphere of revolution about the local z axis, its vertex at the origin.

    ``z(r) = c r**2 / (1 + sqrt(1 - (1 + K) c**2 r**2)) + A1 r**2 + A2 r**4 + ...``,
    c = 1 / R (0 for ``radius`` None), the coefficients in Zemax's and
    Optiland's ``even_asphere`` order: the 2D edge's surface
    (core.glass_curves.AsphereCurve), revolved. It covers
    ``inner_radius <= r <= outer_radius`` (a zone when ``inner_radius > 0``).

    Intersection. With q(t) = |o_perp + t d_perp|**2, a quadratic in t, the
    sag is a smooth function of q, so a ray o + t d meets the surface at the
    roots of F(t) = o_z + t d_z - Z(q(t)), smooth even where the ray crosses
    the axis. Only the stretch of t where the ray is within the surface's
    radii and sag bounds is searched (most rays miss it, at the cost of a
    comparison); on it F is sampled ASPHERE_SAMPLES times, roots bracketed by
    sign changes, and where F turns between two samples without changing
    sign it is split at the turn, so two crossings close together are found.
    Roots are refined by SPLINE_HALVINGS bisections. A ray that only grazes,
    crossing twice closer than the refinement separates, can pass. A ray
    parallel to the axis is solved directly. The normal is exact, from the
    sag's derivative.

    Why a ConicGeometry subclass: as for SplineRevolutionGeometry, only so
    that the backends' lowering accepts it; the conic parameters are
    placeholders (a flat disc of the outer radius). NumPy only, forward only.

    Attributes:
        vertex_radius, asphere_conic, coefficients: The surface, in this frame.
        inner_radius, outer_radius: The radii the surface covers.
        z_inner, z_outer: The sag at those radii.
    """

    def __init__(self, radius: Optional[float], conic: float, coefficients: Sequence[float],
                 outer_radius: float, inner_radius: float = 0.0) -> None:
        if radius is not None and (radius == 0.0 or not math.isfinite(radius)):
            raise ValueError(f"an asphere's vertex radius must be finite and non-zero, or None; got {radius!r}")
        coefficients = [float(a) for a in coefficients]
        if not all(math.isfinite(a) for a in coefficients):
            raise ValueError(f"asphere coefficients must be finite, got {coefficients}")
        if not 0.0 <= inner_radius < outer_radius:
            raise ValueError(f"need 0 <= inner_radius < outer_radius, got {inner_radius}, {outer_radius}")
        self.vertex_radius = None if radius is None else float(radius)
        self.asphere_conic = float(conic)
        self.coefficients = coefficients
        self._c = 0.0 if radius is None else 1.0 / float(radius)
        if 1.0 - (1.0 + self.asphere_conic) * self._c ** 2 * outer_radius ** 2 <= 0.0:
            raise ValueError(f"the asphere's conic base stops being single-valued before r = {outer_radius}.")
        self.inner_radius, self.outer_radius = float(inner_radius), float(outer_radius)
        self.z_inner, self.z_outer = (float(self.sag_q(np.array([v * v]))[0])
                                      for v in (self.inner_radius, self.outer_radius))
        rs = np.linspace(self.inner_radius, self.outer_radius, 8 * ASPHERE_SAMPLES + 1)
        zs = self.sag_q(rs * rs)
        step = rs[1] - rs[0]
        # z''(r) = G(q) + 2 q G'(q): bounded here by finite differences of z, widened twice
        bend = np.abs(np.diff(zs, 2)).max() / (step * step) if rs.size > 2 else 0.0
        margin = 2.0 * bend * step * step / 8.0 + 1e-12 * max(1.0, self.outer_radius)
        self._z_lo, self._z_hi = float(zs.min() - margin), float(zs.max() + margin)
        super().__init__(math.inf, 0.0, self.outer_radius)

    # --- the sag, as a function of q = r**2 -------------------------------------

    def sag_q(self, q):
        """z at r**2 = ``q``."""
        q = np.asarray(q, dtype=float)
        root = np.sqrt(np.maximum(1.0 - (1.0 + self.asphere_conic) * self._c ** 2 * q, 0.0))
        z = self._c * q / (1.0 + root)
        power = q.copy()
        for a in self.coefficients:
            z = z + a * power
            power = power * q
        return z

    def slope_over_r(self, q):
        """dz/dr divided by r, at r**2 = ``q``: finite on the axis."""
        q = np.asarray(q, dtype=float)
        g = self._c / np.sqrt(np.maximum(1.0 - (1.0 + self.asphere_conic) * self._c ** 2 * q, 1e-300))
        power = np.ones_like(q)
        for i, a in enumerate(self.coefficients, start=1):
            g = g + 2 * i * a * power
            power = power * q
        return g

    def meridian_at(self, r):
        """(z, unit normal (n_r, n_z)) at radii ``r``, the normal towards +z."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        slope = self.slope_over_r(r * r) * r
        length = np.hypot(slope, 1.0)
        return self.sag_q(r * r), np.stack([-slope / length, 1.0 / length], axis=1)

    # --- Optiland's geometry interface -----------------------------------------

    def _sag(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        return self.sag_q(x * x + y * y)

    def _normal_local(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        g = self.slope_over_r(x * x + y * y)
        n = np.stack([-g * x, -g * y, np.ones_like(g)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def bounding_box(self, transform):
        from optiland.nonsequential.components.geometry.base import AABB  # noqa: PLC0415

        t_vec = np.array(transform[0], dtype=float)
        rot = np.array(transform[1], dtype=float)
        r = self.outer_radius
        corners = np.array([[sx * r, sy * r, z] for sx in (-1, 1) for sy in (-1, 1)
                            for z in (self._z_lo, self._z_hi)])
        world = corners @ rot.T + t_vec
        return AABB(world.min(axis=0), world.max(axis=0))

    def rims(self):
        """The surface's edge circles, (r, z) with r > 0."""
        out = [(self.outer_radius, self.z_outer)]
        if self.inner_radius > 0.0:
            out.append((self.inner_radius, self.z_inner))
        return out

    def ray_intersect(self, origins, directions, eps=None):
        o = np.asarray(origins, dtype=float)
        d = np.asarray(directions, dtype=float)
        count = o.shape[0]
        eps_arr = np.broadcast_to(np.asarray(1e-9 if eps is None else eps, dtype=float), (count,)).copy()
        eps_arr = np.maximum(eps_arr, SPLINE_SELF_HIT * np.maximum(1.0, np.abs(o).max(axis=1) if count else 1.0))
        ox, oy, oz = o[:, 0], o[:, 1], o[:, 2]
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        A = dx * dx + dy * dy
        B = ox * dx + oy * dy
        C = ox * ox + oy * oy
        r_out2, r_in2 = self.outer_radius ** 2, self.inner_radius ** 2
        best_t = np.full(count, np.inf)

        def F(rays, t):
            q = A[rays] * t * t + 2 * B[rays] * t + C[rays]
            return oz[rays] + t * dz[rays] - self.sag_q(q)

        def Fp(rays, t):
            q = A[rays] * t * t + 2 * B[rays] * t + C[rays]
            return dz[rays] - self.slope_over_r(q) * (A[rays] * t + B[rays])

        # Rays parallel to the axis: one root, directly.
        along = A <= 1e-300
        if np.any(along):
            ia = np.nonzero(along & (C <= r_out2) & (C >= r_in2) & (np.abs(dz) > 0.0))[0]
            t = (self.sag_q(C[ia]) - oz[ia]) / dz[ia]
            ok = t > eps_arr[ia]
            best_t[ia[ok]] = t[ok]

        # The stretch of t inside the radius and sag bounds.
        ib = np.nonzero(~along)[0]
        if ib.size:
            a, b, c = A[ib], B[ib], C[ib]
            disc = b * b - a * (c - r_out2)
            has = disc >= 0.0
            sq = np.sqrt(np.maximum(disc, 0.0))
            t_lo, t_hi = (-b - sq) / a, (-b + sq) / a
            with np.errstate(divide="ignore", invalid="ignore"):
                za, zb = (self._z_lo - oz[ib]) / dz[ib], (self._z_hi - oz[ib]) / dz[ib]
            flat = np.abs(dz[ib]) < 1e-300
            inside_z = (oz[ib] >= self._z_lo) & (oz[ib] <= self._z_hi)
            z_from = np.where(flat, np.where(inside_z, -np.inf, np.inf), np.minimum(za, zb))
            z_to = np.where(flat, np.where(inside_z, np.inf, -np.inf), np.maximum(za, zb))
            lo = np.maximum(np.maximum(t_lo, z_from), eps_arr[ib])
            hi = np.minimum(t_hi, z_to)
            keep = has & (lo < hi)
            rays, lo, hi = ib[keep], lo[keep], hi[keep]
            # A zone: cut out the stretch where the ray is inside the hole.
            pieces = [(rays, lo, hi)]
            if r_in2 > 0.0 and rays.size:
                a, b, c = A[rays], B[rays], C[rays]
                disc_in = b * b - a * (c - r_in2)
                cut = disc_in > 0.0
                sq = np.sqrt(np.maximum(disc_in, 0.0))
                h_lo, h_hi = (-b - sq) / a, (-b + sq) / a
                first_hi = np.where(cut, np.minimum(hi, h_lo), hi)
                second_lo = np.where(cut, np.maximum(lo, h_hi), hi)
                pieces = [(rays, lo, first_hi), (rays[cut], second_lo[cut], hi[cut])]
            steps = np.arange(ASPHERE_SAMPLES + 1) / ASPHERE_SAMPLES
            for rays, lo, hi in pieces:
                ok = lo < hi
                rays, lo, hi = rays[ok], lo[ok], hi[ok]
                if not rays.size:
                    continue
                ts = lo[:, None] + (hi - lo)[:, None] * steps[None, :]
                rr = np.repeat(rays[:, None], steps.size, axis=1)
                f = F(rr, ts)
                fp = Fp(rr, ts)
                left, right = f[:, :-1], f[:, 1:]
                row, col = np.nonzero(left * right <= 0.0)
                br_rays, br_lo, br_hi = [rays[row]], [ts[row, col]], [ts[row, col + 1]]
                # F turns between two samples without changing sign: split at the turn.
                turn_r, turn_c = np.nonzero((left * right > 0.0) & (fp[:, :-1] * fp[:, 1:] < 0.0))
                if turn_r.size:
                    tr = rays[turn_r]
                    a_t, b_t = ts[turn_r, turn_c], ts[turn_r, turn_c + 1]
                    m = _bisect(Fp, tr, a_t, b_t)
                    fm = F(tr, m)
                    crosses = fm * f[turn_r, turn_c] <= 0.0
                    br_rays += [tr[crosses], tr[crosses]]
                    br_lo += [a_t[crosses], m[crosses]]
                    br_hi += [m[crosses], b_t[crosses]]
                br_rays, br_lo, br_hi = np.concatenate(br_rays), np.concatenate(br_lo), np.concatenate(br_hi)
                if not br_rays.size:
                    continue
                t = _bisect(F, br_rays, br_lo, br_hi)
                ok = t > eps_arr[br_rays]
                br_rays, t = br_rays[ok], t[ok]
                np.minimum.at(best_t, br_rays, t)

        hit = np.isfinite(best_t)
        normals_geom = np.zeros((count, 3))
        normals_geom[:, 2] = 1.0
        if np.any(hit):
            p = o[hit] + best_t[hit, None] * d[hit]
            normals_geom[hit] = self._normal_local(p[:, 0], p[:, 1])
        facing = np.sum(d * normals_geom, axis=1, keepdims=True) > 0.0
        normals = np.where(facing, -normals_geom, normals_geom)
        return np.where(hit, best_t, np.inf), normals, hit, normals_geom


class TorusSectionGeometry(ConicGeometry):
    """A section of a torus: the wall of a bend in a round pipe.

    In its own frame the torus's axis is z and its centre the origin: the points at distance
    ``minor_radius`` from the circle of radius ``major_radius`` in the xy plane. The section keeps the
    azimuths 0 <= phi <= ``angle_rad`` (phi from +x towards +y), so its two rims are circles of radius
    ``minor_radius`` in the planes phi = 0 and phi = ``angle_rad``, centred on the major circle: where a
    straight run's cylinder meets it.

    Intersection, exact. A ray o + t d (d a unit vector) meets the torus where
    (|p|**2 + R**2 - a**2)**2 = 4 R**2 (x**2 + y**2), a quartic in t. It is formed about the ray's point
    nearest the centre and in units of R + a (so its coefficients stay of order one wherever the ray
    starts), solved for every ray at once as the eigenvalues of its companion matrix, and each real root
    polished by Newton's method on the quartic. A root is kept if the torus equation holds there, it lies
    ahead of the ray (t > eps) and within the section's azimuths; the nearest is the hit. A ray that only
    grazes the tube, its two crossings closer than the polish separates, can pass, as for the other curved
    geometries. The normal is exact: from the major circle's nearest point to the hit, over a.

    Why a ConicGeometry subclass: as for AsphereRevolutionGeometry, only so that the backends' lowering
    accepts it; the conic parameters are placeholders (a flat disc of radius R + a). NumPy only, forward
    only.

    Attributes:
        major_radius: R, the bend's radius at the pipe's centre line.
        minor_radius: a, the pipe's radius (a < R).
        angle_rad: The section's angle, in (0, 2 pi).
    """

    #: How far past its ends, in radians, the section's azimuth test reaches (a seam with its
    #: neighbour is never left open by round-off).
    SEAM = 1e-9

    def __init__(self, major_radius: float, minor_radius: float, angle_rad: float) -> None:
        if not 0.0 < float(minor_radius) < float(major_radius):
            raise ValueError(f"a torus section needs 0 < minor_radius < major_radius, got {minor_radius}, "
                             f"{major_radius}")
        if not 0.0 < float(angle_rad) < 2.0 * math.pi:
            raise ValueError(f"a torus section's angle is in (0, 2 pi), got {angle_rad}")
        self.major_radius, self.minor_radius, self.angle_rad = float(major_radius), float(minor_radius), float(angle_rad)
        super().__init__(math.inf, 0.0, self.major_radius + self.minor_radius)

    # --- the surface ----------------------------------------------------------------

    def residual(self, p):
        """(rho - R)**2 + z**2 - a**2 at points ``p`` (N, 3): zero on the torus."""
        p = np.asarray(p, dtype=float).reshape(-1, 3)
        rho = np.hypot(p[:, 0], p[:, 1])
        return (rho - self.major_radius) ** 2 + p[:, 2] ** 2 - self.minor_radius ** 2

    def normal_at(self, p):
        """The unit normal at points ``p`` (N, 3) on the torus, out of the tube."""
        p = np.asarray(p, dtype=float).reshape(-1, 3)
        rho = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-300)
        k = 1.0 - self.major_radius / rho
        n = np.stack([p[:, 0] * k, p[:, 1] * k, p[:, 2]], axis=1)
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    def in_section(self, p):
        """Whether points ``p`` (N, 3) lie within the section's azimuths."""
        p = np.asarray(p, dtype=float).reshape(-1, 3)
        phi = np.arctan2(p[:, 1], p[:, 0])
        phi = np.where(phi < -self.SEAM, phi + 2.0 * math.pi, phi)
        return (phi >= -self.SEAM) & (phi <= self.angle_rad + self.SEAM)

    def rim_points(self, theta):
        """Points of the two rims (the circles at phi = 0 and phi = angle), in this frame."""
        theta = np.asarray(theta, dtype=float)
        out = []
        for phi in (0.0, self.angle_rad):
            radial = np.array([math.cos(phi), math.sin(phi), 0.0])
            centre = self.major_radius * radial
            out.append(centre[None, :] + self.minor_radius * (np.cos(theta)[:, None] * radial[None, :]
                                                              + np.sin(theta)[:, None] * np.array([0.0, 0.0, 1.0])))
        return np.concatenate(out)

    def bounding_box(self, transform):
        from optiland.nonsequential.components.geometry.base import AABB  # noqa: PLC0415

        t_vec = np.array(transform[0], dtype=float)
        rot = np.array(transform[1], dtype=float)
        phi = np.linspace(0.0, self.angle_rad, 65)
        R, a = self.major_radius, self.minor_radius
        ring = np.stack([np.cos(phi), np.sin(phi)], axis=1)
        pts = np.concatenate([np.c_[ring * rr, np.full(phi.size, z)] for rr in (R - a, R + a) for z in (-a, a)])
        # the chord between samples bows out by at most (R + a)(1 - cos(step / 2))
        pad = (R + a) * (1.0 - math.cos(0.5 * self.angle_rad / 64)) + 1e-9 * (R + a)
        world = pts @ rot.T + t_vec
        return AABB(world.min(axis=0) - pad, world.max(axis=0) + pad)

    # --- intersection -----------------------------------------------------------------

    def ray_intersect(self, origins, directions, eps=None):
        o = np.asarray(origins, dtype=float).reshape(-1, 3)
        d_in = np.asarray(directions, dtype=float).reshape(-1, 3)
        count = o.shape[0]
        length = np.linalg.norm(d_in, axis=1)
        d = d_in / np.where(length > 0.0, length, 1.0)[:, None]
        eps_arr = np.broadcast_to(np.asarray(1e-9 if eps is None else eps, dtype=float), (count,)).copy()
        eps_arr = np.maximum(eps_arr, SPLINE_SELF_HIT * np.maximum(1.0, np.abs(o).max(axis=1) if count else 1.0))
        R, a = self.major_radius, self.minor_radius
        scale = R + a
        best_t = np.full(count, np.inf)
        t0 = -np.einsum("ij,ij->i", o, d)                          # the point nearest the centre
        q = o + t0[:, None] * d
        near = np.einsum("ij,ij->i", q, q) <= (scale * (1.0 + 1e-9)) ** 2
        near &= np.abs(q[:, 2]) <= a * (1.0 + 1e-9) + np.abs(d[:, 2]) * scale * 2.0
        idx = np.nonzero(near & (length > 0.0))[0]
        if idx.size:
            qq, dd = q[idx] / scale, d[idx]
            G = np.einsum("ij,ij->i", qq, qq) + (R * R - a * a) / scale ** 2
            r2 = (R / scale) ** 2
            c2 = 2.0 * G - 4.0 * r2 * (dd[:, 0] ** 2 + dd[:, 1] ** 2)
            c1 = -8.0 * r2 * (qq[:, 0] * dd[:, 0] + qq[:, 1] * dd[:, 1])
            c0 = G * G - 4.0 * r2 * (qq[:, 0] ** 2 + qq[:, 1] ** 2)
            comp = np.zeros((idx.size, 4, 4))
            comp[:, 1, 0] = comp[:, 2, 1] = comp[:, 3, 2] = 1.0
            comp[:, 0, 3], comp[:, 1, 3], comp[:, 2, 3] = -c0, -c1, -c2
            roots = np.linalg.eigvals(comp)                        # (n, 4), in units of R + a
            real = np.abs(roots.imag) <= 1e-6
            s = roots.real.copy()
            for _ in range(3):                                     # Newton on s**4 + c2 s**2 + c1 s + c0
                f = ((s * s + c2[:, None]) * s + c1[:, None]) * s + c0[:, None]
                fp = (4.0 * s * s + 2.0 * c2[:, None]) * s + c1[:, None]
                step = np.divide(f, fp, out=np.zeros_like(f), where=np.abs(fp) > 1e-300)
                s = s - step
            t = t0[idx, None] + s * scale
            p = o[idx, None, :] + t[..., None] * d[idx, None, :]
            res = self.residual(p.reshape(-1, 3)).reshape(t.shape)
            ok = real & (np.abs(res) <= 1e-7 * a * scale) & (t > eps_arr[idx, None])
            ok &= self.in_section(p.reshape(-1, 3)).reshape(t.shape)
            t = np.where(ok, t, np.inf).min(axis=1)
            best_t[idx] = t
        hit = np.isfinite(best_t)
        normals_geom = np.zeros((count, 3))
        normals_geom[:, 2] = 1.0
        if np.any(hit):
            normals_geom[hit] = self.normal_at(o[hit] + best_t[hit, None] * d[hit])
        facing = np.sum(d * normals_geom, axis=1, keepdims=True) > 0.0
        normals = np.where(facing, -normals_geom, normals_geom)
        t_out = np.where(hit, best_t / np.where(length > 0.0, length, 1.0), np.inf)
        return t_out, normals, hit, normals_geom


class ExtrudedSplineGeometry(FinitePlaneGeometry):
    """A spline curve in the local (x, z) plane, extruded along local y.

    The curve is the 2D spline glass edge's cubic Hermite spline
    (core.glass_curves.SplineCurve): through ``points`` (x, z) with unit
    ``tangents``, each segment's tangents scaled by its chord, over the
    parameter range ``domain`` (default: the whole spline). The surface is
    that curve swept over ``-length/2 <= y <= length/2``: the curved face of
    an extruded profile (a lenticular plate's lenslets, a cylinder lens).
    Unlike SplineRevolutionGeometry the curve need not be monotonic in
    anything: any spline the 2D scene traces is accepted.

    Intersection. A ray o + t d meets the surface where its trace on the
    (x, z) plane meets the curve. Per segment, with the segment's parameter
    u, that is a root of the cubic g(u) = (x(u) - o_x) d_z - (z(u) - o_z) d_x;
    then t = ((P(u) - o) . d) / |d_xz|^2 over the (x, z) components, and the
    hit counts if t > eps and |o_y + t d_y| <= length/2. Roots are bracketed
    by sign changes on SPLINE_BRACKETS equal sub-intervals of each segment,
    after a test of the segment's Bezier hull, and refined by
    SPLINE_HALVINGS bisections. As for the surface of revolution, a ray
    tangent to the curve within one sub-interval passes. A ray along y
    (d_xz = 0) runs parallel to the surface and never meets it. The normal
    is exact: the curve's tangent turned in the (x, z) plane, with no y
    component.

    Orientation. n_geom is the tangent (dx/du, dz/du) turned to
    (-dz/du, 0, dx/du); with ``flip`` it is turned the other way. The
    bridge sets ``flip`` from the profile's stored outward normals, so that
    n_geom points into the solid (material_back), like every other face.

    Why a FinitePlaneGeometry subclass. As for PolygonPlaneGeometry (module
    docstring): the backends lower geometry by class and never read the
    parameters to intersect. The placeholder is the rectangle 2 max|x| by
    ``length``, and bounding_box() is this class's own (the Bezier hulls of
    the segments times the length). NumPy only, forward only.

    Attributes:
        length: The extent along local y.
        flip: Whether n_geom is turned to the right of the tangent.
    """

    def __init__(self, points: Sequence[Tuple[float, float]], tangents: Sequence[Tuple[float, float]],
                 length: float, domain: Optional[Tuple[float, float]] = None, flip: bool = False) -> None:
        pts = np.asarray(points, dtype=float)
        tans = np.asarray(tangents, dtype=float)
        n = pts.shape[0]
        if pts.ndim != 2 or pts.shape[1] != 2 or n < 2 or tans.shape != pts.shape:
            raise ValueError("an extruded spline needs at least 2 (x, z) points and one tangent per point.")
        if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(tans))):
            raise ValueError("an extruded spline's points and tangents must be finite.")
        if not length > 0.0:
            raise ValueError(f"an extruded spline needs a positive length, got {length!r}.")
        self._pts = pts
        self._tans = tans / np.linalg.norm(tans, axis=1, keepdims=True)
        lo, hi = (0.0, float(n - 1)) if domain is None else (float(domain[0]), float(domain[1]))
        lo, hi = min(lo, hi), max(lo, hi)
        if not (0.0 <= lo < hi <= n - 1):
            raise ValueError(f"spline domain must lie in [0, {n - 1}] and not be empty, got {domain!r}.")
        self.length = float(length)
        self.flip = bool(flip)
        self._segments = []                           # (u0, u1, coefficients, Bezier hull)
        for k in range(int(math.floor(lo)), int(math.ceil(hi))):
            u0, u1 = max(lo - k, 0.0), min(hi - k, 1.0)
            if u1 <= u0:
                continue
            p0, p1 = pts[k], pts[k + 1]
            h = float(np.linalg.norm(p1 - p0))
            if h == 0.0:
                raise ValueError(f"spline points {k} and {k + 1} coincide.")
            m0, m1 = self._tans[k] * h, self._tans[k + 1] * h
            coef = (p0, m0, -3 * p0 - 2 * m0 + 3 * p1 - m1, 2 * p0 + m0 - 2 * p1 + m1)
            hull = np.array([p0, p0 + m0 / 3.0, p1 - m1 / 3.0, p1])
            self._segments.append((u0, u1, coef, hull))
        xs = np.concatenate([seg[3][:, 0] for seg in self._segments])
        super().__init__(width=2.0 * float(np.max(np.abs(xs))) or 1.0, height=self.length)

    @staticmethod
    def _eval(coef, u):
        """(x, z, dx/du, dz/du) of one segment at parameters ``u`` (any shape)."""
        a, b, c, d = coef
        u = np.asarray(u, dtype=float)
        x = a[0] + u * (b[0] + u * (c[0] + u * d[0]))
        z = a[1] + u * (b[1] + u * (c[1] + u * d[1]))
        dx = b[0] + u * (2 * c[0] + 3 * u * d[0])
        dz = b[1] + u * (2 * c[1] + 3 * u * d[1])
        return x, z, dx, dz

    def curve_at(self, samples: int = 8):
        """Points (x, z) and unit n_geom (n_x, n_z) along the curve, ``samples``
        per segment: for checking the surface against a profile's samples."""
        out_p, out_n = [], []
        for u0, u1, coef, _ in self._segments:
            u = np.linspace(u0, u1, samples, endpoint=False)
            x, z, dx, dz = self._eval(coef, u)
            out_p.append(np.stack([x, z], axis=1))
            out_n.append(self._turn(dx, dz))
        u0, u1, coef, _ = self._segments[-1]
        x, z, dx, dz = self._eval(coef, np.array([u1]))
        out_p.append(np.stack([x, z], axis=1))
        out_n.append(self._turn(dx, dz))
        return np.concatenate(out_p), np.concatenate(out_n)

    def _turn(self, dx, dz):
        sign = -1.0 if self.flip else 1.0
        length = np.hypot(dx, dz)
        return np.stack([-sign * dz / length, sign * dx / length], axis=1)

    def bounding_box(self, transform):
        from optiland.nonsequential.components.geometry.base import AABB  # noqa: PLC0415

        t_vec = np.array(transform[0], dtype=float)
        rot = np.array(transform[1], dtype=float)
        hull = np.concatenate([seg[3] for seg in self._segments])
        half = self.length / 2.0
        corners = np.array([[x, y, z] for x in (hull[:, 0].min(), hull[:, 0].max())
                            for y in (-half, half) for z in (hull[:, 1].min(), hull[:, 1].max())])
        world = corners @ rot.T + t_vec
        return AABB(world.min(axis=0), world.max(axis=0))

    def ray_intersect(self, origins, directions, eps=None):
        o = np.asarray(origins, dtype=float)
        d = np.asarray(directions, dtype=float)
        count = o.shape[0]
        eps_arr = np.broadcast_to(np.asarray(1e-9 if eps is None else eps, dtype=float), (count,))
        eps_arr = np.maximum(eps_arr, SPLINE_SELF_HIT * np.maximum(1.0, np.abs(o).max(axis=1) if count else 1.0))
        ox, oy, oz = o[:, 0], o[:, 1], o[:, 2]
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        d2 = dx * dx + dz * dz
        moving = d2 > 1e-24
        safe_d2 = np.where(moving, d2, 1.0)
        half = self.length / 2.0
        y_tol = 1e-12 * max(1.0, half)
        best_t = np.full(count, np.inf)
        best_seg = np.full(count, -1)
        best_u = np.zeros(count)
        steps = np.arange(SPLINE_BRACKETS + 1) / SPLINE_BRACKETS

        def g(rays, u, coef):
            x, z, _, _ = self._eval(coef, u)
            return (x - ox[rays]) * dz[rays] - (z - oz[rays]) * dx[rays]

        for seg_i, (u0, u1, coef, hull) in enumerate(self._segments):
            # The hull test: the (x, z) trace meets the hull's box at some t > eps.
            lo_b, hi_b = hull.min(axis=0), hull.max(axis=0)
            t_from, t_to = eps_arr.copy(), np.full(count, np.inf)
            for o_c, d_c, lo_c, hi_c in ((ox, dx, lo_b[0], hi_b[0]), (oz, dz, lo_b[1], hi_b[1])):
                flat = np.abs(d_c) < 1e-300
                with np.errstate(divide="ignore", invalid="ignore"):
                    ta, tb = (lo_c - o_c) / d_c, (hi_c - o_c) / d_c
                inside = (o_c >= lo_c) & (o_c <= hi_c)
                t_from = np.maximum(t_from, np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb)))
                t_to = np.minimum(t_to, np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb)))
            cand = np.nonzero(moving & (t_from <= t_to * (1 + 1e-12) + 1e-12))[0]
            if cand.size == 0:
                continue
            us = u0 + (u1 - u0) * steps
            xs, zs, _, _ = self._eval(coef, us)
            # A segment's ends that are knots are the knots themselves, not the cubic's rounding of them: the
            # two segments meeting at a knot then agree on its sign, and a ray through the knot is bracketed.
            if u0 == 0.0:
                xs[0], zs[0] = hull[0]
            if u1 == 1.0:
                xs[-1], zs[-1] = hull[3]
            vals = (xs[None, :] - ox[cand, None]) * dz[cand, None] - (zs[None, :] - oz[cand, None]) * dx[cand, None]
            rays, lo_u, hi_u = _brackets(cand, vals, us)
            if rays.size == 0:
                continue
            u = _bisect(lambda rr, uu: g(rr, uu, coef), rays, lo_u, hi_u)
            x, z, _, _ = self._eval(coef, u)
            t = ((x - ox[rays]) * dx[rays] + (z - oz[rays]) * dz[rays]) / safe_d2[rays]
            ok = (t > eps_arr[rays]) & (np.abs(oy[rays] + t * dy[rays]) <= half + y_tol)
            rays, u, t = rays[ok], u[ok], t[ok]
            order = np.lexsort((t, rays))              # each ray's nearest root first
            rays, u, t = rays[order], u[order], t[order]
            first = np.r_[True, rays[1:] != rays[:-1]] if rays.size else np.zeros(0, dtype=bool)
            rays, u, t = rays[first], u[first], t[first]
            better = t < best_t[rays]
            rays, u, t = rays[better], u[better], t[better]
            best_t[rays], best_seg[rays], best_u[rays] = t, seg_i, u

        hit = np.isfinite(best_t)
        normals_geom = np.zeros((count, 3))
        normals_geom[:, 2] = 1.0
        for seg_i, (_, _, coef, _) in enumerate(self._segments):
            sel = best_seg == seg_i
            if not np.any(sel):
                continue
            _, _, tx, tz = self._eval(coef, best_u[sel])
            nrm = self._turn(tx, tz)
            normals_geom[sel, 0], normals_geom[sel, 2] = nrm[:, 0], nrm[:, 1]
        facing = np.sum(d * normals_geom, axis=1, keepdims=True) > 0.0
        normals = np.where(facing, -normals_geom, normals_geom)
        return np.where(hit, best_t, np.inf), normals, hit, normals_geom


#: Samples along a ray's stretch through a B-spline surface's box, before the
#: knot spans add theirs (BSplineSurfaceGeometry).
BSPLINE_SAMPLES = 16
#: Samples added per knot span the ray's trace crosses, in x and in y.
BSPLINE_SAMPLES_PER_SPAN = 4
#: A trimmed B-spline face: how many roots outside the trim a ray may pass
#: over before it is taken to miss (the face's extension crossed and recrossed).
TRIM_PASSES = 8


def _bspline_span(t: np.ndarray, p: int, x: np.ndarray) -> np.ndarray:
    """The knot span k (t[k] <= x < t[k + 1], the last one closed) of each ``x``."""
    return np.clip(np.searchsorted(t, x, side="right") - 1, p, len(t) - p - 2)


def _bspline_local(t: np.ndarray, p: int, x: np.ndarray):
    """The p + 1 nonzero basis functions at each ``x``: (first index (N,),
    values (N, p + 1)), The NURBS Book's A2.2, vectorised. Cheaper than the
    dense basis when the surface has many spans."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    k = _bspline_span(t, p, x)
    return k - p, _bspline_local_values(t, p, x, k)


def _bspline_local_values(t: np.ndarray, p: int, x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """A2.2 at the given spans: the degree-p functions k - p .. k, (N, p + 1)."""
    values = np.ones((x.size, 1))
    left = np.zeros((x.size, p + 1))
    right = np.zeros((x.size, p + 1))
    for j in range(1, p + 1):
        left[:, j] = x - t[k + 1 - j]
        right[:, j] = t[k + j] - x
        saved = np.zeros(x.size)
        new = np.empty((x.size, j + 1))
        for r in range(j):
            temp = values[:, r] / (right[:, r + 1] + left[:, j - r])
            new[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        new[:, j] = saved
        values = new
    return values


def _bspline_local_derivs(t: np.ndarray, p: int, x: np.ndarray, nd: int):
    """The p + 1 nonzero basis functions at each ``x`` and their derivatives up
    to order ``nd``: (first index (N,), values (N, nd + 1, p + 1)). Order r is
    the degree p - r functions of the span, raised r times by
    N'_i,m = m / (t_i+m - t_i) N_i,m-1 - m / (t_i+m+1 - t_i+1) N_i+1,m-1."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    k = _bspline_span(t, p, x)
    out = np.zeros((x.size, nd + 1, p + 1))
    for r in range(min(nd, p) + 1):
        d = np.zeros((x.size, p + 2))
        d[:, r:p + 1] = _bspline_local_values(t, p - r, x, k)     # functions k - (p - r) .. k
        for m in range(p - r + 1, p + 1):
            new = np.zeros_like(d)
            for col in range(p + 1):
                i = k - p + col
                a, b = t[i + m] - t[i], t[i + m + 1] - t[i + 1]
                new[:, col] = (np.where(a != 0.0, m / np.where(a != 0.0, a, 1.0), 0.0) * d[:, col]
                               - np.where(b != 0.0, m / np.where(b != 0.0, b, 1.0), 0.0) * d[:, col + 1])
            d = new
        out[:, r] = d[:, :p + 1]
    return k - p, out


def _is_tensor(value) -> bool:
    return type(value).__module__.split(".")[0] == "torch"


def _like(values: np.ndarray, ref):
    """``values`` as an array of the same kind as ``ref``: a NumPy array, or a
    tensor of ``ref``'s dtype and device, outside any autograd graph."""
    return ref.new_tensor(values) if _is_tensor(ref) else values


class BSplineSurfaceGeometry(FinitePlaneGeometry):
    """A height field z = S(x, y), a tensor-product B-spline over a rectangle, in the local frame.

    The surface is the library's ``optical_elements.freeform.BSplineSurface``,
    read from its dict (``from_dict``):
    S(x, y) = sum_ij c_ij N_i,p(x) N_j,q(y) on clamped knots, over
    [x0, x1] x [y0, y1], the knots' ranges.

    Intersection (C-BRIDGE-20). A ray o + t d meets the surface where
    f(t) = o_z + t d_z - S(o_x + t d_x, o_y + t d_y) = 0, with (x, y) in the
    rectangle. The ray's stretch through the box [x0, x1] x [y0, y1] x
    [min c, max c] (the surface lies in it, by the convex-hull property) is
    sampled at BSPLINE_SAMPLES points plus BSPLINE_SAMPLES_PER_SPAN per knot
    span its trace on (x, y) crosses there, in x and in y (rays grouped by
    that count, each group sampled at its largest); the first sign change is bisected SPLINE_HALVINGS times, in
    NumPy, detached. Two roots between neighbouring samples (a ray grazing the
    surface) are not seen: a grazing ray passes.

    Trim. With ``trim`` (a simple polygon of (x, y) points, inside the
    rectangle) the face is the surface over the polygon only: a root whose
    (x, y) is outside it is passed over and the search goes on beyond it (up
    to TRIM_PASSES roots), and the box above is the polygon's bounds. Two
    trimmed height fields over one outline, meeting on it, close a lens.

    Gradients. The heights may be a backend tensor (``requires_grad``). The
    bisected root t0 is then followed by one Newton step in Optiland's
    backend, t = t0 - f(t0) / f'(t0), where f(t0) carries the graph: the
    heights through S(x0, y0), and the ray's origin and direction through
    the first-order terms S_x (x - x0) + S_y (y - y0), with (x0, y0) the
    detached root. Its value is t0 to round-off; its derivative is the
    implicit-function theorem's, exact at the root. The normal is built the
    same way, from S_x and S_y at the root carried to the hit by the second
    derivatives. Under NumpyBackend every array is NumPy.

    Orientation. n_geom is (-S_x, -S_y, 1) / |.|, towards +z; with ``flip``
    it is turned to -z. A solid sets ``flip`` so n_geom points into it.

    Why a FinitePlaneGeometry subclass. As for PolygonPlaneGeometry (module
    docstring): the lowering recognises geometry by class and never reads
    the parameters to intersect; the placeholder is the rectangle about the
    local origin covering the domain, and bounding_box() is this class's
    own (the domain times the heights' range).

    Attributes:
        knots_x, knots_y: The clamped knot vectors (NumPy).
        degree: (p, q).
        heights: The control heights, NumPy or a backend tensor.
        domain: ((x0, x1), (y0, y1)).
        flip: Whether n_geom points to -z.
        trim: The trim outline (m, 2), or None.
    """

    def __init__(self, knots_x, knots_y, heights, degree: Tuple[int, int] = (3, 3), flip: bool = False,
                 trim=None) -> None:
        p, q = (int(v) for v in degree)
        tx, ty = np.asarray(knots_x, dtype=float), np.asarray(knots_y, dtype=float)
        for t, k, axis in ((tx, p, "x"), (ty, q, "y")):
            if k < 1 or t.ndim != 1 or len(t) < 2 * k + 2 or np.any(np.diff(t) < 0.0) or t[-1] <= t[0] \
                    or np.any(t[:k + 1] != t[0]) or np.any(t[-k - 1:] != t[-1]):
                raise ValueError(f"the {axis} knots must be clamped and non-decreasing for degree {k}.")
        shape = (len(tx) - p - 1, len(ty) - q - 1)
        c = heights if _is_tensor(heights) else np.asarray(heights, dtype=float)
        if tuple(c.shape) != shape:
            raise ValueError(f"the knots and degrees need {shape} control heights, got {tuple(c.shape)}.")
        self.knots_x, self.knots_y, self.degree, self.heights = tx, ty, (p, q), c
        self.flip = bool(flip)
        self.domain = ((float(tx[0]), float(tx[-1])), (float(ty[0]), float(ty[-1])))
        self._breaks = (np.unique(tx), np.unique(ty))
        self.trim, self._trim_polygon = None, None
        if trim is not None:
            import shapely  # noqa: PLC0415

            outline = np.asarray(trim, dtype=float)
            polygon = shapely.Polygon(outline) if outline.ndim == 2 and outline.shape[1] == 2 and len(outline) >= 3 \
                else None
            if polygon is None or not polygon.is_valid or polygon.area <= 0.0:
                raise ValueError("the trim must be a simple polygon of at least three (x, y) points.")
            (bx0, by0, bx1, by1), (dx0, dx1), (dy0, dy1) = polygon.bounds, *self.domain
            tol = 1e-9 * max(1.0, abs(dx0), abs(dx1), abs(dy0), abs(dy1))
            if bx0 < dx0 - tol or bx1 > dx1 + tol or by0 < dy0 - tol or by1 > dy1 + tol:
                raise ValueError(f"the trim {polygon.bounds} leaves the surface's rectangle {self.domain}.")
            shapely.prepare(polygon)
            self.trim, self._trim_polygon = outline, polygon
        super().__init__(width=2.0 * max(abs(tx[0]), abs(tx[-1])), height=2.0 * max(abs(ty[0]), abs(ty[-1])))

    @classmethod
    def from_dict(cls, d, heights=None, flip: bool = False, trim=None) -> "BSplineSurfaceGeometry":
        """From the library's dict (``BSplineSurface.to_dict``); ``heights``, if
        given (a tensor to optimise), replaces the dict's."""
        if d.get("type") != "bspline_sag":
            raise ValueError(f"not a 'bspline_sag' surface: type {d.get('type')!r}.")
        return cls(d["knots_x"], d["knots_y"], d["heights"] if heights is None else heights,
                   tuple(d["degree"]), flip=flip, trim=trim)

    def _xy_box(self):
        """The (x, y) box a hit can be in: the rectangle, or the trim's bounds."""
        if self._trim_polygon is None:
            return self.domain
        bx0, by0, bx1, by1 = self._trim_polygon.bounds
        return (bx0, bx1), (by0, by1)

    def in_trim(self, x, y) -> np.ndarray:
        """Whether (x, y) is on the face: inside the trim or on its outline (everywhere when untrimmed)."""
        x, y = np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(y, dtype=float))
        if self._trim_polygon is None:
            return np.ones(np.broadcast(x, y).shape, dtype=bool)
        import shapely  # noqa: PLC0415

        return shapely.intersects_xy(self._trim_polygon, x, y)

    def _heights_np(self) -> np.ndarray:
        from optiland.backend.utils import to_numpy  # noqa: PLC0415

        return np.asarray(to_numpy(self.heights.detach() if _is_tensor(self.heights) else self.heights),
                          dtype=float)

    def sag(self, x, y, dx: int = 0, dy: int = 0) -> np.ndarray:
        """S or a partial derivative at (x, y), NumPy, detached; points clipped to the domain."""
        (x0, x1), (y0, y1) = self.domain
        x = np.clip(np.atleast_1d(np.asarray(x, dtype=float)), x0, x1)
        y = np.clip(np.atleast_1d(np.asarray(y, dtype=float)), y0, y1)
        p, q = self.degree
        if dx == 0 and dy == 0:
            ix, vx = _bspline_local(self.knots_x, p, x)
            iy, vy = _bspline_local(self.knots_y, q, y)
        else:
            ix, vx = _bspline_local_derivs(self.knots_x, p, x, dx)
            iy, vy = _bspline_local_derivs(self.knots_y, q, y, dy)
            vx, vy = vx[:, dx], vy[:, dy]
        return np.einsum("ka,kab,kb->k", vx, self._block(self._heights_np(), ix, iy), vy)

    def _block(self, heights, ix, iy):
        """Each point's (p + 1) x (q + 1) control heights (indexing a tensor keeps its graph)."""
        p, q = self.degree
        return heights[(ix[:, None, None] + np.arange(p + 1)[None, :, None]),
                       (iy[:, None, None] + np.arange(q + 1)[None, None, :])]

    def bounding_box(self, transform):
        from optiland.nonsequential.components.geometry.base import AABB  # noqa: PLC0415

        t_vec = np.array(transform[0], dtype=float)
        rot = np.array(transform[1], dtype=float)
        c = self._heights_np()
        (x0, x1), (y0, y1) = self._xy_box()
        corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (c.min(), c.max())])
        world = corners @ rot.T + t_vec
        return AABB(world.min(axis=0), world.max(axis=0))

    def _first_roots(self, f, o, d, cand, t_from, t_to):
        """(rays, t): each candidate ray's first root on [t_from, t_to], those that have one."""
        # Samples per ray: BSPLINE_SAMPLES, and BSPLINE_SAMPLES_PER_SPAN per knot span its trace crosses,
        # rounded up to a power of two so that rays sampled alike are evaluated together.
        crossed = np.ones(cand.size, dtype=int)
        for axis, breaks in enumerate(self._breaks):
            ends = o[cand, axis][:, None] + np.stack([t_from[cand], t_to[cand]], axis=1) * d[cand, axis][:, None]
            idx = np.searchsorted(breaks, ends)
            crossed += np.abs(idx[:, 1] - idx[:, 0])
        need = BSPLINE_SAMPLES + BSPLINE_SAMPLES_PER_SPAN * crossed
        group = 2 ** np.ceil(np.log2(np.maximum(need, 2))).astype(int)
        found_rays, found_lo, found_hi, found_f = [], [], [], []
        for size in np.unique(group):
            sub = cand[group == size]
            steps = np.linspace(0.0, 1.0, int(size))
            ts = t_from[sub, None] + (t_to - t_from)[sub, None] * steps[None, :]
            vals = f(np.repeat(sub, steps.size), ts.ravel()).reshape(ts.shape)
            change = (vals[:, :-1] * vals[:, 1:] <= 0.0)
            has = change.any(axis=1)
            k = np.argmax(change, axis=1)[has]
            found_rays.append(sub[has])
            found_lo.append(ts[has, k])
            found_hi.append(ts[has, k + 1])
            found_f.append(vals[has, k])
        rays = np.concatenate(found_rays)
        lo_t, hi_t, f_lo = np.concatenate(found_lo), np.concatenate(found_hi), np.concatenate(found_f)
        for _ in range(SPLINE_HALVINGS):
            mid = 0.5 * (lo_t + hi_t)
            f_mid = f(rays, mid)
            same = (f_mid > 0.0) == (f_lo > 0.0)
            lo_t, f_lo = np.where(same, mid, lo_t), np.where(same, f_mid, f_lo)
            hi_t = np.where(same, hi_t, mid)
        return rays, 0.5 * (lo_t + hi_t)

    def ray_intersect(self, origins, directions, eps=None):
        from optiland.backend.utils import to_numpy  # noqa: PLC0415

        o = np.asarray(to_numpy(origins.detach() if _is_tensor(origins) else origins), dtype=float)
        d = np.asarray(to_numpy(directions.detach() if _is_tensor(directions) else directions), dtype=float)
        count = o.shape[0]
        eps_np = np.asarray(to_numpy(eps.detach() if _is_tensor(eps) else (1e-9 if eps is None else eps)),
                            dtype=float)
        eps_arr = np.broadcast_to(eps_np, (count,))
        c = self._heights_np()
        (bx0, bx1), (by0, by1) = self._xy_box()
        (x0, x1), (y0, y1) = self.domain
        lo = np.array([bx0, by0, c.min()])
        hi = np.array([bx1, by1, c.max()])
        pad = 1e-12 * max(1.0, float(np.max(np.abs(np.concatenate([lo, hi])))))
        lo, hi = lo - pad, hi + pad

        # The ray's stretch through the box, t > eps.
        t_from, t_to = eps_arr.copy(), np.full(count, np.inf)
        for k in range(3):
            flat = np.abs(d[:, k]) < 1e-300
            with np.errstate(divide="ignore", invalid="ignore"):
                ta, tb = (lo[k] - o[:, k]) / d[:, k], (hi[k] - o[:, k]) / d[:, k]
            inside = (o[:, k] >= lo[k]) & (o[:, k] <= hi[k])
            t_from = np.maximum(t_from, np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb)))
            t_to = np.minimum(t_to, np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb)))
        cand = np.nonzero(np.isfinite(t_from) & np.isfinite(t_to) & (t_from <= t_to))[0]

        def f(rays, t):
            x = o[rays, 0] + t * d[rays, 0]
            y = o[rays, 1] + t * d[rays, 1]
            return o[rays, 2] + t * d[rays, 2] - self.sag(x, y)

        t0 = np.zeros(count)
        hit_np = np.zeros(count, dtype=bool)
        # A root outside the trim is passed over: the search goes on from it, up to TRIM_PASSES times.
        for _ in range(TRIM_PASSES if self._trim_polygon is not None else 1):
            if not cand.size:
                break
            rays, root = self._first_roots(f, o, d, cand, t_from, t_to)
            inside = self.in_trim(o[rays, 0] + root * d[rays, 0], o[rays, 1] + root * d[rays, 1])
            ok = inside & (root > eps_arr[rays])
            t0[rays[ok]] = root[ok]
            hit_np[rays[ok]] = True
            again = ~inside
            cand = rays[again]
            t_from = t_from.copy()
            t_from[cand] = root[again] * (1.0 + 1e-12) + 1e-12
            cand = cand[t_from[cand] <= t_to[cand]]

        # One Newton step in the backend, carrying the graph (see the class docstring).
        xr = np.clip(o[:, 0] + t0 * d[:, 0], x0, x1)
        yr = np.clip(o[:, 1] + t0 * d[:, 1], y0, y1)
        ix, bx = _bspline_local_derivs(self.knots_x, self.degree[0], xr, 2)
        iy, by = _bspline_local_derivs(self.knots_y, self.degree[1], yr, 2)
        block_np = self._block(c, ix, iy)

        def s_np(i, j):
            return np.einsum("ka,kab,kb->k", bx[:, i], block_np, by[:, j])

        sx, sy = s_np(1, 0), s_np(0, 1)
        sxx, sxy, syy = s_np(2, 0), s_np(1, 1), s_np(0, 2)
        heights = self.heights
        if _is_tensor(heights) or _is_tensor(origins):
            ref = origins if _is_tensor(origins) else heights
            heights = heights.to(ref.dtype) if _is_tensor(heights) else _like(heights, ref)
        else:
            ref = o
            origins, directions = o, d

        block = self._block(heights, ix, iy)

        def s_graph(i, j):
            if _is_tensor(ref):
                return ((_like(bx[:, i], ref)[:, :, None] * block).sum(axis=1) * _like(by[:, j], ref)).sum(axis=1)
            return np.einsum("ka,kab,kb->k", bx[:, i], block, by[:, j])

        ox, oy, oz = origins[:, 0], origins[:, 1], origins[:, 2]
        dx_, dy_, dz_ = directions[:, 0], directions[:, 1], directions[:, 2]
        t0_b = _like(t0, ref)
        xg, yg, zg = ox + t0_b * dx_, oy + t0_b * dy_, oz + t0_b * dz_
        f0 = zg - (s_graph(0, 0) + _like(sx, ref) * (xg - _like(xr, ref)) + _like(sy, ref) * (yg - _like(yr, ref)))
        fprime = d[:, 2] - sx * d[:, 0] - sy * d[:, 1]
        fprime = np.where(hit_np & (np.abs(fprime) > 1e-300), fprime, 1.0)
        t = t0_b - f0 / _like(fprime, ref)
        xt, yt = ox + t * dx_, oy + t * dy_
        gx = s_graph(1, 0) + _like(sxx, ref) * (xt - _like(xr, ref)) + _like(sxy, ref) * (yt - _like(yr, ref))
        gy = s_graph(0, 1) + _like(sxy, ref) * (xt - _like(xr, ref)) + _like(syy, ref) * (yt - _like(yr, ref))
        sign = -1.0 if self.flip else 1.0
        if _is_tensor(ref):
            import torch  # noqa: PLC0415

            n = torch.stack([-gx, -gy, torch.ones_like(gx)], dim=1)
            n_geom = sign * n / torch.linalg.norm(n, dim=1, keepdim=True)
            hit = torch.as_tensor(hit_np, device=ref.device)
            t_out = torch.where(hit, t, torch.full_like(t, float("inf")))
            up = torch.zeros_like(n_geom)
            up[:, 2] = 1.0
            n_geom = torch.where(hit[:, None], n_geom, up)
            facing = (directions * n_geom).sum(dim=1, keepdim=True) > 0.0
            normals = torch.where(facing, -n_geom, n_geom)
            return t_out, normals, hit, n_geom
        n = np.stack([-gx, -gy, np.ones_like(gx)], axis=1)
        n_geom = sign * n / np.linalg.norm(n, axis=1, keepdims=True)
        n_geom = np.where(hit_np[:, None], n_geom, np.array([0.0, 0.0, 1.0]))
        facing = np.sum(d * n_geom, axis=1, keepdims=True) > 0.0
        normals = np.where(facing, -n_geom, n_geom)
        return np.where(hit_np, t, np.inf), normals, hit_np, n_geom


def _brackets(rays, vals, us):
    """Sign changes of ``vals`` (rays x samples, NaN where undefined) between
    neighbouring samples ``us``: (ray, u_lo, u_hi) per bracket."""
    left, right = vals[:, :-1], vals[:, 1:]
    with np.errstate(invalid="ignore"):
        change = (left * right <= 0.0) & np.isfinite(left) & np.isfinite(right)
    rows, cols = np.nonzero(change)
    return rays[rows], us[cols], us[cols + 1]


def _bisect(fn, rays, lo, hi):
    """A root of ``fn(rays, u)`` in each bracket [lo, hi] (a sign change). A bracket that starts on a root (a
    ray through a knot: the value there is exactly zero) returns it: halving would read zero as one side and
    walk away from it."""
    start, f_lo = lo, fn(rays, lo)
    on_root = f_lo == 0.0
    for _ in range(SPLINE_HALVINGS):
        mid = 0.5 * (lo + hi)
        f_mid = fn(rays, mid)
        same = (f_mid > 0.0) == (f_lo > 0.0)
        lo, f_lo = np.where(same, mid, lo), np.where(same, f_mid, f_lo)
        hi = np.where(same, hi, mid)
    return np.where(on_root, start, 0.5 * (lo + hi))


__all__ = [
    "PolygonPlaneGeometry", "CutConicGeometry", "SplineRevolutionGeometry", "AsphereRevolutionGeometry",
    "ExtrudedSplineGeometry", "BSplineSurfaceGeometry",
]
