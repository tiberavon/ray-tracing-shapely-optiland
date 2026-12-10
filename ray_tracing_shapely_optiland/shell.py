"""
Python-specific module: shell -- the shell mixer's dome of cells as a glass solid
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
SHELL -- the 3D shell mixer as a glass solid (C-KOH-08)
===============================================================================
``ShellDomeSolid`` closes a `ray_tracing_shapely...freeform.ShellDome` with three faces: its INNER and
OUTER faces, exact, each one surface however many cells it has, and its FOOT, the cone from the
emitter's middle they both end on.

A ray may come at a face from either side, and more than once (a reflection inside the dome), so a face
is met by marching: between the two spheres that hold it, the face's level function
(`ShellDome.level`) is sampled, each change of sign is closed by bisection, and the root is polished by
Newton's method. A ray that cuts a face twice between two samples is not seen to cut it.

As for the bridge's other geometries, the faces subclass Optiland's `ConicGeometry` because a scene is
lowered by class; the conic's parameters are placeholders. NumPy only.
===============================================================================
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import VACUUM
from optiland.nonsequential.components.compound import CompoundComponent
from optiland.nonsequential.components.geometry.analytic.conic import ConicGeometry
from optiland.nonsequential.components.refractive import RefractiveComponent

#: Samples of a face's level along each stretch of a ray.
MARCH = 24
_BISECTIONS, _NEWTON = 10, 5
#: A hit nearer than this (relative) is the point the ray left.
_SELF = 1e-9
FACES = ("INNER", "OUTER", "FOOT")


class _DomePart(ConicGeometry):
    """One face of a dome, in the dome's frame."""

    def __init__(self, dome: Any, bound: float) -> None:
        self.dome, self.bound = dome, bound
        super().__init__(math.inf, 0.0, bound)

    def bounding_box(self, transform):
        from optiland.nonsequential.components.geometry.base import AABB  # noqa: PLC0415
        t, rot, b = np.array(transform[0], dtype=float), np.array(transform[1], dtype=float), self.bound
        world = np.array([[x, y, z] for x in (-b, b) for y in (-b, b) for z in (0.0, b)]) @ rot.T + t
        return AABB(world.min(axis=0), world.max(axis=0))

    def _hit(self, o: np.ndarray, d: np.ndarray, eps: np.ndarray):
        """(t, into-the-glass normal) per ray, t inf for none."""
        raise NotImplementedError

    def ray_intersect(self, origins, directions, eps=None):
        o, d = np.asarray(origins, dtype=float), np.asarray(directions, dtype=float)
        n = len(o)
        near = np.broadcast_to(np.asarray(1e-9 if eps is None else eps, dtype=float), (n,))
        near = np.maximum(near, _SELF * np.maximum(1.0, np.abs(o).max(axis=1, initial=0.0)))
        t, geom = np.full(n, np.inf), np.tile([0.0, 0.0, 1.0], (n, 1))
        # only rays that come within the bound
        b = np.sum(o * d, axis=1)
        go = np.flatnonzero(b * b - np.sum(o * o, axis=1) + self.bound ** 2 > 0.0)
        if len(go):
            t[go], found = self._hit(o[go], d[go], near[go])
            geom[go] = np.where(np.isfinite(t[go])[:, None], found, geom[go])
        facing = np.sum(d * geom, axis=1, keepdims=True) > 0.0
        return t, np.where(facing, -geom, geom), np.isfinite(t), geom


class DomeFaceGeometry(_DomePart):
    """A dome's inner or outer face.

    Args:
        dome: The `ShellDome`.
        face: ``"inner"`` or ``"outer"``.
    """

    def __init__(self, dome: Any, face: str) -> None:
        self.face = face
        theta, phi = np.meshgrid(np.linspace(0.0, dome.foot, 120), np.linspace(0.0, 2.0 * math.pi, 240))
        u = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1).reshape(-1, 3)
        r = dome.radius(face, u)[0]
        pad = 0.2 * (np.ptp(r) + 1e-3 * r.max())
        self.low = float(r.min() - pad)
        super().__init__(dome, float(r.max() + pad))

    def _hit(self, o, d, eps):
        n = len(o)
        b, c = np.sum(o * d, axis=1), np.sum(o * o, axis=1)
        far, core = np.sqrt(b * b - c + self.bound ** 2), b * b - c + self.low ** 2
        cut = np.sqrt(np.maximum(core, 0.0))                    # 0: the ray passes outside the inner sphere
        lo = np.concatenate([np.maximum(-b - far, eps), np.maximum(-b + cut, eps)])
        hi = np.concatenate([-b - cut, -b + far])
        ray = np.tile(np.arange(n), 2)
        live = hi > lo
        ray, lo, hi = ray[live], lo[live], hi[live]
        if not len(ray):
            return np.full(n, np.inf), np.zeros((n, 3))
        s = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, MARCH + 1)

        def level(r, t):
            return self.dome.level(self.face, o[r] + t[:, None] * d[r])

        f = level(np.repeat(ray, MARCH + 1), s.ravel())[0].reshape(s.shape)
        row, col = np.nonzero((f[:, :-1] > 0.0) != (f[:, 1:] > 0.0))
        r, a, e, fa = ray[row], s[row, col], s[row, col + 1], f[row, col] > 0.0
        for _ in range(_BISECTIONS):
            m = 0.5 * (a + e)
            same = (level(r, m)[0] > 0.0) == fa
            a, e = np.where(same, m, a), np.where(same, e, m)
        t = 0.5 * (a + e)
        for _ in range(_NEWTON):
            v, g, _ = level(r, t)
            slope = np.sum(g * d[r], axis=1)
            t = np.clip(t - v / np.where(slope == 0.0, np.inf, slope), a, e)
        p = o[r] + t[:, None] * d[r]
        ok = (t > eps[r]) & self.dome.over(p)
        g = level(r, t)[1]
        best, normal = np.full(n, np.inf), np.zeros((n, 3))
        for k in np.flatnonzero(ok)[np.argsort(-t[ok])]:        # the nearest last, so it stays
            best[r[k]], normal[r[k]] = t[k], -g[k] / np.linalg.norm(g[k])
        return best, normal


class DomeFootGeometry(_DomePart):
    """A dome's foot: the cone between its two faces."""

    def __init__(self, dome: Any, bound: float) -> None:
        super().__init__(dome, bound)

    def _hit(self, o, d, eps):
        k2, best, normal = math.tan(self.dome.foot) ** 2, np.full(len(o), np.inf), np.zeros((len(o), 3))
        w = np.array([1.0, 1.0, -k2])                           # x^2 + y^2 - k2 z^2 = 0
        a, b, c = (d * d * w).sum(axis=1), (o * d * w).sum(axis=1), (o * o * w).sum(axis=1)
        root = np.sqrt(np.where(b * b - a * c >= 0.0, b * b - a * c, np.nan))
        # both roots, neither by a difference of near numbers
        q = -(b + np.where(b >= 0.0, root, -root))
        with np.errstate(divide="ignore", invalid="ignore"):
            roots = (q / a, c / q)
        for t in roots:
            ok = np.flatnonzero(np.isfinite(t) & (t > eps) & (t < best))
            p = o[ok] + t[ok, None] * d[ok]
            up = p[:, 2] > 0.0
            ok, p = ok[up], p[up]
            glass = (self.dome.level("inner", p)[0] < 0.0) & (self.dome.level("outer", p)[0] < 0.0)
            ok, p = ok[glass], p[glass]
            best[ok] = t[ok]
            rho = np.hypot(p[:, 0], p[:, 1])
            s, z = math.sin(self.dome.foot), math.cos(self.dome.foot)
            normal[ok] = np.stack([-z * p[:, 0] / rho, -z * p[:, 1] / rho, np.full(len(p), s)], axis=1)
        return best, normal


class ShellDomeSolid(CompoundComponent):
    """A glass dome. Register it with the scene's component registry.

    Args:
        name: Registry name; the faces are ``<name>.INNER``, ``.OUTER`` and ``.FOOT``.
        dome: The `ShellDome`.
        interior_material: NSQMaterial of the glass; None: the dome's index.
        cs: Where it stands: the emitter's middle, the axis along its z. None: the world's.
        coating: An Optiland coating on every face, in place of the Fresnel split.
    """

    def __init__(self, name: str, dome: Any, interior_material: Any = None, *,
                 cs: Optional[CoordinateSystem] = None, coating: Any = None) -> None:
        from optiland.materials.ideal import IdealMaterial  # noqa: PLC0415
        from optiland.nonsequential import NSQMaterial  # noqa: PLC0415
        self._name, self.dome = name, dome
        glass = NSQMaterial(IdealMaterial(n=dome.n)) if interior_material is None else interior_material
        outer = DomeFaceGeometry(dome, "outer")
        parts = (DomeFaceGeometry(dome, "inner"), outer, DomeFootGeometry(dome, outer.bound))
        self._faces = {k: RefractiveComponent(CoordinateSystem(), g, material_front=VACUUM, material_back=glass,
                                              name=f"{name}.{k}", coating=coating) for k, g in zip(FACES, parts)}
        self._cs = CoordinateSystem() if cs is None else cs
        if cs is not None:
            for face in self.surfaces:
                face.cs.reference_cs = cs

    @property
    def name(self) -> str:
        return self._name

    @property
    def surfaces(self):
        return [self._faces[k] for k in FACES]

    @property
    def coordinate_system(self) -> CoordinateSystem:
        return self._cs

    def face(self, label: str):
        """One face by its name in `FACES`."""
        return self._faces[label]


__all__ = ["DomeFaceGeometry", "DomeFootGeometry", "FACES", "ShellDomeSolid"]
