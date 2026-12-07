"""
Python-specific module: sequential_freeform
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
SEQUENTIAL FREEFORM -- exported free-form faces in Optiland's sequential engine
===============================================================================
A system of faces in a fixed order, each a NURBS (``freeform.nurbs_net``,
exact), a Forbes Q2D (``freeform_export.export_forbes_q2d``) or a plane, each
placed at its vertex in the design's own frame, the glass (or a mirror, or
air) after it. ``trace_sequential`` sends given rays through them, in any
direction (a design whose light falls along -z needs no turning over), and
returns where each ray met each face.

**Every hit is checked against its face.** A NURBS solves its intersection on
its patch: a ray meeting the face's plane beyond the patch is pinned to the
patch's edge by the clamp, with no error and no flag, and refracts there as if
the face went on (measured: a tilted beam started too high spread a ±5° spot
from 6e-7 to 0.03). A Forbes surface goes on past its data as a polynomial.
So each hit is held to the face's rectangle (and its ``region``, a trimmed
lens's outline): a ray that leaves one is not ``valid``, and is counted, not
dropped silently (C-BRIDGE-21).

This is a check of exported faces, not a scene: no Fresnel split, no sides,
no shading by one face of another.
===============================================================================
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.rays import RealRays

__all__ = ["SequentialFace", "SequentialTrace", "face_grid", "sequential_system", "trace_sequential"]

_EDGE = 1e-9       # how far past its rectangle a hit may lie (relative to the rectangle's size): round-off


@dataclass(frozen=True)
class SequentialFace:
    """One face of a sequential system.

    Attributes:
        name: Its label. surface: ``Optic.surfaces.add``'s arguments (``surface_type`` included).
        vertex: (x, y, z): where the surface's own origin is placed, in the design's frame.
        material: What is after it: an ``IdealMaterial`` (or index), "air" or "mirror".
        domain: The rectangle ((x0, x1), (y0, y1)) the face covers, in the design's frame; None for no bound.
        region: ``region(x, y) -> bool`` (design frame): the part of the rectangle that is the face.
    """

    name: str
    surface: Dict[str, Any]
    vertex: Tuple[float, float, float]
    material: Any = "air"
    domain: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
    region: Optional[Callable] = None

    @classmethod
    def nurbs(cls, name: str, net: Any, material: Any = "air", region: Optional[Callable] = None
              ) -> "SequentialFace":
        """A face from its ``NurbsNet`` (in design units)."""
        if net.units != "design":
            raise ValueError(f"face {name!r}: a sequential check is in design units, the net is in {net.units}.")
        vx, vy, vz = net.vertex
        (x0, x1), (y0, y1) = net.domain
        return cls(name, {"surface_type": "nurbs", **net.optiland_kwargs()}, (vx, vy, vz), material,
                   ((x0 + vx, x1 + vx), (y0 + vy, y1 + vy)), region)

    @classmethod
    def forbes(cls, name: str, export: Any, domain, material: Any = "air", region: Optional[Callable] = None
               ) -> "SequentialFace":
        """A face from its ``ForbesExport`` ("q2d", in design units), over ``domain`` (the design's rectangle)."""
        if export.kind != "q2d":
            raise ValueError(f"face {name!r}: a free-form system takes a Q2D export, not {export.kind!r}.")
        return cls(name, export.surface_kwargs("design"), tuple(export.vertex), material, domain, region)

    @classmethod
    def plane(cls, name: str, z: float, material: Any = "air", domain=None) -> "SequentialFace":
        """A flat face (a receiver, a plate's flat side) at height ``z``."""
        return cls(name, {"surface_type": "standard"}, (0.0, 0.0, float(z)), material, domain, None)

    def inside(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether hits at (x, y) lie on the face."""
        ok = np.isfinite(x) & np.isfinite(y)
        if self.domain is not None:
            (x0, x1), (y0, y1) = self.domain
            e = _EDGE * max(x1 - x0, y1 - y0)
            ok &= (x >= x0 - e) & (x <= x1 + e) & (y >= y0 - e) & (y <= y1 + e)
        if self.region is not None:
            ok &= np.asarray(self.region(np.where(ok, x, 0.0), np.where(ok, y, 0.0)), bool)
        return ok


def _material(m: Any):
    if isinstance(m, (int, float)):
        return IdealMaterial(n=float(m))
    return m


def sequential_system(faces: Sequence[SequentialFace], start_z: float) -> Optic:
    """The faces as an Optiland sequential system: an object plane at ``start_z``, then the faces in order (the
    first the stop), the last the image surface."""
    if len(faces) < 2:
        raise ValueError("a sequential system needs at least two faces (the last is the image).")
    op = Optic()
    op.surfaces.add(index=0, z=float(start_z))
    for i, f in enumerate(faces, start=1):
        kw = dict(f.surface)
        stype = kw.pop("surface_type", "standard")
        vx, vy, vz = f.vertex
        place = {"z": float(vz)}
        if vx or vy:
            place.update(x=float(vx), y=float(vy))
        op.surfaces.add(index=i, surface_type=stype, material=_material(f.material), is_stop=(i == 1),
                        **place, **kw)
    return op


@dataclass(frozen=True)
class SequentialTrace:
    """Where the rays went.

    Attributes:
        names: The faces' names.
        points: (faces, rays, 3): each ray's hit on each face.
        inside: (faces, rays): whether that hit is on the face (``SequentialFace.inside``).
        valid: (rays,): on every face.
        ends, directions: (rays, 3): the last hit and the direction leaving it.
    """

    names: Tuple[str, ...]
    points: np.ndarray
    inside: np.ndarray
    valid: np.ndarray
    ends: np.ndarray
    directions: np.ndarray

    def left(self) -> Dict[str, int]:
        """How many rays left each face (its first miss)."""
        out, seen = {}, np.zeros(self.valid.shape, bool)
        for name, ok in zip(self.names, self.inside):
            miss = ~ok & ~seen
            out[name] = int(miss.sum())
            seen |= miss
        return out


def trace_sequential(op: Optic, faces: Sequence[SequentialFace], origins, directions,
                     wavelength: float = 0.55) -> SequentialTrace:
    """Trace rays from ``origins`` along unit ``directions`` (design frame, (n, 3) each) through the system."""
    o = np.asarray(origins, dtype=float)
    d = np.asarray(directions, dtype=float)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    n = len(o)
    rays = RealRays(*(be.array(v) for v in (o[:, 0], o[:, 1], o[:, 2], d[:, 0], d[:, 1], d[:, 2], np.ones(n),
                                            np.full(n, float(wavelength)))))
    op.surfaces.trace(rays)
    sg = op.surfaces
    X, Y, Z = (np.asarray(be.to_numpy(a), dtype=float) for a in (sg.x, sg.y, sg.z))
    pts = np.stack([X[1:], Y[1:], Z[1:]], axis=-1)
    inside = np.stack([f.inside(pts[i, :, 0], pts[i, :, 1]) for i, f in enumerate(faces)])
    inside &= np.all(np.isfinite(pts), axis=-1)
    dirs = np.stack([np.asarray(be.to_numpy(a), dtype=float) for a in (rays.L, rays.M, rays.N)], axis=-1)
    return SequentialTrace(tuple(f.name for f in faces), pts, inside, inside.all(axis=0), pts[-1], dirs)


def face_grid(op: Optic, faces: Sequence[SequentialFace], index: int, n: int = 81,
              extent: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None):
    """Face ``index`` of a ``sequential_system`` as a grid of design-frame points, read from the system's own
    geometry (what is traced, not the design): (X, Y, Z), each (n, n), Z NaN off the face (its region).

    Args:
        extent: The rectangle for a face without a domain (a plane).
    """
    f = faces[index]
    rect = f.domain if f.domain is not None else extent
    if rect is None:
        raise ValueError(f"face {f.name!r} has no domain: give an extent.")
    (x0, x1), (y0, y1) = rect
    X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n), indexing="ij")
    vx, vy, vz = f.vertex
    geom = op.surfaces.surfaces[index + 1].geometry
    Z = vz + np.asarray(be.to_numpy(geom.sag(be.array((X - vx).ravel()), be.array((Y - vy).ravel()))),
                        dtype=float).reshape(X.shape)
    if f.region is not None:
        Z = np.where(np.asarray(f.region(X.ravel(), Y.ravel()), bool).reshape(X.shape), Z, np.nan)
    return X, Y, Z
