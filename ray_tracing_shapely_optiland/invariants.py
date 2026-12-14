"""
Python-specific module: invariants -- what a 3D ray keeps inside an optic with a declared generator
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
INVARIANTS -- p3 along an extrusion, h about a revolve's axis, along 3D rays
===============================================================================
A continuous symmetry gives each ray a conserved quantity (Chaves §17.1–17.3):

- **An extrusion** along world y (the bridge's mapping, the section in x–z,
  `C-BRIDGE-10`): p₃ = n d_y, the optical momentum along the extrusion
  (eq. 17.19–17.21).
- **A revolve** about the axis through A with direction u: the skew invariant
  h = n ((X − A) × d) · u, the optical angular momentum about the axis
  (eq. 17.28). It is the same at every point of a straight segment.

`ray_invariants` reads one ray of an Optiland event log (`events.split_rays`),
segment by segment. The medium of a segment is found from the 2D scene: its
midpoint is mapped back into the section (the extrusion's coordinate dropped,
or the point turned about the axis into the profile's half-plane) and tested
against each glass's 2D outline. So the check does not lean on the 3D
tracer's own bookkeeping. A record's direction at an event is the ray's
direction arriving there: the segment from event k to event k + 1 runs along
direction k + 1. A ray's last event, when it escapes, repeats its point with
its outgoing direction, in the outside medium. A segment's medium is read at
its midpoint, far from the surfaces, so the 2D outline's sampling of a curved
edge does not decide it.

`skew_table` sorts rays by the invariant they were launched with and counts,
in each band, how they ended (Chaves Ch. 17's "forbidden cylinder" read off a
trace: a pointed tip turns back the skew rays). `guide_end` names a light
guide's ends from a record's faces: ``never`` (reflected at the input face
without entering), ``back`` (out again through it), ``out`` (out through any
other face), ``lost`` (ended inside).

`check_invariants` gives, over a set of rays, the largest change of the
invariant along any one ray (`C-SYM-06`: round-off), and the largest value
it took, so a check on rays that all have p₃ = 0 or h = 0 is seen for what it
is.
===============================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

XY = Tuple[float, float]


@dataclass(frozen=True)
class Frame:
    """How a world point maps back to the 2D section, and the invariant there.

    Attributes:
        kind: ``"extrude"`` (p₃) or ``"revolve"`` (h).
        axis_point: A revolve's axis point, in the 2D scene.
        axis_direction: Its unit direction, in the 2D scene.
    """

    kind: str
    axis_point: XY = (0.0, 0.0)
    axis_direction: XY = (0.0, 1.0)

    @classmethod
    def of(cls, symmetry: Dict[str, Any]) -> "Frame":
        """From a profile's ``symmetry`` (or a generator's ``to_profile()``)."""
        kind = symmetry.get("kind")
        if kind == "extrude":
            if symmetry.get("extrude_axis", "y") != "y" or list(symmetry.get("plane_axes", ["x", "z"])) != ["x", "z"]:
                raise ValueError("the bridge extrudes along world y, the section in x-z (C-BRIDGE-10)")
            return cls("extrude")
        if kind == "revolve":
            a = symmetry["axis"]
            d = (float(a["direction"][0]), float(a["direction"][1]))
            m = math.hypot(*d)
            return cls("revolve", (float(a["point"][0]), float(a["point"][1])), (d[0] / m, d[1] / m))
        if kind == "sweep":
            runs = run_frames(symmetry)
            if len(runs) == len(symmetry["centre_line"]["segments"]) and len(runs) >= 1:
                axes = {(round(f.axis_direction[0], 12), round(f.axis_direction[1], 12)) for _, f, _ in runs}
                if len(axes) == 1:                            # a straight pipe: one axis throughout
                    return runs[0][1]
            raise ValueError("a bent pipe keeps h along each straight run, not through a bend: use run_frames "
                             "or sweep_invariants")
        raise ValueError(f"no invariant for a {kind!r} optic: extrude (p3) or revolve (h)")

    def _world_axis(self) -> Tuple[np.ndarray, np.ndarray]:
        (pa, pb), (da, db) = self.axis_point, self.axis_direction
        return np.array([pa, 0.0, pb]), np.array([da, 0.0, db])

    def to_section(self, x: np.ndarray) -> XY:
        """A world point in the 2D section: (x, z) for an extrusion; for a revolve, turned about
        the axis into the half-plane of the axis's left side."""
        if self.kind == "extrude":
            return float(x[0]), float(x[2])
        a, u = self._world_axis()
        v = np.asarray(x, dtype=float) - a
        along = float(v @ u)
        rho = float(np.linalg.norm(v - along * u))
        (pa, pb), (da, db) = self.axis_point, self.axis_direction
        left = (-db, da)
        return pa + along * da + rho * left[0], pb + along * db + rho * left[1]

    def invariant(self, n: float, x: np.ndarray, d: np.ndarray) -> float:
        if self.kind == "extrude":
            return float(n * d[1])
        a, u = self._world_axis()
        return float(n * (np.cross(np.asarray(x, dtype=float) - a, d) @ u))


def run_frames(symmetry: Dict[str, Any]) -> List[Tuple[int, "Frame", float]]:
    """A swept pipe's straight runs, each as (its segment's index, the revolve `Frame` on its line, its length):
    h is conserved along each, not through a bend."""
    from ray_tracing_shapely.optical_elements.light_pipe import walk_centre_line  # noqa: PLC0415

    line = symmetry["centre_line"]
    walk = walk_centre_line(line["start"], line["direction"], line["segments"], float(symmetry["diameter"]) / 2.0)
    return [(k, Frame("revolve", (float(p[0]), float(p[1])), (float(t[0]), float(t[1]))), float(data))
            for k, (kind, p, t, data) in enumerate(walk[:-1]) if kind == "line"]


def sweep_invariants(record: Any, symmetry: Dict[str, Any], n_inside: float, *,
                     tol: float = 1e-9) -> Dict[int, List[List[float]]]:
    """h along one ray through each straight run of a swept pipe, about that run's axis, passage by passage:
    {segment index of the run: [[h on each segment of a passage], ...]}. A passage is a stretch of consecutive
    segments inside the run (a ray the bend sends back passes through a run again, with another h). A segment
    is inside a run when both its ends are within the run's length and the pipe's radius (a flared run: its
    wider end), so the pipe's index ``n_inside`` applies."""
    pts, dirs = np.asarray(record.points, dtype=float), np.asarray(record.directions, dtype=float)
    a = float(symmetry["diameter"]) / 2.0
    if symmetry.get("end_diameter") is not None:
        a = max(a, float(symmetry["end_diameter"]) / 2.0)
    out: Dict[int, List[List[float]]] = {}
    for k, frame, length in run_frames(symmetry):
        base, u = frame._world_axis()
        passages: List[List[float]] = []
        last = -2
        for j in range(len(pts) - 1):
            if np.linalg.norm(pts[j + 1] - pts[j]) <= 1e-12:
                continue
            ends = pts[j:j + 2] - base
            along = ends @ u
            rho = np.linalg.norm(ends - along[:, None] * u[None, :], axis=1)
            if np.all((along >= -tol) & (along <= length + tol) & (rho <= a * (1.0 + 1e-9) + tol)):
                if j != last + 1:
                    passages.append([])
                passages[-1].append(frame.invariant(n_inside, pts[j], dirs[j + 1]))
                last = j
        if passages:
            out[k] = passages
    return out


def media(glasses: Sequence[Tuple[Sequence[XY], float]], frame: Frame, outside: float = 1.0) -> Callable[[np.ndarray], float]:
    """The index at a world point, from 2D glass outlines ``(outline, n)`` and the frame."""
    from shapely.geometry import Point, Polygon  # noqa: PLC0415
    polys = [(Polygon(o), float(n)) for o, n in glasses]

    def n_at(x: np.ndarray) -> float:
        p = Point(frame.to_section(x))
        for poly, n in polys:
            if poly.contains(p):
                return n
        return outside
    return n_at


def ray_invariants(record: Any, frame: Frame, n_at: Callable[[np.ndarray], float],
                   outside: float = 1.0) -> List[float]:
    """The invariant on each segment of one ray (zero-length segments skipped; a final escape's
    outgoing direction counted in the ``outside`` medium: it goes to infinity, past every glass)."""
    pts, dirs = np.asarray(record.points, dtype=float), np.asarray(record.directions, dtype=float)
    out: List[float] = []
    for k in range(len(pts) - 1):
        seg = pts[k + 1] - pts[k]
        d = dirs[k + 1]
        if np.linalg.norm(seg) > 1e-12:
            out.append(frame.invariant(n_at((pts[k] + pts[k + 1]) / 2), pts[k], d))
        elif k == len(pts) - 2:                               # an escape: to infinity, in the outside medium
            out.append(frame.invariant(outside, pts[k + 1], d))
    return out


@dataclass(frozen=True)
class InvariantReport:
    """Over a set of rays: the largest change of the invariant along one ray, where, and how large
    the invariant was (`C-SYM-06`).

    Attributes:
        kind: ``"p3"`` or ``"h"``.
        rays: Rays read.
        checked: Rays with at least two segments (the rest have nothing to compare).
        worst_drift: The largest |value − first value| along any ray.
        worst_ray: Its ray id.
        largest: The largest |invariant| seen: a check on rays that all have 0 shows 0 here.
        drifts: Per checked ray id, its drift.
    """

    kind: str
    rays: int
    checked: int
    worst_drift: float
    worst_ray: Optional[int]
    largest: float
    drifts: Dict[int, float]

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "rays": self.rays, "checked": self.checked, "worst_drift": self.worst_drift,
                "worst_ray": self.worst_ray, "largest": self.largest}


def check_invariants(records: Sequence[Any], symmetry: Dict[str, Any],
                     glasses: Sequence[Tuple[Sequence[XY], float]] = ()) -> InvariantReport:
    """The invariant along each ray of ``records`` (`events.split_rays`), for an optic of
    ``symmetry`` (a profile's) whose glasses are the 2D ``(outline, n)`` given (none: mirrors in air)."""
    frame = Frame.of(symmetry)
    n_at = media(glasses, frame)
    drifts: Dict[int, float] = {}
    largest = 0.0
    for r in records:
        vals = ray_invariants(r, frame, n_at)
        if vals:
            largest = max(largest, max(abs(v) for v in vals))
        if len(vals) >= 2:
            drifts[int(r.ray_id)] = max(abs(v - vals[0]) for v in vals)
    worst = max(drifts, key=drifts.get) if drifts else None
    return InvariantReport("p3" if frame.kind == "extrude" else "h", len(records), len(drifts),
                           drifts[worst] if worst is not None else 0.0, worst, largest, drifts)


#: A light guide's ends, as `guide_end` names them.
GUIDE_ENDS = ("never", "back", "out", "lost")


def guide_end(record: Any, input_face: Optional[str]) -> str:
    """How a ray of a light guide ended: ``never`` (met only the input face and left), ``back`` (left through
    the input face after entering), ``out`` (left through another face), ``lost`` (did not leave)."""
    if record.end != "escaped":
        return "lost"
    faces = [x for x in record.faces if x]
    if input_face is not None and faces == [input_face]:
        return "never"
    if input_face is not None and faces and faces[-1] == input_face:
        return "back"
    return "out"


@dataclass(frozen=True)
class SkewTable:
    """Rays by the invariant they were launched with, and how each band ended.

    Attributes:
        kind: ``"h"`` or ``"p3"``.
        edges: The bands' edges in |invariant| (mm for h).
        ends: The end classes, in the order of ``flux``'s columns.
        flux: (bands, ends): the launched flux of the rays in each band, by how they ended.
        rays: (bands,): the rays in each band.
    """

    kind: str
    edges: np.ndarray
    ends: Tuple[str, ...]
    flux: np.ndarray
    rays: np.ndarray

    def shares(self, among: Optional[Sequence[str]] = None) -> np.ndarray:
        """Each band's flux by end, over the band's flux in ``among`` (all ends by default)."""
        cols = [self.ends.index(e) for e in (among or self.ends)]
        tot = self.flux[:, cols].sum(axis=1, keepdims=True)
        return np.divide(self.flux, tot, out=np.zeros_like(self.flux), where=tot > 0)

    def rows(self, among: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        """One plain row per band: its edges, its rays and each end's share (see ``shares``)."""
        sh = self.shares(among)
        return [{"from": float(self.edges[i]), "to": float(self.edges[i + 1]), "rays": int(self.rays[i]),
                 **{e: float(sh[i, j]) for j, e in enumerate(self.ends)}} for i in range(len(self.rays))]


def skew_table(records: Sequence[Any], symmetry: Dict[str, Any], edges: Sequence[float], end_of: Callable[[Any], str],
               *, ends: Sequence[str] = GUIDE_ENDS, outside: float = 1.0) -> SkewTable:
    """Sort rays by |invariant| at launch into bands, and add each band's launched flux by how it ended.

    Args:
        records: The rays (`events.split_rays`).
        symmetry: The optic's profile ``symmetry`` (a revolve: h; an extrusion: p3).
        edges: The bands' edges in |invariant|; a ray beyond the last is in the last band.
        end_of: A record's end class (`guide_end` with the input face, say).
        ends: The end classes to count; ``end_of`` must give one of them.
        outside: The index the rays are launched in.

    Raises:
        ValueError: ``end_of`` gave a class not in ``ends``.
    """
    frame = Frame.of(symmetry)
    e = np.asarray(edges, dtype=float)
    ends = tuple(ends)
    flux = np.zeros((len(e) - 1, len(ends)))
    rays = np.zeros(len(e) - 1, dtype=int)
    for r in records:
        h = abs(frame.invariant(outside, np.asarray(r.points[0], float), np.asarray(r.directions[0], float)))
        k = int(np.clip(np.searchsorted(e, h, side="right") - 1, 0, len(e) - 2))
        cls = end_of(r)
        if cls not in ends:
            raise ValueError(f"end class {cls!r} is not one of {ends}")
        flux[k, ends.index(cls)] += float(r.flux[0])
        rays[k] += 1
    return SkewTable("p3" if frame.kind == "extrude" else "h", e, ends, flux, rays)


__all__ = ["Frame", "GUIDE_ENDS", "InvariantReport", "SkewTable", "check_invariants", "guide_end", "media",
           "ray_invariants", "run_frames", "skew_table", "sweep_invariants"]
