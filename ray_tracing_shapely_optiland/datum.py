"""
Python-specific module: datum -- a scene's symmetry axis as a 3D datum frame, elements placed on it, and the skew invariant per element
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
DATUM -- the scene axis in 3D, and the six offsets a section cannot show
===============================================================================
A 2D scene's symmetry axis (`symmetry.SymmetryAxis`) becomes, in 3D, a
**datum frame**: one Optiland `CoordinateSystem` at the axis point, its local
z along the axis, its local x along the section's left side, its local y
out of the section (world −y). It is what `revolve.scene_placement` builds
for one profile, built once per axis (`datum_cs`).

Each element exported about that axis (`profile_export.export_assembly`) is
placed **relative to the datum** (`place`): a `CoordinateSystem` whose
``reference_cs`` is the datum. With every offset zero it is the frame
`scene_placement` gives the element's profile. Moving or turning the datum
moves every element placed on it, at the next trace.

The offsets are the six of a rigid body, in the datum's terms:

- ``decenter = (in_plane, out_of_plane)``: in the section, positive on the
  right of the axis (the 2D sign, `symmetry.offsets`); out of it, along
  world +y. The section can show only the first.
- ``tilt_deg = (in_plane, out_of_plane)``: in the section,
  counter-clockwise as the 2D tilt; out of it, about the section's left
  side.
- ``roll_deg``: about the axis (a square die, a faceted reflector).
- ``along``: along the axis.

Tilts and roll turn about ``pivot_along`` on the axis (default its point).

**The skew invariant per element** (`assembly_invariants`). In a coaxial
assembly every ray keeps its skew invariant h about the axis (Chaves eq.
17.28). An element off the axis changes h where rays meet it. The change of h
at each event is charged to the component met there, so the report names the
element that broke the symmetry, and by how much (the proposal's h-spread).

**After a save** (`relink`). Optiland's scene serialization writes each
component's ``reference_cs`` chain in full, so a shared datum comes back as
one copy per component. `relink` makes the components that sit on a copy of
the datum share the one datum again.
===============================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from optiland.coordinate_system import CoordinateSystem

from .invariants import Frame, media
from .revolve import cs_from_axes

XY = Tuple[float, float]


def _axis(axis: Mapping[str, Any]) -> Tuple[XY, XY]:
    try:
        p = (float(axis["point"][0]), float(axis["point"][1]))
        d = (float(axis["direction"][0]), float(axis["direction"][1]))
    except (TypeError, KeyError, IndexError, ValueError):
        raise ValueError(f"an axis is {{'point': [a, b], 'direction': [ux, uy]}}, got {axis!r}") from None
    m = math.hypot(*d)
    if m == 0.0:
        raise ValueError("the axis direction is zero")
    return p, (d[0] / m, d[1] / m)


def _rotation(axis: Mapping[str, Any]) -> np.ndarray:
    _, (da, db) = _axis(axis)
    la, lb = -db, da
    return np.array([[la, 0.0, da], [0.0, -1.0, 0.0], [lb, 0.0, db]])


def datum_cs(axis: Mapping[str, Any]) -> CoordinateSystem:
    """The datum frame of a scene axis (``{"point", "direction"}``, a `SymmetryAxis`'s ``as_dict`` or a
    profile's ``symmetry["axis"]``): at the axis point, local z along the axis, local x the section's
    left side, local y world −y. The frame `revolve.scene_placement` gives a profile revolved about it."""
    (pa, pb), _ = _axis(axis)
    return cs_from_axes((pa, 0.0, pb), _rotation(axis))


def _turn(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def local_transform(along: float = 0.0, decenter: Sequence[float] = (0.0, 0.0),
                    tilt_deg: Sequence[float] = (0.0, 0.0), roll_deg: float = 0.0,
                    pivot_along: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """The element's translation and rotation in the datum's local frame, for the six offsets.

    In the datum's frame the section's right is local −x and world +y is local −y. An in-plane tilt,
    counter-clockwise in the section (which is world x–z, seen as the 2D scene draws it), is a turn
    about local +y; an out-of-plane tilt a turn about local x; the roll a turn about local z.
    """
    d_in, d_out = float(decenter[0]), float(decenter[1])
    t_in, t_out = float(tilt_deg[0]), float(tilt_deg[1])
    R = _turn("z", roll_deg) @ _turn("y", t_in) @ _turn("x", t_out)
    pivot = np.array([0.0, 0.0, float(pivot_along)])
    t = np.array([-d_in, -d_out, float(along)]) + pivot - R @ pivot
    return t, R


def place(datum: CoordinateSystem, along: float = 0.0, decenter: Sequence[float] = (0.0, 0.0),
          tilt_deg: Sequence[float] = (0.0, 0.0), roll_deg: float = 0.0,
          pivot_along: float = 0.0) -> CoordinateSystem:
    """An element's frame on the datum, with its six offsets (`local_transform`); ``reference_cs`` is the
    datum, so moving the datum moves the element. With every offset zero it is the frame
    `revolve.scene_placement` gives the element's profile (revolved about the same axis)."""
    t, R = local_transform(along, decenter, tilt_deg, roll_deg, pivot_along)
    cs = cs_from_axes(tuple(t), R)
    cs.reference_cs = datum
    return cs


def offsets_of(cs: CoordinateSystem, datum: CoordinateSystem, pivot_along: float = 0.0) -> Dict[str, Any]:
    """An element's frame read back against the datum: its decenter (in-plane and out-of-plane, at the
    pivot), its tilt from the axis (the angle between the two z axes) and its along. The 3D `Coaxial`."""
    from optiland.nonsequential.components.base import _get_transform  # noqa: PLC0415
    td, Rd = _get_transform(datum)
    te, Re = _get_transform(cs)
    R = Rd.T @ Re
    t = Rd.T @ (te - td)
    z = R[:, 2]
    p = t + R @ np.array([0.0, 0.0, float(pivot_along)])
    tilt = math.degrees(math.atan2(math.hypot(z[0], z[1]), z[2]))
    return {"decenter": (float(-p[0]), float(-p[1])), "decenter_magnitude": float(math.hypot(p[0], p[1])),
            "tilt_deg": tilt, "along": float(p[2] - pivot_along)}


def relink(components: Iterable[Any], datum: CoordinateSystem, tol: float = 1e-12) -> int:
    """Make the components whose frame chain ends on a copy of ``datum`` (equal to it within ``tol``) share
    ``datum`` itself again, as after a save and load. Returns how many were relinked."""
    from optiland.nonsequential.components.base import _get_transform  # noqa: PLC0415
    td, Rd = _get_transform(datum)
    n = 0
    for comp in components:
        cs = getattr(comp, "cs", None) or getattr(comp, "coordinate_system", None)
        if cs is None:
            continue
        child = cs
        while child.reference_cs is not None and child.reference_cs.reference_cs is not None:
            child = child.reference_cs
        root = child.reference_cs
        if root is None or root is datum:
            continue
        tr, Rr = _get_transform(root)
        if np.abs(tr - td).max() <= tol and np.abs(Rr - Rd).max() <= tol:
            child.reference_cs = datum
            n += 1
    return n


@dataclass(frozen=True)
class AssemblyInvariants:
    """The skew invariant h along each ray of an assembly about one axis, its changes charged to the
    component met where each happened.

    Attributes:
        rays: Rays read.
        largest: The largest |h| seen (a check on rays all of h = 0 shows 0).
        worst_drift: The largest |h − h at birth| along any ray.
        spread: Per component, the largest |change of h| at an event on it.
        events: Per component, how many events on it were read.
    """
    rays: int
    largest: float
    worst_drift: float
    spread: Dict[str, float]
    events: Dict[str, int]

    def as_dict(self) -> Dict[str, Any]:
        return {"rays": self.rays, "largest": self.largest, "worst_drift": self.worst_drift,
                "spread": dict(self.spread), "events": dict(self.events)}


def assembly_invariants(records: Sequence[Any], axis: Mapping[str, Any],
                        glasses: Sequence[Tuple[Sequence[XY], float]] = (),
                        owner: Optional[Callable[[str], str]] = None) -> AssemblyInvariants:
    """h about ``axis`` along each ray (`events.split_rays`) of an assembly, and the change of h at each
    event charged to the component met there (``owner`` maps a component name to the element it belongs
    to; default the name itself). For a coaxial assembly every spread is round-off; an element off the
    axis shows a spread at that element only.

    Args:
        records: The rays.
        axis: The scene axis, ``{"point", "direction"}``.
        glasses: The 2D outlines and indices, for the medium of each segment (as `check_invariants`).
        owner: Component name to element name.
    """
    p, d = _axis(axis)
    frame = Frame.of({"kind": "revolve", "axis": {"point": list(p), "direction": list(d)}})
    n_at = media(glasses, frame)
    own = owner or (lambda name: name)
    spread: Dict[str, float] = {}
    events: Dict[str, int] = {}
    largest = worst = 0.0
    for r in records:
        pts, dirs = np.asarray(r.points, dtype=float), np.asarray(r.directions, dtype=float)
        h: List[Optional[float]] = []
        for k in range(len(pts) - 1):
            seg = pts[k + 1] - pts[k]
            if np.linalg.norm(seg) > 1e-12:
                h.append(frame.invariant(n_at((pts[k] + pts[k + 1]) / 2), pts[k], dirs[k + 1]))
            elif k == len(pts) - 2:
                h.append(frame.invariant(1.0, pts[k + 1], dirs[k + 1]))
            else:
                h.append(None)
        known = [v for v in h if v is not None]
        if not known:
            continue
        largest = max(largest, max(abs(v) for v in known))
        worst = max(worst, max(abs(v - known[0]) for v in known))
        last = None
        for k, v in enumerate(h):
            if v is None:
                continue
            if last is not None and k >= 1 and k - 1 < len(r.path):
                name = own(str(r.path[k - 1]))
                spread[name] = max(spread.get(name, 0.0), abs(v - last))
                events[name] = events.get(name, 0) + 1
            last = v
    return AssemblyInvariants(len(records), largest, worst, spread, events)


__all__ = ["AssemblyInvariants", "assembly_invariants", "datum_cs", "local_transform", "offsets_of", "place",
           "relink"]
