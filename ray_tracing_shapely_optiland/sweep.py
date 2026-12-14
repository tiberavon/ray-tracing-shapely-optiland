"""
Python-specific module: sweep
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
SWEEP -- a sweep profile.json -> an Optiland NSQ round pipe, bends included
===============================================================================
The sweep half of the scene bridge. A ``symmetry.kind = "sweep"`` profile
(C-PROFILE-01, schema 1.6) is a round pipe: a circle of the profile's
``diameter`` swept along a centre line of straight runs and circular arcs in
the profile's plane, an input disc at its start, and a tip revolved about the
last run's axis. Each part becomes one exact analytic surface:

    part                                   NSQ geometry
    -------------------------------------  ---------------------------------------
    the input face                         FinitePlaneGeometry (a disc)
    a straight run's wall                  CylindricalFrustumGeometry (a flare: a frustum)
    a bend's wall                          TorusSectionGeometry (a section of a torus)
    the tip's spans                        as a revolve profile's (revolve.surface_from_span),
                                           about the last run's axis: a disc, an annulus,
                                           a cone, a spherical cap

A face takes its label's span for its mechanism, finish and scatter: the
wall of segment k is ``walls[k]``, the input face ``input``, each tip span
its own label (the tip's spans are cut on its axis, the half on the left
kept, as a revolve export keeps it).

Placement. The profile's plane maps to the world as the scene bridge maps it,
2D ``(a, b)`` -> world ``(a, 0, b)``; ``cs`` places that plane's frame in the
world (default: the world itself). A 2D left turn is a turn about world -y.

The solid is validated (C-BRIDGE-25): every rim of every face meets another
face's rim (a torus section's rims are its two end circles, where the straight
runs' cylinders meet it), and rays from a point on the centre line cross the
boundary an odd number of times (revolve._validated_volume).

What does not hold through a bend. A ray's skew invariant about the axis is
conserved along each straight run, not through a bend; `invariants` reports h
for the straight runs only.
===============================================================================
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import VACUUM
from optiland.nonsequential.components.base import _get_transform
from optiland.nonsequential.components.compound import CompoundComponent
from optiland.nonsequential.components.geometry.analytic.frustum import CylindricalFrustumGeometry
from optiland.nonsequential.components.geometry.analytic.plane import FinitePlaneGeometry

from .geometry import TorusSectionGeometry
from .revolve import _validated_volume, cs_from_axes, scene_placement, surface_from_span

XY = Tuple[float, float]
#: How close to the tip's axis, in profile units, a point is on it.
AXIS_TOL = 1e-9


def _w(v: XY) -> np.ndarray:
    """A profile point or direction in the plane's world frame: (a, b) -> (a, 0, b)."""
    return np.array([float(v[0]), 0.0, float(v[1])])


def _placed(origin: np.ndarray, x: np.ndarray, z: np.ndarray, reference: CoordinateSystem) -> CoordinateSystem:
    """The coordinate system at ``origin`` with local x and z along ``x`` and ``z`` (y = z cross x), in the frame
    of ``reference``."""
    y = np.cross(z, x)
    base = cs_from_axes(origin, np.column_stack([x, y, z]))
    return CoordinateSystem(x=base.x, y=base.y, z=base.z, rx=base.rx, ry=base.ry, rz=base.rz,
                            reference_cs=reference)


def _probe(geometry: Any, point: np.ndarray, outward: np.ndarray) -> bool:
    """Whether the solid's interior is on the geometry's back (its n_geom points into the solid), found by a
    ray shot at ``point`` along -``outward`` (both in the geometry's frame)."""
    _, _, hit, n_geom = geometry.ray_intersect((point + 1e-3 * outward)[None, :], -outward[None, :])
    if not bool(np.asarray(hit)[0]):
        raise ValueError(f"internal: a probe ray aimed at a point of a {type(geometry).__name__} missed it: the "
                         "surface is misplaced.")
    return float(np.asarray(n_geom, dtype=float)[0] @ outward) < 0.0


def sweep_frames(symmetry: Dict[str, Any]) -> List[Tuple[str, XY, XY, Any]]:
    """The centre line of a sweep symmetry, walked (`light_pipe.walk_centre_line`)."""
    from ray_tracing_shapely.optical_elements.light_pipe import walk_centre_line  # noqa: PLC0415

    line = symmetry["centre_line"]
    return walk_centre_line(line["start"], line["direction"], line["segments"], float(symmetry["diameter"]) / 2.0)


def _tip_half_section(profile: Dict[str, Any], labels: List[str], end: XY, axis: XY) -> Dict[str, Any]:
    """The tip's spans as a revolve profile about the last run's axis: cut on the axis, the left half kept,
    in the profile's own coordinates."""
    left = (-axis[1], axis[0])
    pts_out: List[List[float]] = []
    nrm_out: List[List[float]] = []
    spans: List[Dict[str, Any]] = []

    def v_of(p):
        return (p[0] - end[0]) * left[0] + (p[1] - end[1]) * left[1]

    for sp in profile["spans"]:
        if sp.get("short_label") not in labels:
            continue
        pts = [tuple(p) for p in profile["points"][sp["index_start"]:sp["index_end"]]]
        nrm = [tuple(n) for n in profile["normals"][sp["index_start"]:sp["index_end"]]]
        v = np.array([v_of(p) for p in pts])
        if np.all(v <= AXIS_TOL):
            continue                                   # the right half, or a span along the axis
        if np.any(v < -AXIS_TOL):                      # it crosses the axis: cut it there
            k = int(np.nonzero((v[:-1] < -AXIS_TOL) & (v[1:] >= -AXIS_TOL) | (v[:-1] >= -AXIS_TOL) & (v[1:] < -AXIS_TOL))[0][0])
            curve = sp.get("curve") or {"type": "line"}
            p0, p1 = np.array(pts[k]), np.array(pts[k + 1])
            if curve["type"] == "circle":              # the circle's own point on the axis, nearest the chord
                c, r = np.array(curve["center"], float), float(curve["radius"])
                e, u = np.array(end, float), np.array(axis, float)
                along = (c - e) @ u
                off = (c - e) @ np.array(left)
                half = math.sqrt(max(r * r - off * off, 0.0))
                cands = [e + (along + sgn * half) * u for sgn in (-1.0, 1.0)]
                cross = min(cands, key=lambda q: np.linalg.norm(q - 0.5 * (p0 + p1)))
                n_cross = (cross - c) / r
                if n_cross @ np.array(nrm[k]) < 0.0:
                    n_cross = -n_cross
            else:
                f = v[k] / (v[k] - v[k + 1])
                cross, n_cross = p0 + f * (p1 - p0), np.array(nrm[k])
            keep = [i for i in range(len(pts)) if v[i] > AXIS_TOL]
            before = keep and keep[0] > k
            seq_p = ([tuple(cross)] + [pts[i] for i in keep]) if before else ([pts[i] for i in keep] + [tuple(cross)])
            seq_n = ([tuple(n_cross)] + [nrm[i] for i in keep]) if before else ([nrm[i] for i in keep] + [tuple(n_cross)])
        else:
            seq_p, seq_n = pts, nrm
        i0 = len(pts_out)
        pts_out.extend([float(p[0]), float(p[1])] for p in seq_p)
        nrm_out.extend([float(n[0]), float(n[1])] for n in seq_n)
        spans.append({**sp, "index_start": i0, "index_end": len(pts_out)})
    if len({sp["short_label"] for sp in spans}) != len(spans):
        raise ValueError(f"the tip's half-section has two spans of one label: {[sp['short_label'] for sp in spans]}; "
                         "a swept pipe's tip is mirror-symmetric about its axis, each part labelled once a side")
    return {"points": pts_out, "normals": nrm_out, "spans": spans, "body": "solid",
            "symmetry": {"kind": "revolve", "axis": {"point": list(end), "direction": list(axis)}}}


class SweptProfileSolid(CompoundComponent):
    """A round pipe, bends included, built from a sweep profile.json and validated (see the module docstring).

    Each face is named ``"<name>.<label>"``; ``face(label)`` looks one up. Register it with a scene's registry,
    or pass it to ``setup_trace.trace_setup_3d``.

    Attributes:
        profile: The profile it was built from.
        frames: The centre line, walked (`sweep_frames`).
        start_cs, end_cs: The input face's frame (z along the first run) and the tip's axis frame (as a revolve
            profile's, z along the last run).
        tip_profile: The tip's half-section, a revolve profile about the last run's axis.
        end_centre, end_direction: The tip's base centre and axis, in the world.
        surface_kinds: {label: "disc" | "frustum" | "torus" | the tip's revolve kinds}.
        scatter, build_report: As a revolved solid's (C-BRIDGE-24).
        volume: The validated Optiland Volume (C-BRIDGE-25).

    Raises:
        ValueError: Not a sweep profile, or not a solid; every span absorbing; a label of the symmetry with
            no span; a tip that is not mirror-symmetric about its axis; anything the revolve bridge raises for
            a tip span.
        NonWatertightVolumeError: A rim that meets no other, or a face the wrong way round.
    """

    def __init__(self, name: str, profile: Dict[str, Any], interior_material,
                 material_overrides: Optional[Dict[str, Any]] = None,
                 reflectances: Optional[Dict[str, Any]] = None, *, cs: Optional[CoordinateSystem] = None,
                 base_dir: Any = None, **tolerances) -> None:
        from .scene_bridge import _component_for_mechanism  # noqa: PLC0415
        from .span_scatter import apply_span_scatter, build_report, check_transmitting  # noqa: PLC0415

        sym = profile.get("symmetry") or {}
        if sym.get("kind") != "sweep":
            raise ValueError(f"not a sweep profile: symmetry kind is {sym.get('kind')!r}")
        if profile.get("body", "solid") != "solid":
            raise ValueError(f"profile body is {profile.get('body')!r}: a swept pipe is a solid")
        check_transmitting(profile, f"SweptProfileSolid {name!r}")
        self._name, self.profile = name, profile
        self._cs = cs if cs is not None else CoordinateSystem()
        self.frames = sweep_frames(sym)
        span_of = {}
        for sp in profile["spans"]:
            span_of.setdefault(sp.get("short_label"), sp)
        walls, tip = list(sym["walls"]), list(sym["tip"])
        missing = [lab for lab in [*walls, sym["input"], *tip] if lab not in span_of]
        if missing:
            raise ValueError(f"the sweep names labels no span has: {missing}")
        a = float(sym["diameter"]) / 2.0
        a_end = a if sym.get("end_diameter") is None else float(sym["end_diameter"]) / 2.0
        ny = np.array([0.0, -1.0, 0.0])                  # a 2D left turn, about world -y
        built: List[Tuple[str, CoordinateSystem, Any, bool, str]] = []

        _, p0, t0, _ = self.frames[0]
        z0 = _w(t0)
        disc = FinitePlaneGeometry(aperture_radius=a)
        x0 = np.cross(ny, z0)
        self.start_cs = _placed(_w(p0), x0, z0, self._cs)
        built.append((sym["input"], self.start_cs, disc,
                      _probe(disc, np.zeros(3), np.array([0.0, 0.0, -1.0])), "disc"))
        last = len(self.frames) - 2
        for k, (kind, p, t, data) in enumerate(self.frames[:-1]):
            if kind == "line":
                r2 = a_end if k == last else a
                geom = CylindricalFrustumGeometry(a, r2, 0.0, float(data))
                z = _w(t)
                x = np.cross(ny, z)
                mid = np.array([0.5 * (a + r2), 0.0, 0.5 * float(data)])
                slope = (r2 - a) / float(data)
                out = np.array([1.0, 0.0, -slope]) / math.hypot(1.0, slope)
                built.append((walls[k], _placed(_w(p), x, z, self._cs), geom, _probe(geom, mid, out), "frustum"))
            else:
                (cx, cy), ang = data
                bend = math.hypot(p[0] - cx, p[1] - cy)
                geom = TorusSectionGeometry(bend, a, abs(ang))
                x = _w(((p[0] - cx) / bend, (p[1] - cy) / bend))
                z = ny if ang > 0 else -ny
                half = 0.5 * abs(ang)
                probe_at = np.array([(bend + a) * math.cos(half), (bend + a) * math.sin(half), 0.0])
                out = np.array([math.cos(half), math.sin(half), 0.0])
                built.append((walls[k], _placed(_w((cx, cy)), x, z, self._cs), geom, _probe(geom, probe_at, out),
                              "torus"))
        _, e, u, _ = self.frames[-1]
        tip_profile = _tip_half_section(profile, tip, e, u)
        end_cs = scene_placement(tip_profile)
        end_cs = CoordinateSystem(x=end_cs.x, y=end_cs.y, z=end_cs.z, rx=end_cs.rx, ry=end_cs.ry, rz=end_cs.rz,
                                  reference_cs=self._cs)
        self.tip_profile, self.end_cs = tip_profile, end_cs
        for sp in tip_profile["spans"]:
            surface = surface_from_span(sp, tip_profile, allow_zone=True, **tolerances)
            built.append((sp["short_label"], CoordinateSystem(z=surface.cs.z, reference_cs=end_cs), surface.geometry,
                          surface.interior_on_back, surface.kind))

        material_overrides = material_overrides or {}
        self._faces: Dict[str, Any] = {}
        self.surface_kinds: Dict[str, str] = {}
        for label, fcs, geom, on_back, kind in built:
            if label in self._faces:
                raise ValueError(f"two faces of the sweep share the label {label!r}: each wall, the input and each "
                                 "tip part need their own")
            self._faces[label] = _component_for_mechanism(
                span_of[label].get("mechanism"), fcs, geom, material_overrides.get(label, VACUUM), interior_material,
                f"{name}.{label}", reflectance=(reflectances or {}).get(label), interior_on_back=on_back)
            self.surface_kinds[label] = kind
        self._labels = {id(f): lab for lab, f in self._faces.items()}
        by_face = {"spans": [span_of[lab] for lab in self._faces]}
        self.scatter = apply_span_scatter(self._faces, by_face, interior_material, base_dir=base_dir)
        self.build_report = build_report(by_face, self.scatter)
        self.end_centre, self.end_direction = self.to_world(e), self.vector_to_world(u)
        self.volume = _validated_volume(name, list(self._faces.values()), interior_material, self._inside())

    def _inside(self) -> np.ndarray:
        kind, p, t, data = self.frames[0]
        if kind == "line":
            return self.to_world((p[0] + 0.5 * data * t[0], p[1] + 0.5 * data * t[1]))
        (cx, cy), ang = data
        r = math.hypot(p[0] - cx, p[1] - cy)
        c, s = math.cos(0.5 * ang), math.sin(0.5 * ang)
        dx, dy = p[0] - cx, p[1] - cy
        return self.to_world((cx + c * dx - s * dy, cy + s * dx + c * dy)) if r > 0 else self.to_world(p)

    # --- what a component offers ------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def surfaces(self):
        return list(self._faces.values())

    @property
    def coordinate_system(self) -> CoordinateSystem:
        return self._cs

    def face(self, short_label: str):
        """One named face, e.g. ``pipe.face("W2")``."""
        try:
            return self._faces[short_label]
        except KeyError:
            raise KeyError(f"{self._name!r} has no face named {short_label!r}.") from None

    def label_of(self, face) -> str:
        """The short label of one of this solid's faces."""
        try:
            return self._labels[id(face)]
        except KeyError:
            raise KeyError(f"{getattr(face, 'name', face)!r} is not a face of {self._name!r}.") from None

    def to_world(self, p: XY) -> np.ndarray:
        """A profile point as a world point, through ``cs``."""
        t, r = _get_transform(self._cs)
        return t + r @ _w(p)

    def vector_to_world(self, v: XY) -> np.ndarray:
        """A profile direction as a world direction, through ``cs``."""
        return _get_transform(self._cs)[1] @ _w(v)


__all__ = ["SweptProfileSolid", "sweep_frames"]
