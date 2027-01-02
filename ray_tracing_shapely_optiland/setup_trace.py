"""
Python-specific module: setup_trace -- a common setup's rays through a design's 3D parts, measured and drawn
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
A common setup in 3D
===============================================================================
The core's common setups (``analysis.common_setups``) give the rays of each task as a ``RaySet`` in the scene
frame, each ray with its watts. This module traces them through a design's 3D components (``components_3d``:
a revolved or extruded solid, a revolved mirror sheet) and measures what arrives:

- ``trace_setup_3d(components, rays)``: one Optiland non-sequential trace, the rays given as a rayfile placed
  where they are in the 2D scene; every ray's record (``split_rays``).
- ``delivered_3d(trace, centre, axis_deg, width_mm, shape)``: the power of the rays that left the parts and
  cross the receiver or the target (``common_setups.delivered`` on ``exit_rays_3d``), with its noise.
- ``spot_profile_3d(trace, centre, axis_deg, radius_mm)``: the same crossing as a profile (rings of equal
  area, the share inside any radius, the light merit's unevenness: ``common_setups.spot_profile``).
- ``segments_3d(trace, until_mm)``: every straight piece of every ray, inside the parts too, with the power it
  carries, the light that left carried on to the plane ``until_mm`` along the axis: what the core's measured
  field in 3D (``analysis.measured_field_3d``) takes.
- ``render_setup_3d(trace, ...)``: the parts and some of their rays, from four sides (``show_views``); rays
  that arrive drawn in one colour, the rest in grey.

A ray that ends on a part (absorbed) has left nothing to measure; a ray reflected back out of the entrance
leaves away from the receiver and is not counted.
===============================================================================
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.analysis.common_setups import Delivered, RaySet, SpotProfile, delivered, spot_profile

from .events import DETECTOR, ESCAPED, RayRecord, split_rays

#: Where the trace's one (required) detector is parked, out of every ray's way (as ``compare``).
_PARKED = 1.0e9
#: The scene frame from the world: (x, y, z) -> (a, b, c) = (x, z, y).
_TO_SCENE = [0, 2, 1]


@dataclass
class SetupTrace3D:
    """One 3D trace of a setup's rays.

    Attributes:
        components: The parts traced.
        rays: The setup's rays.
        records: Every ray's record, in the world frame (x = a, y = c, z = b).
        seconds: The trace's wall time.
    """

    components: List[Any]
    rays: RaySet
    records: List[RayRecord]
    seconds: float

    def ends(self) -> dict:
        out: dict = {}
        for r in self.records:
            out[r.end] = out.get(r.end, 0) + 1
        return dict(sorted(out.items()))


def trace_setup_3d(components: Sequence[Any], rays: RaySet, *, max_depth: int = 40, seed: int = 1,
                   wavelength_um: float = 0.55) -> SetupTrace3D:
    """Trace a setup's rays through 3D components, every ray once.

    Args:
        components: Optiland components (``components_3d``'s), each with a ``name``.
        rays: The setup's rays (a 3D ``RaySet``).
        max_depth: The most interactions a ray may have.
    """
    import time  # noqa: PLC0415

    from optiland.coordinate_system import CoordinateSystem  # noqa: PLC0415
    from optiland.nonsequential import IrradianceDetectorConfig, NSQScene  # noqa: PLC0415
    from optiland.nonsequential.backends.numpy_backend import NumpyBackend  # noqa: PLC0415

    from .sources import add_rayfile_source_3d  # noqa: PLC0415

    if rays.dim != 3:
        raise ValueError("a 3D trace needs a 3D ray set (dim=3)")
    scene = NSQScene()
    for c in components:
        scene.component_registry.add(c.name, c)
    add_rayfile_source_3d(scene, "setup", rays.to_rayfile(wavelength_nm=wavelength_um * 1000.0), (0.0, 0.0), 90.0,
                          wavelength_um=wavelength_um)
    scene.add_detector("__parked", CoordinateSystem(y=_PARKED),
                       IrradianceDetectorConfig(width=1e-6, height=1e-6, num_pixels_x=1, num_pixels_y=1))
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = scene.trace(num_rays=rays.n_rays, seed=seed, max_depth=max_depth, backend=NumpyBackend(seed=seed),
                             record_paths=True)
    return SetupTrace3D(list(components), rays, split_rays(result.ray_paths["events"]), time.perf_counter() - t0)


def _exits(records: Sequence[RayRecord]):
    out = [r for r in records if r.end in (ESCAPED, DETECTOR) and len(r.points) >= 2]
    if not out:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    p = np.array([r.points[-2] for r in out])[:, _TO_SCENE]
    d = np.array([r.directions[-1] for r in out])[:, _TO_SCENE]
    return p, d, np.array([float(r.flux[-1]) for r in out])


def exit_rays_3d(trace: SetupTrace3D) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The last free segment of every ray that left the parts, in the scene's frame (a, b, c): its start, its
    direction and the watts it carries (``delivered``'s input: a pattern on a target is mapped from these)."""
    return _exits(trace.records)


def pupil_images_3d(trace: SetupTrace3D, *, centre: Sequence[float], axis: Sequence[float], **kwargs: Any) -> Any:
    """What an eye's pupil collects of the light that left the parts (`C-EYE-08`): the exit rays
    (`exit_rays_3d`) measured by `eye_safety.exposure_from_rays.pupil_images`, ``centre`` and ``axis`` in
    the scene's frame (a, b, c). Chunks of a trace merge by addition (`PupilImages.merge`)."""
    from ray_tracing_shapely.optical_elements.eye_safety.exposure_from_rays import pupil_images

    p, d, w = _exits(trace.records)
    return pupil_images(p, d, w, centre=centre, axis=axis, **kwargs)


def eye_exposure_3d(trace: SetupTrace3D, *, centre: Sequence[float], axis: Sequence[float],
                    fields_mrad: Optional[Sequence[float]] = None, **kwargs: Any) -> Any:
    """The eye's exposure from a 3D trace (`pupil_images_3d`, then `exposure_from_rays.eye_exposure`)."""
    from ray_tracing_shapely.optical_elements.eye_safety.exposure_from_rays import FIELDS_MRAD, eye_exposure

    return eye_exposure(pupil_images_3d(trace, centre=centre, axis=axis, **kwargs),
                        fields_mrad=FIELDS_MRAD if fields_mrad is None else fields_mrad)


def delivered_3d(trace: SetupTrace3D, centre: Sequence[float], axis_deg: float, width_mm: float, *,
                 shape: str = "disc", where: str = "the receiver", within_deg: Optional[float] = None) -> Delivered:
    """The power that left the parts and crosses a ``shape`` of ``width_mm`` at ``centre`` (scene (a, b)), square
    to ``axis_deg``, travelling along it (within ``within_deg`` of it, if given); out of the ray set's power."""
    p, d, f = _exits(trace.records)
    return delivered(p, d, f, centre, axis_deg, width_mm, shape=shape, dim=3, of_w=trace.rays.power_w,
                     rays=trace.rays.n_rays, where=where, within_deg=within_deg)


def spot_profile_3d(trace: SetupTrace3D, centre: Sequence[float], axis_deg: float, radius_mm: float, *,
                    rings: Optional[int] = None, radii: Sequence[float] = ()) -> SpotProfile:
    """The light that left the parts across a disc of ``radius_mm`` at ``centre`` (scene (a, b)), square to
    ``axis_deg``, as a profile (core `spot_profile`): its share equals `delivered_3d`'s fraction on a disc of twice
    the radius, and its rings and unevenness are `LightMerit`'s, out of the ray set's power."""
    p, d, f = _exits(trace.records)
    return spot_profile(p, d, f, centre, axis_deg, radius_mm, rings=rings, radii=radii, of_w=trace.rays.power_w,
                        rays=trace.rays.n_rays)


def segments_3d(trace: SetupTrace3D, until_mm: float, *, axis: Sequence[float] = (0.0, 0.0)
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every straight piece of every ray of a trace, with the power it carries, in a frame whose third
    coordinate is the scene's axis b (the world's z) and whose origin is the scene point ``axis`` (a, b): the
    measured field's input (``measured_field_3d.track_sums_rz``, the axis of revolution the third coordinate).

    The piece from event k - 1 to event k carries ``flux[k]`` (what the ray carries into event k). The light that
    left the parts goes on from its last event along its last direction: up to the plane ``b = until_mm`` if it
    rises, else ``until_mm`` mm on. A ray absorbed ends where it is absorbed.

    Returns:
        (p0, p1, power): (k, 3), (k, 3), (k,).
    """
    shift = np.array([float(axis[0]), 0.0, float(axis[1])])
    p0, p1, w = [], [], []
    for r in trace.records:
        pts = np.asarray(r.points, float) - shift
        if len(pts) < 2:
            continue
        flux = np.asarray(r.flux, float)
        left = r.end in (ESCAPED, DETECTOR)
        inner = len(pts) - 1 if not left else len(pts) - 2
        if inner > 0:
            p0.append(pts[:inner])
            p1.append(pts[1:inner + 1])
            w.append(flux[1:inner + 1])
        if left:
            a, d = pts[-2], np.asarray(r.directions[-1], float)
            ell = (until_mm - shift[2] - a[2]) / d[2] if d[2] > 0.0 else until_mm
            if ell > 0.0:
                p0.append(a[None])
                p1.append((a + ell * d)[None])
                w.append(flux[-1:])
    if not p0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    a, b, f = np.concatenate(p0), np.concatenate(p1), np.concatenate(w)
    keep = np.any(a != b, axis=1)
    return a[keep], b[keep], f[keep]


def _receiver_frame(centre: Sequence[float], axis_deg: float):
    t = np.array([np.cos(np.radians(axis_deg)), np.sin(np.radians(axis_deg)), 0.0])
    return t, np.array([-t[1], t[0], 0.0]), np.array([centre[0], centre[1], 0.0])


def _within(q: np.ndarray, u: np.ndarray, half: float, shape: str) -> bool:
    a, c = float(q @ u), float(q[2])
    return (abs(a) <= half and abs(c) <= half) if shape == "square" else a * a + c * c <= half * half


def _face_arrival(r: RayRecord, frame, half: float, shape: str, tol: float) -> Optional[float]:
    """The flux a record brings to a receiver on a face (its first event on the receiver's plane, within it,
    arriving along the axis), or None. ``flux[k]`` is what the ray carries into event k: a coated face's loss at
    event k - 1 is in it."""
    t, u, c0 = frame
    pts = r.points[:, _TO_SCENE] - c0
    dirs = r.directions[:, _TO_SCENE]
    for k in range(1, len(pts)):
        if abs(pts[k] @ t) <= tol and dirs[k] @ t > 0 and _within(pts[k], u, half, shape):
            return float(r.flux[k])
    return None


def _inside_arrival(r: RayRecord, frame, half: float, shape: str) -> Optional[float]:
    """The flux a record brings to a receiver inside a part (its first crossing of the receiver, along the
    axis), or None (it misses, or meets the receiver's back first)."""
    t, u, c0 = frame
    pts = r.points[:, _TO_SCENE] - c0
    h = pts @ t
    for k in range(1, len(pts)):
        if not (h[k - 1] < 0.0 <= h[k] or h[k - 1] > 0.0 >= h[k]):
            continue
        s = h[k - 1] / (h[k - 1] - h[k])
        if not _within(pts[k - 1] + s * (pts[k] - pts[k - 1]), u, half, shape):
            continue
        return float(r.flux[k]) if h[k] > h[k - 1] else None
    return None


def _counted(trace: SetupTrace3D, fluxes: Sequence[Optional[float]], where: str) -> Delivered:
    import math  # noqa: PLC0415

    got = np.array([f for f in fluxes if f is not None], float)
    total = float(got.sum())
    n = trace.rays.n_rays
    var = float((got * got).sum()) - total * total / max(n, 1)
    return Delivered(total, math.sqrt(max(var, 0.0)), trace.rays.power_w, len(got), n, where)


def arrivals_3d(trace: SetupTrace3D, centre: Sequence[float], axis_deg: float, width_mm: float, *,
                shape: str = "disc", tol: float = 1e-6, where: str = "the receiver") -> Delivered:
    """The power that reaches a face of the parts (an immersed receiver), each ray at its first event on the
    receiver's plane within the ``shape`` of ``width_mm``, arriving along ``axis_deg``, with the flux it carried
    there; out of the ray set's power. Measure a receiver in air with ``delivered_3d``."""
    frame = _receiver_frame(centre, axis_deg)
    return _counted(trace, [_face_arrival(r, frame, 0.5 * width_mm, shape, tol) for r in trace.records], where)


def crossings_3d(trace: SetupTrace3D, centre: Sequence[float], axis_deg: float, width_mm: float, *,
                 shape: str = "disc", where: str = "the receiver") -> Delivered:
    """The power that reaches a receiver inside a part (no face there: a cell embedded in the glass), each ray at
    its first crossing of the receiver's ``shape`` of ``width_mm`` at ``centre`` (scene (a, b)), square to
    ``axis_deg``; out of the ray set's power. A ray crossing it along ``axis_deg`` arrives; one crossing it the
    other way meets the receiver's back and is lost. Each segment between two events is straight."""
    frame = _receiver_frame(centre, axis_deg)
    return _counted(trace, [_inside_arrival(r, frame, 0.5 * width_mm, shape) for r in trace.records], where)


def _tube_arrival(r: RayRecord, c0: np.ndarray, radius: float, half_length: float) -> Optional[float]:
    """The flux a record brings to a tube along scene c (its first segment that meets the tube's wall from
    outside, within its length), or None. The last free segment of a ray that left runs on without end."""
    pts = r.points[:, _TO_SCENE]
    last_free = r.end in (ESCAPED, DETECTOR)
    for k in range(1, len(pts)):
        p, q = pts[k - 1], pts[k]
        if last_free and k == len(pts) - 1:
            q = p + r.directions[-1][_TO_SCENE]
        f, d = p[:2] - c0, q[:2] - p[:2]
        a, b, cc = float(d @ d), 2.0 * float(f @ d), float(f @ f) - radius * radius
        disc = b * b - 4.0 * a * cc
        if a == 0.0 or disc < 0.0 or cc < 0.0:
            continue
        t = (-b - np.sqrt(disc)) / (2.0 * a)
        if t < 0.0 or (t > 1.0 and not (last_free and k == len(pts) - 1)):
            continue
        if abs(p[2] + t * (q[2] - p[2])) <= half_length:
            return float(r.flux[k])
    return None


def tube_crossings_3d(trace: SetupTrace3D, centre: Sequence[float], diameter_mm: float, length_mm: float, *,
                      where: str = "the tube") -> Delivered:
    """The power that reaches a tubular receiver (Chaves's CMEC and CMPC), its axis along scene c through
    ``centre`` (scene (a, b)), Ø ``diameter_mm``, ``length_mm`` long and centred on c = 0; each ray at its
    first arrival on the tube's wall, from outside (no part there: the ray passes through it in the trace);
    out of the ray set's power. Its ends take nothing."""
    c0, radius, half = np.asarray(centre[:2], float), 0.5 * float(diameter_mm), 0.5 * float(length_mm)
    return _counted(trace, [_tube_arrival(r, c0, radius, half) for r in trace.records], where)


def tube_arriving(trace: SetupTrace3D, centre: Sequence[float], diameter_mm: float,
                  length_mm: float) -> np.ndarray:
    """Which records reach the tube, as a boolean array over ``trace.records`` (``tube_crossings_3d``'s)."""
    c0, radius, half = np.asarray(centre[:2], float), 0.5 * float(diameter_mm), 0.5 * float(length_mm)
    return np.array([_tube_arrival(r, c0, radius, half) is not None for r in trace.records], bool)


def arriving(trace: SetupTrace3D, centre: Sequence[float], axis_deg: float, width_mm: float, *,
             shape: str = "disc", receiver: str = "air", tol: float = 1e-6) -> np.ndarray:
    """Which records arrive, as a boolean array over ``trace.records``: with ``receiver`` ``"air"``
    ``delivered_3d``'s rays, ``"face"`` ``arrivals_3d``'s, ``"inside"`` ``crossings_3d``'s."""
    if receiver not in ("air", "face", "inside"):
        raise ValueError(f"receiver is 'air', 'face' or 'inside', got {receiver!r}")
    frame, half = _receiver_frame(centre, axis_deg), 0.5 * width_mm
    out = np.zeros(len(trace.records), bool)
    for k, r in enumerate(trace.records):
        if receiver == "face":
            out[k] = _face_arrival(r, frame, half, shape, tol) is not None
        elif receiver == "inside":
            out[k] = _inside_arrival(r, frame, half, shape) is not None
        elif r.end in (ESCAPED, DETECTOR) and len(r.points) >= 2:
            one = delivered(r.points[-2:-1, _TO_SCENE], r.directions[-1:, _TO_SCENE], [1.0], centre, axis_deg,
                            width_mm, shape=shape, dim=3)
            out[k] = one.rays_in == 1
    return out


def render_setup_3d(trace: SetupTrace3D, *, arrived: Optional[np.ndarray] = None, n_show: int = 80,
                    end_length: float = 0.0, cut_mm: Optional[float] = None,
                    cut_centre: Sequence[float] = (0.0, 0.0), part_opacity: float = 0.4,
                    discs: Sequence[tuple] = (), tubes: Sequence[tuple] = (), panels: Sequence[tuple] = (),
                    light_discs: Sequence[tuple] = (), light_panels: Sequence[tuple] = (), title: str = "",
                    views: Sequence[str] = ("oblique", "side", "top", "end"), seed: int = 0):
    """The parts and ``n_show`` of the rays, from four sides.

    Args:
        arrived: Which records arrived (``arriving``): drawn orange, the rest grey.
        end_length: How far a ray that left is drawn past its last event, mm.
        cut_mm: Draw each ray only within this distance of ``cut_centre`` (scene (a, b)): a long throw cut short.
        part_opacity: The parts' opacity, so that the rays inside them show.
        discs: Receivers or targets to draw, each ``(centre (a, b), axis_deg, diameter_mm)``: a disc square to
            the axis, in blue.
        panels: Rectangular ones, each ``(p1 (a, b), p2 (a, b), length_mm)``: from p1 to p2, and along c, in blue.
        tubes: Tubular receivers to draw, each ``(centre (a, b), diameter_mm, length_mm)``, along c, in blue.
        light_discs, light_panels: Emitters, as ``discs`` and ``panels``, in amber; a light disc may carry a fourth
            number, its depth out of the plane: an ellipse.
    """
    import vtk  # noqa: PLC0415

    from .visualization.renderers import (RevolvedProfileRenderer3D, RevolvedProfileSheetRenderer3D,  # noqa: PLC0415
                                          ExtrudedPolygonRenderer3D, SweptProfileRenderer3D)
    from .visualization.snapshot import polyline_actor, show_views  # noqa: PLC0415

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    for c in trace.components:
        kind = type(c).__name__
        if kind == "RevolvedProfileSolid":
            RevolvedProfileRenderer3D().render(c, renderer)
        elif kind == "RevolvedProfileSheet":
            RevolvedProfileSheetRenderer3D().render(c, renderer)
        elif kind in ("ExtrudedPolygonSolid", "ExtrudedProfileSheet"):
            ExtrudedPolygonRenderer3D().render(c, renderer)
        elif kind == "SweptProfileSolid":
            SweptProfileRenderer3D().render(c, renderer)
        else:
            raise ValueError(f"no renderer for a {kind}")
    actors = renderer.GetActors()
    actors.InitTraversal()
    for _ in range(actors.GetNumberOfItems()):
        actors.GetNextActor().GetProperty().SetOpacity(part_opacity)
    for centre, axis_deg, diameter in discs:
        renderer.AddActor(_disc_actor(vtk, centre, axis_deg, diameter))
    for centre, diameter, length in tubes:
        renderer.AddActor(_tube_actor(vtk, centre, diameter, length))
    for p1, p2, length in panels:
        renderer.AddActor(_panel_actor(vtk, p1, p2, length))
    for centre, axis_deg, diameter, *depth in light_discs:
        renderer.AddActor(_disc_actor(vtk, centre, axis_deg, diameter, colour=_AMBER, depth=depth[0] if depth else None))
    for p1, p2, length in light_panels:
        renderer.AddActor(_panel_actor(vtk, p1, p2, length, colour=_AMBER))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(trace.records), size=min(n_show, len(trace.records)), replace=False)
    good, bad = [], []
    for k in pick:
        r = trace.records[int(k)]
        pts = r.points
        if r.end in (ESCAPED, DETECTOR) and len(pts) >= 2:
            pts = np.vstack([pts[:-1], pts[-2] + end_length * r.directions[-1]])
        if cut_mm is not None:
            o = np.array([cut_centre[0], 0.0, cut_centre[1]])
            pts = _cut(pts - o, cut_mm) + o if len(_cut(pts - o, cut_mm)) else np.zeros((0, 3))
        if len(pts) < 2:
            continue
        (good if arrived is not None and arrived[int(k)] else bad).append(pts)
    if good:
        renderer.AddActor(polyline_actor(good, (0.90, 0.45, 0.05), width=1.2))
    if bad:
        renderer.AddActor(polyline_actor(bad, (0.55, 0.55, 0.55), width=0.8))
    return show_views(renderer, views, title=title or None)


_BLUE, _AMBER = (0.15, 0.35, 0.85), (0.95, 0.65, 0.10)


def _disc_actor(vtk, centre: Sequence[float], axis_deg: float, diameter: float, colour: Sequence[float] = _BLUE,
                depth: Optional[float] = None):
    """A flat disc square to an in-plane axis, at a scene point, in the world (x = a, y = c, z = b); with a
    ``depth``, an ellipse: ``diameter`` in the plane, ``depth`` out of it."""
    a = np.radians(axis_deg)
    disc = vtk.vtkRegularPolygonSource()
    disc.SetNumberOfSides(64)
    disc.SetRadius(0.5 * float(diameter))
    disc.SetCenter(float(centre[0]), 0.0, float(centre[1]))
    disc.SetNormal(float(np.cos(a)), 0.0, float(np.sin(a)))
    disc.GeneratePolygonOn()
    source = disc
    if depth is not None and float(depth) != float(diameter):
        stretch = vtk.vtkTransform()                  # out of the plane is world y: stretched about the centre
        stretch.Translate(float(centre[0]), 0.0, float(centre[1]))
        stretch.Scale(1.0, float(depth) / float(diameter), 1.0)
        stretch.Translate(-float(centre[0]), 0.0, -float(centre[1]))
        source = vtk.vtkTransformPolyDataFilter()
        source.SetTransform(stretch)
        source.SetInputConnection(disc.GetOutputPort())
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(source.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*colour)
    return actor


def _panel_actor(vtk, p1: Sequence[float], p2: Sequence[float], length: float, colour: Sequence[float] = _BLUE):
    """A rectangle from a scene point to another and ``length`` along c, in the world (x = a, y = c, z = b)."""
    plane = vtk.vtkPlaneSource()
    half = 0.5 * float(length)
    plane.SetOrigin(float(p1[0]), -half, float(p1[1]))
    plane.SetPoint1(float(p2[0]), -half, float(p2[1]))
    plane.SetPoint2(float(p1[0]), half, float(p1[1]))
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(plane.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*colour)
    return actor


def _tube_actor(vtk, centre: Sequence[float], diameter: float, length: float):
    """A cylinder along c at a scene point, in the world (x = a, y = c, z = b): vtk's cylinder is along y."""
    tube = vtk.vtkCylinderSource()
    tube.SetResolution(48)
    tube.SetRadius(0.5 * float(diameter))
    tube.SetHeight(float(length))
    tube.SetCenter(float(centre[0]), 0.0, float(centre[1]))
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(tube.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.15, 0.35, 0.85)
    return actor


def _cut(points: np.ndarray, radius: float) -> np.ndarray:
    """A polyline kept within ``radius`` of the origin (each segment clipped where it leaves)."""
    out = [points[0]] if np.linalg.norm(points[0]) <= radius else []
    for a, b in zip(points[:-1], points[1:]):
        inside_a, inside_b = np.linalg.norm(a) <= radius, np.linalg.norm(b) <= radius
        if inside_a and inside_b:
            out.append(b)
            continue
        d = b - a
        qa, qb, qc = d @ d, 2 * a @ d, a @ a - radius * radius
        disc = qb * qb - 4 * qa * qc
        if qa == 0 or disc < 0:
            continue
        roots = sorted(((-qb - np.sqrt(disc)) / (2 * qa), (-qb + np.sqrt(disc)) / (2 * qa)))
        for t in roots:
            if 0 <= t <= 1:
                out.append(a + t * d)
        if inside_b:
            out.append(b)
    return np.array(out) if out else np.zeros((0, 3))


__all__ = ["SetupTrace3D", "arrivals_3d", "arriving", "crossings_3d", "delivered_3d", "exit_rays_3d", "eye_exposure_3d",
           "pupil_images_3d", "render_setup_3d", "segments_3d", "spot_profile_3d", "trace_setup_3d", "tube_arriving",
           "tube_crossings_3d"]
