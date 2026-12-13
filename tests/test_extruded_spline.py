"""
Python-specific module: test the extruded spline face, a placed extruded solid, and two crossed plates (C-BRIDGE-19)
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
Crossed extrusions
===============================================================================
- ExtrudedSplineGeometry: its hits are the roots of the cubic g(u), its
  normal the curve's, its extent the length; a ray along the extrusion
  never meets it.
- A PeriodicKohlerLens plate exported as an extrusion: its spline faces
  built exactly (the samples on them), its two rims both built (F140), and
  meridional rays traced as in 2D within 1e-9.
- Placed with ``cs``: the plate turned 90 degrees about its axis traces the
  same rays turned; the containment check reads events in its frame.
- Two plates crossed: a collimated beam leaves in the square of half-angle
  alpha (the notebook 34_crossed_kohler measures the pattern).
===============================================================================
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import (CollimatedSourceConfig, IrradianceDetectorConfig, NSQMaterial, NSQScene,
                                    Spectrum)
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.prisms.kohler import PeriodicKohlerLens
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.compare import compare_2d_3d
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.geometry import ExtrudedSplineGeometry
from ray_tracing_shapely_optiland.scene_bridge import (ExtrudedPolygonSolid, build_faces_from_profile,
                                                       check_end_cap_crossings, span_names)

ALPHA = 5.0
GLASS = NSQMaterial(IdealMaterial(n=1.5))


def _lens(scene):
    return PeriodicKohlerLens.for_beam(scene, ALPHA, (0.0, 0.0), 1.0, 2, 0.1, 1.5, partial_reflect=False)


def _profile(length):
    sym = {"kind": "extrude", "extrude_axis": "y", "plane_axes": ["x", "z"], "length": length}
    return json.loads(json.dumps(export_profile(_lens(Scene()), symmetry=sym, physical_params={},
                                                numerical_params={})))


@pytest.fixture(scope="module")
def plate():
    return _profile(4.0)


# --- the geometry ------------------------------------------------------------------


def _arc():
    """A quarter circle of radius 1 as a 4-knot spline, in (x, z)."""
    a = np.linspace(0.0, math.pi / 2, 4)
    return np.column_stack([np.cos(a), np.sin(a)]), np.column_stack([-np.sin(a), np.cos(a)])


@pytest.mark.validation
def test_c_bridge_19_hits_are_the_cubics_roots_and_the_normal_the_curves():
    pts, tans = _arc()
    geom = ExtrudedSplineGeometry(pts, tans, 2.0)
    rng = np.random.default_rng(3)
    o = np.column_stack([rng.uniform(-0.2, 0.2, 40), rng.uniform(-0.3, 0.3, 40), rng.uniform(-0.2, 0.2, 40)])
    phi = rng.uniform(0.3, math.pi / 2 - 0.3, 40)                # inside the arc's ends
    d = np.column_stack([np.cos(phi), rng.uniform(-0.2, 0.2, 40), np.sin(phi)])   # |y| < 1 at the hit
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t, normals, hit, n_geom = geom.ray_intersect(o, d)
    assert hit.all()
    for k in range(40):                          # the nearest root of the cubic, from numpy's own solver
        best = math.inf
        for _, _, (a, b, c, e), _ in geom._segments:
            g = [e[0] * d[k, 2] - e[1] * d[k, 0], c[0] * d[k, 2] - c[1] * d[k, 0],
                 b[0] * d[k, 2] - b[1] * d[k, 0], (a[0] - o[k, 0]) * d[k, 2] - (a[1] - o[k, 2]) * d[k, 0]]
            for u in np.roots(g):
                if abs(u.imag) < 1e-9 and -1e-12 <= u.real <= 1 + 1e-12:
                    u = u.real
                    p = a + u * (b + u * (c + u * e))
                    tt = ((p[0] - o[k, 0]) * d[k, 0] + (p[1] - o[k, 2]) * d[k, 2]) / (d[k, 0] ** 2 + d[k, 2] ** 2)
                    if tt > 1e-9:
                        best = min(best, tt)
        assert t[k] == pytest.approx(best, abs=1e-12)
    p = o + t[:, None] * d
    radial = np.column_stack([p[:, 0], np.zeros(40), p[:, 2]])
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    assert np.abs(np.abs(np.sum(n_geom * radial, axis=1)) - 1.0).max() < 1e-3   # a spline, not a circle
    assert np.all(n_geom[:, 1] == 0.0) and np.all(np.sum(normals * d, axis=1) < 0.0)
    flipped = ExtrudedSplineGeometry(pts, tans, 2.0, flip=True).ray_intersect(o, d)[3]
    assert np.allclose(flipped, -n_geom)


def test_c_bridge_19_the_face_ends_at_its_length_and_a_ray_along_it_passes():
    pts, tans = _arc()
    geom = ExtrudedSplineGeometry(pts, tans, 2.0)
    o = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, -5.0, 0.5]])
    d = np.array([[1.0, 1.3, 1.0], [1.0, 1.5, 1.0], [0.0, 1.0, 0.0]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    hit = geom.ray_intersect(o, d)[2]
    assert hit.tolist() == [True, False, False]          # y at the hit 0.92 and 1.06 against 1; along y
    box = geom.bounding_box((np.zeros(3), np.eye(3)))
    assert box.ymax == pytest.approx(1.0) and box.ymin == pytest.approx(-1.0)
    assert box.xmin < 1e-12 and box.zmin < 1e-12 and box.xmax >= 1.0 and box.zmax >= 1.0     # holds the arc
    with pytest.raises(ValueError, match="positive length"):
        ExtrudedSplineGeometry(pts, tans, 0.0)


# --- the plate ---------------------------------------------------------------------


def test_c_bridge_19_both_rims_are_built_and_other_curves_refused_by_name(plate):
    assert span_names(plate) == ["KT", "RIM", "KB", "RIM-2"]            # F140: two spans labelled RIM
    faces = build_faces_from_profile(plate, GLASS)
    assert list(faces) == ["KT", "RIM", "KB", "RIM-2"]
    assert isinstance(faces["KT"].geometry, ExtrudedSplineGeometry)
    solid = ExtrudedPolygonSolid("P", plate, GLASS, end_caps="refract", name_prefix="P.")
    assert [s.name for s in solid.surfaces] == ["P.KT", "P.RIM", "P.KB", "P.RIM-2", "P.end_cap_neg",
                                                "P.end_cap_pos"]
    assert solid.face("RIM-2") is solid.surfaces[3] and solid.face("P.KB") is solid.surfaces[2]
    circle = copy.deepcopy(plate)
    circle["spans"][0]["curve"] = {"type": "circle", "center": [0.0, -5.0], "radius": 5.0}
    with pytest.raises(NotImplementedError, match="'circle' curve"):
        build_faces_from_profile(circle, GLASS)
    moved = copy.deepcopy(plate)
    moved["points"][5][1] += 1e-6
    with pytest.raises(ValueError, match="sample 5 lies"):
        build_faces_from_profile(moved, GLASS)


def _optics(scene):
    lens = _lens(scene)
    scene.add_object(lens)
    return {"P": lens}


def test_c_bridge_19_the_plate_traces_meridional_rays_as_in_2d(plate):
    solid = ExtrudedPolygonSolid("P", plate, GLASS, end_caps="refract", name_prefix="P.")
    top = max(p[1] for p in plate["points"])
    # off the channels' blends: at a blend (radius 0.05) the pencil's 1e-9 spread
    # turns the exit direction by about 1e-8 (F141)
    rays = [((x, top + 1.0), -90.0 + a) for x in (-1.7, -0.6, 0.4, 1.3) for a in (0.0, 3.0)]
    s = compare_2d_3d(_optics, [solid], rays, rays_per_pencil=4,
                      plane={"point": [0.0, -12.0], "normal_deg": -90.0}).summary()
    assert s["agree"] == len(rays)
    assert s["worst_direction_difference"] < 1e-9 and s["worst_point_difference_mm"] < 1e-8


# --- placed ------------------------------------------------------------------------


def _trace(components, source_cs, rays=300):
    sc = NSQScene()
    for c in components:
        sc.component_registry.add(c.name, c)
    sc.add_source("S", source_cs, CollimatedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0,
                                                         aperture_radius=1.5))
    sc.add_detector("R", CoordinateSystem(z=-300.0), IrradianceDetectorConfig(width=1e-3, height=1e-3,
                                                                              num_pixels_x=1, num_pixels_y=1))
    res = sc.trace(num_rays=rays, seed=1, max_depth=30, backend=NumpyBackend(seed=1), record_paths=True)
    return res.ray_paths["events"]


def test_c_bridge_19_the_plate_turned_traces_the_same_rays_turned(plate):
    turn = CoordinateSystem(rz=math.pi / 2)
    plain = _trace([ExtrudedPolygonSolid("P", plate, GLASS, end_caps="refract")], CoordinateSystem(z=2.0, rx=math.pi))
    turned = _trace([ExtrudedPolygonSolid("P", plate, GLASS, end_caps="refract", cs=turn)],
                    CoordinateSystem(z=2.0, rx=math.pi, reference_cs=CoordinateSystem(rz=math.pi / 2)))
    assert len(plain) == len(turned) > 300
    assert (plain["component_name"] == turned["component_name"]).all()
    xyz = np.column_stack([plain["x"], plain["y"], plain["z"]])
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.abs(xyz @ rot.T - np.column_stack([turned["x"], turned["y"], turned["z"]])).max() < 1e-9


def test_c_bridge_19_the_containment_check_reads_events_in_the_solids_frame(plate):
    cs = CoordinateSystem(x=3.0, rz=math.pi / 2)
    # one ray, in the solid's frame: down through the plate, then out along +y past the cap at y = 2
    local = np.array([[0.5, 0.0, 1.0], [0.5, 0.0, -2.0], [0.5, 3.0, -2.0]])
    world = local @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).T + [3.0, 0.0, 0.0]
    dtype = [("ray_id", int), ("event_type", "U8"), ("x", float), ("y", float), ("z", float), ("L", float),
             ("M", float), ("N", float), ("flux", float), ("component_name", "U16")]
    events = np.array([(0, "hit", *p, 0.0, 0.0, -1.0, 1.0, "P.KT") for p in world], dtype=dtype)
    assert check_end_cap_crossings(events, plate, warn=False, cs=cs)["crossings"] == 1
    assert check_end_cap_crossings(events, plate, warn=False)["crossings"] == 0     # read in the wrong frame


# --- crossed -----------------------------------------------------------------------


@pytest.mark.validation
def test_c_bridge_19_two_crossed_plates_spread_a_beam_over_a_square(plate):
    first = ExtrudedPolygonSolid("P1", plate, GLASS, end_caps="refract", name_prefix="P1.")
    second = ExtrudedPolygonSolid("P2", plate, GLASS, end_caps="refract", name_prefix="P2.",
                                  cs=CoordinateSystem(z=-9.5, rz=math.pi / 2))
    events = _trace([first, second], CoordinateSystem(z=2.0, rx=math.pi), rays=1500)
    main = [r for r in split_rays(events) if tuple(r.faces) == ("P1.KT", "P1.KB", "P2.KT", "P2.KB") and r.end == "escaped"]
    assert len(main) > 1000
    d = np.array([r.directions[-1] for r in main])
    ax, ay = np.degrees(np.arctan2(d[:, 0], -d[:, 2])), np.degrees(np.arctan2(d[:, 1], -d[:, 2]))
    assert np.abs(ax).max() < ALPHA + 0.3 and np.abs(ay).max() < ALPHA + 0.3          # the square
    corners = (np.abs(ax) > 0.7 * ALPHA) & (np.abs(ay) > 0.7 * ALPHA)
    assert 0.04 < corners.mean() < 0.14                                              # 0.09 if uniform


def test_c_bridge_19_the_3d_renderer_draws_a_spline_face_as_a_strip(plate):
    vtk = pytest.importorskip("vtk")
    from ray_tracing_shapely_optiland.visualization.renderers import ExtrudedPolygonRenderer3D

    solid = ExtrudedPolygonSolid("P", plate, GLASS, end_caps="refract", cs=CoordinateSystem(z=-3.0))
    renderer = vtk.vtkRenderer()
    ExtrudedPolygonRenderer3D().render(solid, renderer)
    actors = renderer.GetActors()
    actors.InitTraversal()
    cells = []
    while (actor := actors.GetNextActor()) is not None:
        cells.append(actor.GetMapper().GetInput().GetNumberOfCells())
    segments = len(plate["spans"][0]["curve"]["points"]) - 1
    assert cells == [8 * segments, 1, 8 * segments, 1, 1, 1]       # KT, RIM, KB, RIM-2, the caps
    bounds = actors.GetLastActor().GetMapper().GetInput().GetBounds()
    assert bounds[5] < -3.0 + 0.1                                      # placed by cs
