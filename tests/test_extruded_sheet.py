"""
Python-specific module: test an extruded mirror sheet and a tubular receiver (C-BRIDGE-22)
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
Troughs and light pipes: an extruded sheet
===============================================================================
- C-BRIDGE-22: rays in the section's plane leave an extruded sheet (the angle
  rotator of Chaves's Example 3.5) where they leave its 2D mirrors, in the
  same directions; with mirrored ends a trough (a CMPC onto a tube, θ = 40°)
  delivers all of a ±θ cone to its tube, as its section does in 2D, and
  without them it loses the light that walks out of its ends; the tube counts
  each ray once; the sheet is drawn with its tube; what it refuses.
- A spline face meets a ray through one of its knots: the two segments there
  agree on the knot's side (`ExtrudedSplineGeometry`, and the surface of
  revolution's `SplineRevolutionGeometry`).
===============================================================================
"""

import math

import numpy as np
import pytest

from ray_tracing_shapely.analysis.common_setups import ConcentratorSetup, RaySet, trace_setup_2d
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.flowline import CMPC, AngleRotator
from ray_tracing_shapely.optical_elements.mirrors import mirrors_from_sheet_profile
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_sheet_profile
from ray_tracing_shapely_optiland.compare_jobs import components_3d
from ray_tracing_shapely_optiland.geometry import ExtrudedSplineGeometry, SplineRevolutionGeometry
from ray_tracing_shapely_optiland.scene_bridge import ExtrudedProfileSheet
from ray_tracing_shapely_optiland.setup_trace import (exit_rays_3d, render_setup_3d, trace_setup_3d, tube_arriving,
                                                      tube_crossings_3d)


def _extruded(mirrors, length, **kw):
    return export_sheet_profile(mirrors, symmetry={"kind": "extrude", "length": length}, physical_params={},
                                numerical_params={}, **kw)


@pytest.fixture(scope="module")
def cmpc():
    """The CMPC onto a Ø 3 mm tube at 40°, 60 mm long: the 2D scene, its sheet open and with mirrored ends."""
    scene = Scene()
    c = CMPC(scene, 3.0, 40.0, name="cmpc")
    profile = _extruded(c.mirrors, 60.0)
    open_, closed = components_3d([{"name": "cmpc", "profile": profile, "reflectance": 1.0},
                                   {"name": "cmpc_e", "profile": profile, "reflectance": 1.0, "end_mirrors": 1.0}])
    return c, open_, closed


def test_c_bridge_22_in_plane_rays_leave_where_they_leave_the_2d_mirrors():
    rot = AngleRotator(Scene(), 3.0, 45.0, 50.0, position=(0.0, 0.0), name="rot")
    profile = _extruded(rot.mirrors, 3.0)
    (sheet,) = components_3d([{"name": "rot", "profile": profile, "reflectance": 1.0, "end_mirrors": 1.0}])
    rng = np.random.default_rng(4)
    (G, Q) = rot.entrance
    n = 60
    f = 0.02 + 0.96 * rng.random(n)
    ang = np.radians(rot.entrance_axis_deg + 44.0 * (2 * rng.random(n) - 1))
    d = np.c_[np.cos(ang), np.sin(ang), np.zeros(n)]
    p = np.c_[G[0] + f * (Q[0] - G[0]), G[1] + f * (Q[1] - G[1]), np.zeros(n)] - 0.01 * d
    flux = np.full(n, 1.0 / n)
    tr = trace_setup_3d([sheet], RaySet(p, d, flux, 3, "in-plane rays", 1.0))
    p3, d3, _ = exit_rays_3d(tr)
    scene = Scene()
    for m in mirrors_from_sheet_profile(scene, profile):      # the profile's own 2D mirrors (the arc a spline)
        scene.add_object(m)
    p2, d2, _ = trace_setup_2d(scene, RaySet(p, d, flux, 2, "in-plane rays", 1.0))
    assert len(p3) == len(p2) == n
    assert np.abs(p3[:, 2]).max() < 1e-12 and np.abs(d3[:, 2]).max() < 1e-12
    k3, k2 = np.lexsort((p3[:, 1], p3[:, 0])), np.lexsort((p2[:, 1], p2[:, 0]))
    assert np.abs(p3[k3, :2] - p2[k2, :2]).max() < 1e-7
    assert np.abs(d3[k3, :2] - d2[k2, :2]).max() < 1e-9


@pytest.mark.validation
def test_c_bridge_22_a_trough_with_mirrored_ends_takes_all_of_its_cone(cmpc):
    c, open_, closed = cmpc
    rays = ConcentratorSetup().diffuse_rays(c.aperture_width, (0.0, c.aperture[0][1]), -90.0, half_angle_deg=40.0,
                                            n_rays=1500, length_mm=60.0, lead_mm=0.5, seed=3)
    tr = trace_setup_3d([closed], rays)
    got = tube_crossings_3d(tr, (0.0, 0.0), 3.0, 60.0)
    assert got.fraction == pytest.approx(1.0, abs=1e-12) and got.rays_in == rays.n_rays     # each ray once
    assert int(tube_arriving(tr, (0.0, 0.0), 3.0, 60.0).sum()) == got.rays_in
    leaky = tube_crossings_3d(trace_setup_3d([open_], rays), (0.0, 0.0), 3.0, 60.0)
    assert 0.85 < leaky.fraction < 0.97                     # what walks out of the open ends
    past = ConcentratorSetup().rays(c.aperture_width, (0.0, c.aperture[0][1]), -90.0, tilt_deg=42.0, n_rays=300,
                                    length_mm=60.0, lead_mm=0.5, seed=4)
    assert tube_crossings_3d(trace_setup_3d([closed], past), (0.0, 0.0), 3.0, 60.0).power_w == 0.0


def test_c_bridge_22_the_sheet_renders_with_its_tube(cmpc):
    pytest.importorskip("vtk")
    import matplotlib
    matplotlib.use("Agg")
    c, _, closed = cmpc
    rays = ConcentratorSetup().rays(c.aperture_width, (0.0, c.aperture[0][1]), -90.0, n_rays=30, length_mm=60.0,
                                    seed=1)
    tr = trace_setup_3d([closed], rays)
    fig = render_setup_3d(tr, arrived=tube_arriving(tr, (0.0, 0.0), 3.0, 60.0), n_show=10,
                          tubes=[((0.0, 0.0), 3.0, 60.0)], views=("oblique",))
    assert np.asarray(fig.axes[0].images[0].get_array()).size > 0


def test_c_bridge_22_what_an_extruded_sheet_refuses(cmpc):
    c = cmpc[0]
    profile = _extruded(c.mirrors, 60.0)
    with pytest.raises(ValueError, match="no reflectance"):
        ExtrudedProfileSheet("s", profile, {"cmpc_left": 0.9})
    revolved = {**profile, "symmetry": {"kind": "revolve", "axis": {"point": [0, 0], "direction": [0, 1]}}}
    with pytest.raises(ValueError, match="RevolvedProfileSheet"):
        ExtrudedProfileSheet("s", revolved, 0.9)
    with pytest.raises(ValueError, match="ExtrudedPolygonSolid"):
        ExtrudedProfileSheet("s", {**profile, "body": "solid"}, 0.9)
    sheet = ExtrudedProfileSheet("s", profile, 0.9, end_mirrors=0.8)
    assert sheet.face("cmpc_left").name == "s.cmpc_left" and sheet.face("end_plus").name == "s.end_plus"


def test_a_ray_through_a_knot_meets_the_spline():
    """Rays square to the curve through each knot, from either side: each meets the face there."""
    phi = np.linspace(-2.4, 0.0, 41)
    pts = np.c_[-phi * np.cos(phi) + np.sin(phi), -np.cos(phi) - phi * np.sin(phi)]     # an involute
    tans = np.c_[phi * np.sin(phi), -phi * np.cos(phi)]
    tans[-1] = (0.0, 1.0)
    tans /= np.linalg.norm(tans, axis=1, keepdims=True)
    geom = ExtrudedSplineGeometry(pts, tans, 10.0)
    nrm = np.c_[-tans[:, 1], tans[:, 0]]
    for side in (1.0, -1.0):
        o = np.c_[pts[:, 0] + side * 0.03 * nrm[:, 0], np.zeros(len(pts)), pts[:, 1] + side * 0.03 * nrm[:, 1]]
        d = np.c_[-side * nrm[:, 0], np.zeros(len(pts)), -side * nrm[:, 1]]
        t, _, hit, _ = geom.ray_intersect(o, d, eps=0.0)
        far = np.abs(phi) > 0.3                     # near the cusp the curve bends within the probe's 0.03
        far[0] = far[-1] = False                    # its ends: the probe meets the face at its edge
        assert hit[1:-1].all() and np.abs(t[far] - 0.03).max() < 1e-9
    # the surface of revolution of a meridian monotonic in r: a meridional ray square to it through each knot
    r = np.linspace(0.0, 5.0, 26)
    mer = np.c_[r, 0.1 * r ** 2]
    mt = np.c_[np.ones_like(r), 0.2 * r]
    mt /= np.linalg.norm(mt, axis=1, keepdims=True)
    rev = SplineRevolutionGeometry(mer, mt)
    mn = np.c_[-mt[:, 1], mt[:, 0]]
    for side in (1.0, -1.0):
        o = np.c_[mer[:, 0] + side * 0.03 * mn[:, 0], np.zeros(len(r)), mer[:, 1] + side * 0.03 * mn[:, 1]]
        d = np.c_[-side * mn[:, 0], np.zeros(len(r)), -side * mn[:, 1]]
        t, _, hit, _ = rev.ray_intersect(o, d, eps=0.0)
        assert hit[1:-1].all() and np.abs(t[1:-1] - 0.03).max() < 1e-9
    assert math.isfinite(float(t[1]))
