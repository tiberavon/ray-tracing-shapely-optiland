"""
Python-specific module: test invariants 3d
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
What a 3D ray keeps (C-SYM-06), the trough CPC against the rotational one, and
a revolve lit by a square die
===============================================================================
- C-SYM-06, traced through Optiland and read back with the 2D scene's media:
  p3 kept to round-off through an extruded prism (refraction and total
  internal reflection), h through the revolved Example 9.1 RR lens and along
  a rotational CPC; each check on rays whose invariant is far from 0;
- application 1, a CPC of 20 degrees: the trough (an extrusion of mirrors,
  exact in 2D for every ray, C-SYM-07) transmits a step; the rotational one,
  built from its spline arms, falls from 0.9 to 0.1 over about 2.7 degrees,
  against the 2.5 of Winston, Minano and Benitez (Nonimaging Optics, Fig. 4.19);
- application 3: a square Lambertian die on the axis of a revolve is a C4
  light, a rectangle C2, a point the whole rotation; the reduction report
  keeps the claim at meridional rays and gives the die's skew share, which
  the 3D trace's own rays bear out.
===============================================================================
"""

import math
import warnings

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import IrradianceDetectorConfig, NSQScene
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.core.glass_spans import outline_coords
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.developer_tests.test_flowline_designs import traced_share, unit
from ray_tracing_shapely.optical_elements import generators as gn
from ray_tracing_shapely.optical_elements.flowline import CPC
from ray_tracing_shapely.optical_elements.mirrors.spline import SplineMirror
from ray_tracing_shapely.optical_elements.prisms.equilateral import EquilateralPrism
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile, export_sheet_profile
from ray_tracing_shapely.optical_elements.prisms.rr_lens import RRLens
from ray_tracing_shapely_optiland.compare_jobs import components_3d
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.invariants import Frame, check_invariants
from ray_tracing_shapely_optiland.sources import build_source_3d

TH = 20.0
AXIS = ((0.0, 0.0), (0.0, 1.0))
DIE = {"name": "die", "kind": "patch", "position": [0.0, 2.2], "direction_deg": -90, "emission": "lambertian",
       "size": [0.4, 0.4], "wavelength_um": 0.55}


def _trace(component, sources, rays, max_depth=30):
    scene = NSQScene()
    for spec in sources:
        cs, config = build_source_3d(spec)
        scene.add_source(spec["name"], cs, config)
        scene.source_registry.get(spec["name"]).name = spec["name"]
    scene.component_registry.add(component.name, component)
    scene.add_detector("__parked", CoordinateSystem(y=1e6),
                       IrradianceDetectorConfig(width=1e-6, height=1e-6, num_pixels_x=1, num_pixels_y=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = scene.trace(num_rays=rays, seed=1, max_depth=max_depth, backend=NumpyBackend(seed=1),
                             record_paths=True)
    return split_rays(result.ray_paths["events"])


def _rr():
    return RRLens(Scene(), (-1.0, 2.0), (1.0, 2.0), (-0.5, -2.0), (0.5, -2.0),
                  seed_n_angle_deg=303.3, seed_x_angle_deg=42.7, name="lens")


def _cpc_sheet():
    s = Scene()
    cpc = CPC(s, 1.0, TH, name="cpc")
    arms = [SplineMirror.from_conic(s, m, 33) for m in cpc.mirrors]
    gn.declare(cpc, gn.Revolve(*AXIS))
    profile = export_sheet_profile(arms, symmetry=gn.generator_of(cpc).to_profile(),
                                   physical_params={}, numerical_params={})
    (sheet,) = components_3d([{"name": "cpc", "profile": profile, "reflectance": 1.0}])
    top = cpc.mirrors[0].point_at(cpc.mirrors[0].extent[1])
    return cpc, sheet, profile, top[1], abs(top[0])


def test_p3_is_kept_through_an_extruded_prism():
    prism = EquilateralPrism(Scene(), 2.0, n=1.5)
    prism.name = "prism"
    gn.declare(prism, gn.Extrude(8.0))
    profile = export_profile(prism, physical_params={"n": 1.5}, numerical_params={})
    (solid,) = components_3d([{"name": "prism", "profile": profile, "n": 1.5}])
    die = dict(DIE, position=[0.0, 1.5], size=[0.3, 0.3])
    records = _trace(solid, [die], 400)
    report = check_invariants(records, profile["symmetry"], [(outline_coords(prism.path), 1.5)])
    assert report.kind == "p3" and report.checked >= 100            # the rays that meet the prism (148 of 400)
    assert report.largest > 0.5                                  # skew rays, far from the section plane
    assert report.worst_drift < 1e-12, report.as_dict()


def test_h_is_kept_through_a_revolved_lens():
    lens = _rr()
    gn.declare(lens, gn.Revolve(*AXIS))
    profile = export_profile(lens, physical_params={"n": 1.5}, numerical_params={})
    (solid,) = components_3d([{"name": "lens", "profile": profile, "n": 1.5}])
    cone = dict(DIE, emission="uniform", half_angle_deg=18.0)    # into the lens, skew rays still
    records = _trace(solid, [cone], 400)
    report = check_invariants(records, profile["symmetry"], [(outline_coords(lens.path), 1.5)])
    assert report.kind == "h" and report.checked >= 200 and report.largest > 0.03      # 261 of 400 meet it
    assert report.worst_drift < 1e-12, report.as_dict()
    # the medium is read from the section: inside the lens a ray's h is n times its geometric one
    frame = Frame.of(profile["symmetry"])
    assert frame.to_section(np.array([0.3, 0.4, 1.0])) == pytest.approx((-0.5, 1.0))


def _pencils(top, radius, theta_deg, n=15):
    grid = [(x, y) for x in np.linspace(-radius, radius, n) for y in np.linspace(-radius, radius, n)
            if math.hypot(x, y) < radius * 0.999]
    return [{"name": f"p{k}", "kind": "pencil", "position": [x, top - 1e-6, y], "direction_deg": -90 + theta_deg,
             "wavelength_um": 0.55} for k, (x, y) in enumerate(grid)]


@pytest.fixture(scope="module")
def rotational():
    cpc, sheet, profile, top, radius = _cpc_sheet()
    out = {}
    for theta in (16.0, 18.0, 19.0, 20.0, 21.0, 22.0, 24.0):
        records = _trace(sheet, _pencils(top, radius, theta), 145, max_depth=60)
        out[theta] = (sum(1 for r in records if r.directions[-1][2] < 0) / len(records), records)
    return profile, out


@pytest.mark.validation
def test_h_is_kept_along_a_rotational_cpc(rotational):
    profile, runs = rotational
    records = runs[19.0][1]
    report = check_invariants(records, profile["symmetry"])
    assert report.checked >= 100 and report.largest > 0.1 and report.worst_drift < 1e-12, report.as_dict()


def _crossing(points, level):
    for (a, ta), (b, tb) in zip(points, points[1:]):
        if (ta - level) * (tb - level) <= 0 and ta != tb:
            return a + (b - a) * (ta - level) / (ta - tb)
    raise AssertionError(f"no crossing of {level}")


@pytest.mark.validation
def test_the_trough_is_a_step_and_the_rotational_cpc_is_rounded(rotational):
    _, runs = rotational
    t3d = {th: v[0] for th, v in runs.items()}
    assert t3d[16.0] == 1.0 and t3d[24.0] == 0.0 and 0.4 < t3d[20.0] < 0.6
    width = _crossing(sorted(t3d.items()), 0.1) - _crossing(sorted(t3d.items()), 0.9)
    assert 2.0 < width < 3.5                                     # Winston, Minano and Benitez: about 2.5 degrees at 20

    # the trough: an extrusion of mirrors, so the 2D trace is the 3D answer for every ray (C-SYM-07)
    probe = CPC(Scene(), 1.0, TH)
    (d, c), (a, b) = probe.aperture, probe.receiver

    def share(theta):
        t = math.radians(theta)
        direction = unit(math.sin(t), -math.cos(t))
        rays = [((d[0] + (c[0] - d[0]) * (k + 0.5) / 200, d[1] - 1e-6), direction) for k in range(200)]
        return traced_share(lambda s: CPC(s, 1.0, TH), rays, (a, b))
    assert share(19.5) == pytest.approx(1.0) and share(20.5) == pytest.approx(0.0)
    s, cpc = Scene(), CPC(Scene(), 1.0, TH, name="trough")
    for m in cpc.objects():
        s.add_object(m)
    gn.declare(cpc, gn.Extrude(10.0))
    assert gn.reduction_report(s).exact_for == "all rays"


@pytest.mark.validation
def test_a_square_die_lights_a_revolve_with_c4():
    point = {"name": "p", "kind": "point", "position": [0.0, 2.2], "direction_deg": -90, "emission": "lambertian"}
    assert gn.light_group([point], AXIS).continuous == "rotation"
    assert gn.light_group([DIE], AXIS).rotations == 4 and gn.light_group([DIE], AXIS).continuous is None
    assert gn.light_group([dict(DIE, size=[0.4, 0.2])], AXIS).rotations == 2
    assert gn.light_group([dict(DIE, position=[0.01, 2.2])], AXIS).notes == ("die is 0.01 off the axis",)

    lens = _rr()
    scene = Scene()
    scene.add_object(lens)
    gn.declare(lens, gn.Revolve(*AXIS))
    report = gn.reduction_report(scene, sources=[DIE], max_offset=0.05)
    assert report.exact_for == "meridional rays" and report.light_group.rotations == 4
    share = gn.skew_share(DIE, AXIS, 0.05)["skew_share"]
    assert f"{100 * share:.1f} % of its flux passes the axis farther than 0.05" in report.note
    assert gn.reduction_report(scene, sources=[point]).exact_for == "all rays"

    # the 3D trace's own rays: the share leaving the die farther than 0.05 from the axis
    profile = export_profile(lens, physical_params={"n": 1.5}, numerical_params={})
    (solid,) = components_3d([{"name": "lens", "profile": profile, "n": 1.5}])
    records = _trace(solid, [DIE], 2000)
    offsets = []
    for r in records:
        p0, d0 = r.points[0], r.directions[1]
        perp = math.hypot(d0[0], d0[1])
        offsets.append(abs(p0[0] * d0[1] - p0[1] * d0[0]) / perp)
    measured = sum(1 for h in offsets if h > 0.05) / len(offsets)
    assert measured == pytest.approx(share, abs=0.04)
