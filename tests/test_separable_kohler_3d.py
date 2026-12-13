"""
Python-specific module: test the separable Köhler plate traced in Optiland (C-K3D-01, C-BRIDGE-20)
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
The separable Köhler plate in 3D
===============================================================================
- On a cell row's centre plane, in x and in y, the plate traces as the
  extruded 2D section (itself the 2D trace, C-BRIDGE-19): in the plane to
  the fit, out of it by the other section's slope there.
- Fresnel off (a coating), a collimated beam straight down: every cell keeps
  its light, as every 2D channel does (but the sliver between a top junction
  and the bottom's, the 2D design's own); tilted in x by 3 degrees, each
  column loses what its 2D channel loses.
- A plate with a B-spline bottom is closed; a bottom over another rectangle
  or not below the top is refused.
===============================================================================
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import ExtendedSourceConfig, IrradianceDetectorConfig, NSQMaterial, NSQScene, Spectrum
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.base import _get_transform

from ray_tracing_shapely.analysis.kohler_view import channel_passages, channel_report
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.core.scene_objs import Beam
from ray_tracing_shapely.optical_elements.freeform import BSplineSurface, SeparableKohlerArray
from ray_tracing_shapely.optical_elements.prisms.kohler import PeriodicKohlerLens
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.compare import trace_pencils_3d
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.freeform import FreeformPlateSolid
from ray_tracing_shapely_optiland.scene_bridge import ExtrudedPolygonSolid

GLASS = NSQMaterial(IdealMaterial(n=1.5))
NO_FRESNEL = SimpleCoating(1.0, 0.0)


def _lens(scene=None):
    return PeriodicKohlerLens.for_beam(scene or Scene(), 5.0, (0.0, 0.0), 1.0, 2, 0.1, 1.5, partial_reflect=False)


@pytest.fixture(scope="module")
def array():
    return SeparableKohlerArray(_lens())


def _plate(array, cs=None, coating=None):
    return FreeformPlateSolid("S", array.top.to_dict(), array.bottom.to_dict(), GLASS, cs=cs, name_prefix="S.",
                              edge_samples=2, coating=coating)


def _exits(components, rays):
    """Each pencil's mean exit point and direction over its rays through two faces."""
    out = []
    for pencil in trace_pencils_3d(components, rays, rays_per_pencil=4):
        through = [p for p in pencil if len(p.faces) == 2 and p.end == "escaped"]
        out.append((np.mean([p.point for p in through], axis=0), np.mean([p.direction for p in through], axis=0)))
    return out


def test_c_k3d_01_on_a_centre_plane_the_plate_traces_as_the_2d_section(array):
    sym = {"kind": "extrude", "extrude_axis": "y", "plane_axes": ["x", "z"], "length": 4.0}
    profile = json.loads(json.dumps(export_profile(_lens(), symmetry=sym, physical_params={}, numerical_params={})))
    section = _exits([ExtrudedPolygonSolid("E", profile, GLASS, name_prefix="E.")],
                     [((x, 1.2), -90.0 + a) for x in (-1.7, -0.6, 0.3, 1.45) for a in (0.0, 3.0)])
    yc = array.centres("y")[2]
    for cs in (CoordinateSystem(y=-yc), CoordinateSystem(y=-yc, rz=math.pi / 2)):   # the row at yc; the column
        plate = _exits([_plate(array, cs)], [((x, 1.2), -90.0 + a) for x in (-1.7, -0.6, 0.3, 1.45)
                                             for a in (0.0, 3.0)])
        for (p, d), (q, e) in zip(plate, section):
            assert abs(p[0] - q[0]) + abs(p[2] - q[2]) < 1e-6          # in the plane: the fit's
            assert abs(d[0] - e[0]) + abs(d[2] - e[2]) < 1e-6
            assert abs(d[1]) < array.on_axis_slope()                  # out of it: the slope at the centre


def _cells(array, tilt_deg, rays=4000):
    """The cell report of a collimated square beam leaning ``tilt_deg`` toward +x, Fresnel off."""
    sc = NSQScene()
    plate = _plate(array, coating=NO_FRESNEL)
    sc.component_registry.add(plate.name, plate)
    src = CoordinateSystem(z=1.0, rx=math.pi, ry=-math.radians(tilt_deg))
    sc.add_source("B", src, ExtendedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=3.8,
                                                 height=3.8, half_angle_deg=0.0))
    sc.add_detector("R", CoordinateSystem(z=-500.0), IrradianceDetectorConfig(width=1e-3, height=1e-3,
                                                                              num_pixels_x=1, num_pixels_y=1))
    res = sc.trace(num_rays=rays, seed=3, max_depth=40, backend=NumpyBackend(seed=3), record_paths=True)
    recs = split_rays(res.ray_paths["events"])
    assert {tuple(r.faces) for r in recs} == {("S.TOP", "S.BOTTOM")}      # no Fresnel branch
    entry = np.array([r.points[1][:2] for r in recs])
    exit_ = np.array([r.points[2][:2] for r in recs])
    return array.cell_report(entry, exit_)


def _loss_2d(theta_deg):
    """Per 2D channel, left to right, its crosstalk under a beam leaning ``theta_deg`` toward +x."""
    scene = Scene()
    lens = _lens(scene)
    scene.add_object(lens)
    a, h = math.radians(theta_deg), 1.9
    scene.add_object(Beam(scene, {"p1": {"x": -h * math.cos(a), "y": 1.2 - h * math.sin(a)},
                                  "p2": {"x": h * math.cos(a), "y": 1.2 + h * math.sin(a)}, "emisAngle": 0.0}))
    scene.ray_density = 1000.0
    rows = {r["channel"]: r["crosstalk"] for r in channel_report(lens, channel_passages(scene, lens))["channels"]}
    return [rows[k] for k in sorted(rows, key=lambda k: (k > 0, abs(k) if k > 0 else -abs(k)))]


@pytest.mark.validation
def test_c_k3d_01_flat_on_every_cell_keeps_its_light_and_tilted_in_x_each_column_loses_its_2d_share(array):
    straight = _cells(array, 0.0)
    assert len(straight["cells"]) == 16 and straight["kept"] > 0.999   # but the sliver between the junctions
    tilted = _cells(array, 3.0)
    loss_2d = _loss_2d(3.0)
    assert loss_2d[-1] == 0.0 and min(loss_2d[:-1]) > 0.02          # the column the beam leans into loses none
    for i, want in enumerate(loss_2d):
        column = [c for c in tilted["cells"] if c["cell"][0] == i]
        got = sum(c["entered"] * c["loss"] for c in column) / sum(c["entered"] for c in column)
        assert got == pytest.approx(want, abs=0.015), (i, got, want)   # ~1000 rays a column


def test_c_bridge_20_a_plate_with_a_bspline_bottom_is_closed_and_a_bad_bottom_is_refused():
    top = BSplineSurface.from_function(lambda x, y: 0.1 * np.cos(2 * x) * np.cos(3 * y), ((-1, 1), (-1, 1)), (8, 8))
    bottom = BSplineSurface.from_function(lambda x, y: -1.0 + 0.05 * x * y, ((-1, 1), (-1, 1)), (5, 6))
    plate = FreeformPlateSolid("P", top.to_dict(), bottom.to_dict(), GLASS)
    rng = np.random.default_rng(4)
    for _ in range(60):                                  # a ray inside the glass, any direction, meets a face
        start = np.array([rng.uniform(-0.95, 0.95), rng.uniform(-0.95, 0.95), rng.uniform(-0.9, -0.15)])
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        met = False
        for face in plate.surfaces:
            t_vec, rot = _get_transform(face.cs)
            met |= bool(face.geometry.ray_intersect(((start - t_vec) @ rot)[None], (d @ rot)[None])[2][0])
        assert met, "a ray inside the plate escaped through a gap"
    narrow = BSplineSurface.from_function(lambda x, y: -1.0 + 0 * x, ((-1, 0.9), (-1, 1)), (5, 5))
    with pytest.raises(ValueError, match="rectangle"):
        FreeformPlateSolid("P", top.to_dict(), narrow.to_dict(), GLASS)
    high = BSplineSurface.from_function(lambda x, y: -0.05 + 0 * x, ((-1, 1), (-1, 1)), (5, 5))
    with pytest.raises(ValueError, match="below the top"):
        FreeformPlateSolid("P", top.to_dict(), high.to_dict(), GLASS)
