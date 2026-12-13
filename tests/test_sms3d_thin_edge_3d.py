"""
Python-specific module: test the 3D SMS thin-edge lens traced in Optiland (C-SMS3D-03, C-BRIDGE-20)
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
A trimmed B-spline face, and the thin-edge lens made of two of them
===============================================================================
- A trimmed face is met where the first root of the untrimmed surface whose
  (x, y) is inside the outline is: roots outside it are passed over (the
  brute-force search's answer); a trim off the rectangle, or not simple, is
  refused.
- The thin-edge lens, its two faces fitted to the design's points and
  normals and trimmed to its edge, is closed (a ray inside meets a face),
  and images each input front onto its receiver: w1's light to R2, w2's to
  R1 (C-SMS3D-03). A lens whose top is below its bottom is refused.
===============================================================================
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import ExtendedSourceConfig, IrradianceDetectorConfig, NSQMaterial, NSQScene, Spectrum
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.optical_elements.freeform import BSplineSurface, fit_height_field
from ray_tracing_shapely.optical_elements.sms3d import Front3D, design_thin_edge_lens_3d
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.freeform import FreeformLensSolid
from ray_tracing_shapely_optiland.geometry import BSplineSurfaceGeometry

GLASS = NSQMaterial(IdealMaterial(n=1.5))


def _wavy():
    return BSplineSurface.from_function(lambda x, y: 0.3 * np.cos(3 * x) + 0.1 * y, ((-1, 1), (-1, 1)), (14, 6))


def _circle(r, m=64):
    a = np.linspace(0.0, 2 * math.pi, m, endpoint=False)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


@pytest.mark.validation
def test_c_bridge_20_a_trimmed_face_is_met_at_its_first_root_inside_the_outline():
    surface = _wavy()
    outline = _circle(0.7)
    geom = BSplineSurfaceGeometry.from_dict(surface.to_dict(), trim=outline)
    polygon = shapely.Polygon(outline)
    rng = np.random.default_rng(7)
    o = np.column_stack([rng.uniform(-1.5, 1.5, 300), rng.uniform(-1.5, 1.5, 300), np.full(300, 0.6)])
    d = np.column_stack([rng.normal(size=300), rng.normal(size=300), -rng.uniform(0.15, 1.0, 300)])
    d /= np.linalg.norm(d, axis=1, keepdims=True)              # shallow rays cross the waves several times
    t, _, hit, _ = geom.ray_intersect(o, d)
    ts = np.linspace(1e-9, 8.0, 40001)
    passed_over = 0
    for k in range(300):
        p = o[k] + ts[:, None] * d[k]
        inside = (np.abs(p[:, 0]) <= 1) & (np.abs(p[:, 1]) <= 1)
        f = np.where(inside, p[:, 2] - surface.sag(np.clip(p[:, 0], -1, 1), np.clip(p[:, 1], -1, 1)), np.nan)
        roots = np.nonzero(f[:-1] * f[1:] <= 0.0)[0]
        want = None
        for i in roots:
            if shapely.intersects_xy(polygon, *p[i, :2]):
                want = ts[i]
                break
            passed_over += 1
        assert hit[k] == (want is not None), k
        if want is not None:
            assert abs(t[k] - want) < 2 * (ts[1] - ts[0]), k
    assert passed_over > 20                                    # rays met the surface outside the trim first
    with pytest.raises(ValueError, match="leaves the surface"):
        BSplineSurfaceGeometry.from_dict(surface.to_dict(), trim=_circle(1.2))
    with pytest.raises(ValueError, match="simple polygon"):
        BSplineSurfaceGeometry.from_dict(surface.to_dict(), trim=[(0, 0), (0.5, 0.5), (0.5, 0), (0, 0.5)])


def _d3(a):
    return (math.sin(math.radians(a)), 0.0, -math.cos(math.radians(a)))


@pytest.fixture(scope="module")
def lens():
    design = design_thin_edge_lens_3d(Front3D.plane((0, 0, 10), _d3(5.0)), Front3D.plane((0, 0, 10), _d3(-5.0)),
                                      Front3D.point((-0.5, 0, -3)), Front3D.point((0.5, 0, -3)), 1.5, h=0.0,
                                      reach=20.0, edge_points=16, seeds=16)
    outline = design.edge_outline(360)
    ext = 1.01 * np.abs(outline).max(axis=0)
    domain = ((-ext[0], ext[0]), (-ext[1], ext[1]))
    top = fit_height_field(*design.top, domain, (32, 32), smoothing=1e-3)
    bottom = fit_height_field(*design.bottom, domain, (32, 32), smoothing=1e-3)
    return FreeformLensSolid("L", top.surface.to_dict(), bottom.surface.to_dict(), outline, GLASS,
                             name_prefix="L.", coating=SimpleCoating(1.0, 0.0))


@pytest.mark.validation
def test_c_sms3d_03_the_fitted_lens_is_closed_and_images_each_input_onto_its_receiver(lens):
    rng = np.random.default_rng(4)
    xy = rng.uniform(-3.5, 3.5, size=(400, 2))
    xy = xy[shapely.intersects_xy(shapely.Polygon(lens.outline), xy[:, 0], xy[:, 1])]
    zt, zb = lens.top.sag(xy[:, 0], xy[:, 1]), lens.bottom.sag(xy[:, 0], xy[:, 1])
    start = np.column_stack([xy, zb + rng.uniform(0.1, 0.9, len(xy)) * (zt - zb)])
    d = rng.normal(size=start.shape)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    met = lens.top.ray_intersect(start, d)[2] | lens.bottom.ray_intersect(start, d)[2]
    assert met.all()                                           # a ray inside the glass meets a face

    for theta, receiver in ((5.0, 0.5), (-5.0, -0.5)):           # w1's light to R2, w2's to R1
        sc = NSQScene()
        sc.component_registry.add(lens.name, lens)
        sc.add_source("B", CoordinateSystem(z=8.0, rx=math.pi, ry=-math.radians(theta)),
                      ExtendedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=6.8,
                                           height=6.8, half_angle_deg=0.0))
        sc.add_detector("R", CoordinateSystem(z=-3.0), IrradianceDetectorConfig(width=20, height=20, num_pixels_x=1,
                                                                                num_pixels_y=1))
        res = sc.trace(num_rays=1000, seed=3, max_depth=20, backend=NumpyBackend(seed=3), record_paths=True)
        recs = split_rays(res.ray_paths["events"])
        through = [r for r in recs if tuple(r.faces) == ("L.TOP", "L.BOTTOM", "")]
        assert len(through) > 0.98 * len(recs)                 # the beam is inside the edge but for its corners
        spot = np.array([r.points[-1][:2] for r in through]) - np.array([receiver, 0.0])
        assert np.linalg.norm(spot.mean(axis=0)) < 2e-3
        assert math.sqrt(np.mean(np.sum(spot ** 2, axis=1))) < 0.015     # 1.5 % of the receivers' spacing


def test_c_bridge_20_a_lens_whose_top_is_below_its_bottom_is_refused(lens):
    with pytest.raises(ValueError, match="not above the bottom"):
        FreeformLensSolid("X", lens.bottom_surface, lens.top_surface, lens.outline, GLASS)
