"""
Python-specific module: test the seeded 3D SMS lens traced in Optiland (C-SMS3D-05, C-BRIDGE-20)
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
The RR SMS 3D lens grown from a seed curve, fitted and traced
===============================================================================
- Both faces fitted over a rectangle inside the design and closed by a
  free-form plate (flat sides): a collimated beam along w1 lands on R2 and
  one along w2 on R1, from either seed.
- The seed's shape sets the other field: grown from the top of a 2D SMS
  lens designed for fronts tilted in y, the lens images them about as
  well as that 2D lens; from a straight seed, three times worse and short
  of the receiver.
- A plate's B-spline bottom need only lie below the top point by point:
  a lens whose rim is higher than its centre's bottom is accepted.
===============================================================================
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import ExtendedSourceConfig, IrradianceDetectorConfig, NSQMaterial, NSQScene, Spectrum
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.optical_elements.freeform import BSplineSurface, fit_height_field
from ray_tracing_shapely.optical_elements.prisms.sms_adjust import Front, adjust_path_lengths
from ray_tracing_shapely.optical_elements.prisms.sms_chain import SMSPoint
from ray_tracing_shapely.optical_elements.sms3d import Front3D, SeedCurve, design_seeded_lens_3d
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.freeform import FreeformPlateSolid

THETA, F, H, N, T = 5.0, 1.0, 6.0, 1.5, 0.6
GLASS = NSQMaterial(IdealMaterial(n=N))
RECT = ((-0.9, 0.9), (-0.85, 0.85))


def _d3(a):
    return (math.sin(math.radians(a)), 0.0, -math.cos(math.radians(a)))


def _d2(a):
    return (math.sin(math.radians(a)), -math.cos(math.radians(a)))


def _plate(seed):
    design = design_seeded_lens_3d(Front3D.plane((0, 0, 10), _d3(THETA)), Front3D.plane((0, 0, 10), _d3(-THETA)),
                                   Front3D.point((-F / 2, 0, -H)), Front3D.point((F / 2, 0, -H)), N, seed, T,
                                   seeds=21, skin=8)
    faces = []
    for P, normals in (design.top, design.bottom):
        inside = (np.abs(P[:, 0]) <= RECT[0][1]) & (np.abs(P[:, 1]) <= RECT[1][1])
        faces.append(fit_height_field(P[inside], normals[inside], RECT, (24, 24)).surface.to_dict())
    return FreeformPlateSolid("L", faces[0], faces[1], GLASS, name_prefix="L.", coating=SimpleCoating(1.0, 0.0))


@pytest.fixture(scope="module")
def plates():
    flat = adjust_path_lengths(Front.plane((0.0, 10.0), _d2(THETA)), Front.plane((0.0, 10.0), _d2(-THETA)),
                               Front.point((-F / 2, -H)), Front.point((F / 2, -H)), SMSPoint((0.0, 0.0), (0.0, 1.0)),
                               N, T, steps=60)
    seed = SeedCurve.from_2d([q.p for q in flat.top], [q.n for q in flat.top])
    return {"sms": _plate(seed), "line": _plate(SeedCurve.line(seed.y_range[1]))}


def _spot(plate, tx, ty):
    """Centroid and rms about it, on the receivers' plane, of a collimated beam leaning tx toward +x, ty +y."""
    sc = NSQScene()
    sc.component_registry.add(plate.name, plate)
    sc.add_source("B", CoordinateSystem(z=1.0, rx=math.pi + math.radians(ty), ry=-math.radians(tx)),
                  ExtendedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=1.7, height=1.6,
                                       half_angle_deg=0.0))
    sc.add_detector("R", CoordinateSystem(z=-H), IrradianceDetectorConfig(width=20, height=20, num_pixels_x=1,
                                                                          num_pixels_y=1))
    res = sc.trace(num_rays=2000, seed=3, max_depth=20, backend=NumpyBackend(seed=3), record_paths=True)
    recs = split_rays(res.ray_paths["events"])
    end = np.array([r.points[-1][:2] for r in recs if tuple(r.faces) == ("L.TOP", "L.BOTTOM", "")])
    assert len(end) > 0.95 * len(recs)                 # leaning, a few rays near the rim meet a side
    c = end.mean(axis=0)
    return c, math.sqrt(np.mean(np.sum((end - c) ** 2, axis=1)))


@pytest.mark.validation
def test_c_sms3d_05_each_design_front_lands_on_its_receiver_from_either_seed(plates):
    for plate in plates.values():
        for tx, receiver in ((THETA, 0.5), (-THETA, -0.5)):
            c, rms = _spot(plate, tx, 0.0)
            assert abs(c[0] - receiver) < 1e-4 and abs(c[1]) < 1e-4 and rms < 3e-4


@pytest.mark.validation
def test_c_sms3d_05_the_seeds_shape_sets_the_other_field(plates):
    c_sms, rms_sms = _spot(plates["sms"], 0.0, THETA)
    c_line, rms_line = _spot(plates["line"], 0.0, THETA)
    assert abs(c_sms[1] - 0.5) < 1e-3 and rms_sms < 8e-3                  # about the 2D seed lens's own
    assert rms_line > 2.5 * rms_sms and 0.5 - c_line[1] > 5e-3            # a straight seed: worse, and short


def test_c_bridge_20_a_plates_bottom_need_only_lie_below_its_top_pointwise():
    top = BSplineSurface.from_function(lambda x, y: 0.5 * (x ** 2 + y ** 2), ((-1, 1), (-1, 1)), (6, 6))
    bottom = BSplineSurface.from_function(lambda x, y: 0.45 * (x ** 2 + y ** 2) - 0.1, ((-1, 1), (-1, 1)), (6, 6))
    assert bottom.heights.max() > top.heights.min()                        # the control hulls overlap
    FreeformPlateSolid("P", top.to_dict(), bottom.to_dict(), GLASS)
