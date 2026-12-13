"""
Python-specific module: test the SMS 3D Köhler lens traced in Optiland (C-K3D-04, C-BRIDGE-20)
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
The SMS 3D Köhler lens, its faces fitted with a step at each channel edge
===============================================================================
- The base SMS 3D lens images a beam's direction in x onto a point of the
  receivers' line: the spot moves with the beam.
- Cut into Köhler channels, by either construction, the lens spreads any
  beam within the fronts' angles over the receivers' segment R1 R2: the
  spot does not move (the integration), and the same share lands on it.
- In y it is not integrated: a beam tilted in y moves the spot as the base
  lens's does (a one-directional integrator, Chaves §12.6).
- A B-spline with knots of multiplicity p + 1 (a jump) is a plate's face
  like any other.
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
from ray_tracing_shapely.optical_elements.sms3d import Front3D, SeedCurve, design_seeded_lens_3d, design_sms_kohler_3d
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.freeform import FreeformPlateSolid
from ray_tracing_shapely_optiland.geometry import BSplineSurfaceGeometry

THETA, F, H, N, T = 5.0, 1.0, 6.0, 1.5, 0.6
GLASS = NSQMaterial(IdealMaterial(n=N))
RECT = ((-0.9, 0.9), (-0.85, 0.85))


def _d3(a):
    return (math.sin(math.radians(a)), 0.0, -math.cos(math.radians(a)))


def _d2(a):
    return (math.sin(math.radians(a)), -math.cos(math.radians(a)))


FRONTS = (Front3D.plane((0, 0, 10), _d3(THETA)), Front3D.plane((0, 0, 10), _d3(-THETA)),
          Front3D.point((-F / 2, 0, -H)), Front3D.point((F / 2, 0, -H)))


def _plate(top, bottom):
    return FreeformPlateSolid("L", top.to_dict(), bottom.to_dict(), GLASS, name_prefix="L.",
                              coating=SimpleCoating(1.0, 0.0))


@pytest.fixture(scope="module")
def plates():
    flat = adjust_path_lengths(Front.plane((0.0, 10.0), _d2(THETA)), Front.plane((0.0, 10.0), _d2(-THETA)),
                               Front.point((-F / 2, -H)), Front.point((F / 2, -H)), SMSPoint((0.0, 0.0), (0.0, 1.0)),
                               N, T, steps=60)
    seed = SeedCurve.from_2d([q.p for q in flat.top], [q.n for q in flat.top])
    lens = design_seeded_lens_3d(*FRONTS, N, seed, T, seeds=21, skin=8)
    faces = []
    for P, normals in (lens.top, lens.bottom):
        inside = (np.abs(P[:, 0]) <= RECT[0][1]) & (np.abs(P[:, 1]) <= RECT[1][1])
        faces.append(fit_height_field(P[inside], normals[inside], RECT, (24, 24)).surface)
    out = {"base": _plate(*faces)}
    for method in ("edge", "mid"):
        k = design_sms_kohler_3d(*faces, *FRONTS, N, method, rows=21, count=9)
        out[method] = _plate(k.surface("top", (3, 12)).surface, k.surface("bottom", (3, 12)).surface)
    return out


def _spot(plate, tx, ty, rays=4000):
    """The points on the receivers' plane of a collimated beam over the lens leaning tx toward +x, ty +y."""
    sc = NSQScene()
    sc.component_registry.add(plate.name, plate)
    sc.add_source("B", CoordinateSystem(z=1.0, rx=math.pi + math.radians(ty), ry=-math.radians(tx)),
                  ExtendedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=1.6, height=1.5,
                                       half_angle_deg=0.0))
    sc.add_detector("R", CoordinateSystem(z=-H), IrradianceDetectorConfig(width=20, height=20, num_pixels_x=1,
                                                                          num_pixels_y=1))
    res = sc.trace(num_rays=rays, seed=3, max_depth=20, backend=NumpyBackend(seed=3), record_paths=True)
    recs = split_rays(res.ray_paths["events"])
    end = np.array([r.points[-1][:2] for r in recs if tuple(r.faces) == ("L.TOP", "L.BOTTOM", "")])
    assert len(end) > 0.98 * len(recs)
    return end


@pytest.mark.validation
def test_c_k3d_04_cut_into_channels_the_lens_integrates_in_x_by_either_construction(plates):
    for tx in (-4.0, 4.0):                                                   # the base lens images a direction
        assert abs(np.median(_spot(plates["base"], tx, 0.0)[:, 0]) - F / 2 * tx / THETA) < 0.01
    for method in ("edge", "mid"):
        shares = []
        for tx in (-4.0, 0.0, 4.0):
            x = _spot(plates[method], tx, 0.0)[:, 0]
            shares.append(np.mean(np.abs(x) <= F / 2))
            assert abs(np.median(x)) < 0.02                                  # spread over R1 R2, whatever tx
            counts, _ = np.histogram(x, bins=np.linspace(-F / 2, F / 2, 11))
            assert counts.std() / counts.mean() < 0.12                       # flat (4000 rays: 5 % of noise)
        assert min(shares) > 0.9 and max(shares) - min(shares) < 0.03


@pytest.mark.validation
def test_c_k3d_04_in_y_it_is_not_integrated(plates):
    base = np.median(_spot(plates["base"], 0.0, 3.0)[:, 1])
    for method in ("edge", "mid"):
        assert abs(np.median(_spot(plates[method], 0.0, 3.0)[:, 1]) - base) < 0.01


@pytest.mark.validation
def test_c_bridge_20_a_b_spline_with_a_jump_traces_as_the_library_surface(plates):
    surface = plates["edge"].surface
    geometry = BSplineSurfaceGeometry.from_dict(surface)
    ours = BSplineSurface.from_dict(surface)
    knots = np.asarray(surface["knots_x"])
    jumps = [k for k in np.unique(knots[4:-4]) if np.count_nonzero(knots == k) == 4]   # multiplicity p + 1
    assert len(jumps) == 27                                     # 13 channel edges a side and the axis (no step)
    edge = jumps[14]                                            # the first channel edge on x > 0
    x = np.array([np.nextafter(edge, -np.inf), edge, 0.5 * (edge + jumps[15])])
    y = np.full(3, 0.7)                                       # off y = 0, where the steps are (on it: 2D's, ~1e-6)
    assert np.allclose(np.asarray(geometry.sag(x, y), dtype=float), ours.sag(x, y), atol=1e-12)
    assert abs(ours.sag(x[:1], y[:1])[0] - ours.sag(x[1:2], y[1:2])[0]) > 1e-3   # it jumps there
