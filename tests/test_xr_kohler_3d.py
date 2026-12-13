"""
Python-specific module: test the XR Köhler concentrator traced in Optiland (C-K3D-02, C-BRIDGE-20)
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
The XR Köhler concentrator, its faces fitted and traced
===============================================================================
- The mirror is a reflective B-spline face folded on x = 0 and y = 0; the
  secondary a plate turned upside down, its lower face the four oval
  sectors folded the same way, the receiver its flat top.
- Sunlight (a disc of 0.265°) straight down and tilted 0.7°: the spot is the
  receiver's square and its edges hold, as in the reference trace.
- A folded B-spline (a knot of full multiplicity) is a geometry like any
  other: the bridge's sag is the library's on both sides of the fold.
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
from optiland.nonsequential.components.reflective import ReflectiveComponent

from ray_tracing_shapely.optical_elements.freeform import design_xr_kohler, spot_report
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.freeform import FreeformPlateSolid
from ray_tracing_shapely_optiland.geometry import BSplineSurfaceGeometry

PATH = ("M", "S.TOP", "S.BOTTOM")


@pytest.fixture(scope="module")
def xr():
    design = design_xr_kohler()
    return design, design.primary_surface().surface, design.secondary_surface().surface


def _spot(xr, tilt_deg, rays=4000):
    design, primary, secondary = xr
    zR = design.receiver_z
    sc = NSQScene()
    sc.add_component("M", ReflectiveComponent(CoordinateSystem(), BSplineSurfaceGeometry.from_dict(primary.to_dict()),
                                              reflectance=1.0, name="M"))
    plate = FreeformPlateSolid("S", secondary.to_dict(), 0.0, NSQMaterial(IdealMaterial(n=design.n)),
                               cs=CoordinateSystem(z=zR, rx=math.pi), name_prefix="S.", coating=SimpleCoating(1.0, 0.0))
    sc.component_registry.add(plate.name, plate)
    sc.add_source("B", CoordinateSystem(z=zR + 0.5, rx=math.pi, ry=-math.radians(tilt_deg)),
                  ExtendedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=2.0, height=2.0,
                                       half_angle_deg=0.265))
    sc.add_detector("D", CoordinateSystem(z=zR + 0.6), IrradianceDetectorConfig(width=10, height=10, num_pixels_x=1,
                                                                                num_pixels_y=1))
    res = sc.trace(num_rays=rays, seed=3, max_depth=20, backend=NumpyBackend(seed=3), record_paths=True)
    recs = split_rays(res.ray_paths["events"])
    end = np.array([r.points[len(PATH)][:2] for r in recs if r.faces[:len(PATH)] == PATH])   # points[0]: the birth
    met = sum(1 for r in recs if r.faces)           # the source's square drifts off the mirror when tilted
    return len(end) / met, end


@pytest.mark.validation
def test_c_k3d_02_traced_the_spot_is_the_receiver_and_its_edges_hold_as_in_the_reference(xr):
    design = xr[0]
    spots = {}
    for tilt in (0.0, 0.7):
        kept, end = _spot(xr, tilt)
        ref = design.trace(12000, (tilt, 0.0), seed=2)
        assert abs(kept - ref.kept) < 0.02
        spots[tilt] = spot_report(end, design.receiver)
        reference = spot_report(ref.points, design.receiver)
        assert spots[tilt]["inside"] > 0.97
        for edge in ("x0", "x1", "y0", "y1"):
            assert abs(spots[tilt][edge] - reference[edge]) < 2e-3                  # 4000 rays: the edges' noise
    assert spots[0.0]["edge_offset"] < 0.03 * design.receiver
    for edge in ("x0", "x1", "y0", "y1"):
        assert abs(spots[0.7][edge] - spots[0.0][edge]) < 0.05 * 2.0 * design.receiver


def test_c_bridge_20_a_folded_b_spline_traces_as_the_library_surface(xr):
    _, primary, secondary = xr
    for surface in (primary, secondary):
        geometry = BSplineSurfaceGeometry.from_dict(surface.to_dict())
        (x0, x1), (y0, y1) = surface.domain
        x = np.concatenate([np.linspace(x0, x1, 9), [-1e-12, 0.0, 1e-12]])
        y = np.concatenate([np.linspace(y0, y1, 9), [0.0, 1e-12, -1e-12]])
        assert np.allclose(np.asarray(geometry.sag(x, y), dtype=float), surface.sag(x, y), atol=1e-12)
