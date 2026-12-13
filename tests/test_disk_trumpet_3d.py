"""
Python-specific module: test disk trumpet 3d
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
The revolved trumpet is ideal in 3D (C-FIELD-05)
===============================================================================
A Lambertian disk's flow lines in a meridian plane are the strip's
hyperbolas (field_3d, check 10), so the trumpet's arms, revolved about its
axis, lie on flow surfaces of the disk's 3D field: the hyperboloid
concentrator. Traced by Optiland from its round mouth, skew rays included,
every ray aimed at a point of the virtual disk reaches the receiver's disc,
and none aimed at the ring just outside it does. validity_3d says exactly
this for the trumpet revolved, and not for the CPC.
===============================================================================
"""

import pytest
import math
import warnings

import numpy as np

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import IrradianceDetectorConfig, NSQScene
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.analysis.field_3d import validity_3d
from ray_tracing_shapely.analysis.vector_flux import LambertianSegments
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements import generators as gn
from ray_tracing_shapely.optical_elements.flowline import Trumpet
from ray_tracing_shapely.optical_elements.mirrors.spline import SplineMirror
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_sheet_profile
from ray_tracing_shapely_optiland.compare_jobs import components_3d
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.sources import build_source_3d


def _trace(component, specs):
    scene = NSQScene()
    for spec in specs:
        cs, config = build_source_3d(spec)
        scene.add_source(spec["name"], cs, config)
    scene.component_registry.add(component.name, component)
    scene.add_detector("__parked", CoordinateSystem(y=1e6),
                       IrradianceDetectorConfig(width=1e-6, height=1e-6, num_pixels_x=1, num_pixels_y=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = scene.trace(num_rays=len(specs), seed=1, max_depth=60, backend=NumpyBackend(seed=1),
                             record_paths=True)
    return split_rays(result.ray_paths["events"])


@pytest.mark.validation
def test_the_revolved_trumpet_passes_every_ray_aimed_at_its_disk():
    s = Scene()
    t = Trumpet(s, 2.0, 0.6, 3.0, name="tr")
    gn.declare(t, gn.Revolve((0.0, 0.0), (0.0, 1.0)))
    arms = []
    for m in t.mirrors:
        arm = SplineMirror.from_conic(s, m, 33)
        arm.name = f"{m.name}_spline"
        arms.append(arm)
    profile = export_sheet_profile(arms, symmetry=gn.generator_of(t).to_profile(), physical_params={},
                                   numerical_params={})
    (sheet,) = components_3d([{"name": "tr", "profile": profile, "reflectance": 1.0}])
    top, mouth = t.height, t.entrance[1][0]
    rng = np.random.default_rng(3)

    def pencils(r_lo, r_hi, count):
        """From random points of the round mouth, each toward a random point of the annulus at z = 0
        (in its own x-z plane), skew whenever the start is off the section plane."""
        out = []
        while len(out) < count:
            x, y = rng.uniform(-mouth, mouth, 2)
            xt = rng.uniform(-r_hi, r_hi)
            if math.hypot(x, y) < 0.999 * mouth and r_lo <= math.hypot(xt, y) < r_hi:
                out.append({"name": f"p{len(out)}", "kind": "pencil", "position": [x, top - 1e-6, y],
                            "direction_deg": math.degrees(math.atan2(-top, xt - x)), "wavelength_um": 0.55})
        return out

    def reached(records):
        hit = 0
        for r in records:
            p, d = np.asarray(r.points[-1]), np.asarray(r.directions[-1])
            if d[2] < 0 and math.hypot(*(p - p[2] / d[2] * d)[:2]) <= 0.3 + 1e-6:
                hit += 1
        return hit / len(records)

    inside, outside = pencils(0.0, 0.98, 160), pencils(1.02, 1.5, 80)
    assert sum(1 for p in inside if abs(p["position"][2]) > 0.3) > 60        # many skew rays
    assert reached(_trace(sheet, inside)) == 1.0
    assert reached(_trace(sheet, outside)) == 0.0
    field = LambertianSegments.from_dict(t.design_field())
    assert validity_3d(field, gn.generator_of(t))["exact"] is True
