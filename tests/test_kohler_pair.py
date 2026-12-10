"""
Python-specific module: test the Köhler pair's plates as solids -- traced by Optiland, ray by ray the pair's own trace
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
The Köhler pair as solids (`kohler_pair.pair_components`, `C-K3D-06`)
===============================================================================
Optiland's rays, Fresnel off, born at random above the pair: each leaves
where and as the pair's own NumPy trace says, plate 2 shifted and turned.
===============================================================================
"""

import math

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import ExtendedSourceConfig, IrradianceDetectorConfig, NSQScene, Spectrum
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.freeform import SeparableKohlerPair
from ray_tracing_shapely.optical_elements.prisms.kohler_plates import periodic_plates
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.kohler_pair import pair_components


@pytest.mark.parametrize("shift, turn", [((0.0, 0.0), 0.0), ((0.25, -0.1), 8.0)])
def test_c_k3d_06_optiland_traces_the_pair_as_the_pair_does(shift, turn):
    pair = SeparableKohlerPair(*periodic_plates(Scene(), 10.0, 4.0, (0.0, 0.0), 1.0, 3, 0.02, gap=0.5))
    scene = NSQScene()
    for c in pair_components(pair, shift, turn, fresnel=False):
        scene.component_registry.add(c.name, c)
    scene.add_source("beam", CoordinateSystem(z=0.5, rx=math.pi),
                     ExtendedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=3.6, height=3.6,
                                          half_angle_deg=4.0))
    scene.add_detector("away", CoordinateSystem(z=-500.0), IrradianceDetectorConfig(width=1e-3, height=1e-3,
                                                                                     num_pixels_x=1, num_pixels_y=1))
    res = scene.trace(num_rays=400, seed=2, max_depth=30, backend=NumpyBackend(seed=2), record_paths=True)
    rays = split_rays(res.ray_paths["events"])
    faces = ("plate1.TOP", "plate1.BOTTOM", "plate2.BOTTOM", "plate2.TOP")
    assert len(rays) == 400 and {tuple(r.faces) for r in rays} == {faces}
    mine = pair.trace(np.array([r.points[0] for r in rays]), np.array([r.directions[0] for r in rays]), shift, turn)
    assert mine.through.all()
    assert mine.exit == pytest.approx(np.array([r.points[4] for r in rays]), abs=1e-7)
    assert mine.direction == pytest.approx(np.array([r.directions[-1] for r in rays]), abs=1e-7)
