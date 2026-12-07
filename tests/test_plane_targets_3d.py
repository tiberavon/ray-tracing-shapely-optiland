"""
Python-specific module: test plane targets 3d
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
A point source with I0 / cos^3 lights a plane uniformly, traced in 3D
(C-PLANE-01)
===============================================================================
The rays of the intensity (`targets.rays_for_intensity`), as a rayfile at a
point, traced through the bridge onto a plane at D and at 3 D: the rings'
irradiance is the mean to the sampling's accuracy, and E D^2 = I0 at both.
The 2D law (1/cos^2) traced in 3D falls as cos theta instead.
===============================================================================
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import IrradianceDetectorConfig, NSQScene
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.optical_elements import targets as tg
from ray_tracing_shapely.optical_elements.sources.rayfile import Rayfile
from ray_tracing_shapely_optiland.irradiance import disc_profile
from ray_tracing_shapely_optiland.sources import add_rayfile_source_3d

N = 10_000
THETA_MAX = math.radians(40.0)


def _rings(law_dim, D, rings=8):
    dirs, flux = tg.rays_for_intensity(lambda t: tg.intensity_for_uniform_plane(t, law_dim), THETA_MAX, N)
    rayfile = Rayfile(np.zeros((N, 3)), dirs, flux, spectrum_nm=np.array([[550.0, 1.0]]))
    scene = NSQScene()
    add_rayfile_source_3d(scene, "point", rayfile, (0.0, 0.0), 0.0)                  # along world +x
    scene.add_detector("plane", CoordinateSystem(x=D, ry=math.pi / 2),
                       IrradianceDetectorConfig(width=4 * D, height=4 * D, num_pixels_x=2, num_pixels_y=2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        events = scene.trace(num_rays=N, seed=1, max_depth=3, backend=NumpyBackend(seed=1),
                             record_paths=True).ray_paths["events"]
    R = 0.98 * D * math.tan(THETA_MAX)
    return disc_profile(events, radius=R, rings=rings, centre=(D, 0.0, 0.0), axis=(1.0, 0.0, 0.0)), R


def test_c_plane_01_i0_over_cos3_lights_a_plane_at_any_distance():
    I0 = 1.0 / (math.pi * math.tan(THETA_MAX) ** 2)          # 1 W in the cone: Φ = π I0 tan²θ_max
    for D in (10.0, 30.0):
        disc, R = _rings(3, D)
        assert np.abs(np.asarray(disc.profile) - 1.0).max() < 2e-3
        assert disc.received / (math.pi * R * R) * D * D == pytest.approx(I0, rel=1e-3)


def test_c_plane_01_the_2d_law_in_3d_falls_as_cos_theta():
    disc, R = _rings(2, 10.0)
    edges = np.asarray(disc.edges)
    mid = 0.5 * (edges[:-1] + edges[1:])
    cos_t = 10.0 / np.hypot(10.0, mid)
    shape = np.asarray(disc.profile) / cos_t
    assert shape.max() / shape.min() - 1.0 < 0.02 and disc.profile[0] / disc.profile[-1] > 1.2
