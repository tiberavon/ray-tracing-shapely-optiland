"""
Python-specific module: test eye exposure from a 3D trace -- the bridge's adapter (C-EYE-08)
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
`pupil_images_3d` reads a trace's exit rays in the scene's frame (a, b, c), the
rays that left and those that ended on a detector, not the absorbed ones
===============================================================================
"""

from types import SimpleNamespace

import numpy as np

from ray_tracing_shapely.optical_elements.eye_safety.exposure_from_rays import pupil_images
from ray_tracing_shapely_optiland.events import RayRecord
from ray_tracing_shapely_optiland.setup_trace import eye_exposure_3d, pupil_images_3d


def _record(k, end, world_start, world_dir):
    pts = np.array([[0.0, 0.0, 0.0], world_start, np.add(world_start, world_dir)])
    dirs = np.array([[0.0, 0.0, 1.0], world_dir, world_dir])
    return RayRecord(k, "source", (), (), end, pts, dirs, np.full(3, 0.5))


def test_the_adapter_measures_the_exit_rays_in_the_scene_frame():
    # world (x, y, z) is the scene's (a, c, b): a ray along world +x leaves along the scene's +a
    records = [_record(0, "escaped", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
               _record(1, "detector", [1.0, 0.1, 0.0], [1.0, 0.0, 0.0]),
               _record(2, "absorbed at pipe.S3", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])]
    trace = SimpleNamespace(records=records)
    kw = dict(centre=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), thetas_deg=(0.0,))
    im = pupil_images_3d(trace, **kw)
    assert im.rays == 2 and int(im.pupil_rays[0]) == 2 and im.pupil_w[0] > 0.0
    starts = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.1]])                # the scene's (a, b, c)
    same = pupil_images(starts, np.array([[1.0, 0.0, 0.0]] * 2), np.full(2, 0.5), **kw)
    np.testing.assert_allclose(im.pupil_w, same.pupil_w)
    assert eye_exposure_3d(trace, **kw).worst_E["theta_deg"] == 0.0
