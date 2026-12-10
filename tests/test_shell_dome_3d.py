"""
Python-specific module: test the shell mixer's dome as a glass solid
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
The dome as a solid (`shell.ShellDomeSolid`, `C-KOH-08`)
===============================================================================
- Optiland's rays leave it as its own NumPy trace says, the dome moved and
  turned;
- it is closed: any line crosses its faces an even number of times.
===============================================================================
"""

import math

import numpy as np
import pytest

from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import ExtendedSourceConfig, IrradianceDetectorConfig, NSQScene, Spectrum
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.base import _get_transform

from ray_tracing_shapely.optical_elements.freeform import ShellDome
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.shell import FACES, ShellDomeSolid


@pytest.fixture(scope="module")
def dome():
    return ShellDome(1.0, 1.5, 2.5)


def test_c_koh_08_optiland_traces_the_dome_as_the_dome_does(dome):
    cs = CoordinateSystem(x=0.4, y=-0.2, z=5.0, rx=0.6, ry=-0.3)
    shift, turn = _get_transform(cs)
    scene = NSQScene()
    solid = ShellDomeSolid("dome", dome, cs=cs, coating=SimpleCoating(1.0, 0.0))
    scene.component_registry.add("dome", solid)
    assert solid.name == "dome" and [f.name for f in solid.surfaces] == [f"dome.{k}" for k in FACES]
    scene.add_source("die", CoordinateSystem(x=0.2, y=0.1, reference_cs=cs), ExtendedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=0.3, height=0.3, half_angle_deg=60.0))
    scene.add_detector("away", CoordinateSystem(z=-500.0), IrradianceDetectorConfig(width=1e-3, height=1e-3,
                                                                                     num_pixels_x=1, num_pixels_y=1))
    res = scene.trace(num_rays=300, seed=2, max_depth=30, backend=NumpyBackend(seed=2), record_paths=True)
    rays = split_rays(res.ray_paths["events"])
    assert len(rays) == 300 and {tuple(r.faces) for r in rays} == {("dome.INNER", "dome.OUTER")}
    mine = dome.trace((np.array([r.points[0] for r in rays]) - shift) @ turn,
                      np.array([r.directions[0] for r in rays]) @ turn)
    assert mine.kept.all()
    assert mine.points[:, 2] @ turn.T + shift == pytest.approx(np.array([r.points[2] for r in rays]), abs=1e-9)
    assert mine.direction @ turn.T == pytest.approx(np.array([r.directions[-1] for r in rays]), abs=1e-9)


def test_c_koh_08_the_dome_is_closed(dome):
    g = np.random.default_rng(3)
    n = 400
    d = g.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    o = g.uniform((-2.4, -2.4, 0.2), (2.4, 2.4, 2.4), (n, 3)) - 8.0 * d
    faces = [f.geometry for f in ShellDomeSolid("dome", dome).surfaces]
    crossed, at, live = np.zeros((n, 3), dtype=int), np.zeros(n), np.ones(n, dtype=bool)
    for _ in range(12):
        hits = np.array([f.ray_intersect(o + at[:, None] * d, d)[0] for f in faces])
        t, k = hits.min(axis=0), hits.argmin(axis=0)
        live &= np.isfinite(t)
        crossed[np.flatnonzero(live), k[live]] += 1
        at = np.where(live, at + np.where(np.isfinite(t), t, 0.0), at)
    assert not live.any()
    assert (crossed.sum(axis=1) % 2 == 0).all()
    assert (crossed.sum(axis=0) > 50).all() and math.isfinite(faces[0].bound)
