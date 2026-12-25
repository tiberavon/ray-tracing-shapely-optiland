"""
Python-specific module: test lens decentred -- a decentred listing in Optiland, focused by two real rays: functional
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
A decentred listing built in Optiland and focused by two close real rays
===============================================================================
Made-up systems:
- A spherical mirror tilted by α: two close rays in the tilt's plane find
  Coddington's tangential focal length f cos θ, and across it the sagittal
  f / cos θ. Tilted by β, the same with x and y exchanged.
- A 45° fold mirror in front of a lens, set up with a new-axis surface and
  again in the global convention: both give the unfolded lens's focal length
  and back focus from the core's matrix.
- The axis-only planes left out, the stop kept, and the refusals.

A textbook's decentred systems are in
`notebooks/49_kidger_intermediate_optical_design/49_p9_decentred_systems`.
===============================================================================
"""
import math
import warnings

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.imaging import abcd_matrix
from ray_tracing_shapely.optical_elements.imaging.decentred import DecentredSurface as S
from ray_tracing_shapely_optiland.lens_decentred import decentred_optic, trace_rays, two_ray_focus

warnings.simplefilter("ignore")
TILT = 10.0


def test_a_tilted_mirror_has_coddingtons_two_focal_lengths():
    th = math.radians(2 * TILT) / 2                               # the axial ray meets the mirror at the tilt
    for alpha, beta, along, across in ((TILT, 0.0, [0, 1e-3, 0], [1e-3, 0, 0]), (0.0, TILT, [1e-3, 0, 0], [0, 1e-3, 0])):
        lens = decentred_optic([S(-1 / 200.0, 0.0, mirror=True, alpha=alpha, beta=beta), S(0.0, -100.0)], epd=10.0)
        t = two_ray_focus(lens, [0, 0, -10], [0, 0, 1], along)
        s = two_ray_focus(lens, [0, 0, -10], [0, 0, 1], across)
        assert t.efl == pytest.approx(100.0 * math.cos(th), rel=2e-5)
        assert s.efl == pytest.approx(100.0 / math.cos(th), rel=2e-5)
        assert t.distance == pytest.approx(t.efl, rel=2e-5)
        assert t.gap < 1e-8
        # the axial ray leaves at twice the tilt
        assert math.degrees(math.acos(-t.direction[2])) == pytest.approx(2 * TILT, abs=1e-9)


def _lens_after(fold):
    # a fold, then a 6 mm biconvex lens (n 1.5, R 50/-50) 20 mm after it, and the image 40 mm behind the lens
    return decentred_optic(fold + [S(1 / 50.0, 20.0), S(-1 / 50.0, 6.0, index=1.5), S(0.0, 40.0)], epd=10.0)


def test_a_fold_set_up_two_ways_is_the_unfolded_lens():
    new_axis = _lens_after([S(0.0, 10.0, mirror=True, alpha=45.0), S(0.0, 0.0, new_axis=True, alpha=-90.0)])
    flat = abcd_matrix([1 / 50.0, -1 / 50.0], [6.0], [1.0, 1.5, 1.0])
    efl, back = -1.0 / flat[1, 0], -flat[0, 0] / flat[1, 0]
    f = two_ray_focus(new_axis, [0, 0, -10], [0, 0, 1], [1e-3, 0, 0])     # smaller offsets lose digits
    assert f.efl == pytest.approx(efl, rel=1e-6)
    assert f.distance == pytest.approx(back, rel=1e-6)
    assert f.point == pytest.approx([0, -(20 + 6 + back), 10], abs=1e-4)
    assert new_axis.index_of == {1: 1, 2: None, 3: 2, 4: 3, 5: 4}
    glob = decentred_optic([S(0.0, 10.0, mirror=True, alpha=45.0), S(1 / 50.0, 0.0, dy=-20.0, alpha=-90.0),
                            S(-1 / 50.0, 0.0, dy=-26.0, alpha=-90.0, index=1.5), S(0.0, 0.0, dy=-66.0, alpha=-90.0)],
                           epd=10.0)
    g = two_ray_focus(glob, [0, 0, -10], [0, 0, 1], [1e-3, 0, 0])
    assert g.point == pytest.approx(f.point, abs=1e-9) and g.efl == pytest.approx(f.efl, rel=1e-12)
    pts, dirs = trace_rays(glob, [[0, 0, -10]], [[0, 0, 1]])
    assert pts.shape == (4, 1, 3) and dirs[0][0] == pytest.approx([0, -1, 0], abs=1e-12)


def test_refusals():
    with pytest.raises(ValueError):
        decentred_optic([S(0.0, 0.0)], epd=1.0)
    with pytest.raises(ValueError):
        decentred_optic([S(0.0, 0.0), S(0.0, 1.0)], epd=1.0, stop=3)
    afocal = decentred_optic([S(0.0, 0.0, mirror=True, alpha=10.0), S(0.0, -10.0)], epd=1.0)
    with pytest.raises(ValueError):
        two_ray_focus(afocal, [0, 0, -10], [0, 0, 1], [0, 1e-3, 0])
    assert np.isfinite(trace_rays(afocal, [[0, 0, -10]], [[0, 0, 1]])[0]).all()
