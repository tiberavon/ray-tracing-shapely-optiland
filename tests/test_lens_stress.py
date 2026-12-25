"""
Python-specific module: test lens stress -- W, S, R, the Petzval radius and the elements of an Optiland lens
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
lens_stress
===============================================================================
A plano-convex singlet read from Optiland's rays: all its power on one of two
surfaces (W = 1/√2), its Petzval radius −n f from its surfaces, its one
element's focal length the lens's, and a real ray's n sin I where it can be
found by hand (y/R for the marginal ray at the curved face, sin θ for the
chief ray through the stop at the vertex, unchanged through the plane face).
Two such lenses share the power and lower W. An object at a finite distance,
a surface moved off the axis and a lens without a stop are refused.
===============================================================================
"""
import math
import warnings

import numpy as np
import pytest

from ray_tracing_shapely_optiland.imaging import D_LINE_UM, glass_index, prescription_optic
from ray_tracing_shapely_optiland.lens_stress import (element_focal_lengths, lens_stress, n_sin_i, paraxial_surfaces,
                                                      ray_stress_of)

warnings.simplefilter("ignore")
BK7 = ("N-BK7", "schott")


def _singlet(**kw):
    o = prescription_optic([(51.68, 4.0, BK7), (math.inf, 97.0, None)], epd=10.0, field_angles_deg=[0.0, 5.0],
                           wavelengths_um=[D_LINE_UM], **kw)
    o.updater.image_solve()
    return o


def test_a_singlet_reads_as_the_book_says():
    o = _singlet()
    n = glass_index("N-BK7", D_LINE_UM)
    s = lens_stress(o)
    assert s["W"] == pytest.approx(1 / math.sqrt(2), rel=1e-9)
    assert s["k"] == 2
    assert s["petzval_radius"] == pytest.approx(-n * s["focal_length"], rel=1e-9)
    assert s["elements"] == [pytest.approx(s["focal_length"], rel=1e-12)]
    assert s["S"] > 0
    marginal = n_sin_i(o, 0.0, 1.0)
    assert marginal[0] == pytest.approx(5.0 / 51.68, rel=1e-9)
    chief = n_sin_i(o, 1.0, 0.0)
    assert chief == [pytest.approx(math.sin(math.radians(5.0)), rel=1e-9)] * 2
    R = ray_stress_of(o, rays=((0.0, 1.0),))
    assert R[(0.0, 1.0)] == pytest.approx(math.sqrt(sum(v * v for v in marginal) / 2))


def test_splitting_the_power_lowers_w_and_the_stop_is_found():
    two = prescription_optic([(103.36, 3.0, BK7), (math.inf, 1.0, None), (103.36, 3.0, BK7), (math.inf, 95.0, None)],
                             epd=10.0, field_angles_deg=[0.0, 5.0], wavelengths_um=[D_LINE_UM], stop=2)
    two.updater.image_solve()
    s = lens_stress(two)
    assert s["W"] < 1 / math.sqrt(2)
    assert len(s["elements"]) == 2 and element_focal_lengths(two) == s["elements"]
    surfaces, stop = paraxial_surfaces(two)
    assert stop == 1 and len(surfaces) == 4
    assert np.isfinite([x.y for x in surfaces]).all()


def test_what_it_cannot_read_is_refused():
    finite = prescription_optic([(51.68, 4.0, BK7), (math.inf, 150.0, None)], epd=10.0, field_heights=[0.0, 1.0],
                                wavelengths_um=[D_LINE_UM], object_distance=300.0)
    with pytest.raises(ValueError, match="at infinity"):
        lens_stress(finite)
    moved = _singlet()
    moved.surfaces.surfaces[1].geometry.cs.y = 0.5
    with pytest.raises(ValueError, match="off the axis"):
        n_sin_i(moved, 0.0, 1.0)
