"""
Python-specific module: test lens layout -- a first-order layout as an Optiland lens, the two paraxial traces compared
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
layout_optic, compare_layout
===============================================================================
Made-up layouts of thin lenses, at infinity and at a finite distance, the stop
inside: Optiland's paraxial marginal and chief rays on each surface are the
core's to 1e-9 mm, and its focal length the core's. A layout with glass is
refused.
===============================================================================
"""
import pytest

from ray_tracing_shapely.optical_elements.imaging import Layout, layout_chief, layout_marginal
from ray_tracing_shapely_optiland.lens_layout import compare_layout, layout_optic

pytestmark = pytest.mark.filterwarnings("ignore")


def test_a_thin_triplet_at_infinity_traces_as_in_optiland():
    lens = Layout((0.02, -0.04, 0.025), (8.0, 8.0, 40.0), stop=2)
    m, c = layout_marginal(lens, stop_semi=5.0), layout_chief(lens, nu_bar=0.15)
    got = compare_layout(lens, m, c)
    assert got["worst_mm"] < 1e-9
    assert got["optiland_focal_length"] == pytest.approx(got["focal_length"], rel=1e-12)


def test_a_relay_at_a_finite_distance_traces_as_in_optiland():
    lens = Layout((0.012, 0.0, -0.01), (30.0, 20.0, 150.0), object_distance=120.0, stop=1)
    m, c = layout_marginal(lens, nu0=0.08), layout_chief(lens, height=-12.0)
    got = compare_layout(lens, m, c)
    assert got["worst_mm"] < 1e-9
    assert len(got["rows"]) == 4


def test_a_layout_with_glass_is_refused():
    lens = Layout.surfaces([0.02, -0.02], [3.0, 50.0], [1.5, 1.0])
    m, c = layout_marginal(lens, y1=5.0), layout_chief(lens, nu_bar=0.1)
    with pytest.raises(ValueError, match="every index must be 1"):
        layout_optic(lens, m, c)
