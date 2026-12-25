"""
Python-specific module: test lens ghosts -- a lens's two-bounce ghosts by three routes: functional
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
lens_ghosts
===============================================================================
Two N-BK7 singlets made up here (not a book's lens), a stop's plane between
them. Optiland's `GhostAnalysis` runs on a lens of catalogue glasses (the
glass's match policy is Optiland's enum); its pairs are the reflecting
surfaces' (the stop's plane in air is none), the image plane's added when it
reflects. The first-order ghosts focus where the real ones do when close to
the image; the 3D trace finds the same pairs, each with the power and the
spot the sequential route gives, within its counting noise. A quarter-wave
layer's reflectance is the closed form's. Refusals: a cemented face in 3D, an
object at a finite distance. The book's Cooke triplet is in
`notebooks/46_lens_evaluation_and_systems/46_p5_ghosts`.
===============================================================================
"""
import math
import warnings

import pytest

from ray_tracing_shapely_optiland.catalogue import catalogue_material
from ray_tracing_shapely_optiland.imaging import D_LINE_UM, prescription_optic
from ray_tracing_shapely_optiland.lens_ghosts import (coated_reflectances, first_order_table, fresnel_reflectances,
                                                      ghost_rows, ghosts_3d, real_ghosts)

warnings.simplefilter("ignore")
BK7 = ("N-BK7", "schott")
ROWS = [(40.0, 5.0, BK7), (-120.0, 8.0, None), (math.inf, 8.0, None), (60.0, 4.0, BK7), (-60.0, 40.0, None)]


def _lens(rows=ROWS, **kw):
    o = prescription_optic(rows, epd=10.0, field_angles_deg=[0.0, 5.0], wavelengths_um=[D_LINE_UM],
                           primary_um=D_LINE_UM, stop=3, **kw)
    o.updater.image_solve()
    return o


@pytest.fixture(scope="module")
def routes():
    o = _lens()
    return o, first_order_table(o), real_ghosts(o, image_reflectance=0.04), ghosts_3d(o, rays=50_000)


def test_a_catalogue_glass_compares_and_ghost_analysis_runs(routes):
    m = catalogue_material("N-BK7")
    assert m.to_dict()["match_policy"] == "strict" and m == catalogue_material("N-BK7")
    o, first, sequential, _ = routes
    lens_pairs = {(j, i) for j in (1, 2, 4, 5) for i in (1, 2, 4, 5) if i < j}
    assert set(sequential) == lens_pairs | {(6, i) for i in (1, 2, 4, 5)}
    assert set(first) == set(sequential)
    r = fresnel_reflectances(o)
    assert r[3] == 0.0 and r[1] == pytest.approx(((1.5168 - 1.0) / 2.5168) ** 2, rel=1e-3)
    assert sequential[(2, 1)]["reflectance"] == pytest.approx(r[1] * r[2])


def test_first_order_ghosts_focus_where_the_real_ones_do_near_the_image(routes):
    _, first, sequential, _ = routes
    near = [p for p, g in first.items() if abs(g["ghost_mm"]) < 40.0]
    assert len(near) >= 5
    for p in near:
        assert first[p]["ghost_mm"] == pytest.approx(sequential[p]["focus_mm"], abs=2.0), p


def test_the_3d_trace_finds_the_pairs_with_their_power_and_spot(routes):
    _, first, sequential, three = routes
    found = three["ghosts"]
    assert set(found) == {p for p in sequential if p[0] <= 5}           # the image plane does not reflect in 3D
    for p, g in found.items():
        s = sequential[p]
        assert abs(g["share"] - s["share"]) <= 3.0 * g["sigma"], p
        assert g["rms_mm"] == pytest.approx(s["rms_mm"], rel=0.1), p
    rows = {r["pair"]: r for r in ghost_rows(first, sequential, found)}
    assert rows["6-4"]["3D"] is None and rows["5-4"]["3D"]["rays"] == found[(5, 4)]["rays"]


def test_a_quarter_wave_layer_is_the_closed_form():
    o = _lens()
    n = float(o.surfaces.n(D_LINE_UM)[1])
    r = coated_reflectances(o, 1.38)
    assert r[1] == pytest.approx(((n - 1.38 ** 2) / (n + 1.38 ** 2)) ** 2, rel=1e-6)
    assert r[3] == 0.0 and r[1] == pytest.approx(r[5], rel=1e-9)


def test_refusals():
    cemented = [(40.0, 5.0, BK7), (-30.0, 2.0, ("F2", "schott")), (-120.0, 8.0, None), (math.inf, 40.0, None)]
    with pytest.raises(ValueError, match="joins two glasses"):
        ghosts_3d(_lens(cemented), rays=10)
    finite = prescription_optic(ROWS, epd=10.0, field_heights=[0.0], wavelengths_um=[D_LINE_UM],
                                primary_um=D_LINE_UM, stop=3, object_distance=200.0)
    with pytest.raises(ValueError, match="object at infinity"):
        first_order_table(finite)
