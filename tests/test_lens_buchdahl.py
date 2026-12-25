"""
Python-specific module: test lens Buchdahl -- fifth order surface by surface from real rays, against the core's Seidel terms and the image-space fit: functional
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
Lens Buchdahl: it works
===============================================================================
On a made-up triplet with its stop behind the middle lens: each surface's
third-order row is the core's Seidel terms with their signs reversed; the
rows add up to the totals; the totals, times mu, are `lens_orders`' fit in
the image space. With mirrors (the index signed after each reflection): a
made-up lens and concave mirror's rows are the core's Seidel terms with
signed indices, and a made-up concentric three-mirror 1:1 relay has no
third order and no sagittal fifth order, only tangential fifth-order
astigmatism. Textbook tables are read in the notebooks
`notebooks/49_kidger_intermediate_optical_design/49_p1_fifth_order` and
`49_p7_lithographic_optics`.
===============================================================================
"""
import copy
import math

import pytest

from ray_tracing_shapely.optical_elements.imaging.seidel_tables import seidel_table
from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic
from ray_tracing_shapely_optiland.lens_buchdahl import NAMES, buchdahl_table, transverse
from ray_tracing_shapely_optiland.lens_orders import order_coefficients

R = [40.0, -300.0, -35.0, 42.0, math.inf, 600.0, -32.0]
T = [4.0, 9.0, 2.0, 1.5, 7.5, 4.5, 80.0]
ND = [1.62, None, 1.60, None, None, 1.62, None]
VD = [60.0, None, 36.0, None, None, 60.0, None]
STOP, FIELD, EPD = 5, 18.0, 20.0                           # the stop counted from 1 here, as Optiland's
D_LINE = 0.5875618


def _optic():
    rows = [(r, t, None if n is None else abbe_glass(n, v)) for r, t, n, v in zip(R, T, ND, VD)]
    return prescription_optic(rows, epd=EPD, field_angles_deg=(0.0, FIELD), wavelengths_um=(D_LINE,),
                              primary_um=D_LINE, stop=STOP)


@pytest.fixture(scope="module")
def table():
    return buchdahl_table(_optic())


def test_third_order_rows_are_the_seidel_terms(table):
    c = [0.0 if math.isinf(r) else 1.0 / r for r in R]
    n = [1.0] + [1.0 if x is None else x for x in ND]
    core = seidel_table(c, T[:-1], n, STOP - 1, field=FIELD, epd=EPD)
    for row, terms in zip(table.rows, core.terms):
        for name, s in zip(("SA3", "COMA3", "AST3", "PETZ3", "DIST3"),
                           (terms.S_I, terms.S_II, terms.S_III, terms.S_IV, terms.S_V)):
            assert row[name] == pytest.approx(-s, abs=2e-6)


def test_rows_add_up_and_totals_are_the_image_space_fit(table):
    for name in NAMES:
        assert sum(r[name] for r in table.rows) == pytest.approx(table.totals[name], abs=1e-12)
    assert all(v < 1e-5 for v in table.spread.values())
    fit = order_coefficients(_optic()).coefficients
    t = transverse(table.totals, table.mu)
    for ours, theirs in (("SA5", "SA5"), ("COMA5", "TCO5"), ("TOBSA", "OTSA"), ("SOBSA", "OSSA"),
                         ("LCOMA", "ECOM"), ("DIST5", "DIS5"), ("SA7", "SA7"), ("COMA3", "TCO")):
        assert t[ours] == pytest.approx(fit[theirs], abs=1e-6)
    assert t["AST5"] == pytest.approx((fit["TAS5"] - fit["SAG5"]) / 4.0, abs=1e-6)
    assert table.rows[STOP - 1]["SA5"] == pytest.approx(0.0, abs=1e-9)         # a plane stop in air adds nothing


def test_a_lens_and_mirror_reads_with_signed_indices():
    # a lens, then a concave mirror 20 mm behind it; the image 60 mm back toward the lens
    rows = [(60.0, 5.0, abbe_glass(1.5, 60.0)), (200.0, 20.0, None), (-150.0, -60.0, "mirror")]
    o = prescription_optic(rows, epd=20.0, field_angles_deg=(0.0, 2.0), wavelengths_um=(D_LINE,), primary_um=D_LINE,
                           stop=1)
    table = buchdahl_table(o)
    core = seidel_table([1 / 60.0, 1 / 200.0, -1 / 150.0], [5.0, 20.0], [1.0, 1.5, 1.0, -1.0], 0, field=2.0, epd=20.0)
    for row, terms in zip(table.rows, core.terms):
        for name, s in zip(("SA3", "COMA3", "AST3", "PETZ3", "DIST3"),
                           (terms.S_I, terms.S_II, terms.S_III, terms.S_IV, terms.S_V)):
            assert row[name] == pytest.approx(-s, abs=2e-6)
    for name in NAMES:
        assert sum(r[name] for r in table.rows) == pytest.approx(table.totals[name], abs=1e-12)
    assert table.mu > 0                                       # n' = -1 after the mirror: mu = -1/(2 n'u') > 0 here


def test_a_concentric_relay_keeps_only_tangential_fifth_order_astigmatism():
    rows = [(-80.0, -40.0, "mirror"), (-40.0, 40.0, "mirror"), (-80.0, -80.0, "mirror")]
    o = prescription_optic(rows, epd=1.0, wavelengths_um=(D_LINE,), primary_um=D_LINE, stop=2, object_distance=80.0,
                           field_heights=(0.0, 12.0))
    o.set_aperture(aperture_type="objectNA", value=0.1)
    o.obj_space_telecentric = True                            # the entrance pupil is at infinity
    o.fields.set_telecentric(True)
    t = buchdahl_table(o).totals
    for name in ("SA3", "COMA3", "AST3", "PETZ3", "DIST3", "SA5", "COMA5", "SOBSA", "DIST5"):
        assert t[name] == pytest.approx(0.0, abs=1e-7)
    assert t["AST5"] + t["PETZ5"] == pytest.approx(0.0, abs=1e-7)       # sagittal: C5 + P5
    assert abs(5 * t["AST5"] + t["PETZ5"]) > 1e-4                       # tangential: 5 C5 + P5


def test_tilts_and_even_degrees_are_refused():
    o = _optic()
    with pytest.raises(ValueError, match="degree"):
        buchdahl_table(o, degree=8)
    tilted = copy.deepcopy(o)
    tilted.surfaces[2].geometry.cs.rx = 0.01
    with pytest.raises(ValueError, match="tilted"):
        buchdahl_table(tilted)
