"""
Python-specific module: test lens db -- a lens's tables, filled on demand, equal to the functions that fill them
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
lens_db and the lens database tools: functional checks (C-IMG-48)
===============================================================================
A made-up cemented doublet: each table's values against the function that
fills it (the database adds no number of its own); a table filled only when
a query names it; the queries read-only and capped; a lens the paraxial
tables cannot read (placed off its axis) says why. The why-questions by a
second route: the stop shift's sums against the record's own table with the
stop moved, the Jacobian's Petzval column against its closed form, the limit
against the transverse aberrations. The five tools through the context, with
their error envelope. The tolerances table on a singlet against
lens_tolerance.sensitivity.
===============================================================================
"""
import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from ray_tracing_shapely.analysis.agentic_tools import clear_context
from ray_tracing_shapely.optical_elements.imaging.decentred import DecentredSurface as S
from ray_tracing_shapely.optical_elements.imaging.seidel_tables import seidel_table_of

pytest.importorskip("optiland")

from ray_tracing_shapely_optiland import lens_agentic, lens_design  # noqa: E402
from ray_tracing_shapely_optiland.imaging import paraxial_summary, prescription_optic, wave_coefficients  # noqa: E402
from ray_tracing_shapely_optiland.lens_blocks import Lens  # noqa: E402
from ray_tracing_shapely_optiland.lens_db import (TABLES, TOLERANCE_LIMITS, TOLERANCE_OPTIONS, LensDatabase,  # noqa: E402
                                                  limit, sensitivity_of_sums, stop_shift)
from ray_tracing_shapely_optiland.lens_decentred import decentred_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_prescription import prescription_of  # noqa: E402

FdC = [0.4861, 0.5876, 0.6563]
SPEC = lens_design.Specification("doublet", 100.0, 5.0, 3.0)


def _doublet():
    return prescription_optic([(61.07, 4.0, ("N-BK7", "schott")), (-44.5, 2.5, ("F2", "schott")), (-128.7, 92.0, None)],
                              epd=20.0, field_angles_deg=[0.0, 2.1, 3.0], wavelengths_um=FdC)


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LensDatabase(prescription_of(_doublet(), name="doublet"), SPEC)


def _rows(db, sql):
    return db.query(sql)["rows"]


def test_a_table_fills_only_when_a_query_names_it():
    fresh = LensDatabase(prescription_of(_doublet()), SPEC, name="doublet")
    assert all(t["state"].startswith("not filled") for t in fresh.describe().values()) and len(TABLES) == 13
    assert _rows(fresh, "SELECT name, efl FROM lens")[0][0] == "doublet"
    filled = [n for n, t in fresh.describe().items() if t["state"] == "filled"]
    assert filled == ["lens"]


def test_each_table_equals_the_function_that_fills_it(db):
    o = _doublet()
    w = 0.5876
    lens = _rows(db, "SELECT efl, bfd, f_number, total_track FROM lens")[0]
    s = paraxial_summary(o)
    assert lens == pytest.approx([s["efl"], s["bfd"], s["fno"], s["total_track"]], rel=1e-12)
    sums = dict(_rows(db, "SELECT term, SUM(value) FROM aberrations WHERE convention = 'wave_coefficient' "
                          "AND term LIKE 'W%' GROUP BY term"))
    assert sums == pytest.approx(wave_coefficients(o), rel=1e-9)
    y = [r[0] for r in _rows(db, f"SELECT y FROM paraxial WHERE ray = 'marginal' AND wavelength_um = {w} "
                                 "ORDER BY surface")]
    assert y == pytest.approx(np.ravel(o.paraxial.marginal_ray()[0])[1:4], rel=1e-12)
    from ray_tracing_shapely_optiland.lens_design import rms_spot
    spot = _rows(db, "SELECT rms_spot_um FROM field_metrics WHERE field_index = 2 AND wavelength_um IS NULL")[0][0]
    assert spot == pytest.approx(1000.0 * rms_spot(o, 1.0), rel=1e-12)
    from ray_tracing_shapely_optiland.lens_colour import paraxial_foci
    foci = [r[0] for r in _rows(db, "SELECT z_mm FROM foci WHERE kind = 'paraxial' ORDER BY wavelength_um")]
    assert foci == pytest.approx([z for _, z in sorted(zip(FdC, paraxial_foci(o, FdC)))], rel=1e-12)
    from ray_tracing_shapely_optiland.lens_stress import n_sin_i
    marginal = [r[0] for r in _rows(db, "SELECT n_sin_i_marginal FROM stress ORDER BY surface")]
    assert marginal == pytest.approx(n_sin_i(o, 0.0, 1.0), rel=1e-12)
    from ray_tracing_shapely_optiland.lens_ghosts import first_order_table
    ghosts = {(a, b): g for a, b, g in _rows(db, "SELECT first_surface, second_surface, ghost_mm FROM ghosts")}
    assert ghosts == pytest.approx({k: v["ghost_mm"] for k, v in first_order_table(o).items()}, rel=1e-12)
    from ray_tracing_shapely_optiland.lens_buchdahl import buchdahl_table
    b = buchdahl_table(o)
    sa5 = _rows(db, "SELECT SUM(value) FROM aberrations WHERE convention = 'buchdahl' AND term = 'SA5'")[0][0]
    assert sa5 == pytest.approx(b.totals["SA5"], rel=1e-9)
    from ray_tracing_shapely_optiland.lens_buchdahl import FIFTH, THIRD
    orders = {o: {r[0] for r in _rows(db, "SELECT DISTINCT term FROM aberrations WHERE convention = 'buchdahl' "
                                          f"AND aberration_order = {o}")} for o in (3, 5, 7)}
    assert orders == {3: set(THIRD), 5: set(FIFTH) - {"SA7"}, 7: {"SA7"}}     # LCOMA, SOBSA, TOBSA are fifth
    from ray_tracing_shapely_optiland.lens_evaluation import mtf_at
    q, v = _rows(db, "SELECT frequency_lpmm, modulation FROM mtf WHERE field_index = 0 AND azimuth = 'T' "
                     "ORDER BY frequency_lpmm LIMIT 1")[0]
    assert v == pytest.approx(mtf_at(o, 0.0, [q], w)["T"][0], rel=1e-9)
    shares = [r[0] for r in _rows(db, "SELECT share FROM merit_items")]
    assert sum(shares) == pytest.approx(1.0)


def test_the_seidel_tables_trace_the_chief_ray_asked():
    rows = [(40.0, 4.0, ("N-SK16", "schott")), (-250.0, 10.0, None), (-38.0, 2.5, ("F2", "schott")),
            (44.0, 9.5, None), (650.0, 4.5, ("N-SK16", "schott")), (-33.0, 80.0, None)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = prescription_of(prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 10.0, 20.0], wavelengths_um=FdC,
                                               stop=4))
        paraxial, aimed = LensDatabase(p, SPEC), LensDatabase(p, SPEC, chief="aimed")
    sql = "SELECT term, SUM(value) FROM aberrations WHERE convention = 'seidel_sum' GROUP BY term"
    a, b = dict(_rows(paraxial, sql)), dict(_rows(aimed, sql))
    assert b["S_I"] == pytest.approx(a["S_I"], rel=1e-12)             # the marginal ray does not depend on the chief
    assert abs(b["S_II"] - a["S_II"]) > 1e-6                          # the stop is inside the lens: the aim matters
    w = p.primary_um
    own = seidel_table_of(p, indices=aimed._indices(w), aimed=True)
    assert b["S_II"] == pytest.approx(own.sums.S_II, rel=1e-12) and b["S_V"] == pytest.approx(own.sums.S_V, rel=1e-12)
    with pytest.raises(ValueError, match="paraxial or aimed"):
        LensDatabase(p, SPEC, chief="real")


def test_real_rays_are_the_stated_sampling_traced(db):
    import optiland.backend as be
    o = _doublet()
    n, fields, waves = _rows(db, "SELECT COUNT(DISTINCT ray_id), COUNT(DISTINCT field_index), "
                                 "COUNT(DISTINCT wavelength_um) FROM real_rays")[0]
    assert (n, fields, waves) == (7 * 3 * 3, 3, 3)
    y = _rows(db, "SELECT y FROM real_rays WHERE field_index = 2 AND wavelength_um = 0.5876 AND px = 0 AND py = 1 "
                  "AND surface = 4")[0][0]
    rays = o.trace_generic(be.array([0.0]), be.array([1.0]), be.array([0.0]), be.array([1.0]), 0.5876)
    assert y == pytest.approx(float(np.ravel(be.to_numpy(rays.y))[0]), rel=1e-12)


def test_queries_are_read_only_and_capped(db):
    with pytest.raises(ValueError):
        db.query("DELETE FROM lens")
    out = db.query("SELECT * FROM real_rays")
    assert out["row_count"] == 200 and out.get("truncated")


def test_a_lens_the_paraxial_tables_cannot_read_says_why():
    placed = decentred_optic([S(0.0, 10.0, mirror=True, alpha=45.0), S(1 / 50.0, 0.0, dy=-20.0, alpha=-90.0),
                              S(-1 / 50.0, 5.0, index=1.5), S(0.0, 40.0)], epd=10.0).optic
    d = LensDatabase(prescription_of(placed))
    out = d.query("SELECT COUNT(*) FROM paraxial")
    assert out["rows"] == [[0]] and "coaxial" in out["unfilled"]["paraxial"]
    assert d.describe()["paraxial"]["state"] == "could not be filled"
    assert d.query("SELECT COUNT(*) FROM surfaces")["rows"] == [[3]] and "unfilled" not in d.query("SELECT 1 FROM surfaces")


def test_the_stop_shift_is_the_table_with_the_stop_moved(db):
    got = stop_shift(db, 3)
    waves = db.prescription.wavelengths_um
    dn = [a - b for a, b in zip(db._indices(min(waves)), db._indices(max(waves)))]
    moved = seidel_table_of(replace(db.prescription, stop=3), indices=db._indices(0.5876), dn=dn)
    for k, v in got["after"].items():
        assert v == pytest.approx(getattr(moved.sums, k), rel=1e-9, abs=1e-15)
    same = stop_shift(db, 1)
    assert same["stop_shift"] == 0.0 and same["after"] == same["before"]
    with pytest.raises(ValueError):
        stop_shift(db, 4)


def test_the_petzval_column_of_the_jacobian_is_its_closed_form(db):
    got = sensitivity_of_sums(db)
    t = db._table(0.5876)
    K = t.invariant
    row = got["terms"].index("S_IV")
    closed = [K * K * (1.0 / s.n - 1.0 / s.n_prime) for s in t.surfaces]   # S_IV = -K^2 sum c (1/n' - 1/n)
    assert got["jacobian"][row] == pytest.approx(closed, rel=1e-5)
    assert len(sensitivity_of_sums(db, "thicknesses")["variables"]) == 2


def test_the_limit_reads_the_transverse_aberrations(db):
    from ray_tracing_shapely.optical_elements.imaging.lens_forms import transverse_aberrations
    got = limit(db)
    t = db._table(0.5876)
    last = t.surfaces[-1]
    third = transverse_aberrations(t.sums, n_prime=last.n_prime, u_prime=last.u_prime, invariant=t.invariant)
    axis, edge = got["fields"]
    assert axis["third_order"] == pytest.approx(abs(third["spherical"]))
    assert edge["colour"] == pytest.approx(abs(third["axial_colour"]) + abs(third["lateral_colour"]))
    assert {axis["limit"], edge["limit"]} <= {"third_order", "fifth_order", "colour"}


def test_the_five_tools_read_the_lens_set():
    clear_context()
    try:
        assert lens_agentic.query_lens("SELECT 1 FROM lens")["status"] == "error"
        lens = Lens(SPEC, _doublet())
        lens_agentic.set_lens_context(lens)
        schema = lens_agentic.describe_lens_schema()
        assert schema["status"] == "ok" and set(schema["data"]) == set(TABLES)
        q = lens_agentic.query_lens("SELECT surface FROM aberrations WHERE term = 'W131' "
                                    "ORDER BY ABS(value) DESC LIMIT 1")
        assert q["status"] == "ok" and q["data"]["rows"] == [[3]]
        assert lens_agentic.query_lens("DROP TABLE lens")["status"] == "error"
        assert lens_agentic.query_lens("SELECT nothing FROM lens")["message"].startswith("SQL error")
        assert lens_agentic.lens_stop_shift(2)["data"]["to_surface"] == 2
        assert lens_agentic.lens_stop_shift(9)["status"] == "error"
        assert lens_agentic.lens_sensitivity("thicknesses")["status"] == "ok"
        assert lens_agentic.lens_sensitivity("glasses")["status"] == "error"
        assert lens_agentic.lens_limit()["data"]["fields"][0]["place"] == "axis"
        assert lens_agentic.database_of(lens) is lens_agentic.database_of(lens)         # one database per lens
    finally:
        clear_context()


def test_the_tolerances_table_is_the_sensitivity_of_lens_tolerance():
    from ray_tracing_shapely_optiland.lens_tolerance import sensitivity
    singlet = prescription_optic([(50.0, 4.0, ("N-BK7", "schott")), (math.inf, 95.0, None)], epd=8.0,
                                 field_angles_deg=[0.0, 2.0], wavelengths_um=[0.5876])
    d = LensDatabase(prescription_of(singlet))
    rows = _rows(d, "SELECT label, change_plus FROM tolerances")
    want = sensitivity(singlet, dict(TOLERANCE_LIMITS), wavelengths_um=[0.5876], **TOLERANCE_OPTIONS)
    assert rows == [[r["label"], pytest.approx(r["change_plus"], rel=1e-9, abs=1e-12)] for r in want["rows"]]
