"""
Python-specific module: test lens design -- the thin two-doublet construction against Optiland, and the thickening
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
The construction step of Sasián's method, checked two ways
===============================================================================
`solve_two_doublets` finds four shape factors from the structural
coefficients alone. The same thin system, each element 10⁻⁶ mm thick, is
built in Optiland, whose paraxial Seidel sums must agree with the
construction's, to 10⁻⁵ of the largest term: the telephoto of §8.8 (stop at the front group) and the
reverse telephoto of §8.9 (stop at the rear group). The separation that
flattens the field is checked by its invariants; its value for the book's
Petzval layout is in `notebooks/45_imaging_lens_design/45_p4_two_doublet_construction`. The later
steps (re-solve, real-ray optimisation) take a minute and are shown in the
notebooks, not tested here.
===============================================================================
"""
import copy
import math

import pytest

from ray_tracing_shapely.optical_elements.imaging import TwoGroup, equal_groups, reverse_telephoto, telephoto
from ray_tracing_shapely_optiland.imaging import (
    D_LINE_UM, paraxial_summary, prescription_optic, thickened_optic, thickened_rows, wave_coefficients)
from ray_tracing_shapely_optiland.lens_design import (
    MIN_EDGE_AIR, TARGETS, _solve, least_edges, real_semi_diameters, separation_for, solve_layout, solve_two_doublets,
    thicken)

pytest.importorskip("scipy")

T = 1e-6  # mm
BK7, SF5, F2 = ("N-BK7", "schott"), ("SF5", "schott"), ("F2", "schott")
TERMS = ("W040", "W131", "W222", "W220", "W311")


def _thin_optic(c, half_field):
    g = c.groups
    r = [1.0 / x if x else float("inf") for x in c.curvatures]
    rows = [(r[0], T, c.glasses[0]), (r[1], T, None), (r[2], T, c.glasses[1]), (r[3], g.d - 3 * T, None),
            (r[4], T, c.glasses[2]), (r[5], T, None), (r[6], T, c.glasses[3]), (r[7], g.bfl, None)]
    s, stop = g.stop_position, (1 if g.stop == 0 else 5)
    if s < 0.0:                       # a stop surface of its own, in front
        rows, stop = [(float("inf"), -s, None)] + rows, 1
    elif 0.0 < s < g.d:               # a stop surface of its own, in the gap
        rows[3:4], stop = [(r[3], s - 3 * T, None), (float("inf"), g.d - s, None)], 5
    return prescription_optic(rows, epd=g.epd, field_angles_deg=[0.0, half_field], wavelengths_um=[D_LINE_UM],
                              stop=stop)


def _agree(c, half_field):
    thin = c.wave_coefficients(D_LINE_UM)
    traced = wave_coefficients(_thin_optic(c, half_field))
    # 10⁻⁵ of the largest term, and 10⁻⁴ waves where every term is zero (the elements' 10⁻⁶ mm leave 2·10⁻⁵).
    tol = max(1e-4, 1e-5 * max(abs(thin[k]) for k in TERMS))
    for k in TERMS:
        assert traced[k] == pytest.approx(thin[k], abs=tol), k


def test_telephoto_construction_meets_its_targets_and_optiland_agrees():
    g = TwoGroup(*telephoto(100.0, 80.0), epd=25.0, half_field=6.2)
    c = solve_two_doublets(g, [BK7, SF5] * 2, ["spherical", "coma", "astigmatism", "distortion"])
    assert max(abs(v) for v in c.residuals.values()) < 1e-10
    W = c.wave_coefficients(D_LINE_UM)
    assert all(abs(W[k]) < 1e-8 for k in ("W040", "W131", "W222", "W311"))
    # The front doublet is crown-first and positive, the rear one negative: the book's structure.
    assert 1.0 / c.curvatures[0] > 0 and c.curvatures[4] < 0
    _agree(c, 6.2)


def test_reverse_telephoto_construction_with_the_stop_at_the_rear_group():
    g = TwoGroup(*reverse_telephoto(100.0, 200.0), epd=25.0, half_field=12.0, stop=1)
    c = solve_two_doublets(g, [BK7, SF5] * 2, ["A spherical", "A coma", "B spherical", "B coma"])
    assert max(abs(v) for v in c.residuals.values()) < 1e-10
    # Both doublets aplanatic: the system has no spherical aberration or coma, and (Petzval cancelled, the
    # stop at B) no astigmatism; the distortion is left, as in the book.
    W = c.wave_coefficients(D_LINE_UM)
    assert abs(W["W040"]) < 1e-8 and abs(W["W131"]) < 1e-8 and abs(W["W222"]) < 1e-8
    assert W["W311"] > 100.0
    _agree(c, 12.0)


def test_also_reports_without_solving():
    g = TwoGroup(*telephoto(100.0, 80.0), epd=25.0, half_field=6.2)
    c = solve_two_doublets(g, [BK7, SF5] * 2, ["spherical", "coma"], also=["A cemented"])
    assert set(c.residuals) == {"spherical", "coma", "A cemented"}
    assert abs(c.residuals["A cemented"]) > 1e-3
    with pytest.raises(ValueError, match="unknown targets"):
        solve_two_doublets(g, [BK7, SF5] * 2, ["sphericall"])
    assert "flattened field" in TARGETS


def test_petzval_separation_that_flattens_the_field():
    x0 = (-0.034, 1.19, -5.05, 1.56)
    targets = ["A spherical", "A cemented", "B spherical", "coma"]
    g = separation_for(144.0, 200.0, [BK7, F2, F2, BK7], targets, epd=144.0 / 3.7, half_field=16.5,
                       bracket=(90.0, 130.0), x0=x0)
    assert g.f == pytest.approx(144.0, rel=1e-12) and 90.0 < g.d < 130.0
    c = solve_two_doublets(g, [BK7, F2, F2, BK7], targets, x0=x0, also=["flattened field"])
    assert abs(c.residuals["flattened field"]) < 1e-9
    W = c.wave_coefficients(D_LINE_UM)
    assert W["W222"] == pytest.approx(-0.8 * W["W220P"], rel=1e-8)


def test_an_air_gap_of_zero_cements():
    curv = [1 / 60.0, -1 / 40.0, -1 / 41.0, -1 / 150.0]
    rows = thickened_rows(curv, [BK7, F2], semi_diameter=12.0, air_gaps=[0.0])
    assert len(rows) == 3
    assert rows[1][0] == pytest.approx(2.0 / (-1 / 40.0 - 1 / 41.0), rel=1e-15)
    assert rows[1][2] == F2 and rows[2][2] is None
    spaced = thickened_rows(curv, [BK7, F2], semi_diameter=12.0)
    assert len(spaced) == 4 and spaced[1][2] is None


SSK5 = ("N-SSK5", "schott")


def test_a_mirrored_group_and_a_stop_between_the_groups():
    # A lens symmetric about its stop: B is A turned round; Optiland agrees with the stop as a surface of its own.
    fg = equal_groups(100.0, 25.0)
    g = TwoGroup(fg, fg, 25.0, epd=12.5, half_field=10.0, stop_at=12.5)
    c = solve_two_doublets(g, [BK7, SSK5, SSK5, BK7], ["A cemented", "flattened field"], tie="mirror")
    assert max(abs(v) for v in c.residuals.values()) < 1e-10
    X = c.shapes
    assert (X[2], X[3]) == (-X[1], -X[0])
    assert c.curvatures[4:] == pytest.approx([-x for x in c.curvatures[3::-1]], rel=1e-12)
    _agree(c, 10.0)
    with pytest.raises(ValueError, match="reverse order"):
        solve_two_doublets(g, [BK7, SSK5] * 2, ["A cemented"], tie="mirror")
    with pytest.raises(ValueError, match="3 targets for 2"):
        solve_two_doublets(g, [BK7, SSK5, SSK5, BK7], ["A cemented", "coma", "spherical"], tie="mirror")


def test_a_copied_group_and_a_telecentric_stop_in_front():
    fg = equal_groups(100.0, 56.4)
    g = TwoGroup(fg, fg, 56.4, epd=40.0, half_field=3.0).telecentric_stop()
    c = solve_two_doublets(g, [F2, BK7] * 2, ["A spherical", "A cemented"], tie="copy")
    assert c.shapes[2:] == c.shapes[:2] and abs(c.residuals["A spherical"]) < 1e-10
    _agree(c, 3.0)
    with pytest.raises(ValueError, match="same order"):
        solve_two_doublets(g, [F2, BK7, BK7, F2], ["A spherical"], tie="copy")


def test_solve_layout_finds_the_coma_free_power_split_or_refuses():
    targets = ["A spherical", "A cemented", "B spherical", "B cemented"]
    g = solve_layout(lambda a: TwoGroup(a, 5.0, 5.0, epd=2.0, half_field=2.0), [BK7, F2] * 2, targets,
                     bracket=(8.0, 12.0), condition="coma")
    c = solve_two_doublets(g, [BK7, F2] * 2, targets, also=["coma"])
    assert abs(c.residuals["coma"]) < 1e-8 and g.f == pytest.approx(5.0, rel=1e-12)
    with pytest.raises(ValueError, match="same sign"):
        solve_layout(lambda a: TwoGroup(a, 5.0, 5.0, epd=2.0, half_field=2.0), [BK7, F2] * 2, targets,
                     bracket=(10.0, 12.0), condition="coma")


def test_thickening_with_a_stop_of_its_own():
    fg = equal_groups(100.0, 25.0)
    g = TwoGroup(fg, fg, 25.0, epd=12.5, half_field=10.0, stop_at=12.5)
    c = solve_two_doublets(g, [BK7, SSK5, SSK5, BK7], ["A cemented", "flattened field"], tie="mirror")
    from ray_tracing_shapely_optiland.lens_design import Specification
    optic = thicken(c, Specification("t", 100.0, 8.0, 10.0))
    k = optic.surfaces.stop_index
    radii = [float(x) for x in optic.surfaces.radii]
    assert math.isinf(radii[k]) and k == 4          # two cemented doublets: 3 surfaces, the stop, 3 surfaces
    assert paraxial_summary(optic)["efl"] == pytest.approx(100.0, abs=1e-6)
    curv = [1 / 60.0, -1 / 40.0, -1 / 150.0, 1 / 90.0]
    kw = dict(focal_length=100.0, epd=10.0, field_angles_deg=[0.0, 3.0], wavelengths_um=[D_LINE_UM])
    front = thickened_optic(curv, [BK7, F2], stop_before=20.0, **kw)
    assert front.surfaces.stop_index == 1 and paraxial_summary(front)["efl"] == pytest.approx(100.0, abs=1e-6)
    with pytest.raises(ValueError, match="one stop"):
        thickened_optic(curv, [BK7, F2], stop_before=20.0, stop_in_gap=(0, 0.5), **kw)


def test_hard_edges_hold_where_soft_ones_give_way():
    """A term that pulls an air space's edge to -2 mm: weighted edges give way to it, constraints do not."""
    from optiland.optimization import OptimizationProblem
    base = prescription_optic([(50.0, 5.0, BK7), (-50.0, 0.5, None), (-60.0, 4.0, F2), (math.inf, 80.0, None)],
                              epd=20.0, field_angles_deg=[0.0, 5.0], wavelengths_um=[D_LINE_UM])
    semis = real_semi_diameters(base)
    # at the stop: the field's rim rays meet the curved face a little above the marginal ray's 10 mm
    assert 1.02 * 10.0 < semis[1] < 1.02 * 10.5
    least = {}
    for edges in ("soft", "hard"):
        optic = copy.deepcopy(base)

        def build(optic=optic):
            problem = OptimizationProblem()
            problem.add_variable(optic, "radius", surface_number=2)
            problem.add_operand("edge_thickness", target=-2.0, weight=100.0,
                                input_data={"optic": optic, "surface_number": 2})
            return problem

        out = _solve(build, optic, edges, method="lm", maxiter=100, tol=1e-10)
        least[edges] = least_edges(optic)["air"]
        assert out["least_edge_air"] == pytest.approx(least[edges])
    assert least["soft"] < 0.0
    assert least["hard"] >= MIN_EDGE_AIR - 1e-6
    with pytest.raises(ValueError, match="edges is one of"):
        _solve(lambda: OptimizationProblem(), copy.deepcopy(base), "firm", method="lm", maxiter=1, tol=1e-6)
