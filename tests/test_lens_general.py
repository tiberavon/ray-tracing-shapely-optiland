"""
Python-specific module: test lens general -- the general lens blocks: a record read, a layout, a thin solve, a join, glass, thickness, edits, a staged merit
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
The general lens blocks, on made-up lenses
===============================================================================
Each block's promise checked by Optiland's own paraxial numbers: a thin solve
keeps its checks and its focal length with the catalogue's glasses, thicken
holds the focal length, join keeps each part, choose_glass picks the nearest
glass, edit_lens does what the five blocks it generalises do and refuses an
input its operation does not take, a staged merit runs each stage.
===============================================================================
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("optiland")

from ray_tracing_shapely.blocks.registry import run_block  # noqa: E402
from ray_tracing_shapely.blocks.types import BlockTypeError  # noqa: E402
from ray_tracing_shapely.optical_elements.imaging.bricks import brick  # noqa: E402
from ray_tracing_shapely.optical_elements.imaging.steps import numbers  # noqa: E402

import ray_tracing_shapely_optiland.blocks  # noqa: E402,F401
from ray_tracing_shapely_optiland.lens_blocks import (  # noqa: E402
    EDITS, LENS_SPEC, bend_lens_element, edit_lens, lens_specification, optimise_lens, reverse_lens, scale_lens,
    split_lens_element,
)
from ray_tracing_shapely_optiland.lens_general import (  # noqa: E402
    choose_glass, first_order_layout, index_of, join_lens, lens_from_listing, lens_tables, lens_tolerance, merit_function,
    nearest_glass, thicken_lens, thin_solve,
)


def _efl(lens):
    return float(lens.optic.paraxial.f2())


@pytest.fixture(scope="module")
def triplet():
    spec = lens_specification("made-up triplet", 60.0, 5.0, 12.0)
    return thin_solve(spec, "cooke_triplet", ["N-SK16", "F2", "N-SK16"])


@pytest.fixture(scope="module")
def thick(triplet):
    return thicken_lens(triplet["lens"], min_center=2.0, min_edge=1.0, min_air=0.2)


def test_a_thin_solve_keeps_its_checks_with_the_catalogue_glasses(triplet):
    assert all(c["holds"] for c in triplet["solve"]["checks"])
    media = [s.medium for s in triplet["lens"].prescription.surfaces if s.medium is not None]
    assert [m.glass for m in media] == ["N-SK16", "F2", "N-SK16"] and {m.catalogue for m in media} == {"schott"}
    assert _efl(triplet["lens"]) == pytest.approx(60.0, rel=1e-9)
    with pytest.raises(BlockTypeError):
        thin_solve(lens_specification("x", 60.0, 5.0, 12.0), "achromat", ["N-BK7", "F2"], petzval=-0.3)
    with pytest.raises(BlockTypeError):
        thin_solve(lens_specification("x", 60.0, 5.0, 12.0), "achromat", ["N-BK7"])


def test_a_group_s_own_focal_length_may_be_negative():
    spec = lens_specification("x", 100.0, 4.0, 5.0)
    neg = thin_solve(spec, "achromat", ["N-BK7", "SF5"], focal_length=-70.0)
    assert _efl(neg["lens"]) == pytest.approx(-70.0, rel=1e-9) and all(c["holds"] for c in neg["solve"]["checks"])


def test_thicken_holds_the_focal_length_in_optiland(thick):
    assert _efl(thick) == pytest.approx(60.0, rel=1e-9)
    glass = [s.thickness for s in thick.prescription.surfaces if s.medium is not None]
    assert min(glass) >= 2.0 - 1e-12
    assert [s["step"] for s in thick.steps][-1] == "thickened"


def test_join_lens_takes_a_brick_and_a_record_on_one_list(triplet):
    spec = lens_specification("pair", 100.0, 8.0, 2.0)
    a = brick("thin_lens", focal_length=120.0, medium={"n": 1.6, "v": 58.0})
    out = run_block("join_lens", {"parts": [a.to_dict(), triplet["lens"].prescription.to_dict()],
                                  "spaces": ["10 mm"], "specification": LENS_SPEC.format(spec)})
    assert len(out["prescription"]["surfaces"]) == 2 + len(triplet["lens"].prescription.surfaces)
    live = join_lens([a, triplet["lens"].prescription], [10.0], spec)
    assert live["prescription"].surfaces[1].thickness == 10.0
    with pytest.raises(BlockTypeError):
        join_lens([a, a], [], spec)


def test_choose_glass_takes_the_nearest_and_reports_the_focal_length():
    spec = lens_specification("s", 100.0, 8.0, 2.0)
    a = brick("thin_lens", focal_length=100.0, medium={"n": 1.517, "v": 64.2})
    lens = join_lens([a], [], spec)["lens"]
    got = choose_glass(lens, among=["N-BK7", "F2", "N-SF6"])
    (g,) = got["chosen"]["glasses"]
    assert g["glass"] == "N-BK7"
    assert got["chosen"]["focal_length_after"] == pytest.approx(_efl(got["lens"]), rel=1e-9)
    assert got["chosen"]["focal_length_after"] == pytest.approx(100.0, rel=1e-9)        # held
    free = choose_glass(lens, among=["N-BK7"], hold_focal_length=False)["chosen"]
    assert free["focal_length_after"] == pytest.approx(free["focal_length_swapped"], rel=1e-9) != 100.0
    name, nd, vd, dist = nearest_glass(1.517, 64.2, "schott", among=["N-BK7", "F2"])
    assert name == "N-BK7" and dist < 0.5


def test_edit_lens_does_what_the_five_blocks_do(thick):
    pairs = [(edit_lens(thick, "scale", focal_length=30.0), scale_lens(thick, 30.0)),
             (edit_lens(thick, "reverse"), reverse_lens(thick)),
             (edit_lens(thick, "bend", element=1, shape=0.2), bend_lens_element(thick, 1, 0.2)),
             (edit_lens(thick, "split", element=3, share=0.4), split_lens_element(thick, 3, 0.4, 0.5))]
    for a, b in pairs:
        assert a.prescription.to_dict()["surfaces"] == b.prescription.to_dict()["surfaces"]
        assert a.steps[-1]["step"] == b.steps[-1]["step"]
    assert set(EDITS) >= {"scale", "reverse", "split", "bend", "reaim", "decentre", "remove", "move_stop", "conic"}


def test_edit_lens_refuses_an_input_its_operation_does_not_take_or_lacks(thick):
    with pytest.raises(BlockTypeError, match="not surface"):
        edit_lens(thick, "bend", surface=2)
    with pytest.raises(BlockTypeError, match="needs focal_length"):
        edit_lens(thick, "scale")
    with pytest.raises(BlockTypeError, match="stop"):
        edit_lens(thick, "remove", element=2)          # the triplet's stop is on its middle element


def test_the_record_edits_keep_the_focus_or_refocus(thick):
    k = edit_lens(thick, "conic", surface=1, conic=-0.4)
    assert k.prescription.surfaces[0].conic == -0.4 and _efl(k) == pytest.approx(_efl(thick), rel=1e-12)
    s = edit_lens(thick, "move_stop", surface=1)
    assert s.prescription.stop == 1
    r = edit_lens(edit_lens(thick, "move_stop", surface=1), "remove", element=3)
    assert len(r.prescription.surfaces) == len(thick.prescription.surfaces) - 2
    bfd = numbers(r.prescription, index_of(r.prescription.primary_um))["back_focal_distance"]
    assert r.prescription.surfaces[-1].thickness == pytest.approx(bfd, rel=1e-12)


def test_a_staged_merit_runs_each_stage_and_refuses_other_settings(thick):
    m = merit_function(maxiter=5, label="first")
    m = merit_function(maxiter=5, distortion_weight=0.1, label="second", before=m)
    assert json.loads(json.dumps(m))["stages"][1]["label"] == "second"
    out = optimise_lens(thick, merit=m)
    assert [s["step"] for s in out.steps][-2:] == ["optimised (RMS spot): first", "optimised (RMS spot): second"]
    with pytest.raises(BlockTypeError, match="maxiter"):
        optimise_lens(thick, maxiter=10, merit=m)


def test_lens_from_listing_reads_a_record_rows_and_a_file(thick, tmp_path):
    rec = thick.prescription.to_dict()
    a = lens_from_listing(rec)
    assert a["prescription"].to_dict() == thick.prescription.to_dict()
    assert a["lens"].spec.focal_length == pytest.approx(60.0, rel=1e-9)
    p = tmp_path / "lens.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    assert lens_from_listing(str(p), name="from file")["prescription"].name == "from file"
    rows = {"rows": [[50.0, 4.0, ["N-BK7", "schott"]], [-50.0, 45.0, None]], "epd": 10.0,
            "field_angles_deg": [0.0, 5.0], "wavelengths_um": [0.55]}
    b = lens_from_listing(rows)
    assert b["lens"].spec.f_number == pytest.approx(b["lens"].spec.focal_length / 10.0)
    with pytest.raises(BlockTypeError):
        lens_from_listing("lens.txt")


def test_first_order_layout_meets_its_checks_and_refuses_another_forms_input():
    spec = lens_specification("tele", 100.0, 4.0, 5.0, 80.0)
    got = first_order_layout(spec, "telephoto")
    assert all(c["holds"] for c in got["layout"]["checks"])
    assert _efl(got["lens"]) == pytest.approx(100.0, rel=1e-9)
    with pytest.raises(BlockTypeError, match="does not take"):
        first_order_layout(spec, "petzval", track=80.0)
    with pytest.raises(BlockTypeError, match="back_focal_distance"):
        first_order_layout(spec, "retrofocus")


def test_lens_tables_and_lens_tolerance_answer_on_the_lens(thick):
    t = lens_tables(thick, "SELECT surface, radius FROM surfaces ORDER BY surface", 50)
    assert len(t["rows"]["rows"]) == len(thick.prescription.surfaces)
    assert "surfaces" in json.dumps(t["schema"])
    with pytest.raises(BlockTypeError):
        lens_tables(thick, "DELETE FROM surfaces")
    tol = lens_tolerance(thick, {"thickness": 0.05})
    assert tol["rows"] and tol["rss"] >= 0.0


def test_the_steps_template_is_a_complete_graph():
    from ray_tracing_shapely.graph import check_graph, template
    assert check_graph(template("lens_steps")) == ["spec", "thin", "thick", "stage1", "stage2", "optimised", "tables",
                                                   "metrics"]


def test_the_recipe_template_is_a_complete_graph():
    from ray_tracing_shapely.graph import check_graph, template
    assert check_graph(template("lens_recipe")) == ["spec", "layout", "front", "rear", "joined", "thick", "stage1",
                                                    "optimised", "tables", "tolerances", "metrics"]


def test_a_thin_solve_and_a_join_read_a_layout():
    spec = run_block("lens_specification", {"name": "t", "focal_length": "100 mm", "f_number": 4.0,
                                            "half_field": "5 deg", "total_track": "80 mm"})["specification"]
    layout = run_block("first_order_layout", {"specification": spec, "form": "telephoto"})["layout"]
    parts = [run_block("thin_solve", {"specification": spec, "form": "achromat", "glasses": ["N-BK7", "SF5"],
                                      "layout": layout, "group": g})["prescription"] for g in (1, 2)]
    from ray_tracing_shapely_optiland.lens_blocks import lens_specification
    from ray_tracing_shapely_optiland.lens_general import join_lens
    joined = join_lens(parts, [], lens_specification("t", 100.0, 4.0, 5.0, 80.0), layout=layout)["lens"]
    assert joined.optic.paraxial.f2() == pytest.approx(100.0, rel=1e-9)
    with pytest.raises(BlockTypeError, match="not both"):
        run_block("thin_solve", {"specification": spec, "form": "achromat", "glasses": ["N-BK7", "SF5"],
                                 "layout": layout, "group": 1, "focal_length": "50 mm"})


def test_a_lens_on_axis_only_has_metrics_and_no_distortion():
    from ray_tracing_shapely_optiland.lens_blocks import lens_metrics
    listing = {"rows": [[50.0, 5.0, ["N-BK7", "schott"]], [-50.0, 95.0, None]], "epd": 10.0, "field_angles_deg": [0.0],
               "wavelengths_um": [0.5876]}
    m = lens_metrics(lens_from_listing(listing)["lens"])["metrics"]
    assert m["distortion_pct"] == 0.0 and m["paraxial"]["efl"] > 0.0


def test_a_lens_claim_as_a_graph_gives_the_number_the_blocks_give():
    from ray_tracing_shapely.blocks.claims import checked_table
    from ray_tracing_shapely.graph import GraphRunner, new_graph
    listing = {"rows": [[60.0, 4.0, ["N-BK7", "schott"]], [-45.0, 2.5, ["F2", "schott"]], [-130.0, 92.0, None]],
               "epd": 20.0, "field_angles_deg": [0.0, 3.0], "wavelengths_um": [0.4861, 0.5876, 0.6563]}
    doc = new_graph()
    doc["nodes"] = [
        {"id": "lens", "block": "lens_from_listing", "inputs": {"listing": listing}},
        {"id": "t", "block": "lens_tables", "inputs": {"lens": {"from": "lens.lens"},
                                                       "query": "SELECT efl, bfd FROM lens", "chief": "aimed"}},
        {"id": "f", "block": "value_at", "inputs": {"data": {"from": "t.rows"}, "path": "rows.0.0"}},
        {"id": "c", "block": "check_against", "inputs": {"claim": "f near 100", "value": {"from": "f.value"},
                                                         "reference": 100.0, "tolerance": 5.0}}]
    runner = GraphRunner()
    runner.run(doc)
    (row,) = checked_table(doc, {"c": runner.values(doc, "c")})
    direct = lens_tables(lens_from_listing(listing)["lens"], "SELECT efl FROM lens")["rows"]["rows"][0][0]
    assert row["value"] == direct and row["node"] == "c" and row["passed"] == (abs(direct - 100.0) <= 5.0)
