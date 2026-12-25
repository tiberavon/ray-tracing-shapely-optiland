"""
Python-specific module: test lens recipe -- the common recipe as a flow: each box a decision on record, the lens the blocks give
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
The lens recipe flow, on made-up lenses
===============================================================================
The flow's lens is the lens the same blocks give in the same order; every box
is on record with its decision and its lens file; a wrong answer is refused
where it enters, and a step that cannot be made sends the flow back to its
question with the reason. Groups by brick and by a chain of surface rules, and
a stop midway, join as asked.
===============================================================================
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("optiland")
pytest.importorskip("transitions")

from ray_tracing_shapely.flows import persistence  # noqa: E402

import ray_tracing_shapely_optiland.blocks  # noqa: E402,F401
from ray_tracing_shapely_optiland.lens_recipe import LensRecipeFlow, RECIPE_STATES, run_recipe  # noqa: E402

SPEC = {"name": "Made-up triplet", "focal_length": 60.0, "f_number": 5.0, "half_field_deg": 12.0}
GROUP = {"solve": "cooke_triplet", "glasses": ["N-SK16", "F2", "N-SK16"]}
MERIT = {"stages": [{"maxiter": 3, "label": "short"}]}


@pytest.fixture(scope="module")
def recipe(tmp_path_factory):
    base = tmp_path_factory.mktemp("recipe")
    return run_recipe({"specification": SPEC, "petzval": {"petzval": -0.3}, "groups": [GROUP],
                       "thickness": {"min_center": 2.0}, "merit": MERIT}, base)


def test_the_flow_s_lens_is_the_blocks_lens_in_the_same_order(recipe):
    from ray_tracing_shapely_optiland.lens_blocks import lens_specification, optimise_lens
    from ray_tracing_shapely_optiland.lens_general import merit_function, thicken_lens, thin_solve
    spec = lens_specification(SPEC["name"], 60.0, 5.0, 12.0)
    thin = thin_solve(spec, "cooke_triplet", GROUP["glasses"], petzval=-0.3)["lens"]
    lens = optimise_lens(thicken_lens(thin, min_center=2.0), merit=merit_function(maxiter=3, label="short"))
    assert recipe.result["prescription"] == lens.prescription.to_dict()


def test_every_box_is_on_record_with_its_decision_and_lens_file(recipe):
    boxes = [s["box"] for s in recipe.result["steps"]]
    assert boxes == ["specification", "layout", "petzval", "groups", "glass", "thickness", "merit", "limits",
                     "tolerances", "reference"]
    folder = persistence.run_dir(recipe.base_dir, recipe.run_id)
    for s in recipe.result["steps"]:
        assert s["decision"]
        if "lens_file" in s:
            assert json.loads((folder / s["lens_file"]).read_text(encoding="utf-8"))["format"].startswith(
                "lens_prescription")
    assert [s["decision"] for s in recipe.result["steps"] if s["box"] == "glass"] == [
        "no model glass: the lens is kept"]
    assert recipe.result["limits"]["fields"][0]["place"] == "axis"
    assert persistence.read_result(recipe.base_dir, recipe.run_id)["result"]["numbers"]["elements"] == 3
    assert set(s for s in RECIPE_STATES) >= {"budgeting", "comparing"}


def test_a_wrong_answer_is_refused_and_a_failed_step_sends_back(tmp_path):
    flow = LensRecipeFlow(tmp_path, render_svg=False)
    out = flow.answer({**SPEC, "wavelength": 0.55})
    assert not out["accepted"] and "unknown ['wavelength']" in out["reason"]
    assert flow.answer(SPEC)["accepted"]
    assert flow.answer({"form": "telephoto"})["accepted"] is True        # no track: sent back
    assert flow.state == "awaiting_layout" and "track" in flow.problem
    assert flow.answer({"form": "telephoto", "track": 48.0})["accepted"]
    assert flow.answer_default()["accepted"]
    out = flow.answer([GROUP])
    assert not out["accepted"] and "2 group(s)" in out["reason"]
    out = flow.answer([{"solve": "achromat", "glasses": ["N-BK7", "NO-SUCH"]},
                       {"solve": "achromat", "glasses": ["N-BK7", "SF5"]}])
    assert out.get("sent_back") and flow.state == "awaiting_groups"
    assert flow.answer([{"solve": "achromat", "glasses": ["N-BK7", "SF5"]},
                        {"solve": "achromat", "glasses": ["N-BK7", "SF5"]}])["accepted"]
    assert flow.state == "awaiting_glass"
    assert flow.lens.optic.paraxial.f2() == pytest.approx(60.0, rel=1e-9)


def test_a_brick_group_a_chain_group_and_a_stop_midway(tmp_path):
    from ray_tracing_shapely.optical_elements.imaging.steps import numbers

    flow = LensRecipeFlow(tmp_path, render_svg=False)
    flow.answer(SPEC)
    flow.answer({"form": "petzval"})
    flow.answer({})
    crown, flint = {"n": 1.6, "v": 58.0}, {"n": 1.65, "v": 33.0}
    out = flow.answer({"groups": [{"brick": "achromat", "crown": crown, "flint": flint},
                                  {"brick": "achromat", "crown": crown, "flint": flint}], "stop": "midway"})
    assert out["accepted"] and flow.state == "awaiting_glass"
    record = flow.lens.prescription
    assert record.stop == 4 and record.surfaces[2].thickness == pytest.approx(30.0)
    assert numbers(record)["focal_length"] == pytest.approx(60.0, rel=1e-9)
    assert flow.answer({"catalogue": "schott"})["accepted"]
    chosen = [s for s in flow.steps if s["box"] == "glass"][0]["chosen"]
    assert len(chosen["glasses"]) == 4 and chosen["focal_length_after"] == pytest.approx(60.0, rel=1e-9)

    flow = LensRecipeFlow(tmp_path, render_svg=False)
    flow.answer(SPEC)
    flow.answer({})
    flow.answer({})
    rules = [{"rule": 40.0, "medium": crown, "thickness": 3.0}, {"rule": "M", "thickness": 6.0},
             {"rule": "A", "medium": flint, "thickness": 3.0}, {"rule": "C"}]
    assert flow.answer([{"chain": rules, "stop_space": 4.0}])["accepted"]
    assert flow.lens.optic.paraxial.f2() == pytest.approx(60.0, rel=1e-9)
    assert "chain of surface rules RMAC" in flow.steps[-1]["decision"]


def test_a_step_whose_lens_misses_the_focal_length_is_recorded_with_a_warning(tmp_path):
    from ray_tracing_shapely_optiland.lens_blocks import scale_lens

    flow = LensRecipeFlow(tmp_path, render_svg=False)
    flow.answer(SPEC)
    flow.answer({})
    flow.answer({})
    flow.answer([GROUP])
    assert "warnings" not in flow.steps[-1]
    assert flow.budget["field_radius"] == pytest.approx(-60.0 / 0.625, rel=1e-12)    # -1/P: the field curves inwards
    flow._record("groups", "a test", "scaled", scale_lens(flow.lens, 70.0))
    assert flow.steps[-1]["warnings"] and "WARNING" in flow.steps[-1]["decision"]
