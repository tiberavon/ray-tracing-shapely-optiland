"""
Python-specific module: test light recipe -- a nonimaging optic designed on the light as a flow: each box a decision on record, the design the blocks give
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
The light recipe flow, on a small cup and few rays
===============================================================================
- The flow's design is the design the light blocks give run in the same order
  on the same answers: the cup searched on the light, and its reading, to the
  last bit.
- Every box is on record with its decision; a working box writes its design
  beside. Lenses in turn: one position's lenses stand on the axis past the
  cup's top, and the chain reads what the blocks read.
- A wrong answer is refused where it enters, and a step that cannot be made
  sends the flow back to its question with the reason.
===============================================================================
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("transitions")

from ray_tracing_shapely.blocks import call_block  # noqa: E402
from ray_tracing_shapely.flows import persistence  # noqa: E402

import ray_tracing_shapely_optiland.light_blocks  # noqa: E402,F401
from ray_tracing_shapely_optiland.light_recipe import LightRecipeFlow, run_light_recipe  # noqa: E402

TASK = {"spot_radius": 33.5, "distances": [500.0], "rays": 400}
DESIGN = {"block": "tir_cup_free", "inputs": {"name": "cup"}, "axis": {"place": "focus"}}
SHAPING = {"vary": {"cavity_depth": [2.0, 6.0]}, "trials": 2, "rays": 200, "report_rays": 400}


def test_the_flow_s_design_is_the_blocks_design_in_the_same_order(tmp_path):
    runs = tmp_path / "runs"
    flow = run_light_recipe({"task": TASK, "design": DESIGN, "shaping": SHAPING}, tmp_path / "flows", runs=runs)
    cup = call_block("tir_cup_free", {"name": "cup"})["entry"]
    axis = call_block("axis_at", {"place": "focus"}, {"entry": cup})["axis"]
    led = call_block("led_package", {})["led"]
    task = call_block("light_task", {}, {"spot_radius": 33.5, "distances": [500.0]})["task"]
    got = call_block("design_on_light", {**SHAPING, "runs": str(runs), "receiver": "air"},
                     {"design": cup, "axis": axis, "led": led, "task": task})
    assert got["report"]["read_back"] and flow.design == got["entry"]
    scene = call_block("assemble", {}, {"entries": [got["entry"]], "axes": [axis]})["scene"]
    light = call_block("trace_on_light", {"rays": 400}, {"axis": axis, "led": led, "scene": scene})["light"]
    read = call_block("light_reading", {}, {"light": light, "task": task})
    assert flow.result["shares"][0]["chip"] == read["delivered"][0]["fraction"]
    assert flow.result["shares"][0]["leaving"] == pytest.approx(read["delivered"][0]["fraction"] / flow.leaving,
                                                                abs=1e-15)


def test_every_box_is_on_record_and_the_lenses_stand_past_the_cup(tmp_path):
    lenses = {"signs": [1], "radii": [12.0], "max_length": 60.0, "gaps": [2.0, 40.0], "generations": 2,
              "layout_rays": 300, "rays": 300, "trials": 20, "rounds": 1}
    flow = run_light_recipe({"task": TASK, "design": DESIGN, "lenses": lenses, "tolerance": {"led_shift": 0.3},
                             "reference": {"values": [0.5], "of": "chip", "tolerance": 1.0}},
                            tmp_path / "flows", runs=tmp_path / "runs")
    boxes = [s["box"] for s in flow.result["steps"]]
    assert boxes == ["source", "task", "route", "design", "reading", "shaping", "lenses", "field", "tolerance",
                     "reference"]
    assert all(s["decision"] for s in flow.result["steps"])
    folder = persistence.run_dir(tmp_path / "flows", flow.run_id)
    for s in flow.result["steps"]:
        if "design_file" in s:
            assert json.loads((folder / s["design_file"]).read_text(encoding="utf-8"))
    (lens,) = flow.position_entries[0]
    top = flow.rounds[0]["top_mm"]
    a = flow.axis.as_dict()
    along = ((lens["placement"]["dx"] - a["point"][0]) * a["direction"][0]
             + (lens["placement"]["dy"] - a["point"][1]) * a["direction"][1])
    assert along == pytest.approx(top + flow.lenses["gaps"][0][0], abs=1e-9)
    task = call_block("light_task", {}, {"spot_radius": 33.5, "distances": [500.0]})["task"]
    scene = call_block("assemble", {}, {"entries": [flow.design, lens], "axes": [flow.axis]})["scene"]
    light = call_block("trace_on_light", {"rays": 400}, {"axis": flow.axis, "led": flow.led, "scene": scene})["light"]
    read = call_block("light_reading", {}, {"light": light, "task": task})
    assert flow.result["shares"][0]["chip"] == read["delivered"][0]["fraction"]
    assert [c["passed"] for c in flow.claims] == [True, True]
    got = flow.result["shares"][0]["chip"]
    for values, sense, held in (([got + 0.5], "at_least", False), ([got - 0.5], "at_least", True),
                                ([got - 0.5], "equal", False), ([got], "equal", True)):
        flow.answers["reference"] = {"values": values, "of": "chip", "tolerance": 0.0, "sense": sense}
        flow._claim()
        assert flow.claims[-1]["passed"] is held, (values, sense)


def test_a_wrong_answer_is_refused_and_a_failed_step_sends_back(tmp_path):
    flow = LightRecipeFlow(tmp_path, render_svg=False, runs=tmp_path / "runs")
    out = flow.answer({"package": {}, "ray_file": "x"})
    assert not out["accepted"] and "unknown ['ray_file']" in out["reason"]
    assert flow.answer({"package": {}})["accepted"]
    out = flow.answer({**TASK, "rayz": 3})
    assert not out["accepted"] and "unknown ['rayz']" in out["reason"]
    assert flow.answer(TASK)["accepted"] and flow.answer_default()["accepted"]
    out = flow.answer({"block": "tir_cup_free", "inputs": {"cavity_depth": 40.0}})
    assert out.get("sent_back") and flow.state == "awaiting_design" and "cavity_depth" in flow.problem
    assert flow.answer(DESIGN)["accepted"] and flow.state == "awaiting_shaping"
    for _ in range(3):
        assert flow.answer_default()["accepted"]
    out = flow.answer({"led_shift": -1.0})
    assert not out["accepted"] and "over 0 mm" in out["reason"]
    assert flow.answer_default()["accepted"]
    out = flow.answer({"values": [0.5, 0.6]})
    assert not out["accepted"] and "one per distance (1)" in out["reason"]
