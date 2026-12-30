"""
Python-specific module: test lens blocks -- an imaging lens as blocks, and the read-only lens tools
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
lens_blocks, lens_agentic: functional checks
===============================================================================
Each block on a small doublet (the construction with its Seidel re-solve and
its spot diagrams replaced: with them, a quarter of a minute), the lens's JSON form, a graph
that takes a lens as JSON, the templates' wiring, and the tools. A glass moved
off the axis: its group moved, kept in the lens's JSON, and the section laid
along a given axis.
===============================================================================
"""
import json
import math

import pytest

from ray_tracing_shapely.analysis.agentic_tools import clear_context
from ray_tracing_shapely.blocks.types import BlockTypeError
from ray_tracing_shapely.graph import GRAPH_VERSION, GraphRunner, check_graph, template
from ray_tracing_shapely_optiland import lens_agentic, lens_design
from ray_tracing_shapely_optiland.imaging import D_LINE_UM, paraxial_summary, prescription_optic
from ray_tracing_shapely_optiland.lens_blocks import (LENS, LENS_SPEC, Lens, lens_metrics, lens_offsets, lens_section,
                                                      lens_specification, lens_view, optimise_lens, scale_lens,
                                                      two_doublet_lens)
from ray_tracing_shapely_optiland.lens_design import Specification, rms_spot

SPEC = Specification("doublet", 100.0, 5.0, 3.0)


def _lens():
    rows = [(61.07, 4.0, ("N-BK7", "schott")), (-44.5, 2.5, ("F2", "schott")), (-128.7, 92.0, None)]
    optic = prescription_optic(rows, epd=SPEC.epd, field_angles_deg=[0.0, 2.1, 3.0],
                               wavelengths_um=list(SPEC.wavelengths_um), primary_um=SPEC.primary_um, stop=1)
    optic.fields.fields[2].vy = 0.1
    return Lens(SPEC, optic, [lens_design._snapshot(optic, SPEC, "typed")])


@pytest.fixture
def no_context():
    clear_context()
    yield
    clear_context()


def test_a_specification_and_its_refusals():
    s = lens_specification("t", 100.0, 4.0, 6.2, total_track=80.0)
    assert (s.epd, s.total_track, s.primary_um) == (25.0, 80.0, s.wavelengths_um[1])
    assert lens_specification("t", 100.0, 4.0, 6.2, colour="d").wavelengths_um == (s.primary_um,)
    assert LENS_SPEC.parse(LENS_SPEC.format(s)) == s
    for bad in (dict(focal_length=-1.0), dict(f_number=0.0), dict(half_field=90.0), dict(total_track=0.0)):
        with pytest.raises(BlockTypeError):
            lens_specification(**{"name": "t", "focal_length": 100.0, "f_number": 4.0, "half_field": 6.2, **bad})


def test_the_construction_block_wires_the_groups_and_refuses(monkeypatch):
    seen = []
    monkeypatch.setattr(lens_design, "seidel_resolve", lambda optic, spec, w, edges="soft": seen.append(edges) or {})
    monkeypatch.setattr(lens_design, "_snapshot", lambda optic, spec, step, **kw: {"step": step})
    spec = lens_specification("telephoto", 100.0, 4.0, 6.2, total_track=80.0)
    glasses, targets = ["N-BK7", "SF5", "N-BK7", "SF5"], ["spherical", "coma", "astigmatism", "distortion"]
    out = two_doublet_lens(spec, glasses, targets, 72.36067977499789, 52.36067977499789)    # f_B solved: -72.36
    assert out["construction"]["f_B"] == "-72.36 mm" and out["construction"]["stop at"] == "A"
    lens = out["lens"]
    assert [st["step"] for st in lens.steps] == ["thickened", "Seidel re-solved"]
    assert paraxial_summary(lens.optic)["efl"] == pytest.approx(100.0, rel=1e-9)
    hard = two_doublet_lens(spec, glasses, targets, 72.36067977499789, 52.36067977499789, edges="hard")
    assert seen == ["soft", "hard"] and "hard" in hard["construction"]["edges"]
    layout = {"front_focal_length": 72.36067977499789, "rear_focal_length": -72.36067977499789,
              "separation": 52.36067977499789}
    by_layout = two_doublet_lens(spec, glasses, targets, layout=layout)
    numbers = by_layout["construction"]["numbers"]
    assert numbers["f_B"] == pytest.approx(-72.36067977499789)
    assert numbers["curvatures"] == pytest.approx(out["construction"]["numbers"]["curvatures"], rel=1e-9)
    assert max(abs(v) for v in numbers["residuals"].values()) < 1e-10 and len(numbers["curvatures"]) == 8
    with pytest.raises(BlockTypeError, match="not both"):
        two_doublet_lens(spec, glasses, targets, f_A=72.36, layout=layout)
    with pytest.raises(BlockTypeError, match="or a layout"):
        two_doublet_lens(spec, glasses, targets, f_A=72.36)
    for bad, words in ((dict(targets=["sharpness"] * 4), "no target"), (dict(glasses=glasses[:3]), "four glasses"),
                       (dict(glasses=["N-BK8"] + glasses[1:]), "N-BK8")):
        with pytest.raises(BlockTypeError, match=words):
            two_doublet_lens(spec, f_A=72.36, d=52.36, **{"glasses": glasses, "targets": targets, **bad})


def test_a_lens_round_trips_through_its_json_form():
    lens = _lens()
    back = LENS.parse(LENS.format(lens))
    assert back.optic.fields.fields[2].vy == 0.1 and back.steps == lens.steps
    for h in (0.0, 1.0):
        assert rms_spot(back.optic, h) == pytest.approx(rms_spot(lens.optic, h), rel=1e-12)


def test_optimising_and_scaling_work_on_a_copy():
    lens = _lens()
    before = rms_spot(lens.optic, 1.0)
    better = optimise_lens(lens, maxiter=5)
    assert rms_spot(lens.optic, 1.0) == before and better.steps[-1]["step"] == "optimised (RMS spot)"
    small = scale_lens(lens, 5.0)
    assert small.spec.focal_length == 5.0 and lens.spec.focal_length == 100.0
    assert paraxial_summary(small.optic)["efl"] == pytest.approx(paraxial_summary(lens.optic)["efl"] / 20.0)


def test_metrics_view_and_section():
    lens = _lens()
    out = lens_metrics(lens)
    assert set(out["metrics"]["rms_um"]) == {"0", "0.7", "1"} and out["listing"][0]["stop"] and out["prescription"].stop == 1
    assert lens_view(lens, "2D").svg.startswith("<svg")
    text = lens.report().to_markdown()
    assert "| typed |" in text and "N-BK7 (schott)" in text and "**Distortion**" in text
    got = lens_section(lens, ray_density=0.5)
    assert got["check"]["agree"] and "table" not in got["check"]
    names = [o.name for o in got["scene"].objs]
    assert names[:2] == ["E1", "E2"] and names[-1] == "image" and names.count("stop_upper") == 1
    with pytest.raises(BlockTypeError, match="positive"):
        lens_section(lens, ray_density=0.0)


def test_a_graph_takes_a_lens_as_json_and_the_template_is_wired():
    doc = {"graph_version": GRAPH_VERSION, "nodes": [
        {"id": "section", "block": "lens_section", "inputs": {"lens": LENS.format(_lens())}},
        {"id": "traced", "block": "trace", "inputs": {"scene": {"from": "section.scene"}}},
        {"id": "reading", "block": "detector_reading", "inputs": {"trace": {"from": "traced.trace"},
                                                                  "detector": "image"}}]}
    runner = GraphRunner(inline_limit_s=None)
    assert runner.run(doc).done
    assert runner.outputs("section")["check"]["agree"] and runner.outputs("reading")["reading"]["share"] > 0.5
    assert check_graph(template("lens_design"))[:3] == ["spec", "construction", "optimised"]
    assert check_graph(template("lens_3d"))[2:6] == ["moved", "tube", "section", "solid"]


def test_a_glass_moved_off_the_axis_and_the_section_along_an_axis():
    from ray_tracing_shapely.optical_elements.symmetry import SymmetryAxis, coaxial_offsets, scene_axes
    lens = _lens()
    got = lens_offsets(lens, "E2", decenter=0.05, tilt=0.1)                 # E2 is cemented to E1: they move as one
    assert got["offsets"] == [[0.05, 0.1]] and len(got["lens"].steps) == len(lens.steps) + 1
    assert "offsets" not in lens.to_dict()                                   # a copy
    back = Lens.from_dict(json.loads(json.dumps(got["lens"].to_dict())))
    assert back.to_dict()["offsets"] == [[pytest.approx(0.05), pytest.approx(0.1)]]
    axis = SymmetryAxis("tube", (5.0, 2.0), (0.0, 1.0))
    sec = lens_section(back, axis=axis, fields=[0.0])
    assert sec["check"]["agree"] and scene_axes(sec["scene"])["tube"] == axis
    assert [o.name for o in sec["scene"].objs].count("field_1") == 1
    assert coaxial_offsets(sec["scene"], "E1", "tube")[1] == pytest.approx(0.1, abs=1e-12)
    with pytest.raises(BlockTypeError, match="no element 'E3'; the lens has E1..E2"):
        lens_offsets(lens, "E3", decenter=0.1)
    with pytest.raises(BlockTypeError, match="within ±90"):
        lens_offsets(lens, "E1", tilt=90.0)


def test_the_lens_tools_read_what_is_set(no_context):
    assert lens_agentic.list_lenses()["status"] == "error"
    lens = _lens()
    assert lens_agentic.set_lens_context(lens) == "doublet"
    before = json.dumps(lens.to_dict(), sort_keys=True)
    lens_agentic.set_lens_context(lens, name="again")
    assert [x["name"] for x in lens_agentic.list_lenses()["data"]] == ["doublet", "again"]
    assert "several" not in lens_agentic.describe_lens()["message"] and "name one" in lens_agentic.describe_lens()["message"]
    d = lens_agentic.describe_lens("doublet")["data"]
    assert d["specification"]["focal_length"] == 100.0 and math.isfinite(d["metrics"]["rms_um"]["1"])
    ab = lens_agentic.lens_aberrations("doublet")["data"]
    assert len(ab["per_surface"]["W040"]) == 3 and set(ab["sum"]) >= {"W040", "W131"}
    # the answer says its unit, wavelength, sign and terms; W220P is the Petzval part of W220: W220 - W222/2
    assert ab["unit"] == "waves" and ab["wavelength_um"] == pytest.approx(D_LINE_UM) and "opposite" in ab["sign"]
    assert set(ab["terms"]) == set(ab["sum"])
    assert ab["sum"]["W220P"] == pytest.approx(ab["sum"]["W220"] - ab["sum"]["W222"] / 2, rel=1e-9, abs=1e-12)
    assert sum(ab["per_surface"]["W220P"]) == pytest.approx(ab["sum"]["W220P"], rel=1e-9, abs=1e-12)
    wf = lens_agentic.lens_wavefront_by_surface(1.0, "doublet")["data"]
    assert wf["unit"] == "waves RMS" and wf["wavelength_um"] == pytest.approx(D_LINE_UM) and "book sign" in wf["sign"]
    assert set(wf["per_surface"]) == set(wf["seidel_per_surface"]) == {"1", "2", "3"}
    for term in ("coma", "astigmatism", "spherical"):   # surfaces + image shift = the whole lens (to the rounding)
        assert sum(r[term] for r in wf["per_surface"].values()) + wf["image_shift"][term] == pytest.approx(
            wf["total"][term], abs=5e-4)
    assert lens_agentic.lens_wavefront_by_surface(1.0, "nothing")["status"] == "error"
    assert lens_agentic.lens_section_check("again", wavelength_nm=D_LINE_UM * 1000)["data"]["agree"]
    assert lens_agentic.describe_lens("nothing")["status"] == "error"
    assert json.dumps(lens.to_dict(), sort_keys=True) == before        # read, never changed
