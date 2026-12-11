"""
Python-specific module: test blocks -- a 2D scene made solid and traced in 3D, as blocks, and their template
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
Small cases, each with its known answer
===============================================================================
"""

import json
import math

import pytest

from ray_tracing_shapely.blocks import BlockTypeError, BlockWarning, call_block, get_block
from ray_tracing_shapely.graph import GraphEditor, LAYOUTS, compile_script

from ray_tracing_shapely_optiland.blocks import SCENE_3D

LENS = {"radius_front": "50 mm", "radius_back": "-50 mm", "thickness": "6 mm", "semi_diameter": "10 mm"}


def _call(block, output, **inputs):
    wired = {k: inputs.pop(k) for k in ("scene", "scene_3d", "trace_3d", "axes") if k in inputs}
    return call_block(block, inputs, wired)[output]


def _scene(*entries, axis=True):
    axes = [_call("axis", "axis", point=[0, 0], direction=[1, 0])] if axis else []
    return call_block("assemble", {"entries": list(entries)}, {"axes": axes})["scene"]


BEAM = {"object": {"type": "Beam", "p1": {"x": 0, "y": -1}, "p2": {"x": 0, "y": 1}}, "name": "beam"}
SCREEN = {"object": {"type": "Detector", "p1": {"x": 10, "y": -1}, "p2": {"x": 10, "y": 1}}, "name": "screen"}
BACKWARD = {"object": {"type": "Detector", "p1": {"x": 10, "y": 1}, "p2": {"x": 10, "y": -1}}, "name": "screen"}


def _read(scene, rays=2000, **solid):
    s3 = _call("to_3d", "scene_3d", scene=scene, **({"solid": "revolve"} | solid))
    return _call("reading_3d", "reading", trace_3d=_call("trace_3d", "trace_3d", scene_3d=s3, rays=rays),
                 detector="screen")


# --- the light and the reading, with no optic ------------------------------------------------------------------

def test_a_beam_crosses_a_detector_and_all_of_it_is_read():
    got = _read(_scene(BEAM, SCREEN), power="3 W")
    assert got["power_w"] == pytest.approx(3.0) and got["of_w"] == 3.0 and got["rays_in"] == got["rays"] == 2000
    got = _read(_scene(BEAM, SCREEN), solid="extrude", length="4 mm")
    assert got["power_w"] == pytest.approx(1.0)


def test_a_detector_turned_round_reads_negative_and_a_one_sided_one_nothing():
    with pytest.warns(BlockWarning, match="from the back"):
        assert _read(_scene(BEAM, BACKWARD))["power_w"] == pytest.approx(-1.0)
    one = {**BACKWARD, "object": {**BACKWARD["object"], "twoSided": False}}
    with pytest.warns(BlockWarning, match="no light reached"):
        assert _read(_scene(BEAM, one))["power_w"] == 0.0


@pytest.mark.parametrize("half, solid, share", [(0.5, "revolve", 0.25), (0.5, "extrude", 0.5)])
def test_a_small_detector_takes_the_beam_s_share_of_its_area(half, solid, share):
    """A disc of half the diameter, a quarter; a strip of half the width, a half."""
    small = {**SCREEN, "object": {**SCREEN["object"], "p1": {"x": 10, "y": -half}, "p2": {"x": 10, "y": half}}}
    got = _read(_scene(BEAM, small), rays=20000, solid=solid, **({"length": "3 mm"} if solid == "extrude" else {}))
    assert got["power_w"] == pytest.approx(share, abs=5 * got["sigma_w"])


def test_a_point_gives_a_disc_its_solid_angle():
    point = {"object": {"type": "PointSource", "x": 0, "y": 0}, "name": "point"}
    got = _read(_scene(point, SCREEN), rays=20000)
    share = 0.5 * (1.0 - 10.0 / math.hypot(10.0, 1.0))
    assert got["power_w"] == pytest.approx(share, abs=5 * got["sigma_w"]) and got["sigma_w"] < 0.01 * share


@pytest.mark.parametrize("symmetric, ends", [(True, ((0, 0), (1, 0))), (False, ((0, 0), (1, -math.tan(math.radians(5)))))])
def test_an_angle_source_is_a_cone(symmetric, ends):
    """All of a 10 deg cone falls within 10 tan(5 deg) = 0.87 of the axis, 10 away; a one-sided one starts at p2."""
    (a, b), (c, d) = ends
    cone = {"object": {"type": "AngleSource", "p1": {"x": a, "y": b}, "p2": {"x": c, "y": d}, "emisAngle": 10.0,
                       "symmetric": symmetric}, "name": "cone"}
    assert _read(_scene(cone, SCREEN))["power_w"] == pytest.approx(1.0)


def test_lights_share_the_power_by_brightness():
    far = {"object": {"type": "SingleRay", "p1": {"x": 0, "y": 50}, "p2": {"x": 1, "y": 50}, "brightness": 0.5},
           "name": "far"}
    near = {**BEAM, "object": {**BEAM["object"], "brightness": 1.5}}
    assert _read(_scene(near, far, SCREEN), power="2 W")["power_w"] == pytest.approx(1.5)


# --- with an optic, from the templates ---------------------------------------------------------------------------

def _graph(optic, inputs, **more):
    e = GraphEditor()

    def ok(kind, **fields):
        s = e.handle({"type": kind, **fields})
        assert s["error"] is None, s["error"]
        return s
    ok("template", name="raytrace_2d")
    ok("choose", id="optic", block=optic)
    ok("choose", id="light", block="Beam")
    for k, v in inputs.items():
        ok("set", id="optic", input=k, value=v)
    s = ok("template", name="trace_3d")
    assert s["notice"] == "solid.scene is fed by setup.scene" and s["layout"] == "raytrace_3d"
    assert s["missing"] == ["solid needs solid"]
    for (node, name), v in more.pop("also", {}).items():
        ok("set", id=node, input=name, value=v)
    for k, v in more.items():
        ok("set", id="solid", input=k, value=v)
    return e, ok


@pytest.mark.parametrize("solid", [{"solid": "revolve"}, {"solid": "extrude", "length": "10 mm"}])
def test_a_lens_gives_its_focus_the_same_in_3d_as_in_2d(solid):
    e, ok = _graph("SingletLens", LENS, also={("setup", "ray_density"): 30}, **solid)
    ok("run")
    flat, got = e.runner.outputs("reading")["reading"], e.runner.outputs("reading_3d")["reading"]
    assert flat["share"] == pytest.approx(0.9216, abs=0.002)
    assert got["fraction"] == pytest.approx(flat["share"], abs=4 * got["sigma_w"])
    assert e.runner.outputs("view_3d")["picture"].svg.startswith("<svg")
    state = ok("select", id="traced_3d")                                  # its value has no JSON form: shown as none
    assert state["values"] is None or state["values"]["trace_3d"] in ("null", None)


def test_a_revolved_cpc_loses_its_skew_rays_only():
    """In 2D a CPC takes all its acceptance; turned round its axis it turns a few per cent of skew rays back."""
    e, ok = _graph("CPC", {"receiver_width": "2 mm", "half_angle_deg": "30 deg"},
                   also={("light", "emisAngle"): "60 deg", ("traced_3d", "rays"): 2000}, solid="revolve")
    ok("run")
    assert 0.95 < e.runner.outputs("reading_3d")["reading"]["fraction"] < 0.99


def test_the_table_has_the_3d_blocks_to_the_right():
    e, _ = _graph("SingletLens", LENS)
    cell = e.table().cell
    names = LAYOUTS["raytrace_3d"].columns
    assert [names[cell[n][1]] for n in ("setup", "traced", "reading", "solid", "traced_3d", "reading_3d", "view_3d")] == [
        "scene", "trace", "readings, pictures", "3D scene", "3D trace", "3D readings, pictures", "3D readings, pictures"]


def test_the_graph_compiles_to_a_notebook():
    e, _ = _graph("SingletLens", LENS, solid="revolve")
    script = compile_script(e.document())
    assert "solid = call_block('to_3d'" in script and script.rstrip().endswith("view_3d['picture']")


def test_a_fold_is_a_plate_and_the_lens_after_it_is_round():
    ax = _call("axis", "axis", point=[0, 0], direction=[1, 0])
    fold = call_block("fold", {"along": "20 mm", "width": "6 mm"}, {"axis": ax})
    after = fold["axis"]
    lens = call_block("SingletLens", {**LENS, "name": "lens"})["entry"]
    lens = call_block("on_axis", {"along": "15 mm"}, {"entry": lens, "axis": after})["entry"]
    at = call_block("across_axis", {"from_place": "focus", "width": "1 mm"}, {"from_element": lens, "axis": after})
    screen = {"object": {"type": "Detector", "p1": dict(zip("xy", at["p1"])), "p2": dict(zip("xy", at["p2"]))},
              "name": "screen"}
    scene = call_block("assemble", {}, {"entries": [BEAM, fold["entry"], lens, screen], "axes": [ax, after]})["scene"]
    got = _read(scene, rays=4000)
    assert got["fraction"] == pytest.approx(0.96 ** 2, abs=4 * got["sigma_w"])


# --- refused, with the reason --------------------------------------------------------------------------------------

LENS_ENTRY = {"recipe": "SingletLens", "name": "lens", "args": {"radius_front": 50.0, "radius_back": -50.0, "thickness": 6.0,
                                                               "semi_diameter": 10.0, "position": [20.0, 3.0]}}
BLOCKER = {"object": {"type": "Blocker", "p1": {"x": 5, "y": -1}, "p2": {"x": 5, "y": 1}}, "name": "stop"}
MIRROR = {"object": {"type": "Mirror", "p1": {"x": 5, "y": 2}, "p2": {"x": 8, "y": 2}}, "name": "side"}


@pytest.mark.parametrize("entries, inputs, says", [
    ([BEAM, LENS_ENTRY], {"solid": "revolve"}, "'lens' cannot be revolved about axis"),
    ([BEAM, MIRROR], {"solid": "revolve"}, "'side' cannot be revolved about axis"),
    ([BEAM, BLOCKER], {"solid": "revolve"}, "'stop', a Blocker, has no 3D form"),
    ([SCREEN], {"solid": "revolve"}, "the scene has no light"),
    ([BEAM], {"solid": "extrude"}, "extrude needs a length"),
    ([BEAM], {"solid": "revolve", "length": "1 mm"}, "a length is for extrude"),
    ([BEAM], {"solid": "revolve", "power": "0 W"}, "the power must be positive"),
])
def test_what_has_no_solid_is_refused(entries, inputs, says):
    with pytest.raises(BlockTypeError, match=says):
        _call("to_3d", "scene_3d", scene=_scene(*entries), **inputs)


def test_revolved_about_what_and_a_detector_that_is_not_there():
    with pytest.raises(BlockTypeError, match="has no axis"):
        _call("to_3d", "scene_3d", scene=_scene(BEAM, axis=False), solid="revolve")
    s3 = _call("to_3d", "scene_3d", scene=_scene(BEAM, SCREEN), solid="revolve")
    t3 = _call("trace_3d", "trace_3d", scene_3d=s3, rays=10)
    for block, output in (("reading_3d", "reading"), ("view_3d", "picture")):
        with pytest.raises(BlockTypeError, match="no detector named 'x'; detectors: screen"):
            _call(block, output, trace_3d=t3, detector="x")
    with pytest.raises(BlockTypeError, match="rays is from 1"):
        _call("trace_3d", "trace_3d", scene_3d=s3, rays=0)


# --- the values ----------------------------------------------------------------------------------------------------

def test_a_solid_scene_s_json_form_makes_it_again():
    s3 = _call("to_3d", "scene_3d", scene=_scene(BEAM, SCREEN), solid="extrude", length="4 mm", power="2 W")
    again = SCENE_3D.parse(json.loads(json.dumps(SCENE_3D.format(s3))))
    assert (again.solid, again.length_mm, again.power_w, list(again.detectors)) == ("extrude", 4.0, 2.0, ["screen"])


@pytest.mark.parametrize("name", ["to_3d", "trace_3d", "reading_3d", "view_3d"])
def test_every_input_is_explained(name):
    block = get_block(name)
    assert block.doc and all(p.doc for p in block.inputs)


# --- the far field -----------------------------------------------------------------------------------------------

def test_the_far_field_is_a_cone_s_angle_and_all_of_its_power():
    cone = {"object": {"type": "AngleSource", "p1": {"x": 0, "y": 0}, "p2": {"x": 1, "y": 0}, "emisAngle": 20.0},
            "name": "cone"}
    traced = _call("trace_3d", "trace_3d", rays=5000,
                   scene_3d=_call("to_3d", "scene_3d", scene=_scene(cone, SCREEN), solid="revolve", power="2 W"))
    tally = _call("far_field", "tally", trace_3d=traced)
    assert tally.forward_w == pytest.approx(2.0) and tally.power_within_w(10.0) == pytest.approx(2.0)
    assert (tally.source_w, tally.rays) == (2.0, 5000)
    half = (1 - math.cos(math.radians(5))) / (1 - math.cos(math.radians(10)))
    assert tally.power_within_w(5.0) == pytest.approx(2.0 * half, rel=0.08)
    back = _call("far_field", "tally", trace_3d=traced, direction=[-1, 0])
    assert back.forward_w == pytest.approx(0.0, abs=1e-12) and back.losses["backward"] == pytest.approx(2.0)


def test_a_far_field_needs_a_direction():
    traced = _call("trace_3d", "trace_3d", rays=10, scene_3d=_call(
        "to_3d", "scene_3d", scene=_scene(BEAM, SCREEN, axis=False), solid="extrude", length="1 mm"))
    with pytest.raises(BlockTypeError, match="no axis"):
        _call("far_field", "tally", trace_3d=traced)
