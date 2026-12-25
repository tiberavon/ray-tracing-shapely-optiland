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

import numpy as np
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


def _glass(corners, arc=False, n=1.5):
    return {"object": {"type": "Glass", "refIndex": n,
                       "path": [{"x": x, "y": y, "arc": arc and k == 1} for k, (x, y) in enumerate(corners)]},
            "name": "slab"}


def test_extruded_a_blocker_is_a_black_plate():
    stop = {"object": {"type": "Blocker", "p1": {"x": 5, "y": -2}, "p2": {"x": 5, "y": 2}}, "name": "stop"}
    with pytest.warns(BlockWarning, match="no light reached"):
        assert _read(_scene(BEAM, stop, SCREEN), solid="extrude", length="4 mm")["power_w"] == 0.0


def test_extruded_a_plain_glass_of_straight_edges_is_bare_glass():
    """A slab square across the beam: two faces at normal incidence, each passing 1 - ((n-1)/(n+1))^2 = 0.96."""
    slab = _glass([(4, -2), (6, -2), (6, 2), (4, 2)])
    got = _read(_scene(BEAM, slab, SCREEN), rays=4000, solid="extrude", length="4 mm")
    r = 0.04
    assert got["power_w"] == pytest.approx((1 - r) ** 2 / (1 - r * r), abs=4 * got["sigma_w"] + 1e-3)


def test_a_glass_with_an_arc_has_no_3d_form():
    with pytest.raises(BlockTypeError, match="'slab', a Glass, has no 3D form"):
        _call("to_3d", "scene_3d", scene=_scene(BEAM, _glass([(4, -2), (6, -2), (6, 0), (6, 2), (4, 2)], arc=True),
                                                 SCREEN), solid="extrude", length="4 mm")


@pytest.mark.parametrize("half, solid, share", [(0.5, "revolve", 0.25), (0.5, "extrude", 0.5)])
def test_a_small_detector_takes_the_beam_s_share_of_its_area(half, solid, share):
    """A disc of half the diameter, a quarter; a strip of half the width, a half."""
    small = {**SCREEN, "object": {**SCREEN["object"], "p1": {"x": 10, "y": -half}, "p2": {"x": 10, "y": half}}}
    got = _read(_scene(BEAM, small), rays=20000, solid=solid, **({"length": "3 mm"} if solid == "extrude" else {}))
    assert got["power_w"] == pytest.approx(share, abs=5 * got["sigma_w"])


@pytest.mark.validation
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


@pytest.mark.validation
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


@pytest.mark.validation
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
        "scene", "trace", "readings, pictures", "what uses them, 3D scene", "3D trace", "3D readings, pictures", "3D readings, pictures"]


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
BLOCKER = {"object": {"type": "Blocker", "p1": {"x": 5, "y": 1}, "p2": {"x": 5, "y": 3}}, "name": "stop"}   # no twin below
MIRROR = {"object": {"type": "Mirror", "p1": {"x": 5, "y": 2}, "p2": {"x": 8, "y": 2}}, "name": "side"}


@pytest.mark.parametrize("entries, inputs, says", [
    ([BEAM, MIRROR], {"solid": "revolve"}, "'side' cannot be revolved about axis"),
    ([BEAM, BLOCKER], {"solid": "revolve"}, "'stop' cannot be revolved about axis"),
    ([SCREEN], {"solid": "revolve"}, "the scene has no light"),
    ([BEAM], {"solid": "extrude"}, "extrude needs a length"),
    ([BEAM], {"solid": "revolve", "length": "1 mm"}, "a length is for extrude"),
    ([BEAM], {"solid": "revolve", "power": "0 W"}, "the power must be positive"),
])
def test_what_has_no_solid_is_refused(entries, inputs, says):
    with pytest.raises(BlockTypeError, match=says):
        _call("to_3d", "scene_3d", scene=_scene(*entries), **inputs)


def test_a_lens_off_the_axis_turns_about_its_own_line():
    s3 = _call("to_3d", "scene_3d", scene=_scene(BEAM, LENS_ENTRY), solid="revolve")
    lens = next(p for p in s3.parts if p["name"] == "lens")
    assert lens["profile"]["symmetry"]["axis"]["point"][1] == pytest.approx(3.0)


def test_revolved_about_what_and_a_detector_that_is_not_there():
    with pytest.raises(BlockTypeError, match="has no axis"):
        _call("to_3d", "scene_3d", scene=_scene(BEAM, axis=False), solid="revolve")
    s3 = _call("to_3d", "scene_3d", scene=_scene(BEAM, SCREEN), solid="revolve")
    t3 = _call("trace_3d", "trace_3d", scene_3d=s3, rays=10)
    for block, output in (("reading_3d", "reading"), ("view_3d", "picture"), ("spot_3d", "spot")):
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

@pytest.mark.validation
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


@pytest.mark.validation
@pytest.mark.parametrize("absorbs, behind, left", [(True, 1.5, 1.5), (False, 3.0, 3.0)])
def test_a_detector_that_absorbs_ends_the_light(absorbs, behind, left):
    """Half the beam's area meets it; the screen behind, and the far field, have the rest."""
    r = math.sqrt(0.5)
    cell = {"object": {"type": "Photodetector", "p1": {"x": 5, "y": -r}, "p2": {"x": 5, "y": r}, "absorbs": absorbs},
            "name": "cell"}
    s3 = _call("to_3d", "scene_3d", scene=_scene(BEAM, SCREEN, cell), solid="revolve", power="3 W")
    t3 = _call("trace_3d", "trace_3d", scene_3d=s3, rays=4000)
    got = {n: _call("reading_3d", "reading", trace_3d=t3, detector=n)["power_w"] for n in ("cell", "screen")}
    assert got["cell"] == pytest.approx(1.5, abs=0.08) and got["screen"] == pytest.approx(behind, abs=0.08)
    assert _call("far_field", "tally", trace_3d=t3).losses["absorbed"] == pytest.approx(3.0 - left, abs=0.08)


@pytest.mark.parametrize("absorbs", [True, False])
def test_a_detector_that_absorbs_keeps_the_books(absorbs):
    """On 200 rays: what an absorbing detector reads is what the far field lost to absorption, and the screen
    has the rest; one that does not absorb takes nothing from it."""
    r = math.sqrt(0.5)
    cell = {"object": {"type": "Photodetector", "p1": {"x": 5, "y": -r}, "p2": {"x": 5, "y": r}, "absorbs": absorbs},
            "name": "cell"}
    s3 = _call("to_3d", "scene_3d", scene=_scene(BEAM, SCREEN, cell), solid="revolve", power="3 W")
    t3 = _call("trace_3d", "trace_3d", scene_3d=s3, rays=200)
    got = {n: _call("reading_3d", "reading", trace_3d=t3, detector=n)["power_w"] for n in ("cell", "screen")}
    absorbed = _call("far_field", "tally", trace_3d=t3).losses["absorbed"]
    if absorbs:
        assert absorbed == pytest.approx(got["cell"], abs=1e-12)
        assert got["cell"] + got["screen"] == pytest.approx(3.0, abs=1e-9)
    else:
        assert absorbed == 0.0 and got["screen"] == pytest.approx(3.0, abs=1e-9)


def test_the_3d_templates_run_on_a_few_rays():
    """The lens and CPC graphs of the validation tests, run on a few rays: each reading in range, the 3D view
    drawn, a trace shown as having no JSON form."""
    e, ok = _graph("SingletLens", LENS, also={("setup", "ray_density"): 1, ("traced_3d", "rays"): 200}, solid="revolve")
    ok("run")
    flat, got = e.runner.outputs("reading")["reading"], e.runner.outputs("reading_3d")["reading"]
    assert 0.0 < flat["share"] <= 1.0 and 0.0 < got["fraction"] <= 1.0
    assert e.runner.outputs("view_3d")["picture"].svg.startswith("<svg")
    state = ok("select", id="traced_3d")
    assert state["values"] is None or state["values"]["trace_3d"] in ("null", None)
    e, ok = _graph("CPC", {"receiver_width": "2 mm", "half_angle_deg": "30 deg"},
                   also={("light", "emisAngle"): "60 deg", ("traced_3d", "rays"): 200}, solid="revolve")
    ok("run")
    assert 0.0 < e.runner.outputs("reading_3d")["reading"]["fraction"] <= 1.0
    e, ok = _graph("SingletLens", LENS, also={("setup", "ray_density"): 1, ("traced_3d", "rays"): 200},
                   solid="extrude", length="10 mm")
    ok("run")
    assert 0.0 < e.runner.outputs("reading_3d")["reading"]["fraction"] <= 1.0
    tube = {"object": {"type": "RoundLamp", "center": {"x": 0, "y": 0}, "radius": 0.5}, "name": "tube"}
    plate = {"object": {"type": "Detector", "p1": {"x": 1, "y": -100}, "p2": {"x": 1, "y": 100}}, "name": "screen"}
    assert 0.0 < _read(_scene(tube, plate), rays=200, solid="extrude", length="2000 mm")["power_w"] <= 1.0
    point = {"object": {"type": "PointSource", "x": 0, "y": 0}, "name": "point"}
    got = _read(_scene(point, SCREEN), rays=200)
    assert 0.0 < got["power_w"] <= 1.0 and got["sigma_w"] > 0.0


def test_a_round_detector_has_no_3d_form():
    tube = {"object": {"type": "RoundDetector", "center": {"x": 5, "y": 0}, "radius": 1}, "name": "tube"}
    with pytest.raises(BlockTypeError, match="RoundDetector, has no 3D form"):
        _call("to_3d", "scene_3d", scene=_scene(BEAM, tube), solid="revolve")


# --- lamps -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("solid", [{"solid": "revolve"}, {"solid": "extrude", "length": "1 mm"}])
def test_a_flat_lamp_in_3d_is_a_lambertian_beam(solid):
    """The same rays as the Beam it stands for."""
    lamp = {"object": {**BEAM["object"], "type": "FlatLamp"}, "name": "lamp"}
    beam = {"object": {**BEAM["object"], "emisAngle": 180.0, "lambert": True}, "name": "lamp"}
    got, beam_s = (_read(_scene(x, SCREEN), rays=10000, **solid)["power_w"] for x in (lamp, beam))
    assert got == beam_s > 0


def test_a_round_lamp_revolved_is_a_ball():
    """A Lambertian ball sends a disc the light a point at its middle would, seen whole: 1 of radius, 10 off, its
    share of 4 pi."""
    ball = {"object": {"type": "RoundLamp", "center": {"x": 0, "y": 0}, "radius": 0.5}, "name": "ball"}
    got = _read(_scene(ball, SCREEN), rays=40000)
    assert got["power_w"] == pytest.approx(0.5 * (1.0 - 10.0 / math.hypot(10.0, 1.0)), abs=5 * got["sigma_w"])


@pytest.mark.validation
def test_a_round_lamp_extruded_is_a_tube():
    """A Lambertian tube between two long plates: each sees it as a wide lamp at its middle, by the angle it spans."""
    tube = {"object": {"type": "RoundLamp", "center": {"x": 0, "y": 0}, "radius": 0.5}, "name": "tube"}
    plate = {"object": {"type": "Detector", "p1": {"x": 1, "y": -100}, "p2": {"x": 1, "y": 100}}, "name": "screen"}
    got = _read(_scene(tube, plate), rays=20000, solid="extrude", length="2000 mm")
    assert got["power_w"] == pytest.approx(0.5, abs=0.02)


def test_a_round_lamp_off_the_axis_is_not_revolved():
    tube = {"object": {"type": "RoundLamp", "center": {"x": 0, "y": 3}, "radius": 1}, "name": "tube"}
    with pytest.raises(BlockTypeError, match="'tube' is off the axis"):
        _read(_scene(tube, SCREEN))


def _lamp(x, p1, p2, **more):
    return {"object": {"type": "FlatLamp", "p1": {"x": x, "y": p1}, "p2": {"x": x, "y": p2}, "emisAngle": 10.0, **more}, "name": f"lamp {p1}"}


def _total(*lamps, **inputs):
    scene = call_block("to_3d", {"scene": _scene(*lamps, SCREEN), "solid": "extrude", "length": "1 mm", **inputs})["scene_3d"]
    return scene


def test_lamps_with_a_power_share_by_it_and_set_the_whole():
    from ray_tracing_shapely_optiland.blocks import _light
    near, far = _lamp(0, -1, 1, power=300.0), _lamp(0, 100, 101, power=100.0, brightness=0.9)
    scene = _total(near, far)
    assert scene.power_w == pytest.approx(0.4)
    rays = _light(scene, 4000, 1)
    assert rays.flux[rays.positions[:, 1] < 50].sum() == pytest.approx(0.3)
    with pytest.raises(BlockTypeError, match="not both"):
        _total(near, power="1 W")


def test_lamps_without_one_share_by_their_size():
    """As they do in 2D, where a lamp's brightness is per length."""
    from ray_tracing_shapely_optiland.blocks import _light
    scene = _total(_lamp(0, -1, 1), _lamp(0, 100, 101))
    rays = _light(scene, 3000, 1)
    assert scene.power_w == 1.0 and rays.flux[rays.positions[:, 1] < 50].sum() == pytest.approx(2 / 3)


# --- the eye's exposure, and a classification from it (C-EYE-08, C-EYE-09) ---------------------------------------

@pytest.mark.validation
def test_an_eye_sees_a_point_as_its_intensity_over_d_squared():
    """A point of 1 W in every direction: E = (1 / 4 pi) / (0.2 m)^2 at 200 mm on its axis (C-EYE-08); the 3D
    light is sent only towards the scene's parts, here the screen's cone. The block's outputs feed the
    classification flow's block as they are (C-EYE-09)."""
    point = {"object": {"type": "PointSource", "x": 0, "y": 0}, "name": "point"}
    traced = _call("trace_3d", "trace_3d", rays=40000,
                   scene_3d=_call("to_3d", "scene_3d", scene=_scene(point, SCREEN), solid="revolve", power="1 W"))
    out = call_block("eye_exposure", {"centre": [0, 0]}, {"trace_3d": traced})
    on_axis = next(a for a in out["exposure"]["angles"] if a["theta_deg"] == 0.0)
    expected = 1.0 / (4 * math.pi) / 0.2 ** 2
    assert on_axis["E"] == pytest.approx(expected, rel=5 * on_axis["E_rel_noise"] + 0.01)
    assert float(out["irradiance"]) >= on_axis["E"] and out["irradiance"].unit == "W/m^2"   # the worst angle
    assert float(out["alpha"]) < 0.011                          # a point: a small source
    na = "not applicable"
    c = call_block("classify_iec62471", {"actinic_uv": na, "near_uv": na, "retinal_thermal": na, "ir": na,
                                         "blue_light_viewing": "table_6_1"},
                   {"alpha": out["alpha"], "blue_light": out["irradiance"]})["classification"]
    assert c["group"] in ("Exempt", "RG1", "RG2", "RG3") and c["limits"][0]["unit"] == "W/m^2"


def test_an_eye_exposure_needs_an_axis():
    traced = _call("trace_3d", "trace_3d", rays=10, scene_3d=_call(
        "to_3d", "scene_3d", scene=_scene(BEAM, SCREEN, axis=False), solid="extrude", length="1 mm"))
    with pytest.raises(BlockTypeError, match="axis"):
        call_block("eye_exposure", {"centre": [0, 0]}, {"trace_3d": traced})


def test_a_light_pipe_guides_in_3d_where_a_lens_s_rim_absorbs():
    # A 70 mm rod lit from its input face: as a LightPipe every face is glass and the walls guide by total
    # internal reflection; as a SingletLens of the same size the rim absorbs, as a lens's edge does in 3D.
    lamp = call_block("FlatLamp", {"p1": [-0.01, -4.9], "p2": [-0.01, 4.9], "emisAngle": "178 deg", "power": "1 W",
                                   "name": "led"})["entry"]
    pipe = call_block("LightPipe", {"centre_line": [["line", 70.0]], "diameter": "10 mm", "name": "pipe"})["entry"]
    rod = call_block("SingletLens", {"radius_front": None, "radius_back": None, "thickness": "70 mm",
                                     "semi_diameter": "5 mm", "n": 1.41, "name": "pipe"})["entry"]
    ends = {}
    for name, part in (("pipe", pipe), ("lens", rod)):
        s3 = _call("to_3d", "scene_3d", scene=_scene(lamp, part), solid="revolve")
        records = _call("trace_3d", "trace_3d", scene_3d=s3, rays=600, max_bounces=200).trace.records
        ends[name] = sum(r.end.startswith("absorbed") for r in records) / len(records)
    assert ends["pipe"] == 0.0 and ends["lens"] > 0.5


@pytest.mark.parametrize("entry", ["convex", "concave"])
def test_a_light_pipe_with_a_shaped_entry_revolves_to_a_closed_solid(entry):
    # A 12 mm pipe whose input face is a dome or a dimple, lit from 2 mm in front of the face's plane: a closed
    # solid of exact faces, so every ray leaves (nothing absorbed, nothing stuck), and light goes in through the
    # shaped entry and out through the tip.
    lamp = call_block("FlatLamp", {"p1": [-2.0, -1.5], "p2": [-2.0, 1.5], "emisAngle": "178 deg", "power": "1 W",
                                   "name": "led"})["entry"]
    pipe = call_block("LightPipe", {"centre_line": [["line", 12.0]], "diameter": "4 mm", "entry": entry,
                                    "entry_params": {"sag": 1.3}, "tip": "concave", "tip_params": {"sag": 1.0},
                                    "name": "pipe"})["entry"]
    s3 = _call("to_3d", "scene_3d", scene=_scene(lamp, pipe), solid="revolve")
    records = _call("trace_3d", "trace_3d", scene_3d=s3, rays=600, max_bounces=200).trace.records
    assert all(r.end == "escaped" for r in records)
    through = [r for r in records if [f for f in r.faces if f][:1] == ["pipe.IN"]
               and [f for f in r.faces if f][-1:] == ["pipe.TIP"]]
    assert len(through) > 0.1 * len(records)        # most of the light misses a 4 mm pipe 2 mm away


# --- a light pipe's books, and the eye per watt out of its end -------------------------------------------------

def _lit_pipe(rays=3000, tip="flat", tip_params=None):
    """A 12 mm, 4 mm pipe with a dome entry, a 3 mm lamp 1.5 mm before its rim, traced in 3D."""
    lamp = call_block("FlatLamp", {"p1": [-1.5, -1.5], "p2": [-1.5, 1.5], "emisAngle": "180 deg", "power": "1 W",
                                   "name": "led"})["entry"]
    pipe = call_block("LightPipe", {"centre_line": [["line", 12.0]], "diameter": "4 mm", "entry": "convex",
                                    "entry_params": {"sag": 1.3}, "tip": tip, "tip_params": tip_params,
                                    "name": "pipe"})["entry"]
    s3 = _call("to_3d", "scene_3d", scene=_scene(lamp, pipe), solid="revolve")
    return _call("trace_3d", "trace_3d", scene_3d=s3, rays=rays, max_bounces=200)


def test_a_light_pipe_s_books_close_face_by_face():
    t3 = _lit_pipe(tip="notch", tip_params={"w": 1.5, "h": 2.0})
    out = call_block("light_by_face_3d", {"input_face": "pipe.IN", "end_faces": ["pipe.TIP", "pipe.TIP_RIM"]},
                     {"trace_3d": t3})
    b = out["books"]
    total = b["missed_w"] + b["reflected_w"] + b["back_w"] + sum(b["out_w"].values()) + b["lost_w"]
    assert total == pytest.approx(1.0, abs=1e-9) and b["lost_w"] < 1e-3 and b["detected_w"] == {}
    assert set(b["out_w"]) == {"pipe.TIP", "pipe.TIP_RIM", "pipe.W1"}
    assert float(out["end"]) == pytest.approx(b["out_w"]["pipe.TIP"] + b["out_w"]["pipe.TIP_RIM"])
    assert float(out["entered"]) == pytest.approx(1.0 - b["missed_w"] - b["reflected_w"])
    assert 0.2 < b["share"]["missed"] < 0.5 and b["share"]["end"] == pytest.approx(float(out["end"]))
    # Without an input face, the light the entry reflects or sends back is light out by that face.
    plain = call_block("light_by_face_3d", {}, {"trace_3d": t3})["books"]
    assert plain["out_w"]["pipe.IN"] == pytest.approx(b["reflected_w"] + b["back_w"]) and plain["end_w"] == 0.0
    with pytest.raises(BlockTypeError, match="no face 'pipe.TIP_RIM'.*pipe.IN"):
        call_block("light_by_face_3d", {"end_faces": ["pipe.TIP_RIM"]}, {"trace_3d": _lit_pipe(rays=10)})


def test_the_light_a_housing_would_stop_is_left_out_of_the_eye_and_the_eye_per_watt_out():
    t3 = _lit_pipe()
    kept = call_block("eye_exposure", {"centre": [12, 0]}, {"trace_3d": t3})
    housed = call_block("eye_exposure", {"centre": [12, 0], "missed": "absorbed"}, {"trace_3d": t3})
    by_angle = lambda out: {a["theta_deg"]: a["E"] for a in out["exposure"]["angles"]}       # noqa: E731
    k, h = by_angle(kept), by_angle(housed)
    assert h[0.0] == pytest.approx(k[0.0]) and h[90.0] < k[90.0]     # the lamp's own light, seen from the side
    assert housed["angle"].unit == "deg" and float(housed["irradiance"]) == pytest.approx(h[float(housed["angle"])])
    end = call_block("light_by_face_3d", {"end_faces": ["pipe.TIP"]}, {"trace_3d": t3})["end"]
    per = call_block("irradiance_per_watt", {}, {"irradiance": housed["irradiance"], "power": end})
    assert float(per["per_watt"]) == pytest.approx(0.1 * float(housed["irradiance"]) / float(end))
    assert float(per["lambertian"]) == pytest.approx(1e3 / (math.pi * 20.0 ** 2))       # mW/cm^2 per W at 20 cm
    assert float(per["hemisphere"]) == pytest.approx(0.5 * float(per["lambertian"]))
    with pytest.raises(BlockTypeError, match="power must be positive"):
        call_block("irradiance_per_watt", {"irradiance": "1 W/m^2", "power": "0 W"}, {})


def test_a_revolved_flat_lamp_is_a_disc_or_a_square_of_its_width():
    lamp = call_block("FlatLamp", {"p1": [0.0, -1.5], "p2": [0.0, 1.5], "emisAngle": "180 deg", "name": "led"})["entry"]
    for shape, corner in (("disc", False), ("square", True)):
        s3 = _call("to_3d", "scene_3d", scene=_scene(lamp, SCREEN), solid="revolve", flat_lights=shape)
        assert SCENE_3D.parse(SCENE_3D.format(s3)).flat_lights == shape
        starts = _call("trace_3d", "trace_3d", scene_3d=s3, rays=4000).trace.rays.positions
        assert abs(starts[:, 1]).max() <= 1.5 and abs(starts[:, 2]).max() <= 1.5          # the world's y, z
        assert (np.hypot(starts[:, 1], starts[:, 2]) > 1.5 + 1e-9).any() == corner        # a square's corners
    with pytest.raises(BlockTypeError, match="flat_lights is for revolve"):
        _call("to_3d", "scene_3d", scene=_scene(lamp, SCREEN), solid="extrude", length="3 mm", flat_lights="square")


def test_a_beam_with_a_depth_is_an_ellipse_in_3d():
    import numpy as np
    from ray_tracing_shapely_optiland import blocks as b3
    s3 = _call("to_3d", "scene_3d", scene=_scene({**BEAM, "depth_3d": 6.0}, SCREEN), solid="revolve")
    starts, dirs, watts = b3._rays_of(s3.lights[0], 4000, 1.0, s3, np.random.default_rng(1))
    across, out = starts[:, 1], starts[:, 2]                 # the scene's frame: b in the plane, c out of it
    assert np.abs(across).max() <= 1.0 and 0.98 < np.abs(across).max()
    assert np.abs(out).max() <= 3.0 and 2.9 < np.abs(out).max()
    assert ((across / 1.0) ** 2 + (out / 3.0) ** 2).max() <= 1.0 + 1e-12   # inside the ellipse
    assert np.std(out) / np.std(across) == pytest.approx(3.0, rel=0.05)
    square = _call("to_3d", "scene_3d", scene=_scene({**BEAM, "depth_3d": 6.0}, SCREEN), solid="revolve",
                   flat_lights="square")
    starts, _, _ = b3._rays_of(square.lights[0], 4000, 1.0, square, np.random.default_rng(1))
    assert 2.95 < np.abs(starts[:, 2]).max() <= 3.0 and np.abs(starts[:, 1]).max() <= 1.0
