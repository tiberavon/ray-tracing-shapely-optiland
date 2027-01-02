"""
Python-specific module: test the blocks of designing on the light (C-LIGHT-11)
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
led_package, light_task, trace_on_light, light_reading and the blocks beside them
===============================================================================
- A TIR cup from its block, its axis at its focus, read by the blocks, is the
  library's own call (`trace_design`, `delivered_3d`) on the same rays, to
  round-off; turned to another axis, the same light within its noise.
- The chip alone, bare, puts a Lambertian share in a spot and in a beam.
- What cannot be read is refused by name: a spot and a beam together, a dome
  that does not cover its chip, no rays, a trace written as JSON.
- A spot read net, in the open, is the open-air reading; against the axis,
  its opposite. A common setup's source carries its watts (sin² of a beam).
- The route takes the LED's étendue as the library does; the light at a
  plane is all of a bare chip's. A cup by its free proportions is an entry,
  scaled to a width as the library scales a design; what it cannot meet, and a
  face no part has, are refused.
- The field measured by workers: a group is the kernel's own trace of the same
  seed, summed on the grid to the last bit; on a turned axis the same field;
  stored, and read back the next time without a ray traced.
- A design searched by a worker, which runs the blocks: the design found reads
  on the canvas what the search read, to the last bit; stored and read back;
  an input it does not have, or bounds not round its value, are refused.
- Lenses shaped on the light at a plane by a worker are the library's own
  (`light_zoom_layout`, `lenses_on_light`) on the same rays, to the last bit;
  placed on the axis past the plane; read back; a position the task does not
  have is refused. A design searched through them reads each trial's light
  through each position's lenses as `LensesAfter` does, on the same rays.
"""

import math

import pytest

from ray_tracing_shapely.blocks import BlockTypeError, call_block, get_block

from ray_tracing_shapely_optiland.light_blocks import SETUP_TRACE

RAYS = 3000


def _cup_light(rotation, bare, rays=RAYS):
    entry = call_block("TIRCollimator", {"name": "tir", "rotation": f"{rotation} deg"})["entry"]
    axis = call_block("axis_at", {"place": "focus"}, {"entry": entry})["axis"]
    scene = call_block("assemble", {}, {"entries": [entry], "axes": [axis]})["scene"]
    led = call_block("led_package", {"bare": bare})["led"]
    return call_block("trace_on_light", {"rays": rays}, {"axis": axis, "led": led, "scene": scene})["light"]


def _spot(radius, *distances):
    return call_block("light_task", {"spot_radius": f"{radius} mm", "distances": [f"{d} mm" for d in distances]})["task"]


def test_c_light_11_the_blocks_give_the_library_s_light_on_the_same_rays():
    from ray_tracing_shapely.core.scene import Scene
    from ray_tracing_shapely.optical_elements.lenses.tir_collimator import TIRCollimator

    from ray_tracing_shapely_optiland.nonimaging_on_light import DomedChip, trace_design
    from ray_tracing_shapely_optiland.setup_trace import delivered_3d, spot_profile_3d

    task = _spot(33.5, 300.0, 500.0)
    light = _cup_light(90.0, bare=False)
    read = call_block("light_reading", {}, {"light": light, "task": task})
    direct = trace_design(TIRCollimator(Scene(), rotation=90.0), 1.49, DomedChip(), RAYS, seed=1)
    for d, got, prof in zip((300.0, 500.0), read["delivered"], read["profile"]["spots"]):
        want = delivered_3d(direct, (0.0, d), 90.0, 67.0)
        assert got["power_w"] == pytest.approx(want.power_w, abs=1e-12)
        assert got["sigma_w"] == pytest.approx(want.sigma_w, abs=1e-12)
        assert prof["share"] == pytest.approx(spot_profile_3d(direct, (0.0, d), 90.0, 33.5).share, abs=1e-12)
    assert read["share"] == pytest.approx(sum(g["fraction"] for g in read["delivered"]) / 2, abs=1e-12)
    assert light.parts == ["dome", "tir"]

    turned = call_block("light_reading", {}, {"light": _cup_light(0.0, bare=False), "task": task})
    for a, b in zip(turned["delivered"], read["delivered"]):
        assert abs(a["power_w"] - b["power_w"]) < 3.0 * math.hypot(a["sigma_w"], b["sigma_w"]) + 1e-9


def test_c_light_11_the_chip_alone_puts_a_lambertian_share_in_a_spot_and_a_beam():
    axis = call_block("axis", {"point": [5, -3], "direction": [0.6, 0.8]})["axis"]
    led = call_block("led_package", {"bare": True})["led"]
    light = call_block("trace_on_light", {"rays": 20000}, {"axis": axis, "led": led})["light"]
    spot = call_block("light_reading", {}, {"light": light, "task": _spot(100.0, 100.0)})["delivered"][0]
    assert abs(spot["fraction"] - 0.5) < 3.0 * spot["sigma_w"] + 0.005          # sin² 45°, the chip 1 mm of 100
    beam = call_block("light_task", {"half_angle": "30 deg"})["task"]
    got = call_block("light_reading", {}, {"light": light, "task": beam})
    assert abs(got["share"] - 0.25) < 3.0 * got["delivered"][0]["sigma_w"]       # sin² 30°
    assert light.parts == []


def test_c_light_11_what_cannot_be_read_is_refused():
    with pytest.raises(BlockTypeError, match="not both"):
        call_block("light_task", {"spot_radius": "10 mm", "distances": ["100 mm"], "half_angle": "10 deg"})
    assert get_block("light_task").needed({}) == ["spot_radius", "distances"]
    with pytest.raises(BlockTypeError, match="does not cover a chip of 3 mm"):
        call_block("led_package", {"side": "3 mm", "dome_radius": "2 mm"})
    axis = call_block("axis", {"point": [0, 0], "direction": [1, 0]})["axis"]
    led = call_block("led_package", {})["led"]
    with pytest.raises(BlockTypeError, match="rays is from 1"):
        call_block("trace_on_light", {"rays": 0}, {"axis": axis, "led": led})
    light = call_block("trace_on_light", {"rays": 50}, {"axis": axis, "led": led})["light"]
    with pytest.raises(BlockTypeError, match="stays in the kernel"):
        SETUP_TRACE.format(light)
    with pytest.warns(UserWarning, match="rough"):
        call_block("light_reading", {}, {"light": light, "task": _spot(5.0, 100.0)})


def _bare_light(rays=4000, side=1.0):
    axis = call_block("axis", {"point": [0, 0], "direction": [0, 1]})["axis"]
    led = call_block("led_package", {"bare": True, "side": f"{side} mm"})["led"]
    return led, call_block("trace_on_light", {"rays": rays}, {"axis": axis, "led": led})["light"]


def test_c_light_11_a_spot_read_net_is_the_open_air_reading_and_against_it_the_opposite():
    _, light = _bare_light()
    task = _spot(20.0, 50.0)
    air = call_block("light_reading", {}, {"light": light, "task": task})["delivered"][0]
    net = call_block("light_reading", {"receiver": "net"}, {"light": light, "task": task})["delivered"][0]
    back = call_block("light_reading", {"receiver": "net", "against": True}, {"light": light, "task": task})
    assert net["power_w"] == pytest.approx(air["power_w"], abs=1e-12)
    assert back["delivered"][0]["power_w"] == pytest.approx(-air["power_w"], abs=1e-12)
    with pytest.raises(BlockTypeError, match="a beam is the light that left"):
        call_block("light_reading", {"receiver": "net"}, {"light": light, "task": call_block(
            "light_task", {"half_angle": "10 deg"})["task"]})


def test_c_light_11_a_common_setup_s_source_carries_its_watts_and_says_what_it_needs():
    axis = call_block("axis", {"point": [0, 0], "direction": [0, 1]})["axis"]
    src = call_block("setup_source", {"setup": "illuminator"})["led"]
    light = call_block("trace_on_light", {"rays": 20000}, {"axis": axis, "led": src})["light"]
    got = call_block("light_reading", {}, {"light": light, "task": call_block(
        "light_task", {"half_angle": "30 deg"})["task"]})
    assert abs(got["share"] - 0.25) < 3.0 * got["delivered"][0]["sigma_w"] / got["delivered"][0]["of_w"]
    with pytest.raises(BlockTypeError, match="needs its aperture"):
        call_block("setup_source", {"setup": "finite source", "aperture": "0 mm"})
    with pytest.raises(BlockTypeError, match="has none"):
        call_block("setup_source", {"setup": "illuminator", "tilt": "3 deg"})


def test_c_light_11_the_route_takes_the_led_s_etendue_and_the_plane_its_light():
    from ray_tracing_shapely.analysis.route import RouteTarget, suggest_route

    led, light = _bare_light(side=1.4)
    task = call_block("light_task", {"half_angle": "7.8 deg"})["task"]
    got = call_block("route", {"last_optic": "15.2 mm"}, {"task": task, "led": led})
    want = suggest_route(math.pi * 1.4 ** 2, RouteTarget(beams_deg=(7.8,)), last_optic_mm=15.2)
    assert got["route"]["smallest_last_optic_mm"] == pytest.approx(want.smallest_last_optic_mm, abs=1e-12)
    assert got["route"]["names"] == list(want.names)
    assert f"{want.smallest_last_optic_mm:.1f} mm" in got["limit"]
    with pytest.raises(BlockTypeError, match="one of the light"):
        call_block("route", {"etendue": 3.0}, {"task": task, "led": led})
    plane = call_block("plane_light", {"at": "5 mm"}, {"light": light})
    assert plane["description"]["power"] == pytest.approx(1.0, abs=1e-9)          # a bare chip: all forwards


def test_c_light_11_a_cup_by_its_free_proportions_and_its_light_by_face():
    entry = call_block("tir_cup_free", {"name": "cup"})["entry"]
    assert entry["recipe"] == "TIRCollimator" and entry["args"]["mount_radius"] > 0.0
    with pytest.raises(BlockTypeError, match="cavity_depth must lie in"):
        call_block("tir_cup_free", {"cavity_depth": "40 mm"})
    with pytest.raises(BlockTypeError, match="must be over 1"):
        call_block("tir_cup_free", {"n": 0.5})
    from shapely import affinity

    from ray_tracing_shapely.analysis import scene_file as sf
    from ray_tracing_shapely.analysis.glass_overlap import glass_outline
    from ray_tracing_shapely.core.scene import Scene
    from ray_tracing_shapely.optical_elements.lenses.tir_collimator import TIRCollimator

    from ray_tracing_shapely_optiland.nonimaging_on_light import _scaled
    small = sf.assemble([call_block("tir_cup_free", {"width": "20 mm"})["entry"]]).objs[0]
    library = _scaled(TIRCollimator.free_proportions(Scene(), lens_distance=25.9, cavity_radius=18.2, cavity_depth=4.0,
                                                     center_thickness=15.8, exit_tilt_deg=0.0,
                                                     cavity_draft_deg=4.2), 20.0)
    turned = affinity.rotate(glass_outline(small), 90.0, origin=(0.0, 0.0))
    assert turned.symmetric_difference(glass_outline(library)).area < 1e-9
    _, light = _bare_light(rays=200)
    with pytest.raises(BlockTypeError, match="light_by_face"):
        call_block("light_by_face", {"input_face": "pipe.IN"}, {"light": light})


def test_c_light_11_the_field_by_workers_is_the_kernel_s_trace_stored_and_read_back(tmp_path):
    import numpy as np

    from ray_tracing_shapely.analysis.measured_field_3d import RZGrid, track_sums_rz
    from ray_tracing_shapely.flows.sweep import SweepStore

    from ray_tracing_shapely_optiland.setup_trace import segments_3d

    grid = {"radius": 10, "from": 0, "to": 10, "cells": [10, 10]}
    task = _spot(5.0, 10.0)
    got = {}
    for name, point, direction in (("up", [0, 0], [0, 1]), ("turned", [5, -3], [0.6, 0.8])):
        axis = call_block("axis", {"point": point, "direction": direction})["axis"]
        led = call_block("led_package", {"bare": True})["led"]
        light = call_block("trace_on_light", {"rays": 2000, "seed": 1}, {"axis": axis, "led": led})["light"]
        inputs = {"grids": [grid], "rays": 2000, "groups": 2, "most_groups": 2, "runs": str(tmp_path / name),
                  "workers": 2}
        got[name] = (call_block("field_on_light", inputs, {"light": light, "task": task}), light, inputs)
    up, light, inputs = got["up"]
    assert up["report"]["traced"] == 2 and up["report"]["read_back"] == 0
    assert np.abs(got["turned"][0]["field"].fields[0].u - up["field"].fields[0].u).max() < 1e-12
    p0, p1, w = segments_3d(light.trace, 10.0)
    kernel = track_sums_rz(p0, p1, w, RZGrid.uniform(10, 0, 10, 10, 10))
    with SweepStore(tmp_path / "up" / "light_field.sqlite") as store:
        groups = [store.data(cid) for (cid,) in store.conn.execute("SELECT config_id FROM configs")]
    first = next(g for g in groups if g["rays"] == 2000 and np.allclose(np.array(g["sums"][0]), kernel, atol=0.0))
    reading = call_block("light_reading", {}, {"light": light, "task": task})["delivered"][0]
    assert first["spots"][0] == pytest.approx(reading["power_w"], abs=1e-12)
    again = call_block("field_on_light", inputs, {"light": light, "task": task})
    assert again["report"]["traced"] == 0 and again["report"]["read_back"] == 2
    assert call_block("field_view", {"show": "cone"}, {"field": again["field"]})["picture"]
    with pytest.raises(BlockTypeError, match="no grid 2"):
        call_block("field_view", {"which": 2}, {"field": again["field"]})
    with pytest.raises(BlockTypeError, match="past most_minutes"):
        call_block("field_on_light", {**inputs, "runs": str(tmp_path / "new"), "most_minutes": 1e-6},
                   {"light": light})
    with pytest.raises(BlockTypeError, match="a grid is"):
        call_block("field_on_light", {**inputs, "grids": [[1, 2]]}, {"light": light})


def test_c_light_11_a_design_searched_by_a_worker_reads_the_same_on_the_canvas(tmp_path):
    cup = call_block("tir_cup_free", {"name": "cup"})["entry"]
    axis = call_block("axis_at", {"place": "focus"}, {"entry": cup})["axis"]
    led = call_block("led_package", {})["led"]
    task = _spot(33.5, 500.0)
    inputs = {"vary": {"cavity_depth": [2.0, 6.0]}, "trials": 2, "rays": 200, "report_rays": 400,
              "runs": str(tmp_path)}
    got = call_block("design_on_light", inputs, {"design": cup, "axis": axis, "led": led, "task": task})
    assert got["report"]["searched"] and got["report"]["share"] >= got["report"]["start_share"]
    assert got["entry"]["free_proportions"]["cavity_depth"] == pytest.approx(got["values"]["cavity_depth"], abs=0.0)
    scene = call_block("assemble", {}, {"entries": [got["entry"]], "axes": [axis]})["scene"]
    light = call_block("trace_on_light", {"rays": 400}, {"axis": axis, "led": led, "scene": scene})["light"]
    assert call_block("light_reading", {}, {"light": light, "task": task})["share"] == got["report"]["share"]
    again = call_block("design_on_light", inputs, {"design": cup, "axis": axis, "led": led, "task": task})
    assert again["report"]["read_back"] and again["values"] == got["values"]
    with pytest.raises(BlockTypeError, match="has no number 'cut'"):
        call_block("design_on_light", {**inputs, "vary": {"cut": [1, 2]}},
                   {"design": cup, "axis": axis, "led": led, "task": task})
    with pytest.raises(BlockTypeError, match="around the design's own value"):
        call_block("design_on_light", {**inputs, "vary": {"cavity_depth": [5.0, 6.0]}},
                   {"design": cup, "axis": axis, "led": led, "task": task})
    with pytest.raises(BlockTypeError, match="past most_minutes"):
        call_block("design_on_light", {**inputs, "runs": str(tmp_path / "new"), "most_minutes": 1e-6},
                   {"design": cup, "axis": axis, "led": led, "task": task})


def test_c_light_11_lenses_shaped_by_a_worker_are_the_library_s_and_stand_on_the_axis(tmp_path):
    from ray_tracing_shapely.analysis.light_merit import LightMerit, light_zoom_layout
    from ray_tracing_shapely_optiland.light_lenses import lenses_on_light

    axis = call_block("axis", {"point": [0, 0], "direction": [0, 1]})["axis"]
    _, light = _bare_light(rays=600)
    plane = call_block("plane_light", {"at": "5 mm"}, {"light": light})["plane_light"]
    task = _spot(20.0, 200.0)
    inputs = {"at": "5 mm", "signs": [1], "radii": ["12 mm"], "max_length": "60 mm", "gaps": [2, 40],
              "generations": 3, "layout_rays": 600, "rays": 600, "trials": 40, "runs": str(tmp_path)}
    got = call_block("lenses_on_light", inputs, {"light": plane, "task": task, "axis": axis})
    z = light_zoom_layout(plane, (), [1], lens_radius=[12.0], max_length=60.0, gap_range=(2.0, 40.0), rays=600,
                          targets=[LightMerit(spot_radius_mm=20.0, distances_mm=(195.0,), evenness_weight=0.0)],
                          maxiter=3)
    want = lenses_on_light(plane, z, radii=[12.0], max_length=60.0, rays=600, maxfev=40)
    assert got["report"]["value"] == want.value and got["chain"]["gaps"] == [list(g) for g in want.gaps]
    assert got["entries"][0]["placement"]["dy"] == pytest.approx(5.0 + want.gaps[0][0], abs=1e-12)
    assert got["entries"][0]["args"]["thickness"] == pytest.approx(want.singlets[0].thickness, abs=1e-12)
    again = call_block("lenses_on_light", inputs, {"light": plane, "task": task, "axis": axis})
    assert again["report"]["read_back"] and again["chain"] == got["chain"]
    with pytest.raises(BlockTypeError, match="no position 2; the task has 1"):
        call_block("lenses_on_light", {**inputs, "position": 2}, {"light": plane, "task": task})


def test_c_light_11_a_design_searched_through_lenses_reads_them_as_lenses_after_does(tmp_path):
    from ray_tracing_shapely_optiland.light_jobs import lenses_after, top_along

    cup = call_block("tir_cup_free", {"name": "cup"})["entry"]
    axis = call_block("axis_at", {"place": "focus"}, {"entry": cup})["axis"]
    led = call_block("led_package", {})["led"]
    task = _spot(33.5, 500.0)
    top = top_along(cup, axis)
    scene = call_block("assemble", {}, {"entries": [cup], "axes": [axis]})["scene"]
    light = call_block("trace_on_light", {"rays": 400}, {"axis": axis, "led": led, "scene": scene})["light"]
    plane = call_block("plane_light", {}, {"light": light, "at": top})["plane_light"]
    chain = call_block("lenses_on_light", {"signs": [1], "radii": ["20 mm"], "max_length": "60 mm", "gaps": [2, 40],
                                           "generations": 2, "layout_rays": 300, "rays": 300, "trials": 20,
                                           "runs": str(tmp_path)}, {"light": plane, "task": task, "at": top})["chain"]
    inputs = {"vary": {"cavity_depth": [2.0, 6.0]}, "trials": 2, "rays": 200, "report_rays": 400,
              "runs": str(tmp_path)}
    got = call_block("design_on_light", inputs, {"design": cup, "axis": axis, "led": led, "task": task,
                                                 "lenses": chain})
    scene = call_block("assemble", {}, {"entries": [got["entry"]], "axes": [axis]})["scene"]
    light = call_block("trace_on_light", {"rays": 400}, {"axis": axis, "led": led, "scene": scene})["light"]
    at_chip = call_block("plane_light", {}, {"light": light, "at": 0.0})["plane_light"]
    want = lenses_after(chain).inside(at_chip.points, at_chip.directions) @ at_chip.power
    assert got["report"]["share"] == pytest.approx(float(want[0]), abs=1e-12)
    assert got["report"]["share"] >= got["report"]["start_share"]
    with pytest.raises(BlockTypeError, match="one position per distance of the task"):
        call_block("design_on_light", inputs, {"design": cup, "axis": axis, "led": led, "task": _spot(33.5, 500.0, 900.0),
                                               "lenses": chain})
