"""
Python-specific module: test one 3D path -- a scene made solid and an LED's light are one trace, read either way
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
One 3D path
===============================================================================
- `trace_on_light` is `to_3d` then `trace_3d` lit by the same LED: the same
  records, ray for ray, and so the same readings.
- One trace is read by both families of readings: a detector's (`reading_3d`)
  and the light readings (`light_reading`, `light_by_face`).
- A scene's own 1 mm square Lambertian lamp, made solid, is the bare 1 mm chip
  of `led_package`: the same light in the spot within the noise.
===============================================================================
"""
import math

import numpy as np
import pytest

from ray_tracing_shapely.blocks import BlockTypeError, call_block

import ray_tracing_shapely_optiland.blocks  # noqa: F401  (the bridge's blocks, the light blocks with them)

TASK = {"spot_radius": "33.5 mm", "distances": ["500 mm"]}


def _cup():
    cup = call_block("tir_cup_free", {"name": "cup"})["entry"]
    axis = call_block("axis_at", {"place": "focus"}, {"entry": cup})["axis"]
    return cup, axis


def _scene(axis, *entries):
    return call_block("assemble", {}, {"entries": list(entries), "axes": [axis]})["scene"]


def _book(light):
    return call_block("light_by_face", {}, {"light": light})["books"]


def test_trace_on_light_is_the_scene_made_solid_and_lit_by_the_led():
    cup, axis = _cup()
    led = call_block("led_package", {})["led"]
    task = call_block("light_task", TASK)["task"]
    scene = _scene(axis, cup)
    light = call_block("trace_on_light", {"rays": 1500}, {"axis": axis, "led": led, "scene": scene})["light"]
    s3 = call_block("to_3d", {"solid": "revolve"}, {"scene": scene})["scene_3d"]
    t3 = call_block("trace_3d", {"rays": 1500}, {"scene_3d": s3, "led": led, "axis": axis})["trace_3d"]
    assert len(t3.trace.records) == len(light.trace.records)
    for a, b in zip(light.trace.records, t3.trace.records):
        assert np.array_equal(a.points, b.points) and a.end == b.end and a.faces == b.faces
    read = [call_block("light_reading", {}, {"light": x, "task": task}) for x in (light, t3)]
    assert read[0]["delivered"] == read[1]["delivered"]
    assert _book(light) == _book(t3)
    # without its axis, the scene's one axis is the LED's
    again = call_block("trace_3d", {"rays": 1500}, {"scene_3d": s3, "led": led})["trace_3d"]
    assert call_block("light_reading", {}, {"light": again, "task": task})["delivered"] == read[0]["delivered"]


def test_one_trace_is_read_by_a_detector_and_by_the_light_readings():
    cup, axis = _cup()
    screen = {"object": {"type": "Detector", "p1": {"x": 500.0, "y": -33.5}, "p2": {"x": 500.0, "y": 33.5}},
              "name": "screen"}
    led = call_block("led_package", {"bare": True})["led"]
    s3 = call_block("to_3d", {"solid": "revolve"}, {"scene": _scene(axis, cup, screen)})["scene_3d"]
    t3 = call_block("trace_3d", {"rays": 3000}, {"scene_3d": s3, "led": led, "axis": axis})["trace_3d"]
    detector = call_block("reading_3d", {"detector": "screen"}, {"trace_3d": t3})["reading"]
    spot = call_block("light_reading", {}, {"light": t3, "task": call_block("light_task", TASK)["task"]})
    assert detector["power_w"] == pytest.approx(spot["delivered"][0]["power_w"], abs=1e-12)
    assert detector["power_w"] > 0.5


def test_a_square_lamp_made_solid_is_the_bare_chip():
    cup, axis = _cup()
    lamp = call_block("FlatLamp", {"p1": [0.0, -0.5], "p2": [0.0, 0.5], "power": "1 W", "name": "chip"})["entry"]
    task = call_block("light_task", TASK)["task"]
    s3 = call_block("to_3d", {"solid": "revolve", "flat_lights": "square"}, {"scene": _scene(axis, cup, lamp)})
    lit = call_block("trace_3d", {"rays": 20000}, {"scene_3d": s3["scene_3d"]})["trace_3d"]
    led = call_block("led_package", {"bare": True})["led"]
    chip = call_block("trace_on_light", {"rays": 20000}, {"axis": axis, "led": led, "scene": _scene(axis, cup)})["light"]
    a, b = (call_block("light_reading", {}, {"light": x, "task": task})["delivered"][0] for x in (lit, chip))
    assert abs(a["fraction"] - b["fraction"]) <= 3.0 * math.hypot(a["sigma_w"], b["sigma_w"])


def test_what_one_path_cannot_do_is_refused_with_the_reason():
    cup, axis = _cup()
    s3 = call_block("to_3d", {"solid": "revolve"}, {"scene": _scene(axis, cup)})["scene_3d"]
    with pytest.raises(BlockTypeError, match="the scene has no light: put one in it, or give trace_3d an LED"):
        call_block("trace_3d", {"rays": 10}, {"scene_3d": s3})
    lamp = call_block("FlatLamp", {"p1": [0.0, -0.5], "p2": [0.0, 0.5], "name": "chip"})["entry"]
    lit = call_block("trace_3d", {"rays": 200}, {"scene_3d": call_block("to_3d", {"solid": "revolve"}, {
        "scene": _scene(axis, cup, lamp)})["scene_3d"]})["trace_3d"]
    with pytest.raises(BlockTypeError, match="field_on_light: the field is measured by tracing the LED's light again"):
        call_block("field_on_light", {}, {"light": lit, "grids": [{"radius": 10.0, "from": 0.0, "to": 10.0,
                                                                   "cells": [2, 2]}]})
    with pytest.raises(BlockTypeError, match="an axis places an LED"):
        call_block("trace_3d", {"rays": 10}, {"scene_3d": s3, "axis": axis})
