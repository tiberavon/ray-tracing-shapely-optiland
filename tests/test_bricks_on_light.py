"""
Python-specific module: test bricks on light -- a cup joined from its bricks, read on the LED's light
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
A cup joined from its bricks, on the LED's light
===============================================================================
The TIR cup's faces made by their bricks and joined (`tir_cup_faces`,
`join_faces`) are `tir_cup_free`'s cup: the same outline, and on the same
rays the same light in the spot and the same books face by face.
===============================================================================
"""
from ray_tracing_shapely.analysis import scene_file as sf
from ray_tracing_shapely.blocks import call_block

import ray_tracing_shapely_optiland.light_blocks  # noqa: F401

PROPORTIONS = dict(lens_distance=19.6413, cavity_radius=14.3321, cavity_depth=2.562, center_thickness=15.4978,
                   exit_tilt=0.0219, cavity_draft=5.8039)


def test_a_cup_joined_from_its_bricks_reads_tir_cup_free_s_light():
    cup = call_block("tir_cup_free", {}, PROPORTIONS)["entry"]
    faces = call_block("tir_cup_faces", {}, PROPORTIONS)
    joined = call_block("join_faces", {}, {"faces": faces["faces"], "paths": faces["paths"]})["entry"]
    assert sf.assemble([joined]).objs[0].path == sf.assemble([cup]).objs[0].path
    led = call_block("led_package", {})["led"]
    task = call_block("light_task", {"spot_radius": "33.5 mm", "distances": ["500 mm"]})["task"]
    read = []
    for entry in (cup, joined):
        axis = call_block("axis_at", {"place": "focus"}, {"entry": entry})["axis"]
        scene = call_block("assemble", {}, {"entries": [entry], "axes": [axis]})["scene"]
        light = call_block("trace_on_light", {"rays": 1000}, {"axis": axis, "led": led, "scene": scene})["light"]
        books = call_block("light_by_face", {}, {"light": light})["books"]
        read.append((call_block("light_reading", {}, {"light": light, "task": task})["share"],
                     {k.split(".", 1)[1]: v for k, v in books["out_w"].items() if "." in k}))
    assert read[0] == read[1]
