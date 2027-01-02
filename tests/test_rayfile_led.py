"""
Python-specific module: test rayfile LED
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
A maker's rayfile as the LED a design on the light is traced with
===============================================================================
Synthetic files only (C-SOURCE-08). A chip 0.8 mm above its file's origin,
placed by its apparent height, gives the rays of the same chip at the origin
placed by its origin; placed by its apparent source, a chip off the axis is
moved onto it. The spec placed the same way (the 3D source) puts the file's
records where the LED puts them. Through the blocks, a bare chip's file
traces the Lambertian shares the chip block does, and the route takes the
file's étendue.
===============================================================================
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from optiland.nonsequential.components.base import _get_transform

from ray_tracing_shapely.blocks import BlockTypeError, call_block
from ray_tracing_shapely.optical_elements.sources.led_package import LedPackage
from ray_tracing_shapely.optical_elements.sources.rayfile import read_rayfile, write_tm25
from ray_tracing_shapely.optical_elements.sources.source_spec import rayfile_source_spec
from ray_tracing_shapely_optiland.light_blocks import LED_SOURCE, source_etendue
from ray_tracing_shapely_optiland.rayfile_led import RayfileLed, RayfileLedError
from ray_tracing_shapely_optiland.sources import rayfile_frame, scene_to_world

N = 100_000
SPECTRUM = np.array([[650.0, 1.0], [660.0, 2.0], [670.0, 1.0]])


def _write(path, shift=(0.0, 0.0, 0.0), **package):
    rf = LedPackage(**package).to_rayfile(N, seed=2)
    write_tm25(path, rf.positions + np.asarray(shift), rf.directions, rf.flux, spectrum_nm=SPECTRUM)
    return str(path)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    top = tmp_path_factory.mktemp("rayfile_led")
    return {"chip": _write(top / "chip.TM25RAY"), "lifted": _write(top / "lifted.TM25RAY", (0.0, 0.0, 0.8)),
            "off": _write(top / "off.TM25RAY", chip_offset_mm=(0.6, 0.0))}


def test_a_lifted_chip_placed_by_its_apparent_height_is_the_chip_at_the_origin(files):
    at_origin = RayfileLed(files["chip"], place="origin")
    lifted = RayfileLed(files["lifted"], place="apparent_height")
    assert lifted.shift[2] == pytest.approx(0.8, abs=0.01) and lifted.shift[:2] == (0.0, 0.0)
    a, b = at_origin.rays(2000, seed=5), lifted.rays(2000, seed=5)
    assert np.allclose(b.directions, a.directions)
    assert np.abs(b.positions - a.positions).max() < 0.01                   # the apparent height found to 0.01 mm
    assert a.flux.sum() == pytest.approx(1.0) and a.dim == 3 and a.power_w == 1.0
    assert RayfileLed(files["lifted"], place="origin").rays(10, seed=5).positions[:, 1].min() > 0.79


def test_placed_by_its_apparent_source_a_chip_off_the_axis_is_moved_onto_it(files):
    kept = RayfileLed(files["off"], place="apparent_height")
    moved = RayfileLed(files["off"], place="apparent_source")
    assert kept.description.offset_mm[0] == pytest.approx(0.6, abs=0.01)
    p, d, w = moved._placed()
    back = p - (p[:, 1] / d[:, 1])[:, None] * d                             # each line where it crosses b = 0
    up = d[:, 1] > 0.0
    assert np.median(back[up, 2]) == pytest.approx(0.0, abs=0.01)           # the file's x is +c: now on the axis
    assert np.median(kept._placed()[0][:, 2]) == pytest.approx(0.6, abs=0.05)


def test_the_spec_placed_alike_puts_the_records_where_the_led_does(files):
    for place in ("apparent_height", "apparent_source"):
        led = RayfileLed(files["off"], place=place)
        spec = rayfile_source_spec("s", files["off"], (3.0, 10.0), 90.0, place=place)
        t, rot = _get_transform(rayfile_frame(spec["position"], 90.0))
        world = read_rayfile(files["off"]).positions @ np.asarray(rot).T + np.asarray(t).ravel()
        from_led = np.array([scene_to_world(q) for q in led._placed()[0][:50] + np.array([3.0, 10.0, 0.0])])
        assert np.abs(world[:50] - from_led).max() < 1e-9


def test_through_the_blocks_a_chip_s_file_traces_the_lambertian_shares(files):
    opened = call_block("rayfile_led", {"place": "apparent_height", "rayfile": files["chip"]})
    led, description = opened["led"], opened["description"]
    assert description["placed_by"] == "apparent_height" and len(description["shift_mm"]) == 3
    assert LED_SOURCE.parse(LED_SOURCE.format(led)) == led
    axis = call_block("axis", {"point": [5, -3], "direction": [0.6, 0.8]})["axis"]
    light = call_block("trace_on_light", {"rays": 20000}, {"axis": axis, "led": led})["light"]
    task = call_block("light_task", {"spot_radius": "100 mm", "distances": ["100 mm"]})["task"]
    spot = call_block("light_reading", {}, {"light": light, "task": task})["delivered"][0]
    assert abs(spot["fraction"] - 0.5) < 3.0 * spot["sigma_w"] + 0.005          # sin² 45°
    d = description["apparent_diameter_mm"]
    assert source_etendue(led) == pytest.approx(math.pi ** 2 * d * d / 4.0)


def test_what_cannot_be_an_led_is_refused(files, tmp_path):
    with pytest.raises(RayfileLedError, match="place is one of"):
        RayfileLed(files["chip"], place="chip")
    with pytest.raises(RayfileLedError, match="nowhere"):
        RayfileLed(str(tmp_path / "nowhere.TM25RAY")).rays(10)
    with pytest.raises(RayfileLedError, match="count is at least 1"):
        RayfileLed(files["chip"]).rays(0)
    with pytest.raises(BlockTypeError, match="place"):
        call_block("rayfile_led", {"place": "chip", "rayfile": files["chip"]})


def test_a_search_s_json_names_a_rayfile_as_its_led(files, tmp_path):
    from ray_tracing_shapely.optical_elements.sources.source_spec import file_sha256
    from ray_tracing_shapely_optiland.nonimaging_on_light import NonimagingDesignError, problem_from, source_from

    path = files["lifted"]
    led = source_from({"rayfile": str(path), "place": "apparent_source", "sha256": file_sha256(path)})
    assert isinstance(led, RayfileLed) and led.place == "apparent_source"
    with pytest.raises(NonimagingDesignError, match="SHA-256"):
        source_from({"rayfile": str(path), "sha256": "0" * 64})
    with pytest.raises(NonimagingDesignError, match="not \\['side_mm'\\]"):
        source_from({"rayfile": str(path), "side_mm": 1.0})
    names = ("lens_distance", "cavity_radius", "cavity_depth", "center_thickness", "exit_tilt_deg", "cavity_draft_deg")
    start = dict(zip(names, (17.28, 11.11, 0.78, 12.42, 0.0, 5.48)))
    p = problem_from({"factory": "ray_tracing_shapely.optical_elements.lenses.tir_collimator:"
                                 "TIRCollimator.free_proportions", "fixed": {"n": 1.49},
                      "variables": {k: [0.5 * v, 1.5 * v + 1.0] for k, v in start.items()}, "start": start,
                      "merit": {"spot_radius_mm": 87.5, "distances_mm": [4000.0]},
                      "source": {"rayfile": str(path)}, "diameter_mm": 80.0, "rays": 200, "report_rays": 200})
    assert isinstance(p.source, RayfileLed) and p.reference_light(200) == 1.0
    assert p.check(start) is None
