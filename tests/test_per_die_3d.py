"""
Python-specific module: test the per-die maps traced in 3D (C-KOH-09, C-FIELD-14)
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
Each die of a source traced in Optiland to its own irradiance map
===============================================================================
- bare rectangular dies, off the axis both ways and turned: each traced map
  is its closed form within the noise, the noise the size it says;
- the map changes no ray: the far field beside it is the one without it;
- a glass plate in the way is one of the job's free-form plates: the traced
  power through it is Fresnel's;
- a sweep over the dies merges to the maps traced here.
===============================================================================
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ray_tracing_shapely.analysis.irradiance import ExitPlane
from ray_tracing_shapely.analysis.per_die import PerDieError, PerDieMaps, per_die_maps_analytic
from ray_tracing_shapely_optiland.per_die import per_die_maps_3d
from ray_tracing_shapely_optiland.sweep_jobs import RevolvedSweepSpec, revolved_chunk_job, trace_here

PLANE = ExitPlane.at((0.0, 3.0), 90.0)
MAP = {**PLANE.to_dict(), "half_size_mm": 3.0, "pixels": 6}


def _die(name, a, c, roll=0.0, flux=1.0):
    return {"name": name, "kind": "patch", "position": [a, 0.0, c], "direction_deg": 90.0, "emission": "lambertian",
            "size": [0.6, 1.4], "roll_deg": roll, "flux": flux}


DIES = [_die("red", 0.9, 0.4), _die("blue", -0.7, -1.1, roll=30.0, flux=2.0)]


@pytest.mark.validation
def test_c_field_14_bare_dies_traced_are_their_closed_forms_within_the_noise():
    traced = per_die_maps_3d({}, DIES, MAP, rays=160_000, chunks=8, seed=3)
    # a pixel's mean, not its centre: nine points a pixel
    fine = per_die_maps_analytic(DIES, PLANE, half_size_mm=3.0, pixels=18)
    assert traced.names == fine.names == ("red", "blue")
    for name in traced.names:
        exact = fine.of(name).values.reshape(6, 3, 6, 3).mean(axis=(1, 3))
        d = traced.of(name)
        z = (d.values - exact) / d.noise
        assert math.sqrt(np.mean(z ** 2)) < 1.8                      # 7 degrees of freedom: about 1.2
        assert np.abs(d.values / exact - 1.0).max() < 0.15
        assert d.power_w == pytest.approx(fine.of(name).power_w, rel=1e-9)
    k = np.unravel_index(traced.of("blue").values.argmax(), (6, 6))  # u = -a, v = c
    assert k[0] in (1, 2) and k[1] == 3


@pytest.mark.validation
def test_c_koh_09_the_map_changes_no_ray_and_its_light_is_the_far_fields():
    inputs = {"source": {"spec": DIES[0]}, "n": 20_000, "seed": 2}
    without = revolved_chunk_job(inputs, None)
    with_map = revolved_chunk_job({**inputs, "map": {**MAP, "half_size_mm": 500.0}}, None)
    assert with_map["flux"] == without["flux"] and "map_w" not in without
    through = float(np.sum(with_map["map_w"]))
    assert through == pytest.approx(math.sin(math.atan(500.0 / 3.0)) ** 2, abs=1e-3)


@pytest.mark.validation
def test_c_koh_09_a_free_form_plate_is_one_of_the_jobs_parts():
    from ray_tracing_shapely.optical_elements.freeform import BSplineSurface
    k = [-4.0, -4.0, -4.0, -4.0, 4.0, 4.0, 4.0, 4.0]
    flat = BSplineSurface(k, k, np.full((4, 4), 1.5), (3, 3)).to_dict()
    small = {"name": "ray", "kind": "pencil", "position": [0.0, 0.0], "direction_deg": 90.0, "flux": 1.0}
    inputs = {"source": {"spec": small}, "n": 4000, "seed": 1, "map": MAP,
              "plates": [{"name": "P", "top": flat, "bottom": 0.5, "n": 1.5}]}
    bare = revolved_chunk_job({**inputs, "plates": []}, None)
    glass = revolved_chunk_job(inputs, None)
    clear = revolved_chunk_job({**inputs, "plates": [{**inputs["plates"][0], "fresnel": False}]}, None)
    assert np.sum(bare["map_w"]) == pytest.approx(1.0) and np.sum(clear["map_w"]) == pytest.approx(1.0)
    r = 0.04
    assert np.sum(glass["map_w"]) == pytest.approx((1 - r) ** 2 / (1 - r * r), abs=0.01)


class Dies(RevolvedSweepSpec):
    name = "dies"
    chunk_rays = 2000

    def scene(self, config, folder):
        return {"source": {"spec": next(d for d in DIES if d["name"] == config["die"])}, "map": MAP}


def test_c_koh_09_a_sweep_over_the_dies_gives_the_maps_traced_here(tmp_path):
    here = per_die_maps_3d({}, DIES, MAP, rays=6000, chunks=3, seed=5)
    spec = Dies()
    merged = {d["name"]: trace_here(spec, {"die": d["name"], "rays": 6000, "seed": 5 + i}, tmp_path)["data"]
              for i, d in enumerate(DIES)}
    swept = PerDieMaps.from_tallies(MAP["half_size_mm"], merged)
    for name in here.names:
        assert np.array_equal(swept.of(name).values, here.of(name).values)
        assert np.array_equal(swept.of(name).noise, here.of(name).noise)
        assert swept.of(name).power_w == pytest.approx(here.of(name).power_w)


def test_c_koh_09_what_cannot_be_traced_is_refused():
    with pytest.raises(PerDieError, match="two chunks"):
        per_die_maps_3d({}, DIES, MAP, rays=100, chunks=1)
    with pytest.raises(PerDieError, match="name of its own"):
        per_die_maps_3d({}, [DIES[0], DIES[0]], MAP, rays=100)
    with pytest.raises(PerDieError, match="in W: red"):
        per_die_maps_3d({}, [{**DIES[0], "flux_unit": "lm"}], MAP, rays=100)
