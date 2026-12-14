"""
Python-specific module: test the eye's exposure as a sweep (C-EYE-08)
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
Chunks of a light pipe's trace, each reduced to pupil images, merge into what
one measurement of all their rays gives; the light's bookkeeping adds up
===============================================================================
"""

import json

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.eye_safety.exposure_from_rays import PupilImages, pupil_images
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.eye_jobs import (EyeSweepSpec, build_part, eye_chunk_job, lambertian_disc_rays,
                                                   merge_chunks, trace_here)
from ray_tracing_shapely_optiland.setup_trace import exit_rays_3d, trace_setup_3d
from ray_tracing_shapely_optiland.sweep_jobs import chunk_seed


class _Outline:
    """What export_profile needs of a prism: its path and a label for each edge."""

    def __init__(self, path):
        self.path = path

    def get_functional_label(self, i):
        return (f"S{i}", f"edge {i}")

    def get_edge_role(self, i):
        return None


def _pipe(length=40.0, d=10.0):
    path = [{"x": 0.0, "y": -d / 2}, {"x": length, "y": -d / 2}, {"x": length, "y": d / 2}, {"x": 0.0, "y": d / 2}]
    return export_profile(_Outline([dict(p, arc=False) for p in path]),
                          symmetry={"kind": "revolve", "axis": {"point": [0, 0], "direction": [1, 0]}},
                          physical_params={"n": 1.41}, numerical_params={})


EYE = {"centre": [40.0, 0.0, 0.0], "axis": [1, 0, 0], "thetas_deg": [0.0, 30.0, 60.0]}
SOURCE = {"radius_mm": 4.9, "theta_max_deg": 89.0, "power_w": 2.0}


def _inputs(n, chunk, total):
    return {"profile": _pipe(), "n_index": 1.41, "source": SOURCE, "eye": EYE, "n": n, "rays_total": total,
            "seed": 3, "chunk": chunk}


@pytest.fixture(scope="module")
def two_chunks():
    return [eye_chunk_job(json.loads(json.dumps(_inputs(1500, k, 3000))), None) for k in (0, 1)]


def test_two_chunks_merged_are_one_measurement_of_their_rays(two_chunks):
    """Each chunk traced again by hand with its own seed: the exit rays of both, measured at once, give the
    merged images, pixel for pixel."""
    merged = merge_chunks(two_chunks)["images"]
    p, d, w = [], [], []
    for k in (0, 1):
        seed = chunk_seed(3, k)
        solid, _ = build_part(_inputs(1500, k, 3000))
        trace = trace_setup_3d([solid], lambertian_disc_rays(1500, 4.9, 89.0, seed, power_w=1.0), max_depth=200,
                               seed=seed)
        pk, dk, wk = exit_rays_3d(trace)
        p.append(pk), d.append(dk), w.append(wk)
    eye = dict(EYE)
    whole = pupil_images(np.vstack(p), np.vstack(d), np.concatenate(w), centre=eye.pop("centre"),
                         axis=eye.pop("axis"), **eye)
    assert merged.rays == whole.rays > 2990                       # the rays that left
    np.testing.assert_allclose(merged.pupil_w, whole.pupil_w, rtol=1e-12)
    np.testing.assert_allclose(merged.image_w, whole.image_w, rtol=1e-12, atol=1e-18)
    np.testing.assert_array_equal(merged.counts, whole.counts)


def test_the_light_is_booked(two_chunks):
    """The chunks launch the configuration's power between them; it is reflected at the entrance, back out of
    it, out of the rest, or (a ray in a thousand or fewer, past the depth limit) lost; about 4 to 10 % at
    the entrance for n = 1.41 over a lambertian fill."""
    m = merge_chunks(two_chunks)
    assert m["launched_w"] == pytest.approx(2.0)
    assert m["never_w"] + m["back_w"] + m["out_w"] + m["lost_w"] == pytest.approx(2.0, rel=1e-9)
    assert m["lost_w"] < 2e-3 * 2.0
    assert 0.04 < m["never_w"] / 2.0 < 0.10 and m["out_w"] > m["back_w"]
    assert PupilImages.from_dict(two_chunks[0]["images"]).rays == 1500


class _Pipes(EyeSweepSpec):
    chunk_rays = 1000

    def part(self, config):
        return {"profile": _pipe(float(config["length_mm"])), "n_index": 1.41, "source": SOURCE,
                "eye": {**EYE, "centre": [float(config["length_mm"]), 0.0, 0.0]}}


def test_a_configuration_is_cut_into_chunks_and_merged(tmp_path):
    spec = _Pipes()
    config = {"length_mm": 40.0, "rays": 2500, "seed": 3}
    jobs = spec.jobs(config, tmp_path, "local_process")
    assert [j.inputs["n"] for j in jobs] == [1000, 1000, 500] and [j.inputs["chunk"] for j in jobs] == [0, 1, 2]
    assert all(j.memory_mb > 730.0 and j.budget_s > 0.0 for j in jobs)
    out = trace_here(spec, config, tmp_path)
    m = out["metrics"]
    assert m["rays"] == 2500 and m["launched_w"] == pytest.approx(2.0)
    assert m["E_per_w_entered"] == pytest.approx(m["E"] / m["entered_share"])
    assert [x for x, _ in out["curves"]["L11"]] == EYE["thetas_deg"]
    assert set(out["data"]) >= {"angles", "worst", "worst_E"}
