"""
Python-specific module: test the revolved chunk job and its sweep spec (C-BRIDGE-23)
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
A revolved scene's chunk, traced to a far-field tally
===============================================================================
- C-BRIDGE-23: a chunk is a pure function of its inputs (the same seed and
  chunk, the same tally bin for bin; another chunk, other rays); a bare
  lambertian disc gives cos(theta)/pi per watt and a lambertian dome
  (1 + cos(theta))/(4 pi), its backward quarter caught by the base absorber;
  flux is conserved through mirrors, which narrow the beam; a sweep of two
  travels of a nested reflector on local workers stores what the same
  configurations give traced here, bin for bin; an emitter moved off the
  axis is the same emitter, translated.
===============================================================================
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.flows import LocalProcessExecutor
from ray_tracing_shapely.flows.executors import JobCancelled, JobContext
from ray_tracing_shapely.flows.sweep import SweepStore, config_id, run_sweep
from ray_tracing_shapely.optical_elements.mirrors import NestedReflector, Section
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_sheet_profile
from ray_tracing_shapely_optiland.sweep_jobs import (
    RevolvedSweepSpec,
    chunk_seed,
    revolved_chunk_job,
    trace_here,
    trace_tally,
)

AXIS = {"kind": "revolve", "axis": {"point": [0.0, 0.0], "direction": [0.0, 1.0]}}
DISC = {"kind": "disc", "diameter_mm": 3.0, "flux_w": 1.0}


def _conserved(t) -> float:
    return abs(t.source_w - t.forward_w - sum(t.losses.values()))


def test_c_bridge_23_a_chunk_is_a_function_of_its_seed_and_index():
    a = trace_tally({"source": DISC, "n": 5000, "seed": 7, "chunk": 1})
    b = trace_tally({"source": DISC, "n": 5000, "seed": 7, "chunk": 1})
    c = trace_tally({"source": DISC, "n": 5000, "seed": 7, "chunk": 2})
    assert np.array_equal(a.flux, b.flux)
    assert not np.array_equal(a.flux, c.flux)
    assert len({chunk_seed(7, k) for k in range(100)}) == 100


@pytest.mark.validation
@pytest.mark.parametrize("kind", ["disc", "dome"])
def test_c_bridge_23_bare_lambertian_emitters_against_their_closed_forms(kind):
    src = {"kind": kind, "diameter_mm": 3.0, "flux_w": 1.0, "base_absorber_mm": 50.0}
    t = trace_tally({"source": src, "n": 400_000, "seed": 1})
    assert _conserved(t) < 1e-9
    for deg in (10.0, 20.0, 30.0, 45.0, 60.0, 75.0):          # the power within deg, against its closed form
        a = math.radians(deg)
        law = math.sin(a) ** 2 if kind == "disc" else 0.5 * (1.0 - math.cos(a) + 0.5 * math.sin(a) ** 2)
        assert t.power_within_w(deg) == pytest.approx(law, abs=0.003)
    forward = 1.0 if kind == "disc" else 0.75
    assert t.forward_w == pytest.approx(forward, abs=0.005)
    # the dome's backward quarter, on the base (the shallowest rays cross the base plane past the absorber's edge)
    assert t.losses["absorbed"] + t.losses["escaped"] == pytest.approx(1.0 - forward, abs=0.005)
    assert t.losses["absorbed"] >= (0.24 if kind == "dome" else 0.0)


def _profile(reflector: NestedReflector, travel: float, folder: Path) -> Path:
    mirrors = reflector.mirrors_2d(Scene(), travel)
    path = folder / f"sheet_{travel:g}.json"
    path.write_text(json.dumps(export_sheet_profile(mirrors, symmetry=AXIS, physical_params={},
                                                    numerical_params={})))
    return path


class Telescope(RevolvedSweepSpec):
    """Two cones sliding: a configuration is a travel, a source form, rays and a seed."""

    name = "telescope"
    chunk_rays = 4000
    reflector = NestedReflector((Section.cone("lower", 4.0, 1.8, 3.8), Section.cone("upper", 3.75, 3.9, 5.9)),
                                source_radius=1.5)

    def scene(self, config, folder):
        path = _profile(self.reflector, config["travel"], folder)
        return {"profiles": [{"path": str(path), "name": "cones", "reflectance": 0.9}],
                "source": {"kind": config["source"], "diameter_mm": 3.0, "flux_w": 1.0, "base_absorber_mm": 30.0}}


@pytest.mark.validation
def test_c_bridge_23_flux_is_conserved_through_the_mirrors(tmp_path):
    spec = Telescope()
    inputs = {**spec.scene({"travel": 0.0, "source": "dome"}, tmp_path), "n": 20_000, "seed": 3}
    t = trace_tally(inputs)
    assert _conserved(t) < 1e-9
    assert t.losses["coating"] > 0.0                         # a mirror of 0.9 takes its share
    bare = trace_tally({"source": inputs["source"], "n": 20_000, "seed": 3})
    assert t.power_within_w(30.0) > 1.3 * bare.power_within_w(30.0)    # the cones narrow the beam


def test_c_bridge_23_a_sweep_on_local_workers_stores_what_is_traced_here(tmp_path):
    spec = Telescope()
    configs = [{"travel": 0.0, "source": "disc", "rays": 8000, "seed": 1},
               {"travel": 3.75, "source": "dome", "rays": 6000, "seed": 1}]
    with SweepStore(tmp_path / "s.sqlite") as store:
        out = run_sweep(spec, configs, LocalProcessExecutor(tmp_path / "jobs"), store, tmp_path / "runs", go=True,
                        timeout_s=300.0, poll_s=0.5)
        assert out["failed"] == [] and len(out["stored"]) == 2
        for c in configs:
            here = trace_here(spec, c, tmp_path / "here")
            cid = config_id(c)
            assert store.data(cid)["flux"] == here["data"]["flux"]                   # bin for bin
            m = store.metrics(cid)
            assert m["rays"] == c["rays"] and m["source_w"] == pytest.approx(1.0)
            assert m["peak_rel_noise_pct"] is not None                            # two chunks: a spread
            theta, e = store.curve(cid, "irradiance_mw_cm2_1m")
            assert len(theta) == 180 and max(e) == pytest.approx(m["peak_mw_cm2_1m"])


@pytest.mark.validation
def test_c_bridge_23_recorded_paths_are_the_traced_rays_and_change_nothing(tmp_path):
    """A chunk asked to record rays traces the same rays: its tally and losses are those of the chunk
    traced without recording. The sweep records in the first chunk only, and the merge keeps them."""
    spec = Telescope()
    spec.record_paths = 40
    config = {"travel": 0.0, "source": "dome", "rays": 8000, "seed": 4}
    jobs = spec.jobs(config, tmp_path, "in_process")
    assert [("record_paths" in j.inputs) for j in jobs] == [True, False]
    with_paths = revolved_chunk_job(jobs[0].inputs, None)
    without = revolved_chunk_job({k: v for k, v in jobs[0].inputs.items() if k != "record_paths"}, None)
    assert with_paths["flux"] == without["flux"] and with_paths["losses"] == without["losses"]
    paths = with_paths["paths"]
    assert len(paths) > 0 and "paths" not in without
    for p in paths:
        pts = np.asarray(p["points"])
        assert pts.shape[1] == 3 and len(pts) >= 2
        assert p["end"] == "detector" or p["end"] == "escaped" or p["end"].startswith("absorbed at ")
        assert abs(np.linalg.norm(p["last_dir"]) - 1.0) < 1e-5 or p["end"].startswith("absorbed at ")
    # every ray starts on the dome (radius 1.5 about the origin)
    assert all(abs(np.linalg.norm(p["points"][0]) - 1.5) < 1e-3 for p in paths)
    merged = spec.merge(config, [with_paths, revolved_chunk_job(jobs[1].inputs, None)])
    assert merged["data"]["paths"] == paths


@pytest.mark.validation
@pytest.mark.parametrize("kind", ["disc", "dome"])
def test_c_bridge_23_an_emitter_off_the_axis_is_the_same_emitter_moved(kind):
    """``x_mm`` moves the emitter across the axis and changes nothing else: bare, its far field is the centred
    emitter's bin for bin (the same rays, translated), and every ray starts on the moved disc or dome."""
    src = {"kind": kind, "diameter_mm": 3.0, "flux_w": 1.0, "base_absorber_mm": 50.0}
    centred = trace_tally({"source": src, "n": 20_000, "seed": 5})
    moved = revolved_chunk_job({"source": {**src, "x_mm": 0.5}, "n": 20_000, "seed": 5, "record_paths": 30}, None)
    assert np.allclose(np.asarray(moved["flux"]), centred.flux, rtol=1e-12, atol=1e-15)
    for p in moved["paths"]:
        x, y, z = p["points"][0]
        if kind == "disc":
            assert abs(z) < 1e-6 and math.hypot(x - 0.5, y) <= 1.5 + 1e-6
        else:
            assert abs(math.sqrt((x - 0.5) ** 2 + y * y + z * z) - 1.5) < 1e-3


def _ctx(tmp_path, reports, cancel_after=None):
    def on_progress(p):
        reports.append((p["done"], p["total"]))
    return JobContext(tmp_path, {}, on_progress,
                      lambda: cancel_after is not None and len(reports) > cancel_after)


def test_c_flow_04_a_chunk_reports_its_progress_and_traces_the_same_rays(tmp_path):
    spec = Telescope()
    inputs = {**spec.scene({"travel": 0.0, "source": "disc"}, tmp_path), "n": 40_000, "seed": 5, "chunk": 1}
    reports = []
    out = revolved_chunk_job(inputs, _ctx(tmp_path, reports))
    assert out["flux"] == trace_tally(inputs).to_dict()["flux"]                 # reporting changes no ray
    done = [d for d, _ in reports]
    assert done[0] == 0 and done[-1] == 40_000 and all(t == 40_000 for _, t in reports)
    assert done == sorted(done) and len(set(done)) >= 3                         # one report a launched batch


def test_c_flow_04_a_cancel_stops_a_chunk_between_batches(tmp_path):
    spec = Telescope()
    inputs = {**spec.scene({"travel": 0.0, "source": "disc"}, tmp_path), "n": 60_000, "seed": 5}
    reports = []
    with pytest.raises(JobCancelled):
        revolved_chunk_job(inputs, _ctx(tmp_path, reports, cancel_after=1))
    assert max(d for d, _ in reports) < 60_000


class TwoKinds(Telescope):
    """A spec whose configurations cost differently: each gets its own rate, so its own budget."""

    s_per_ray_by = {"fast": {"local_process": 1e-5}, "slow": {"local_process": 1e-3}}

    def rate(self, executor_kind, config=None):
        rates = self.s_per_ray_by["slow" if config is None else config["kind"]]
        return rates.get(executor_kind, rates["local_process"])


@pytest.mark.validation
def test_c_flow_04_each_configuration_is_budgeted_at_its_own_rate(tmp_path):
    spec = TwoKinds()
    fast = spec.jobs({"travel": 0.0, "source": "disc", "rays": 4000, "kind": "fast"}, tmp_path, "local_process")
    slow = spec.jobs({"travel": 0.0, "source": "disc", "rays": 4000, "kind": "slow"}, tmp_path, "local_process")
    assert fast[0].budget_s == pytest.approx(4000 * 1e-5 + 6.0)
    assert slow[0].budget_s == pytest.approx(4000 * 1e-3 + 6.0)
    assert fast[0].memory_mb == pytest.approx(625.0, abs=1.0)            # admission counts it (C-FLOW-04)
    assert fast[0].stall_limit_s == 60.0                                  # at least a minute without progress
    assert slow[0].stall_limit_s == 60.0                                  # 10 x 4000 rays x 1 ms is 40 s: the floor
    assert spec.work_s({"rays": 4000, "kind": "fast"}, "local_process") == pytest.approx(0.04)


def test_c_flow_04_a_rerun_with_kept_chunks_merges_to_the_uninterrupted_run(tmp_path):
    spec = Telescope()
    cfg = {"travel": 1.5, "source": "dome", "rays": 16_000, "seed": 4}            # 4 chunks of 4000
    cid = config_id(cfg)
    (tmp_path / "kept").mkdir()
    jobs = spec.jobs(cfg, tmp_path / "kept", "in_process")
    ctx = JobContext(tmp_path / "kept", {}, lambda _p: None, lambda: False)
    with SweepStore(tmp_path / "s.sqlite") as store:
        for k in (0, 2):                                          # as if an earlier run had finished these two
            store.put_chunk(cid, k, json.loads(json.dumps(revolved_chunk_job(jobs[k].inputs, ctx))))
        out = run_sweep(spec, [cfg], LocalProcessExecutor(tmp_path / "jobs"), store, tmp_path / "runs", go=True,
                        timeout_s=300.0, poll_s=0.5)
        assert out["stored"] == [cid] and out["jobs_sent"] == 2 and out["chunks_kept"] == 2
        here = trace_here(spec, cfg, tmp_path / "here")
        assert store.data(cid)["flux"] == here["data"]["flux"]                       # bin for bin
        assert store.metrics(cid)["rays"] == 16_000 and store.chunks(cid) == {}
