"""
Python-specific module: test a nonimaging design shaped on the light it delivers, traced in 3D (C-LIGHT-09)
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
DomedChip, NonimagingOnLight (a TIR cup on a domed LED, a few hundred rays)
===============================================================================
- A trial's shares are the light `delivered_3d` counts in the same spots, of
  the light leaving the dome, to round-off; its standard error is the rays';
  the spot's profile counts the same light and the merit's unevenness.
- A design is scaled to its diameter exactly.
- A design that comes too near the package, and one that cannot be built,
  are refused, each scoring below every design that keeps the limits, a
  near miss above a failed build.
- The search never ends worse than its start, and keeps every trial.
- A start that is refused (too near the package, or not made solid) is
  refused before any search.
- A search runs as a job from plain JSON (its factory by import path), and
  its sweep spec merges it into metrics.
- A design taller than its limit is refused, a merit with lenses after the
  design sets that limit by itself, and the lenses stand as solids where
  their gaps put them.
- The field of a traced chain (C-FIELD-15): every piece of every ray is
  summed, the light that left carried on to the target's plane, so the flux
  of J through a thin last row is the light `delivered_3d` counts there; a
  group is the same for the same seed and new for another; its sweep spec
  runs one group a configuration.

What the notebook `53_p1_cup_from_the_proposal` asserts: the proposal's cup
reproduced, its optimum flat, the LED's place critical.
===============================================================================
"""

import math
import warnings

import pytest

pytest.importorskip("optiland")

from ray_tracing_shapely.analysis.glass_overlap import glass_outline  # noqa: E402
from ray_tracing_shapely.analysis.light_merit import LightMerit  # noqa: E402
from ray_tracing_shapely.optical_elements.lenses.tir_collimator import TIRCollimator  # noqa: E402
from ray_tracing_shapely_optiland.nonimaging_on_light import (  # noqa: E402
    DomedChip, FieldSweepSpec, NonimagingDesignError, NonimagingOnLight, NonimagingSweepSpec, chain_parts, field_job,
    lens_parts, light_of, problem_from, search_evaluations, search_job, trace_design)
from ray_tracing_shapely_optiland.setup_trace import delivered_3d, segments_3d, spot_profile_3d  # noqa: E402

NAMES = ("lens_distance", "cavity_radius", "cavity_depth", "center_thickness", "exit_tilt_deg", "cavity_draft_deg")
KEPT = dict(zip(NAMES, (17.28, 11.11, 0.78, 12.42, 0.0, 5.48)))   # the outside proposal's cup (its §6.5)
BOUNDS = dict(zip(NAMES, [(12, 40), (8, 24), (0.2, 4.0), (3, 16), (0, 30), (1.0, 6.0)]))
DISTANCES = (2000.0, 4000.0)
MERIT = LightMerit(spot_radius_mm=87.5, distances_mm=DISTANCES, evenness_weight=0.0)


def cup(scene, **kw):
    rear = kw["cavity_radius"] + (kw["lens_distance"] - kw["cavity_depth"]) * math.tan(
        math.radians(kw["cavity_draft_deg"]))
    return TIRCollimator(scene, rotation=90.0, n=1.49, outer_radius=None, mount_radius=1.02 * rear + 0.05,
                         mount_length=0.3, **kw)


def problem(source=None, rays=300, **kw):
    warnings.filterwarnings("ignore")
    return NonimagingOnLight(cup, BOUNDS, MERIT, source or DomedChip(), dict(KEPT), n=1.49, diameter_mm=80.0,
                             rays=rays, report_rays=rays, **kw)


def test_a_trial_reads_the_light_delivered_3d_counts():
    p = problem(rays=600)
    t = p.trial(KEPT)
    trace = trace_design(p.build(KEPT), 1.49, p.source, 600)
    ref = p.reference_light(600)
    assert 0.95 < ref < 1.0                       # some light stays in the dome
    for share, L in zip(t.shares, DISTANCES):
        assert share == pytest.approx(delivered_3d(trace, (0.0, L), 90.0, 175.0).power_w / ref, abs=1e-12)
    assert t.share == pytest.approx(sum(t.shares) / 2, abs=1e-12) and t.value == pytest.approx(t.share)
    assert 0.3 * math.sqrt(t.share * (1 - t.share) / 600) < t.standard_error < 3 * math.sqrt(0.25 / 600)
    for share, L in zip(t.shares, DISTANCES):                 # the spot's profile counts the same light
        prof = spot_profile_3d(trace, (0.0, L), 90.0, 87.5, radii=(87.5,))
        assert prof.share == pytest.approx(share * ref, abs=1e-12) and prof.encircled[0][1] == prof.share
    m = LightMerit(spot_radius_mm=87.5, distances_mm=(4000.0,), evenness_weight=1.0)
    light = light_of(trace)
    assert m(light.points, light.directions, light.power).unevenness == pytest.approx(
        spot_profile_3d(trace, (0.0, 4000.0), 90.0, 87.5).unevenness, abs=1e-9)     # and the merit's unevenness


def test_a_design_is_scaled_to_its_diameter_exactly():
    x0, _, x1, _ = glass_outline(problem().build(KEPT)).bounds
    assert x1 - x0 == pytest.approx(80.0, abs=1e-9)


def test_a_design_too_near_the_package_or_not_built_is_refused():
    near = problem(source=DomedChip(dome_radius_mm=16.0)).trial(KEPT)   # the cavity's nearest wall is 14.3 mm away
    assert near.refused is not None and "from the package" in near.refused
    broken = problem().trial(dict(KEPT, cavity_radius=1.0, lens_distance=1.2))      # the ring would reach the lens
    assert broken.refused is not None and broken.refused.startswith("not built")
    assert broken.value < near.value < -100.0
    assert problem(source=DomedChip(dome_radius_mm=None)).clearance(problem().build(KEPT)) > 0.37   # a bare chip


def test_the_search_never_ends_worse_than_its_start():
    p = problem(rays=200)
    r = p.solve("local", maxfev=3)
    assert r.report.value >= r.start.value - 1e-12
    assert r.evaluations == len(r.trials) and r.report.refused is None
    if r.kept_start:                                  # nothing better found: the start itself
        assert r.values == {k: float(v) for k, v in KEPT.items()}


def test_a_start_that_is_refused_is_refused_before_any_search():
    p = problem(source=DomedChip(dome_radius_mm=30.0), rays=200)
    with pytest.raises(NonimagingDesignError, match="the start is refused"):
        p.solve("local", maxfev=4)
    assert p.trials == []
    # a section that builds in 2D but does not close into a half-section the 3D solid takes
    flat = dict(lens_distance=16.48, cavity_radius=17.375, cavity_depth=3.33, center_thickness=6.864,
                exit_tilt_deg=20.55, cavity_draft_deg=3.319)
    assert problem().check(flat).startswith("not made solid") and problem().check(KEPT) is None


def test_a_start_outside_its_bounds_is_refused():
    with pytest.raises(NonimagingDesignError, match="lens_distance"):
        NonimagingOnLight(cup, BOUNDS, MERIT, DomedChip(), dict(KEPT, lens_distance=50.0))


def test_a_search_runs_as_a_job_from_json_and_merges():
    warnings.filterwarnings("ignore")
    config = {"factory": "ray_tracing_shapely.optical_elements.lenses.tir_collimator:TIRCollimator.free_proportions",
              "fixed": {"n": 1.49}, "variables": {k: list(v) for k, v in BOUNDS.items()}, "start": KEPT,
              "merit": {"spot_radius_mm": 87.5, "distances_mm": [4000.0], "evenness_weight": 0.0},
              "source": {}, "n": 1.49, "diameter_mm": 80.0, "rays": 150, "report_rays": 150,
              "method": "local", "maxfev": 2}
    r = search_job(config)
    assert r["report"]["value"] >= r["start"]["value"] - 1e-12 and r["evaluations"] == len(r["trials"])
    assert search_evaluations(config) == 2 and search_evaluations(dict(config, method="global", popsize=2,
                                                                       maxiter=3)) == 2 * 6 * 4
    m = NonimagingSweepSpec().merge(config, [r])
    assert m["metrics"]["value"] == r["report"]["value"] and m["data"] is r


def test_a_design_taller_than_its_room_is_refused_and_lenses_stand_where_their_gaps_put_them():
    from ray_tracing_shapely_optiland.light_lenses import ConicSinglet, LensesAfter

    p = problem()
    top = glass_outline(p.build(KEPT)).bounds[3]                       # 43.1 mm
    assert p.height_limit is None and p.check(KEPT) is None
    low = problem(max_height_mm=top - 1.0)
    assert "taller than" in low.check(KEPT)
    t = low.trial(KEPT)
    assert t.refused and -1000.0 - 500.0 <= t.value < -1000.0 + 1e-9     # below every valid design
    lenses = (ConicSinglet(-0.02, 0.0, 0.03, 0.0, 10.0), ConicSinglet(0.01, -1.0, -0.01, 0.0, 15.0))
    after = LensesAfter(lenses, ((top + 0.2, 3.0),), (MERIT,))
    q = NonimagingOnLight(cup, BOUNDS, after, DomedChip(), dict(KEPT), n=1.49, diameter_mm=80.0, rays=200,
                          report_rays=200)
    assert q.height_limit == pytest.approx(after.room_mm) and after.room_mm < top    # its concave face bows down
    assert "taller than" in q.check(KEPT)
    config = {"factory": "ray_tracing_shapely.optical_elements.lenses.tir_collimator:TIRCollimator.free_proportions",
              "variables": {k: list(v) for k, v in BOUNDS.items()}, "start": dict(KEPT), "diameter_mm": 80.0,
              "merit": {"lenses": after.as_dict()}, "max_height_mm": 30.0}
    r = problem_from(config)
    assert r.merit == after and r.height_limit == 30.0
    parts = lens_parts(lenses, (5.0, 3.0), plane_mm=2.0)
    on_axis = [min(y for x, y in part["profile"]["points"] if abs(x) < 1e-9) for part in parts]
    assert on_axis == pytest.approx([2.0 + 5.0, 2.0 + 5.0 + lenses[0].thickness + 3.0], abs=1e-9)  # front vertices
    with pytest.raises(NonimagingDesignError, match="one gap before each lens"):
        lens_parts(lenses, (5.0,))



def test_c_field_15_a_chains_field_carries_the_light_to_its_target():
    import numpy as np

    from ray_tracing_shapely.analysis.measured_field_3d import RZGrid, field_from_sums, flux_through_plane
    from ray_tracing_shapely_optiland.light_lenses import ConicSinglet

    warnings.filterwarnings("ignore")
    factory = "ray_tracing_shapely.optical_elements.lenses.tir_collimator:TIRCollimator.free_proportions"
    lenses = [{"c1": -0.02, "k1": 0.0, "c2": 0.03, "k2": 0.0, "radius": 20.0},
              {"c1": 0.01, "k1": -1.0, "c2": -0.01, "k2": 0.0, "radius": 30.0}]
    assert len(chain_parts({})) == 1                                          # the dome alone
    assert len(chain_parts({"factory": factory, "start": KEPT, "diameter_mm": 20.0,
                            "lenses": {"singlets": lenses, "gaps": [15.0, 20.0]}})) == 4
    far = RZGrid(tuple(np.linspace(0.0, 150.0, 7)), (0.0, 100.0, 999.9, 1000.0))
    config = {"factory": factory, "start": KEPT, "diameter_mm": 80.0, "rays": 400, "seed": 3, "until_mm": 1000.0,
              "grids": [far.as_dict()], "spots": [[1000.0, 75.0]]}
    r = field_job(config)
    f = field_from_sums(far, np.array([r["sums"][0]]), r["rays"])
    flux, _ = flux_through_plane(f, 999.95, 75.0)
    assert flux == pytest.approx(r["spots"][0], rel=1e-3) and r["spots"][0] > 0.3
    assert field_job(config)["sums"] == r["sums"] and field_job(dict(config, seed=4))["sums"] != r["sums"]
    p = problem(rays=200)
    t = trace_design(p.build(KEPT), 1.49, DomedChip(), 200)
    p0, p1, w = segments_3d(t, 1000.0)
    absorbed = sum(len(x.points) - 1 for x in t.records if x.end not in ("escaped", "detector"))
    left = sum(len(x.points) - 1 for x in t.records if x.end in ("escaped", "detector"))
    assert len(w) == absorbed + left and np.all(w > 0)                       # an escape's last event repeats
    up = np.isclose(p1[:, 2], 1000.0, rtol=0.0, atol=1e-6)
    assert up.sum() == sum(1 for x in t.records if x.end == "escaped" and x.directions[-1][2] > 0)
    spec = FieldSweepSpec()
    job = spec.jobs(config, None, "local")[0]
    assert job.inputs == config and spec.work_s(config, "local") > 0
    assert spec.merge(config, [r])["data"] is r
    assert ConicSinglet(**lenses[0]).thickness > 0
