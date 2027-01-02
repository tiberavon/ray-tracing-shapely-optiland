"""
Python-specific module: test starting points -- the adapter around generated starting points, without the generator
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
The adapter's own parts, which need neither protolens nor torch
===============================================================================
- a lens to rows and back keeps its first order;
- a candidate and a set survive JSON;
- a request out of the generator's domain is noted, and one it cannot
  express is not sent, and says why;
- without the ``design`` extra, the call says what to install;
- a sweep reads a lens's accepted light against the gate its configuration
  names, else the specification's, else the even gate the specification
  fills; a batch of published lenses is one job, a lens that cannot be
  opened a refused row, and the merge counts them.
The generator itself (its candidates, their reproducibility with a seed) is
run in the notebook `45_p5_protolens_beside_the_book`: it downloads weights and
takes minutes.
===============================================================================
"""
import json
import math
import sys

import pytest

from ray_tracing_shapely_optiland.imaging import D_LINE_UM, paraxial_summary, prescription_optic
from ray_tracing_shapely_optiland.lens_design import Specification
from ray_tracing_shapely_optiland.starting_points import (
    DesignSweepSpec, GeneratedSet, GeneratedStart, accepted_metrics, design_job, domain_notes, gate_for, generate,
    rows_of, spec_from_dict, spec_to_dict, start_optic)

BK7, F2 = ("N-BK7", "schott"), ("F2", "schott")
SPEC = Specification("test", 100.0, 5.0, 3.0)


def _doublet():
    rows = [(61.07, 6.0, BK7), (-44.17, 2.5, F2), (-128.9, 94.0, None)]
    return prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 3.0], wavelengths_um=[D_LINE_UM])


def test_rows_round_trip_and_rebuild_under_the_specification():
    optic = _doublet()
    rows, stop = rows_of(optic)
    assert stop == 1 and [m for _, _, m in rows] == [BK7, F2, None]
    start = GeneratedStart(rank=1, n_elements=2, glasses=[BK7, F2], rows=rows, stop=stop, metrics={}, flags={})
    back = start_optic(GeneratedStart.from_dict(json.loads(json.dumps(start.to_dict()))), SPEC)
    a, b = paraxial_summary(optic), paraxial_summary(back)
    assert b["efl"] == pytest.approx(a["efl"], rel=1e-12)
    assert b["fno"] == pytest.approx(b["efl"] / SPEC.epd, rel=1e-9)        # the specification's pupil
    assert [f.y for f in back.fields.fields] == pytest.approx([0.0, 2.1, 3.0])


def test_a_set_and_a_specification_survive_json():
    s = GeneratedSet(spec=spec_to_dict(SPEC), request={"n_elements": 2}, warnings=["w"], out_of_domain=["o"],
                     seconds=1.5, error=None,
                     starts=[GeneratedStart(1, 1, [BK7], [(50.0, 5.0, BK7), (math.inf, 90.0, None)], 1,
                                            {"rms_spot_um": 3.0}, {"valid": True})])
    back = GeneratedSet.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.starts[0].rows[1][0] == math.inf and back.out_of_domain == ["o"]
    assert spec_from_dict(json.loads(json.dumps(spec_to_dict(SPEC)))) == SPEC


def test_the_domain_is_noted_and_what_cannot_be_asked_is_not_sent():
    notes, fatal = domain_notes(Specification("slow", 100.0, 20.0, 1.0), n_elements=20)
    assert not fatal and len(notes) == 3                     # F/20, 1°, 20 elements: flagged, still asked
    s = generate(SPEC, n_elements=2, object_distance=500.0, aspheric=True)
    assert s.starts == [] and s.error.startswith("not sent") and len(s.out_of_domain) == 2


def test_without_the_extra_the_call_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "optiland.design", None)
    with pytest.raises(ImportError, match=r"\[design\]"):
        generate(SPEC, n_elements=2)


def test_the_sweep_spec_and_its_refusal():
    spec = DesignSweepSpec()
    config = {"kind": "generated", "lens": "t", "spec": spec_to_dict(SPEC)}
    (job,) = spec.jobs(config, None, "local_process")
    assert job.procedure.endswith(":design_job") and job.budget_s == spec.seconds["generated"]
    with pytest.raises(ValueError, match="unknown kind"):
        design_job({"kind": "other", "spec": spec_to_dict(SPEC)})


def test_a_sweep_reads_the_light_a_lens_accepts_and_measures_published_lenses_in_batches():
    from ray_tracing_shapely.analysis.plane_light import Gate
    from ray_tracing_shapely_optiland.lens_radiometry import accepted_etendue

    even = gate_for(SPEC)
    assert even.radius_mm == pytest.approx(100.0 * math.tan(math.radians(3.0))) and even.sin_cone == 0.1
    named = {"radius_mm": 4.0, "sin_cone": 0.08, "tilt_per_mm": -0.01, "n": 1.0}
    assert gate_for(SPEC, {"gate": named}) == Gate(**named)
    own = Gate(5.0, 0.09)
    assert gate_for(Specification("g", 100.0, 5.0, 3.0, gate=own), {}) == own
    m = accepted_metrics(_doublet(), even, 3.0)
    a = accepted_etendue(_doublet(), even, half_field_deg=3.0, grid=31)
    assert m["accepted_as_given"] == a.as_given and m["accepted_field_lens"] == a.field_lens
    assert m["accepted_axis"] == a.shares[0] and 0.0 < m["accepted_telecentric"] <= 1.0
    spec = DesignSweepSpec()
    config = {"kind": "entries", "entries": ["no-such-lens", "nor-this"], "spec": spec_to_dict(SPEC), "accepted": {}}
    (job,) = spec.jobs(config, None, "local_process")
    assert job.budget_s == pytest.approx(10.0 + 2 * spec.entry_seconds)
    out = design_job(config)
    assert [r["id"] for r in out["rows"]] == ["no-such-lens", "nor-this"] and all(r["refused"] for r in out["rows"])
    merged = spec.merge(config, [out])
    assert merged["metrics"]["lenses"] == 2 and merged["metrics"]["refused"] == 2 and merged["data"] == out

