"""
Python-specific module: test lens tolerance -- a lens toleranced by Optiland: its data, compensator, Monte Carlo and sweep: functional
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
lens_tolerance
===============================================================================
A small singlet, on axis, at one wavelength: its prescription kept as data and
rebuilt; the back-focus compensator finding the best image distance from far
outside its first step; Optiland's fringe tolerance and the core's ring
arithmetic giving the same radius; a seeded Monte Carlo drawn the same twice;
the sensitivity's RSS over its rows; the sweep's chunks seeded apart and merged
whole; the as-built statistics in the design report; a moulder's tolerance table
read as tolerances (glass thickness, radius in %, surface decentre); a made-up
airspaced doublet toleranced from a per-surface table with a distribution per
kind, a seeded Monte Carlo of a measure, and the two measures (the RMS less
tilt and focus, the MTF at the best focus); and the refusals. A real lens (Sasián's Cooke triplet, chapter 10) is
toleranced in `notebooks/46_lens_evaluation_and_systems/46_p3_tolerancing`.
===============================================================================
"""
import math
import warnings

import numpy as np
import pytest
from optiland.tolerancing.types.surface import FringesTolerance

from ray_tracing_shapely.optical_elements.imaging import rings_to_radius, rss
from ray_tracing_shapely.optical_elements.manufacturing.tolerances import MOLDED_GLASS, MOLDED_STANDARD, PLASTIC_GRADES
from ray_tracing_shapely_optiland.imaging import D_LINE_UM, abbe_glass, prescription_optic
from ray_tracing_shapely_optiland.lens_design import DesignReport, Specification
from ray_tracing_shapely_optiland.lens_tolerance import (BACK_FOCUS_LABEL, ToleranceSweepSpec, as_built,
                                                         build_tolerancing, chunk_seed, compensated_rms, criterion,
                                                         from_tolerance_set, monte_carlo, monte_carlo_measure,
                                                         mtf_at_best_focus, optic_from_json, rows_to_json,
                                                         sensitivity, tolerance_places)

warnings.simplefilter("ignore")
ROWS = [(51.68, 4.0, ("N-BK7", "schott")), (math.inf, 97.0, None)]
LENS = {"rows": rows_to_json(ROWS), "epd": 10.0, "field_deg": 1.0, "wavelengths_um": [D_LINE_UM],
        "primary_um": D_LINE_UM, "stop": 1}
AXIS = {"fields": [(0.0, 0.0)]}


def _singlet():
    return optic_from_json(LENS)


def test_a_prescription_as_data_and_back():
    built = prescription_optic(ROWS, epd=10.0, field_angles_deg=[0.0, 1.0], wavelengths_um=[D_LINE_UM])
    assert _singlet().paraxial.f2() == pytest.approx(built.paraxial.f2(), rel=1e-12)
    model = rows_to_json([(40.0, 3.0, abbe_glass(1.6, 40.0)), (math.inf, 50.0, None)])
    assert model[0][2] == {"n_d": pytest.approx(1.6), "nu_d": pytest.approx(40.0)} and model[1][0] == "inf"
    with pytest.raises(ValueError, match="a medium is"):
        rows_to_json([(40.0, 3.0, "N-BK7")])


def test_the_back_focus_reaches_the_best_image_distance():
    o = _singlet()
    o.updater.image_solve()
    gap = o.surfaces.num_surfaces - 2
    start = float(o.surfaces.surfaces[gap].thickness) + 0.6                        # twelve steps out of focus
    o.updater.set_thickness(start, gap)
    t = build_tolerancing(o, {}, **AXIS)
    best = t.apply_compensators()[BACK_FOCUS_LABEL]
    here = criterion(t.evaluate())
    for d in (-0.01, 0.01):
        o.updater.set_thickness(best + d, gap)
        assert criterion(t.evaluate()) >= here - 1e-6
    assert abs(best - start) > 0.3
    t.reset()                                                    # the gap back where the trial found it
    assert float(o.surfaces.surfaces[gap].thickness) == pytest.approx(start)


def test_optilands_fringes_are_the_cores_rings():
    o = _singlet()
    tol = FringesTolerance(o, 1, semi_aperture=5.0)
    assert tol.radius_for(2.5) - 51.68 == pytest.approx(rings_to_radius(51.68, 5.0, 2.5), rel=1e-9)


def test_a_seeded_monte_carlo_draws_the_same_twice():
    tol = {"thickness": 0.05, "fringes": 2.0}
    a = monte_carlo(_singlet(), tol, 3, seed=7, **AXIS)
    b = monte_carlo(_singlet(), tol, 3, seed=7, **AXIS)
    assert a["criteria"] == b["criteria"] and len(a["compensator"]) == 3
    assert a["mean"] == pytest.approx(np.mean(a["criteria"])) and a["std"] > 0.0
    with pytest.raises(ValueError, match="two trials"):
        monte_carlo(_singlet(), tol, 1, seed=7)


def test_sensitivity_rows_and_their_rss():
    s = sensitivity(_singlet(), {"thickness": 0.05}, **AXIS)
    assert len(s["rows"]) == 1                                   # the lens's one gap inside it
    r = s["rows"][0]
    assert (r["minus"], r["plus"]) == (-0.05, 0.05)
    assert s["rss"] == pytest.approx(rss([max(abs(r["change_minus"]), abs(r["change_plus"]))]))


def test_the_sweep_chunks_seeded_apart_and_merged_whole():
    spec = ToleranceSweepSpec()
    cfg = {"name": "t", "lens": LENS, "tolerances": {"thickness": 0.05}, "trials": 5, "seed": 3, "chunk": 2,
           "options": {"fields": [[0.0, 0.0]]}}
    jobs = spec.jobs(cfg, None, "local")
    assert spec.chunks(cfg) == 3 and [j.inputs["trials"] for j in jobs] == [2, 2, 1]
    assert len({j.inputs["seed"] for j in jobs}) == 3 and jobs[1].inputs["seed"] == chunk_seed(3, 1)
    parts = [{"nominal": 1.0, "criteria": [1.0, 1.05], "compensator": [97.0, 97.1], "seconds": 1.0},
             {"nominal": 1.0, "criteria": [1.15, 1.3], "compensator": [97.2, 97.3], "seconds": 2.0}]
    m = spec.merge(cfg, parts)
    assert m["metrics"]["trials"] == 4 and m["metrics"]["within_10"] == 0.5 and m["metrics"]["within_20"] == 0.75
    assert m["data"]["compensator"] == [97.0, 97.1, 97.2, 97.3] and m["metrics"]["seconds"] == 3.0


def test_the_as_built_statistics_in_the_report():
    a = as_built([1.0, 1.05, 1.1, 1.3], 1.0, tolerances={"thickness": 0.1}, seed=5)
    std = float(np.std([1.0, 1.05, 1.1, 1.3], ddof=1))
    assert a["mean"] == pytest.approx(1.1125) and a["yield"] == 0.75
    assert a["mean_noise"] == pytest.approx(std / 2.0) and a["std_noise"] == pytest.approx(std / math.sqrt(6.0))
    report = DesignReport(Specification("t", 100.0, 4.0, 5.0), {}, as_built=a)
    md = report.to_markdown()
    assert "**As built** (Monte Carlo of 4 lenses, seed 5" in md and "75.0 % within 10 %" in md
    with pytest.raises(ValueError, match="two trials"):
        as_built([1.0], 1.0, tolerances={}, seed=1)


def test_a_moulders_table_read_as_tolerances():
    t, skipped = from_tolerance_set(MOLDED_STANDARD)
    assert t == {"radius_percent": 0.5, "glass_thickness": pytest.approx(0.020), "surface_decenter": pytest.approx(0.020)}
    assert any(x.startswith("surface_form") for x in skipped) and any(x.startswith("diameter") for x in skipped)
    tight, _ = from_tolerance_set(PLASTIC_GRADES["commercial"], end="tight")
    loose, _ = from_tolerance_set(PLASTIC_GRADES["commercial"])
    assert (tight["radius_percent"], loose["radius_percent"]) == (2.0, 3.0)
    glass, _ = from_tolerance_set(MOLDED_GLASS["precision"])
    assert glass["fringes"] == 3.0 and glass["surface_tilt_arcmin"] == 3.0
    o = _singlet()
    built = build_tolerancing(o, t, **AXIS)
    labels = [p.label for p in built.ordered_perturbations()]
    assert len(labels) == 1 + 1 + 2  # the glass's thickness, its curved face's radius, that face's decentre in x, y
    r = abs(float(np.ravel(o.surfaces.surfaces[1].geometry.radius)[0]))
    radius = next(p for p in built.ordered_perturbations() if "adius" in p.label)
    assert radius.plus == pytest.approx(0.005 * r)


@pytest.mark.parametrize("tol, kw, match", [
    ({"decenter": 0.1}, {}, "unknown tolerances"),
    ({"thickness": -0.1}, {}, "zero or more"),
    ({"thickness": 0.1}, {"distribution": "cauchy"}, "distribution is one of"),
    ({"thickness": 0.1}, {"compensator": "focus"}, "compensator is one of"),
    ({"surface_tilt_arcmin": 1.0}, {"compensator": "quick_focus"}, "coaxial"),
])
def test_refusals_name_the_reason(tol, kw, match):
    with pytest.raises(ValueError, match=match):
        build_tolerancing(_singlet(), tol, **kw)


def _airspaced():
    """A made-up airspaced doublet, f about 100 mm, F/5."""
    return prescription_optic([(60.0, 6.0, ("N-BK7", "schott")), (-45.0, 0.5, None), (-44.0, 3.0, ("SF2", "schott")),
                               (-160.0, 95.0, None)], epd=20.0, field_angles_deg=[0.0],
                              wavelengths_um=[0.4861, D_LINE_UM, 0.6563], primary_um=D_LINE_UM)


def test_a_per_surface_table_and_its_distributions():
    o = _airspaced()
    assert tolerance_places(o, "thickness") == [1, 2, 3] and tolerance_places(o, "index") == [1, 3]
    assert tolerance_places(o, "element_decenter") == [1, 3] and tolerance_places(o, "radius_mm") == [1, 2, 3, 4]
    table = {"radius_mm": {"1": 0.2, "4": 1.3}, "thickness": {2: 0.01}, "abbe_percent": {3: 0.5},
             "element_wedge_arcmin": {1: 2.0}, "element_decenter": 0.01}
    t = build_tolerancing(o, table, fields=(), compensator="none",
                          distribution={"radius_mm": "uniform", "thickness": "end_point"})
    rows = {(p.label, p.plus): type(p.distribution).__name__ for p in t.perturbations}
    assert {lab for lab, _ in rows} >= {"Radius S1", "Radius S4", "Thickness S2", "Abbe S3", "Tilt X S2",
                                        "Element Decenter X S3-4"}
    assert rows[("Radius S4", 1.3)] == "Uniform" and rows[("Thickness S2", 0.01)] == "EndPoint"
    assert rows[("Element Decenter Y S1-2", 0.01)] == "TruncatedNormal"
    v_sf2 = float(np.ravel(o.surfaces.surfaces[3].material_post.abbe())[0])
    assert [p.plus for p in t.perturbations if p.label == "Abbe S3"] == [pytest.approx(v_sf2 * 0.005)]
    assert [p.plus for p in t.perturbations if p.label == "Tilt Y S2"] == [pytest.approx(2.0 / 60.0)]
    with pytest.raises(ValueError, match="not at"):
        build_tolerancing(o, {"index": {2: 0.001}}, fields=())
    with pytest.raises(ValueError, match="unknown tolerances"):
        build_tolerancing(o, {"thickness": 0.1}, fields=(), distribution={"wedge": "uniform"})
    with pytest.raises(ValueError, match="zero or more"):
        build_tolerancing(o, {"thickness": {1: -0.1}}, fields=())


def test_a_measure_judged_monte_carlo_is_seeded_and_puts_the_lens_back():
    o = _airspaced()
    before = compensated_rms(o)
    table = {"thickness": {2: 0.05}, "element_decenter": 0.02, "irregularity": 0.5}
    a = monte_carlo_measure(o, table, 4, 7, compensated_rms, distribution="uniform")
    b = monte_carlo_measure(o, table, 4, 7, compensated_rms, distribution="uniform")
    assert a["values"] == b["values"] and a["draws"] == b["draws"]
    assert a["nominal"] == pytest.approx(before, abs=1e-12) and compensated_rms(o) == pytest.approx(before, abs=1e-12)
    assert all(c == pytest.approx(v - a["nominal"]) for c, v in zip(a["changes"], a["values"]))
    with pytest.raises(ValueError, match="two trials"):
        monte_carlo_measure(o, table, 1, 7, compensated_rms)


def test_the_measures_take_out_the_focus():
    o = _singlet()
    o.updater.image_solve()
    gap = o.surfaces.num_surfaces - 2
    t0 = float(o.surfaces.surfaces[gap].thickness)
    w020 = 0.2 / (8 * 10.0 ** 2) / (D_LINE_UM * 1e-3)                  # a defocus of 0.2 mm at F/10, in waves

    def rms_at(dz, focus):
        o.updater.set_thickness(t0 + dz, gap)
        return compensated_rms(o, samples=48, focus=focus)
    with_focus = [rms_at(dz, True) for dz in (-0.2, 0.0, 0.2)]
    assert max(with_focus) - min(with_focus) < 2e-3                    # the focus taken out
    var = [rms_at(dz, False) ** 2 for dz in (-0.2, 0.0, 0.2)]
    assert (var[0] + var[2] - 2 * var[1]) / 2 == pytest.approx(w020 ** 2 / 12, rel=0.03)  # a defocus's variance
    o.updater.set_thickness(t0 + 0.2, gap)
    start = mtf_at_best_focus(o, frequency=20.0, num_rays=64)[0]
    assert float(o.surfaces.surfaces[gap].thickness) == pytest.approx(t0 + 0.2)          # the image put back
    o.updater.set_thickness(t0, gap)
    assert start == pytest.approx(mtf_at_best_focus(o, frequency=20.0, num_rays=64)[0], abs=0.02)
    with pytest.raises(ValueError, match="azimuth"):
        mtf_at_best_focus(o, frequency=20.0, azimuth="radial")

