"""
Python-specific module: test lens miniature -- a phone lens in Optiland, its sensor specification, moulding and thermal checks: functional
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
lens_miniature
===============================================================================
A two-element plastic lens made up here (an aspheric E48R positive, an OKP4 negative; not a book's lens): its
prescription read back, a radius solved for the focal length, the moulding profile against the core's from the
same numbers, the thermal focus shift by two routes, the highest Nyquist frequency it serves, and the refusals.
"""
import copy
import math
import warnings

import pytest

pytest.importorskip("optiland")

from ray_tracing_shapely.optical_elements.imaging.miniature import (  # noqa: E402
    ONE_THIRD_INCH, conic_sag, plastic, thickness_profile)
from ray_tracing_shapely_optiland.lens_miniature import (  # noqa: E402
    SensorSpecification, aspheric_optic, chief_ray_angle_deg, element_profiles, evaluate_sensor, focal_length,
    focus_distance, highest_nyquist, molded_measures, molded_review, moulding_check, plastic_material,
    set_radius_for_focal_length, thermal_focus_shift, total_track)
from ray_tracing_shapely.optical_elements.manufacturing.sourced import Override  # noqa: E402
from ray_tracing_shapely_optiland.lens_design import D_LINE_UM  # noqa: E402

WAVES = (0.4861, 0.5876, 0.6563)


def _rows(back=3.4187, edge_cut=None):
    E, O = plastic_material("E48R"), plastic_material("OKP4")
    return [(math.inf, 0.0, None), (2.2, 1.0, E, -0.5, -0.004), (-5.0, 0.35, None),
            (-3.0, 0.45, O, 0.0, 0.01), (-30.0, back, None)]


def _lens(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return aspheric_optic(_rows(**kw), epd=1.2, field_angles_deg=(0.0, 14.0, 20.0), wavelengths_um=WAVES)


def test_a_prescription_read_back_and_a_radius_solved_for_the_focal_length():
    o = _lens()
    g = o.surfaces.surfaces[2].geometry
    assert float(g.k) == -0.5 and float(g.coefficients[1]) == -0.004
    assert total_track(o) == pytest.approx(0.0 + 1.0 + 0.35 + 0.45 + 3.4187)
    r = set_radius_for_focal_length(o, 2, 5.0, (1.8, 2.8))
    assert focal_length(o) == pytest.approx(5.0, abs=1e-8) and float(o.surfaces.surfaces[2].geometry.radius) == r
    work = copy.deepcopy(o)
    work.updater.image_solve()
    assert focus_distance(o) == pytest.approx(float(work.surfaces.surfaces[5].thickness), abs=1e-9)
    assert 0.0 < chief_ray_angle_deg(o) < 30.0
    with pytest.raises(ValueError, match="not reached"):
        set_radius_for_focal_length(o, 2, 50.0, (1.8, 2.8))


def test_the_moulding_profile_is_the_cores_from_the_same_numbers():
    o = _lens()
    e = element_profiles(o)
    assert [x["element"] for x in e] == [1, 2]
    p1 = e[0]["profile"]
    core = thickness_profile(1.0, (1 / 2.2, -0.5, -0.004), (-1 / 5.0, 0.0, 0.0), p1.height)
    assert p1.edge == pytest.approx(core.edge, rel=1e-12) and p1.shape == "positive"
    assert e[1]["profile"].shape == "negative"
    assert all(r["ok"] for r in moulding_check(o))
    tight = moulding_check(o, thresholds={"LENS_POSITIVE_RATIO": Override(1.1, "1", "a strict moulder")})
    assert [r["ok"] for r in tight if r["rule"] == "LENS_POSITIVE_RATIO"] == [False]


def test_each_element_reviewed_by_every_manufacturing_rule():
    o = _lens()
    m = molded_measures(o, 1, "E48R", volume=1e5)
    p = element_profiles(o)[0]["profile"]
    assert m.profile == p and m.wall_mm == p.thickest and m.wall_ratio == pytest.approx(p.thickest / p.thinnest)
    assert m.material.key == "COP" and m.material.n_d == pytest.approx(1.531) and m.diameter_mm == 2 * p.height
    reviews = molded_review(o, ["E48R", "OKP4"])
    assert len(reviews) == 2 and all("LENS_POSITIVE_RATIO" in {r.id for r in d.rules} for d in reviews)
    assert "HIGH_WATER_ABS" in {f.rule for f in reviews[1].findings}  # O-PET's 0.15 %
    assert "HIGH_WATER_ABS" not in {f.rule for f in reviews[0].findings}  # COP's < 0.01 %
    with pytest.raises(ValueError, match="one plastic per"):
        molded_review(o, ["E48R"])
    with pytest.raises(ValueError, match="no moulded element 3"):
        molded_measures(o, 3)


def test_the_thermal_focus_shift_by_eq_7_17_and_by_optiland():
    o = _lens()
    g = [plastic("E48R").gamma, plastic("OKP4").gamma]
    t = thermal_focus_shift(o, g, 40.0)
    assert t["optiland"] > 0.0 and t["eq_7_17"] > 0.0  # the plastics lose power when warm: focus moves out
    assert t["eq_7_17"] == pytest.approx(t["optiland"], rel=0.1)
    assert thermal_focus_shift(o, [0.0, 0.0], 40.0)["optiland"] == 0.0
    with pytest.raises(ValueError, match="one opto-thermal"):
        thermal_focus_shift(o, g[:1], 40.0)


def test_the_sensor_specification_and_the_highest_nyquist_it_serves():
    o = _lens()  # made up and corrected on axis only: the targets are read there
    best = highest_nyquist(o, fields=(0.0,), steps=200)
    assert best["nyquist"] > 50.0 and best["binding"].startswith("field 0")

    def spec(pixel_um):
        return SensorSpecification("made up", focal_length(o), 4.2, ONE_THIRD_INCH.with_pixel(pixel_um),
                                   cra_max_deg=30.0, telephoto_max=1.0, ri_min=0.3, distortion_max_pct=3.0,
                                   mtf_fields=(0.0,))

    def mtf_ok(pixel_um):
        return [r["ok"] for r in evaluate_sensor(o, spec(pixel_um)) if r["item"].startswith("MTF")]

    assert len(mtf_ok(best["pixel_um"])) == 3
    assert all(mtf_ok(best["pixel_um"] * 1.02))  # a slightly larger pixel: all met
    assert not all(mtf_ok(best["pixel_um"] * 0.9))  # a finer one: the binding cell fails
    rows = {r["item"]: r for r in evaluate_sensor(o, spec(3.0), mtf=False)}
    assert rows["telephoto ratio"]["value"] == pytest.approx(total_track(o) / focal_length(o))
    assert rows["telephoto ratio"]["ok"] is (total_track(o) / focal_length(o) <= 1.0)
    assert rows["half field (°), at least the sensor's diagonal"]["ok"] is (20.0 >= spec(3.0).half_field_deg)


def test_plastics_from_the_table_and_from_optilands_catalogue_and_the_refusals():
    table, cat = plastic_material("E48R"), plastic_material("E48R", "catalogue")
    assert float(cat.n(D_LINE_UM)[0]) == pytest.approx(plastic("E48R").n_d, abs=1e-3)
    assert float(table.n(D_LINE_UM)[0]) == pytest.approx(plastic("E48R").n_d, abs=1e-9)
    with pytest.raises(ValueError, match="source='table'"):
        plastic_material("OKP4", "catalogue")
    with pytest.raises(ValueError, match="source is one of"):
        plastic_material("E48R", "vendor")
    with pytest.raises(ValueError, match="row 1"):
        aspheric_optic([(1.0, 1.0)], epd=1.0, field_angles_deg=(0.0,), wavelengths_um=WAVES)
    with pytest.raises(ValueError, match="field angle"):
        aspheric_optic(_rows(), epd=1.0, field_angles_deg=(), wavelengths_um=WAVES)
    assert conic_sag(0.0, 0.0, 1.0) == 0.0
