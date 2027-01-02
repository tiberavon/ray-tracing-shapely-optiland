"""
Python-specific module: test lens stock -- a lens of catalogue parts in Optiland, its optimisation and the substitution loop: functional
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
lens_stock
===============================================================================
Made-up parts (no supplier's catalogue) and a made-up two-element lens: the prescription built from parts and read
back, a supplier's glass name through its alias, an element's focal length against the core's, a part fitted,
the optimisation lowering the wavefront with the focal length held, the substitution loop ending with every element
a part, the refusals, and the air kept out to the parts' rims.
"""
import math
import warnings

import pytest

pytest.importorskip("optiland")
pytest.importorskip("scipy")

from ray_tracing_shapely.optical_elements.imaging.stock import StockGlass, StockLens  # noqa: E402
from ray_tracing_shapely_optiland.catalogue import CatalogueError, index_at  # noqa: E402
from ray_tracing_shapely_optiland.lens_stock import (  # noqa: E402
    Custom, Placed, Stop, element_focal_length, fit_part, focal_length, index_of, optimise, rms_summary,
    stock_material, stock_optic, substitute, telecentricity_deg, wavefront_rms)

FdC = [0.4861327, 0.5875618, 0.6562725]
BK7 = StockGlass("N-BK7")
PCX = StockLens("Made-up", "PCX-50", (25.84, math.inf), (4.0,), (BK7,), 25.4)
PCX_B = StockLens("Made-up", "PCX-75", (38.76, math.inf), (3.5,), (BK7,), 25.4)
PCV = StockLens("Made-up", "PCV-100", (math.inf, 51.68), (2.0,), (BK7,), 25.4)


def _lens(first=None):
    first = first or Custom((26.0, math.inf), (4.0,), (BK7,), 2.0, label="front")
    return stock_optic([Stop(5.0), first, Custom((40.0, math.inf), (3.5,), (BK7,), 40.0, label="rear")],
                       epd=6.0, field_angles_deg=[0.0, 3.0], wavelengths_um=FdC)


def setup_module():
    warnings.simplefilter("ignore")


def test_a_lens_built_from_parts_reads_back():
    d = _lens(Placed(PCX, 2.0))
    o = d.optic
    assert [e.label for e in d.elements] == ["PCX-50", "rear"] and d.elements[0].fitted and d.custom == [1]
    assert (d.elements[0].first, d.elements[0].last) == (2, 3) and d.air == [1, 3, 5]
    assert float(o.surfaces[2].geometry.radius) == pytest.approx(25.84) and o.surfaces[1].is_stop
    n = index_at("N-BK7", 587.5618)
    assert element_focal_length(d, 0) == pytest.approx(PCX.focal_length_at([n]), rel=1e-9)
    assert element_focal_length(d, 0) == pytest.approx(25.84 / (n - 1), rel=1e-9)


def test_a_suppliers_glass_through_its_alias():
    assert stock_material(StockGlass("C79-80", "corning")).n(0.4)[0] == pytest.approx(index_at("Malitson", 400, "SiO2"))
    assert index_of(0.3)(StockGlass("CaF2", "any")) == pytest.approx(index_at("Malitson", 300, "CaF2"))
    with pytest.raises(CatalogueError, match="aliases"):
        stock_material(StockGlass("unobtainium"))


def test_fit_part_sets_the_element_and_the_wavefront_is_read():
    d = _lens()
    fit_part(d, 0, PCX_B.flipped())
    assert d.elements[0].part.part == "PCX-75" and d.elements[0].part.is_flipped
    assert float(d.optic.surfaces[2].geometry.radius) == math.inf
    assert float(d.optic.surfaces[3].geometry.radius) == pytest.approx(-38.76)
    w = wavefront_rms(d.optic, (0.0, 1.0))
    assert w.shape == (2, 3) and (w > 0).all()
    s = rms_summary(d.optic, (0.0, 1.0))
    assert s["max"] >= s["mean"] > 0 and len(s["by_field"]) == 2
    assert abs(telecentricity_deg(d.optic)) > 0.5                      # stop in front, not at the front focus
    with pytest.raises(ValueError, match="layers"):
        fit_part(d, 1, StockLens("x", "D", (30.0, -30.0, -90.0), (4.0, 2.0), (BK7, StockGlass("N-SF10"))))


def test_optimise_lowers_the_wavefront_holding_the_focal_length():
    d = _lens()
    f0 = focal_length(d.optic)
    out = optimise(d, fields=(0.0, 1.0), focal_length_target=f0, focal_length_weight=100.0, max_nfev=40)
    assert out["rms_after"] < out["rms_before"]
    assert out["focal_length"] == pytest.approx(f0, rel=2e-3)
    kinds = {(v["kind"], v["surface"]) for v in out["variables"]}
    assert kinds == {("air", 1), ("air", 3), ("air", 5), ("radius", 2), ("radius", 4)}  # plano faces stay plano
    assert all(v["value"] >= 0.2 for v in out["variables"] if v["kind"] == "air")


def test_substitution_ends_with_every_element_a_part():
    d = _lens()
    seen = []
    sf11 = StockLens("Made-up", "PCX-SF11-33", (26.0, math.inf), (4.0,), (StockGlass("N-SF11"),), 25.4)
    steps = substitute(d, [sf11, PCX, PCX_B, PCV], fields=(0.0, 1.0), max_nfev=15, on_step=seen.append)
    assert not d.custom and len(steps) == 2 and seen == steps
    assert steps[0]["element"] == 0 and steps[0]["part"] == "PCX-50"   # the stronger first, its nearest in its glass
    assert "PCX-SF11-33" not in steps[0]["tried"]
    for s in steps:                                                   # each part of its element's sign
        assert s["part_focal_length"] * s["element_focal_length"] > 0 and s["tried"] == [s["part"]]
    assert [e.part.part for e in d.elements] == [s["part"] for s in steps]
    with pytest.raises(ValueError, match="no part fits"):
        substitute(_lens(), [PCV], fields=(0.0,), max_nfev=5)
    with pytest.raises(ValueError, match="nothing to vary"):
        optimise(d, vary_air=False)


def test_refusals():
    with pytest.raises(ValueError, match="exactly one stop"):
        stock_optic([Stop(5.0), Placed(PCX, 40.0, stop=True)], epd=6.0, field_angles_deg=[0.0], wavelengths_um=FdC)
    with pytest.raises(ValueError, match="object heights"):
        stock_optic([Stop(5.0), Placed(PCX, 40.0)], epd=6.0, wavelengths_um=FdC, object_distance=100.0)
    with pytest.raises(ValueError, match="primary"):
        stock_optic([Stop(5.0), Placed(PCX, 40.0)], epd=6.0, field_angles_deg=[0.0], wavelengths_um=FdC,
                    primary_um=0.55)
    d = stock_optic([Placed(PCX, 50.0), Stop(50.0), Placed(PCX.flipped(), 50.0)], epd=6.0, wavelengths_um=FdC,
                    object_distance=50.0, object_heights=[0.0, 2.0])
    assert d.optic.object_surface.is_infinite is False


def test_the_rays_against_each_parts_clear_aperture():
    from ray_tracing_shapely_optiland.lens_stock import aperture_excess, ray_heights
    d = _lens(Placed(PCX, 2.0))
    h = ray_heights(d.optic)
    assert h[2] == pytest.approx(3.0 + 5.0 * math.tan(math.radians(3.0)), rel=0.05)  # marginal 3 + chief at 5 mm
    rows = aperture_excess(d, 0.9)
    assert [r["surface"] for r in rows] == [2, 3] and all(r["excess"] == 0.0 for r in rows)  # the custom rear skipped
    small = stock_optic([Stop(5.0), Placed(StockLens("Made-up", "PCX-small", PCX.radii, PCX.thicknesses, PCX.glasses, 4.0),
                                           40.0)], epd=6.0, field_angles_deg=[0.0, 3.0], wavelengths_um=FdC)
    over = aperture_excess(small, 0.9)
    assert over[0]["clear_semi"] == pytest.approx(1.8) and over[0]["excess"] > 1.0


def test_the_air_is_kept_out_to_the_rims_not_only_on_the_axis():
    from ray_tracing_shapely_optiland.lens_stock import air_clearance
    # two plano-concave parts, their hollow faces turned to each other 0.3 mm apart on the axis: their rims cross
    d = stock_optic([Stop(5.0), Placed(PCV, 0.3), Placed(PCV.flipped(), 40.0)], epd=6.0,
                    field_angles_deg=[0.0, 3.0], wavelengths_um=FdC)
    before = {c["surface"]: c for c in air_clearance(d)}
    k = d.elements[0].last
    assert before[k]["air"] < 0 and before[k]["semi"] == pytest.approx(12.7)
    out = optimise(d, fields=(0.0, 1.0), vary_curvatures=False, fixed_air=(1,), max_nfev=10)
    assert all(c["air"] >= 0.2 - 1e-9 for c in out["rim_air"])
