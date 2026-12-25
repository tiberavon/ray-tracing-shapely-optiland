"""
Python-specific module: test catalogue -- a named catalogue glass from Optiland's catalogue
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
Catalogue glass from Optiland's catalogue
===============================================================================
Schott's datasheet values (n_d to 5 decimals, ν_d to 2) reproduced; the
index at a wavelength; the block wired into a prism's n_prism; the refusals,
among them an obsolete name that Optiland loads as another glass's data
(``F6`` in Schott's catalogue: SF6). A material for a band beyond the visible
is refused when its data set stops short of the band (Optiland's default
germanium), and a lens of such materials is optimised like any other.
===============================================================================
"""
import numpy as np
import pytest

from ray_tracing_shapely_optiland.catalogue import CatalogueError, catalogue_glass, catalogue_index, index_at


@pytest.mark.parametrize("name, n_d, nu_d", [
    ("N-BK7", 1.51680, 64.17), ("F2", 1.62004, 36.37), ("N-SF10", 1.72828, 28.53), ("N-SF11", 1.78472, 25.68),
    ("N-LAF34", 1.77250, 49.62)])
def test_schott_datasheet_values_reproduced(name, n_d, nu_d):
    g = catalogue_glass(name)
    assert g["n_d"] == pytest.approx(n_d, abs=5e-6)
    assert g["nu_d"] == pytest.approx(nu_d, abs=5e-3)
    assert g["catalog"] == "schott" and "schott" in g["source"]


def test_index_at_a_wavelength_falls_with_wavelength_and_meets_n_d_on_the_d_line():
    assert index_at("N-SF10", 587.5618) == pytest.approx(catalogue_glass("N-SF10")["n_d"], abs=1e-12)
    assert index_at("N-SF10", 450.0) > index_at("N-SF10", 587.5618) > index_at("N-SF10", 850.0)


def test_the_block_feeds_a_prism_its_index():
    from ray_tracing_shapely.graph.document import check_graph
    out = catalogue_index("N-SF10", "schott", 850.0)
    assert out["n"] == pytest.approx(index_at("N-SF10", 850.0), abs=0) and out["glass_data"]["name"] == "N-SF10"
    doc = {"graph_version": 1, "nodes": [
        {"id": "glass", "block": "catalogue_index", "inputs": {"glass": "N-SF10", "wavelength": "850 nm"}},
        {"id": "prism", "block": "CriticalRayRefractometerPrism",
         "inputs": {"n_prism": {"from": "glass.n"}, "n_target": 1.33, "ray_path_length": "20.0 mm"}}]}
    assert check_graph(doc) == ["glass", "prism"]


@pytest.mark.parametrize("call, match", [
    (lambda: catalogue_glass("N-BK8"), "no glass named 'N-BK8'|No matches"),
    (lambda: catalogue_glass("NOPE-1"), "No matches"),
    (lambda: index_at("N-BK7", 3000.0), "outside its data"),
    (lambda: catalogue_glass("F6"), "no glass named 'F6'; the nearest is 'SF6'"),
    (lambda: catalogue_glass("LAK33"), "no glass named 'LAK33'")])
def test_refusals_name_the_reason(call, match):
    with pytest.raises(CatalogueError, match=match):
        call()


def test_a_printed_glass_is_exact_at_its_printed_wavelengths_and_linear_between():
    from ray_tracing_shapely_optiland.catalogue import printed_glass
    glass = printed_glass("XF1", {0.6563: 1.70, 0.5876: 1.71, 0.4861: 1.73}, source="a made-up listing")
    for w, n in ((0.6563, 1.70), (0.5876, 1.71), (0.4861, 1.73)):
        assert float(glass.n(w)[0]) == pytest.approx(n, abs=1e-12)
    mid = 0.5 * (0.5876 + 0.4861)
    assert float(glass.n(mid)[0]) == pytest.approx(1.72, abs=1e-12)
    assert "printed: a made-up listing" in glass.name
    with pytest.raises(ValueError):
        glass.n(0.80)                                   # outside the printed points


@pytest.mark.parametrize("indices, source, match", [
    ({0.5876: 1.71}, "a listing", "at least two"),
    ({0.5876: 1.71, 0.4861: 0.9}, "a listing", "at least 1"),
    ({0.5876: 1.71, -0.4861: 1.72}, "a listing", "positive"),
    ({0.5876: 1.71, 0.4861: 1.72}, " ", "source"),
])
def test_a_printed_glass_refuses_what_it_cannot_hold(indices, source, match):
    from ray_tracing_shapely_optiland.catalogue import printed_glass
    with pytest.raises(CatalogueError, match=match):
        printed_glass("XF1", indices, source=source)


def test_a_band_material_is_refused_where_its_data_stops_short_of_the_band():
    from ray_tracing_shapely_optiland.catalogue import band_material
    with pytest.raises(CatalogueError, match=r"Ge/Aspnes.yml\): its data runs 0.2066-0.8266"):
        band_material("Ge", [8.0, 10.0, 12.0])               # Optiland's default data set stops in the near IR
    ge = band_material("Ge", [12.0, 8.0, 10.0], reference="Li-293K")
    n = [float(np.ravel(ge.n(w))[0]) for w in (8.0, 10.0, 12.0)]
    assert 4.0 < n[2] < n[1] < n[0] < 4.01                      # normal dispersion, near 4
    for call, match in ((lambda: band_material("Ge", [], reference="Li-293K"), "a band"),
                        (lambda: band_material("Ge", [10.0], reference="no such set"), "Ge:")):
        with pytest.raises(CatalogueError, match=match):
            call()


def test_a_lens_of_infrared_materials_is_optimised_as_any_other():
    # The optimiser tells air from glass by an index at 0.55 um, where an infrared material has no data.
    from ray_tracing_shapely_optiland.catalogue import printed_glass
    from ray_tracing_shapely_optiland.imaging import prescription_optic
    from ray_tracing_shapely_optiland.lens_design import Specification, optimise_rms
    glass = printed_glass("IR1", {8.0: 2.42, 10.0: 2.41, 12.0: 2.40}, source="a made-up table")
    lens = prescription_optic([(60.0, 5.0, glass), (90.0, 70.0, None)], epd=20.0, field_angles_deg=[0.0, 2.0],
                              wavelengths_um=[8.0, 10.0, 12.0], primary_um=10.0)
    spec = Specification("IR singlet", 80.0, 4.0, 2.0, wavelengths_um=(8.0, 10.0, 12.0), primary_um=10.0)
    optimise_rms(lens, spec, fields=(0.0, 1.0), rings=2, maxiter=40)
    assert float(np.ravel(lens.paraxial.f2())[0]) == pytest.approx(80.0, rel=1e-3)
