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
index at a wavelength; the block wired into a prism's n_prism; the refusals.
===============================================================================
"""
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
    (lambda: index_at("N-BK7", 3000.0), "outside its data")])
def test_refusals_name_the_reason(call, match):
    with pytest.raises(CatalogueError, match=match):
        call()
