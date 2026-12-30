"""
Python-specific module: test lens collection -- a collection entry opened in Optiland and checked: functional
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
Lens collection: it works
===============================================================================
A formula glass becomes an Optiland material whose index is the formula's,
and reads back as the same medium. A made-up singlet of that glass, as a
collection entry, opens and its focal length is the thick-lens formula's; an
entry with no stated focal length, or one whose glass no catalogue holds, is
a check result, not a crash. Built into a folder, the collection answers the
agent's tools: its schema, a read-only query, and an entry opened as a lens
whose citation the lens database gives back. The bridge imports without the
source installed. A stock part's focal length is its glasses' at its design
wavelength, a crystal's included, and the stock list keeps the parts whose
focal length is the source's own trace. The whole collection is built, checked
and searched in the notebooks `51_p1_lens_collection_designs`,
`51_p2_lens_collection_search` and `51_p3_lens_collection_stock`.
===============================================================================
"""
import dataclasses
import json
import subprocess
import sys

import pytest

from ray_tracing_shapely.optical_elements.imaging.collection import CollectionEntry
from ray_tracing_shapely.optical_elements.imaging.prescription import LensPrescription, Medium, PrescriptionSurface
from ray_tracing_shapely_optiland.lens_collection import check_entry
from ray_tracing_shapely_optiland.lens_prescription import material_of, optic_of, prescription_of

D = 0.5875618
BK7 = Medium(glass="N-BK7", formula="sellmeier", coefficients=(1.03961212, 0.231792344, 1.01046945),
             terms=(0.00600069867, 0.0200179144, 103.560653))


def _entry(medium, stated_efl):
    lens = LensPrescription(surfaces=(PrescriptionSurface(), PrescriptionSurface(60.0, 6.0, medium),
                                      PrescriptionSurface(-80.0, 60.0)), stop=1, aperture=("stop_diameter", 10.0),
                            wavelengths_um=(0.4861327, D, 0.6562725), primary_um=D, field_angles_deg=(0.0, 5.0),
                            citation="made up")
    return CollectionEntry(id="lens-made-up", lens=lens, kind="camera_lens", title="a singlet", citation="made up",
                           licence="MIT", terms="", stated={"efl_mm": stated_efl})


def test_a_formula_glass_is_its_formula_in_optiland_and_reads_back():
    m = material_of(BK7)
    for w in (0.4861327, D, 0.6562725, 1.014):
        assert float(m.n(w)) == pytest.approx(BK7.index_at(w), abs=1e-12)
    back = prescription_of(optic_of(_entry(BK7, 1.0).lens))
    assert back.surfaces[1].medium == BK7


def test_the_check_opens_the_lens_and_finds_the_thick_lens_focal_length():
    n, r1, r2, t = BK7.index_at(D), 60.0, -80.0, 6.0
    efl = 1.0 / ((n - 1.0) * (1.0 / r1 - 1.0 / r2 + (n - 1.0) * t / (n * r1 * r2)))
    c = check_entry(_entry(BK7, efl))
    assert c["opened"] and c["efl_mm"] == pytest.approx(efl, rel=1e-12) and c["within_1pct"]
    assert check_entry(_entry(BK7, efl * 1.02))["within_1pct"] is False
    assert check_entry(_entry(BK7, None))["error"] == "the record states no focal length"
    bad = check_entry(_entry(Medium(glass="NO-SUCH-GLASS", catalogue="schott"), efl))
    assert bad["opened"] is False and bad["within_1pct"] is False and bad["error"]


@pytest.fixture
def collection(tmp_path, monkeypatch):
    """A built collection of one checked singlet and one refused record, as the default folder."""
    from ray_tracing_shapely.optical_elements.imaging import collection as core
    n, r1, r2, t = BK7.index_at(D), 60.0, -80.0, 6.0
    efl = 1.0 / ((n - 1.0) * (1.0 / r1 - 1.0 / r2 + (n - 1.0) * t / (n * r1 * r2)))
    e = _entry(BK7, efl)
    e = e.with_checks(check_entry(e))
    (tmp_path / "designs.jsonl").write_text(json.dumps(e.to_dict()) + "\n", encoding="utf-8")
    (tmp_path / "refused.jsonl").write_text(json.dumps({"id": "lens-zoom", "title": "a zoom", "code":
                                                        "several_configurations", "detail": "3 configurations"})
                                            + "\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"source": "os-optics-lens", "version": "0.4.0",
                                                        "checked": True}), encoding="utf-8")
    monkeypatch.setattr(core, "default_collection_dir", lambda version=None: tmp_path)
    return efl


def test_the_tools_find_a_design_and_open_it_as_a_lens_with_its_citation(collection):
    from ray_tracing_shapely.analysis.agentic_tools import clear_context
    from ray_tracing_shapely_optiland import lens_agentic
    from ray_tracing_shapely_optiland.lens_collection import (describe_collection_schema, open_collection_design,
                                                              query_collection)
    schema = describe_collection_schema()["data"]
    assert schema["built"] and schema["counts"]["designs"] == 1 and schema["counts"]["in_default_search"] == 1
    rows = query_collection("SELECT id, elements IS NULL, within_1pct FROM designs WHERE efl_mm BETWEEN 60 AND 70")["data"]
    assert rows["rows"] == [["lens-made-up", 1, 1]]
    assert query_collection("DELETE FROM designs")["status"] == "error"
    assert "SQL error" in query_collection("SELECT nothing FROM designs")["message"]
    clear_context()
    try:
        opened = open_collection_design("lens-made-up", name="singlet")
        assert opened["status"] == "ok" and opened["data"]["citation"] == "made up"
        assert opened["data"]["focal_length"] == pytest.approx(collection, rel=1e-9)
        assert "licence" in opened["data"]["patent_note"]
        assert opened["data"]["confirmed_by"] is None          # no second source compared it
        row = lens_agentic.query_lens("SELECT efl, citation FROM lens", "singlet")["data"]["rows"][0]
        assert row[0] == pytest.approx(collection, rel=1e-9) and row[1] == "made up"
        refused = open_collection_design("lens-zoom")
        assert refused["status"] == "error" and "several_configurations" in refused["message"]
    finally:
        clear_context()


def test_the_block_opens_an_entry_and_a_lens_without_a_source_has_no_citation(collection):
    from ray_tracing_shapely_optiland.lens_blocks import lens_from_prescription
    from ray_tracing_shapely_optiland.lens_collection import lens_from_collection, open_entry
    from ray_tracing_shapely_optiland.lens_db import LensDatabase
    out = lens_from_collection("lens-made-up")
    assert out["lens"].prescription.citation == out["prescription"].citation == "made up"
    assert out["entry"]["in_default_search"] and out["entry"]["licence"] == "MIT"
    lens, _ = open_entry("lens-made-up")
    changed = lens.copy()
    changed.steps.append({"step": "optimised"})
    assert changed.prescription.citation.startswith("Derived from a published design, changed since by: optimised.")
    assert changed.prescription.citation.endswith("The design: made up") and lens.prescription.citation == "made up"
    plain = lens_from_prescription(dataclasses.replace(_entry(BK7, 1.0).lens, citation=None), lens.spec)
    db = LensDatabase(plain.prescription, plain.spec)
    assert db.query("SELECT citation, primary_um FROM lens")["rows"] == [[None, D]]


def test_without_a_collection_the_tools_say_how_to_build_it(tmp_path, monkeypatch):
    from ray_tracing_shapely.optical_elements.imaging import collection as core
    from ray_tracing_shapely_optiland.lens_collection import (describe_collection_schema, open_collection_design,
                                                              query_collection)
    monkeypatch.setattr(core, "default_collection_dir", lambda version=None: tmp_path / "none")
    schema = describe_collection_schema()["data"]
    assert schema["built"] is False and "lens_collection build" in schema["how_to_build"]
    assert "[collection]" in query_collection("SELECT 1")["message"]
    assert open_collection_design("lens-a")["status"] == "error"


def test_the_bridge_imports_without_the_source():
    code = ("import sys; import ray_tracing_shapely_optiland.agentic, ray_tracing_shapely_optiland.blocks; "
            "print('os_optics_lens' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True
                          ).stdout.strip() == "False"


def test_the_stock_check_computes_each_part_at_its_design_wavelength(tmp_path):
    from ray_tracing_shapely.optical_elements.imaging.stock_sources import build_stock, load_stock
    from ray_tracing_shapely_optiland.lens_collection import check_stock
    from ray_tracing_shapely_optiland.lens_stock import index_of

    def record(part, glass, r, t, wavelength_nm, traced):
        return {"id": f"acme:{part}", "vendor": "acme", "part_number": part, "title": part, "category": "lens",
                "coating": {"kind": "uncoated"}, "offer": None,
                "lens": {"diameter_mm": 25.4, "efl_mm": round(traced), "design_wavelength_nm": wavelength_nm,
                         "surfaces": [{"radius_mm": r, "thickness_mm": t, "material": glass},
                                      {"radius_mm": None, "thickness_mm": 0.0, "material": "AIR"}]},
                "checks": {"prescription": {"passed": True, "efl_traced_mm": traced}}}

    def plano_convex_f(n, r, t):          # a plano-convex lens, curved face first: f = r / (n - 1), whatever t
        return r / (n - 1.0)
    from ray_tracing_shapely.optical_elements.imaging.stock import StockGlass
    n_bk7 = index_of(0.5876)(StockGlass("N-BK7"))
    n_znse = index_of(10.6)(StockGlass("ZNSE", "crystal"))
    assert n_znse == pytest.approx(2.4028, abs=2e-4)
    folder = tmp_path / "src" / "data" / "parts" / "acme"
    folder.mkdir(parents=True)
    rows = [record("BK", "N-BK7", 51.5, 3.6, 587.6, plano_convex_f(n_bk7, 51.5, 3.6)),
            record("ZN", "ZNSE", 140.0, 5.0, 10600.0, plano_convex_f(n_znse, 140.0, 5.0)),
            record("OFF", "N-BK7", 60.0, 3.0, 587.6, 1.05 * plano_convex_f(n_bk7, 60.0, 3.0))]
    for r in rows:
        (folder / f"{r['part_number']}.json").write_text(json.dumps(r), encoding="utf-8")
    build_stock(tmp_path / "src", tmp_path / "out", commit="test")
    m = check_stock(tmp_path / "out")
    assert (m["parts"], m["trace_agrees"], m["listed"]) == (3, 2, 2)
    assert sorted(p.part for p in load_stock(tmp_path / "out")) == ["BK", "ZN"]
