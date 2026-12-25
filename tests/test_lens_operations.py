"""
Python-specific module: test lens operations -- scale, reverse, split, bend and re-aim on an Optic; the merit by categories; their blocks and tools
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
lens_operations, merit_by_categories, the blocks and tools: functional checks
===============================================================================
On a made-up cemented doublet and two singlets: a scaled lens's wave
coefficients times k and its distortion unchanged; a lens at finite
conjugates turned round with its bundle run backwards keeps its spherical
aberration, astigmatism, field curvature and Petzval sum (the odd field terms
change sign: the field is measured from the other side); a split or bent
singlet keeps its focal length; re-aiming sets the pupil and fields; the merit
function by categories is the optimiser's; the blocks wire and the tools read.
===============================================================================
"""
import math

import pytest

from ray_tracing_shapely.analysis.agentic_tools import clear_context
from ray_tracing_shapely.blocks.types import BlockTypeError
from ray_tracing_shapely.graph import check_graph, template
from ray_tracing_shapely.optical_elements.imaging.operations import element_focal_length
from ray_tracing_shapely_optiland import lens_agentic, lens_design
from ray_tracing_shapely_optiland import lens_operations as lo
from ray_tracing_shapely_optiland.imaging import paraxial_summary, prescription_optic
from ray_tracing_shapely_optiland.lens_blocks import (Lens, bend_lens_element, lens_merit, reaim_lens, reverse_lens,
                                                      spectral_weights, split_lens_element)
from ray_tracing_shapely_optiland.lens_design import Specification

BK7, F2 = ("N-BK7", "schott"), ("F2", "schott")
SPEC = Specification("doublet", 100.0, 5.0, 3.0)
FCD = [0.4861327, 0.5875618, 0.6562725]


def _doublet():
    rows = [(61.07, 4.0, BK7), (-44.5, 2.5, F2), (-128.7, 92.0, None)]
    return prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 2.1, 3.0], wavelengths_um=FCD, stop=1)


def _singlets():
    rows = [(50.0, 5.0, BK7), (-80.0, 20.0, None), (40.0, 3.0, F2), (30.0, 40.0, None)]
    return prescription_optic(rows, epd=10.0, field_angles_deg=[0.0, 3.0], wavelengths_um=FCD, stop=1)


def _n_of(optic):
    from ray_tracing_shapely_optiland.imaging import _n_at
    return lambda m: 1.0 if m is None else _n_at(m, float(optic.primary_wavelength))


@pytest.fixture
def no_context():
    clear_context()
    yield
    clear_context()


def test_a_scaled_lens_has_its_aberrations_in_proportion_except_distortion():
    got = lo.operation_check(_doublet(), lo.scaled(_doublet(), 1.7), half_field_deg=3.0)["ratio"]
    for k in ("efl", "total_track", "W040", "W131", "W222", "W220", "W311"):
        assert got[k] == pytest.approx(1.7, rel=1e-9)
    assert got["fno"] == pytest.approx(1.0, rel=1e-9) and got["distortion_pct"] == pytest.approx(1.0, rel=1e-6)
    assert got["petzval_sum"] == pytest.approx(1 / 1.7, rel=1e-9)
    with pytest.raises(ValueError):
        lo.scaled(_doublet(), -1.0)


def test_a_lens_turned_round_keeps_its_even_aberrations():
    rows = [(61.07, 4.0, BK7), (-44.5, 2.5, F2), (-128.7, 170.0, None)]
    finite = prescription_optic(rows, epd=15.0, field_heights=[0.0, 5.0, 10.0], wavelengths_um=[0.5875618], stop=1,
                                object_distance=300.0)
    finite.updater.image_solve()
    check = lo.operation_check(finite, lo.reversed_lens(finite))
    a, b = check["before"], check["after"]
    for k in ("efl", "W040", "W222", "W220", "petzval_sum"):
        assert b[k] == pytest.approx(a[k], rel=1e-9)
    for k in ("W131", "W311"):                          # the field measured from the other side
        assert b[k] == pytest.approx(-a[k], rel=1e-9)
    twice = lo.reversed_lens(lo.reversed_lens(_doublet()))
    assert [r for r, _, _ in lo.optic_rows(twice)[0]] == pytest.approx([61.07, -44.5, -128.7])
    assert paraxial_summary(twice)["efl"] == pytest.approx(paraxial_summary(_doublet())["efl"], rel=1e-12)


def test_a_split_or_bent_singlet_keeps_its_focal_length():
    o = _singlets()
    rows, _, _ = lo.optic_rows(o)
    f = element_focal_length(rows, 0, 1, _n_of(o))
    split = lo.split_element(o, 1, share=0.6, gap=1.0)
    srows, stop, _ = lo.optic_rows(split)
    assert len(srows) == 6 and stop == 1 and element_focal_length(srows, 0, 3, _n_of(o)) == pytest.approx(f, rel=1e-9)
    bent = lo.bent_element(o, 1, 1.0)
    brows, _, _ = lo.optic_rows(bent)
    assert math.isinf(brows[1][0]) and element_focal_length(brows, 0, 1, _n_of(o)) == pytest.approx(f, rel=1e-9)
    assert paraxial_summary(bent)["bfd"] == pytest.approx(brows[-1][1], rel=1e-9)        # refocused
    with pytest.raises(ValueError):
        lo.split_element(_doublet(), 1)                                                # a cemented group
    with pytest.raises(ValueError):
        lo.bent_element(o, 3, 0.0)


def test_reaiming_sets_the_pupil_and_the_fields():
    optic, spec, timing = lo.reaimed(_doublet(), SPEC, half_field_deg=1.5, f_number=4.0, optimise=False)
    assert (spec.half_field_deg, spec.f_number, timing) == (1.5, 4.0, {})
    assert float(optic.aperture.value) == pytest.approx(25.0)
    assert [f.y for f in optic.fields.fields] == pytest.approx([0.0, 1.05, 1.5])
    with pytest.raises(ValueError):
        lo.reaimed(_doublet(), SPEC, half_field_deg=95.0, f_number=4.0)


def test_the_merit_by_categories_is_the_optimisers():
    optic = _doublet()
    by = lens_design.merit_by_categories(optic, SPEC, wavelength_weights=[0.2, 0.6, 0.2])
    cats = by["categories"]
    assert set(cats) == {"image quality", "packaging", "first order"} and cats["image quality"]["terms"] == 9
    efl = paraxial_summary(optic)["efl"]
    assert cats["first order"]["merit"] == pytest.approx(abs(efl - 100.0), rel=1e-9)
    num = sum(t["weight"] ** 2 * t["miss"] ** 2 for t in by["terms"])
    den = sum(t["weight"] ** 2 for t in by["terms"])
    assert by["merit"] == pytest.approx(math.sqrt(num / den), rel=1e-12)
    dropped = lens_design.merit_by_categories(optic, SPEC, wavelength_weights=[0.0, 1.0, 0.0])
    assert dropped["categories"]["image quality"]["terms"] == 3
    with pytest.raises(ValueError):
        lens_design.merit_by_categories(optic, SPEC, wavelength_weights=[1.0])


def test_the_blocks_and_the_template(no_context):
    lens = Lens(SPEC, _singlets(), [])
    assert reverse_lens(lens).steps[-1]["step"] == "reversed" and lens.steps == []
    assert len(lo.optic_rows(split_lens_element(lens, 1).optic)[0]) == 6
    assert bend_lens_element(lens, 1, 0.0).steps[-1]["step"] == "element 1 bent to shape 0"
    again = reaim_lens(lens, 2.0, 8.0, maxiter=0)
    assert (again.spec.half_field_deg, again.spec.f_number) == (2.0, 8.0) and lens.spec.f_number == 5.0
    assert lens_merit(lens)["merit"] > 0 and "first order" in lens_merit(lens)["categories"]
    w = spectral_weights([486.13, 587.56, 656.27])
    assert sum(w) == pytest.approx(1.0)
    for bad in (lambda: split_lens_element(Lens(SPEC, _doublet(), []), 1), lambda: spectral_weights([300.0]),
                lambda: reaim_lens(lens, 2.0, 0.0), lambda: lens_merit(lens, wavelength_weights=[1.0])):
        with pytest.raises(BlockTypeError):
            bad()
    assert check_graph(template("lens_adjust")) == ["spec", "construction", "eye", "optimised", "merit", "reaimed",
                                                    "metrics", "view"]
    lens_agentic.set_lens_context(Lens(SPEC, _doublet(), []))
    merit = lens_agentic.lens_merit()
    assert merit["status"] == "ok" and "first order" in merit["data"]["categories"]
    sampled = lens_agentic.lens_sampling(rel_tol=0.5)
    assert sampled["status"] == "ok" and sampled["data"]["settled_at"] == 3
    assert lens_agentic.lens_merit("nobody")["status"] == "error"
