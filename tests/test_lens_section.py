"""
Python-specific module: test lens section -- an Optiland lens in the 2D scene, its 2D trace against Optiland's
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
section_of, compare_section
===============================================================================
The same meridional rays, traced by Optiland and in the 2D scene, meet the
image plane within the stated tolerance: a cemented doublet behind a stop of
its own, at the primary wavelength and another; a lens with a face all but
flat, laid flat in 2D; an element whose faces cross below its rays, cut and named; a
conic singlet; a two-mirror telescope, its central rays obscured.
===============================================================================
"""
import math

import pytest

from ray_tracing_shapely_optiland.imaging import C_LINE_UM, D_LINE_UM, F_LINE_UM, prescription_optic
from ray_tracing_shapely_optiland.lens_section import TOLERANCE_MM, clipped_elements, compare_section, section_of

BK7, F2 = ("N-BK7", "schott"), ("F2", "schott")
WAVES = dict(wavelengths_um=[F_LINE_UM, D_LINE_UM, C_LINE_UM], primary_um=D_LINE_UM)


def _doublet(back=-128.7):
    rows = [(math.inf, 5.0, None), (61.07, 4.0, BK7), (-44.5, 2.5, F2), (back, 95.0, None)]
    return prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 3.5, 5.0], stop=1, **WAVES)


def test_a_cemented_doublet_traces_alike_in_2d_and_in_optiland():
    optic = _doublet()
    sec = section_of(optic)
    assert sec.stop == 1 and sec.indices[0] == 1.0 and sec.indices[-1] == 1.0
    assert sec.indices[1] > 1.5 and sec.indices[2] > sec.indices[1]
    assert sec.semi_diameters[0] == pytest.approx(10.0, rel=1e-5)     # the stop: its rays' height, by a hair
    for w in (None, F_LINE_UM):
        got = compare_section(optic, wavelength_um=w)
        assert got["agree"] and got["rays"] == 15 and got["one_stopped"] == 0
        assert got["worst_mm"] < TOLERANCE_MM and got["flattened"] == []
        assert {row["Hy"] for row in got["table"]} == {0.0, 0.7, 1.0}


def test_a_face_all_but_flat_is_laid_flat_and_still_agrees():
    got = compare_section(_doublet(back=-5e8))
    assert got["flattened"] == [4] and got["agree"]


def test_a_conic_singlet_agrees_with_optiland():
    rows = [(50.0, 5.0, BK7, -1.0), (-50.0, 90.0, None)]
    optic = prescription_optic(rows, epd=10.0, field_angles_deg=[0.0, 2.0], stop=1, **WAVES)
    sec = section_of(optic)
    assert sec.conic(0) == -1.0 and sec.conic(1) == 0.0
    got = compare_section(optic)
    assert got["agree"] and got["worst_mm"] < TOLERANCE_MM


def test_a_two_mirror_telescope_agrees_and_its_central_rays_are_obscured():
    rows = [(-400.0, -140.0, "mirror", -1.05), (-120.0, 200.0, "mirror", -3.0)]   # made up, Cassegrain-like
    optic = prescription_optic(rows, epd=60.0, field_angles_deg=[0.0, 0.3], stop=1, **WAVES)
    sec = section_of(optic)
    assert sec.mirrors == (1, 2) and sec.hole(0) > 0.0
    assert [sec.direction(k) for k in (0, 1)] == [-1, 1]
    got = compare_section(optic)
    assert got["agree"] and got["obscured"] > 0


def test_an_element_cut_below_its_rays_is_named_and_does_not_agree():
    rows = [(25.0, 2.0, BK7), (-25.0, 60.0, None)]                   # its faces cross 9.3 mm from the axis
    optic = prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 2.0], stop=1, **WAVES)
    assert clipped_elements(optic) == ["E1"]
    sec = section_of(optic)
    assert sec.semi_diameters[0] < 10.0
    got = compare_section(optic)
    assert got["clipped"] == ["E1"] and not got["agree"]
