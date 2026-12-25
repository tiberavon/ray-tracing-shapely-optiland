"""
Python-specific module: test imaging prescription -- a prescription as an Optic, its first order and wave coefficients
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
`imaging.prescription_optic` and what is read from it: functional
===============================================================================
A thick singlet's first order against the lensmaker's equation (exact), the
wave-coefficient sign rule, surfaces adding up to the total, Sweatt's index,
and the refusals. The book's printed lenses (Tables 2.9–2.11, 7.1, 7.3, 8.2)
are checked in `notebooks/45_imaging_lens_design/45_p1_wave_coefficients` and
`45_p1_book_prescriptions`.
===============================================================================
"""
import math

import numpy as np
import pytest
from optiland.materials import IdealMaterial

from ray_tracing_shapely_optiland.imaging import (
    D_LINE_UM, OPTILAND_TO_WAVE_SIGN, WAVE_TERMS, SweattMaterial, abbe_glass, paraxial_summary, prescription_optic,
    wave_coefficients, wave_coefficients_per_surface)


def test_a_thick_singlet_is_the_lensmakers_equation():
    n, r1, r2, t = 1.5, 60.0, -90.0, 6.0
    phi = (n - 1) * (1 / r1 - 1 / r2) + (n - 1) ** 2 * t / (n * r1 * r2)
    bfd = (1 - (n - 1) * t / (n * r1)) / phi
    s = paraxial_summary(prescription_optic([(r1, t, IdealMaterial(n)), (r2, 80.0, None)], epd=10.0,
                                            field_angles_deg=[0.0, 3.0], wavelengths_um=[D_LINE_UM]))
    assert s["efl"] == pytest.approx(1 / phi, rel=1e-12)
    assert s["bfd"] == pytest.approx(bfd, rel=1e-12)
    assert s["fno"] == pytest.approx(1 / phi / 10.0, rel=1e-12)


def test_the_sign_rule_and_the_surfaces_adding_up():
    lens = prescription_optic([(51.68, 5, ("N-BK7", "schott")), (math.inf, 96.7, None)], epd=20.0,
                              field_angles_deg=[0.0, 5.0], wavelengths_um=[D_LINE_UM])
    assert OPTILAND_TO_WAVE_SIGN == -1.0
    S_I = float(np.ravel(lens.aberrations.seidels())[0])
    W, per = wave_coefficients(lens), wave_coefficients_per_surface(lens)
    assert W["W040"] == pytest.approx(OPTILAND_TO_WAVE_SIGN * S_I / 8 / (D_LINE_UM * 1e-3), rel=1e-12)
    assert W["W040"] > 0   # an under-corrected positive lens, in the book's sign
    for term in WAVE_TERMS:
        assert math.fsum(per[term]) == pytest.approx(W[term], abs=1e-9)


def test_media_other_than_a_catalogue_glass():
    assert float(np.ravel(SweattMaterial().n(D_LINE_UM))[0]) == pytest.approx(1e4 * D_LINE_UM, rel=1e-15)
    glass = abbe_glass(1.63636, 35.34)
    assert float(np.ravel(glass.n(D_LINE_UM))[0]) == pytest.approx(1.63636, abs=1e-5)
    mirror = prescription_optic([(-200.0, -100.0, "mirror")], epd=20.0, field_angles_deg=[0.0], wavelengths_um=[0.55])
    # |R|/2; Optiland gives the focal length after a reflection the negative sign.
    assert abs(paraxial_summary(mirror)["efl"]) == pytest.approx(100.0, rel=1e-12)


@pytest.mark.parametrize("rows, match", [
    ([(50.0, 5, "N-BK7"), (math.inf, 95.0, None)], "with its catalogue"),
    ([(50.0, 5, ("F6", "schott")), (math.inf, 95.0, None)], "nearest is 'SF6'"),
    ([], "at least one surface")])
def test_refusals(rows, match):
    with pytest.raises(ValueError, match=match):
        prescription_optic(rows, epd=10.0, field_angles_deg=[0.0], wavelengths_um=[D_LINE_UM])
