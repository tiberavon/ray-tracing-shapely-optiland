"""
Python-specific module: test lens system -- pupil aberrations of an Optiland lens, and two lenses joined: functional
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
lens_system
===============================================================================
Two N-BK7 singlets made up here (not a book's lens), the stop between them:
the core's Seidel sums are Optiland's; the pupil coefficients by the exchanged
rays and by Table A2.1 agree; the exit pupil's colour shift is the rear
group's C̄_L. The lens given an external stop is telecentric in image space,
turned round it keeps its even coefficients and flips its odd ones, and a
relay of the two (meeting in collimated space, or at the image) has the sum
of their Seidel sums and the double-telecentric identities. Optiland's Seidel
sums read NaN for a lens that images to infinity; the core's do not. Mismatched joins
are refused with the mismatch named. The book's lenses and relays are in
`notebooks/46_lens_evaluation_and_systems/46_p4_pupils_and_systems`.
===============================================================================
"""
import math
import warnings

import pytest

from ray_tracing_shapely.optical_elements.imaging.pupils import seidel_sums
from ray_tracing_shapely_optiland.imaging import (C_LINE_UM, D_LINE_UM, F_LINE_UM, prescription_optic,
                                                  wave_coefficients)
from ray_tracing_shapely_optiland.lens_stress import paraxial_surfaces
from ray_tracing_shapely_optiland.lens_system import (JoinError, external_stop, join, optic_rows,
                                                      pupil_coefficients, pupil_colour, relative_illumination_13_6,
                                                      reversed_optic, seidel_waves)

warnings.simplefilter("ignore")
BK7 = ("N-BK7", "schott")
ROWS = [(40.0, 5.0, BK7), (-120.0, 8.0, None), (math.inf, 8.0, None), (60.0, 4.0, BK7), (-60.0, 40.0, None)]
FDC = [F_LINE_UM, D_LINE_UM, C_LINE_UM]
TERMS = ("W040", "W131", "W222", "W220", "W311")


def _lens(**kw):
    o = prescription_optic(ROWS, epd=10.0, field_angles_deg=[0.0, 5.0], wavelengths_um=FDC, primary_um=D_LINE_UM,
                           stop=3, **kw)
    o.updater.image_solve()
    return o


def test_the_cores_sums_are_optilands_and_the_two_routes_agree():
    o = _lens()
    surfaces, stop = paraxial_surfaces(o)
    mine = seidel_sums(surfaces).wave_coefficients(D_LINE_UM * 1e-3)
    theirs = wave_coefficients(o)
    for k in TERMS:
        assert mine[k] == pytest.approx(theirs[k], rel=1e-9, abs=1e-12)
    p = pupil_coefficients(o)
    for k, v in p["identities"].items():
        assert p["exchanged"][k] == pytest.approx(v, rel=1e-9, abs=1e-12)
    assert abs(p["exchanged"]["W131"]) > 1e-3
    assert 0.9 < relative_illumination_13_6(o, 1.0) < 1.0


def test_the_exit_pupils_colour_is_the_rear_groups():
    c = pupil_colour(_lens(), F_LINE_UM, C_LINE_UM)
    assert c["shift"] == pytest.approx(c["predicted"], rel=0.03)   # F-C, linearised: within a few per cent
    assert abs(c["C_L"] - c["C_L_rear"]) > 1e-6                       # the whole lens's is not the rear's


def test_external_stop_and_reversal():
    t = external_stop(_lens())
    p = pupil_coefficients(t)
    assert abs(p["slopes"]["ubar_prime"]) < 1e-9                      # telecentric in image space
    rows, stop = optic_rows(t)
    assert stop == 1 and math.isinf(rows[0][0]) and rows[0][2] is None
    r = reversed_optic(t)
    assert r.obj_space_telecentric
    wt, wr = seidel_waves(t), seidel_waves(r)                         # r images to infinity: Optiland's read NaN
    assert math.isnan(wave_coefficients(r)["W040"])
    for k in TERMS:
        assert wt[k] == pytest.approx(wave_coefficients(t)[k], rel=1e-9)
    for k in ("W040", "W222", "W220"):
        assert wr[k] == pytest.approx(wt[k], rel=1e-9)
    for k in ("W131", "W311"):
        assert wr[k] == pytest.approx(-wt[k], rel=1e-9)


@pytest.mark.parametrize("order", ["collimated", "at the image"])
def test_a_relay_has_the_sum_of_its_parts(order):
    t = external_stop(_lens())
    r = reversed_optic(t)
    first, second = (r, t) if order == "collimated" else (t, r)
    joined = join(first, second)
    wj, w1, w2 = wave_coefficients(joined), seidel_waves(first), seidel_waves(second)
    for k in TERMS:
        assert wj[k] == pytest.approx(w1[k] + w2[k], rel=1e-9, abs=1e-9)
    if order == "collimated":                                         # telecentric on both sides
        p = pupil_coefficients(joined)
        assert abs(p["slopes"]["ubar"]) < 1e-9 and abs(p["slopes"]["ubar_prime"]) < 1e-9
        for bar, image in (("W222", "W222"), ("W220", "W220"), ("W131", "W311")):
            assert p["exchanged"][bar] == pytest.approx(p["image"][image], rel=1e-9, abs=1e-9)


def test_mismatched_joins_are_refused():
    t = external_stop(_lens())
    r = reversed_optic(t)
    with pytest.raises(JoinError, match="the image is not the object"):
        join(t, _lens())
    wide = external_stop(prescription_optic(ROWS, epd=12.0, field_angles_deg=[0.0, 5.0], wavelengths_um=FDC,
                                            primary_um=D_LINE_UM, stop=3))
    with pytest.raises(JoinError, match="the beam's radius"):
        join(r, wide)
    wider_field = external_stop(prescription_optic(ROWS, epd=10.0, field_angles_deg=[0.0, 6.0], wavelengths_um=FDC,
                                                   primary_um=D_LINE_UM, stop=3))
    with pytest.raises(JoinError, match="the field"):
        join(r, wider_field)
    with pytest.raises(ValueError, match="object at infinity"):
        external_stop(r)
