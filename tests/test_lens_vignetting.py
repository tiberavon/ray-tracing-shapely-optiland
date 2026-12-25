"""
Python-specific module: test lens vignetting -- a lens's vignetting from its clear apertures, two ways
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
vignetting_factors, section_vignetting
===============================================================================
A made-up two-singlet lens with a stop between them, its clear apertures
smaller than its oblique bundle below the chief ray: Optiland's clipped rays
and the 2D section with the same apertures give the same factors, the bundle
is cut below and not above, the axial bundle only by the stop.
===============================================================================
"""
import math

import pytest

from ray_tracing_shapely_optiland.imaging import prescription_optic
from ray_tracing_shapely_optiland.lens_vignetting import (
    compare_vignetting,
    pupil_centre,
    vignetting_factors,
    with_apertures,
)

BK7 = ("N-BK7", "schott")
ROWS = [(40.0, 5.0, BK7), (-150.0, 8.0, None), (math.inf, 8.0, None), (150.0, 5.0, BK7), (-40.0, 40.0, None)]
RADII = [10.0, 10.0, 6.64, 9.0, 9.0]                    # the stop's as its axial rays reach it


def _lens():
    return prescription_optic(ROWS, epd=16.0, field_angles_deg=[0.0, 10.0, 15.0], stop=3,
                              wavelengths_um=(0.4861, 0.5876, 0.6563))


def test_both_routes_measure_the_same_cut_below_the_chief_ray():
    got = compare_vignetting(_lens(), RADII)
    assert got["routes_worst"] < 1e-4
    axis, edge = got["optiland"][0], got["optiland"][-1]
    assert abs(axis["VUY"]) < 0.01 and axis["VUY"] == pytest.approx(axis["VLY"], abs=1e-9)
    assert edge["VLY"] > 0.1 and edge["VUY"] < 0.0           # cut below; above, only the stop, the pupil aberrated
    assert edge["contiguous"]


def test_the_bundle_is_centred_on_the_ray_through_the_stop():
    lens = _lens()
    assert pupil_centre(lens, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert pupil_centre(lens, 1.0) != pytest.approx(0.0, abs=1e-4)
    row = vignetting_factors(lens, RADII, fields=[1.0])[0]
    assert row["pupil_centre"] == pytest.approx(pupil_centre(lens, 1.0), abs=1e-9)


def test_apertures_are_one_positive_radius_per_surface():
    with pytest.raises(ValueError, match="5 surfaces"):
        with_apertures(_lens(), RADII[:4])
    with pytest.raises(ValueError, match="positive"):
        with_apertures(_lens(), [10.0, 10.0, 0.0, 9.0, 9.0])
