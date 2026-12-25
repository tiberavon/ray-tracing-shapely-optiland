"""
Python-specific module: test lens radiometry -- the relative illumination by the 3D trace, by Optiland and by cos^4 with the vignetting; the pupil area passed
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
chief_ray_heights, pupil_area_share, covering_beam, power_3d, relative_illumination_routes
===============================================================================
A made-up lens: a stop 5 mm before an N-BK7 biconvex singlet, F/10, 10 deg.
- Unvignetted, its pupil passes all its area at every field; a rim smaller
  than the bundle cuts it at the edge of the field first.
- The 3D route is Sasian's eq. 13.6 (the chief ray's slope and the pupil
  coma) within its noise, and cos^4 within a few per cent; the 3D trace's
  transmission is the Fresnel product of the two faces. (Optiland's
  RelativeIllumination reads 1.017 at 10 deg on this lens, against 0.96 by
  both; on the double Gauss of the notebook it agrees.)
- Bad inputs are refused.
===============================================================================
"""
import math

import pytest

from ray_tracing_shapely.optical_elements.imaging.radiometry import uncoated_transmission
from ray_tracing_shapely_optiland.imaging import prescription_optic
from ray_tracing_shapely_optiland.lens_system import relative_illumination_13_6
from ray_tracing_shapely_optiland.lens_radiometry import (chief_ray_heights, covering_beam, power_3d,
                                                          pupil_area_share, relative_illumination_routes)

pytestmark = pytest.mark.filterwarnings("ignore")

BK7 = ("N-BK7", "schott")
RADII = [3.0, 12.0, 12.0]                       # the stop's opening is the pupil (in air, in front)


def _singlet(**kw):
    o = prescription_optic([(math.inf, 5.0, None), (60.0, 4.0, BK7), (-60.0, 55.0, None)], epd=6.0,
                           field_angles_deg=(0.0, 10.0), wavelengths_um=(0.5876,), stop=1, **kw)
    o.image_solve()
    return o


def test_the_pupil_area_passed_unvignetted_and_cut_by_a_rim():
    o = _singlet()
    full = pupil_area_share(o, RADII, [0.0, 5.0, 10.0])
    assert full == pytest.approx([1.0, 1.0, 1.0], abs=0.01)
    cut = pupil_area_share(o, [3.0, 3.5, 12.0], [0.0, 5.0, 10.0])
    wide_stop = pupil_area_share(o, [5.0, 12.0, 12.0], [0.0])
    assert wide_stop[0] == pytest.approx((5.0 / 3.0) ** 2, rel=0.01)   # the radii's stop opening is what passes
    assert cut[0] == pytest.approx(1.0, abs=0.01) and cut[2] < cut[1] < 1.0
    h = chief_ray_heights(o, [0.0, 10.0])
    assert h[0] == pytest.approx(0.0, abs=1e-12) and h[1] > 0.0


def test_the_3d_route_is_sasians_closed_form_and_the_transmission_is_fresnels():
    o = _singlet()
    r = relative_illumination_routes(o, RADII, [0.0, 5.0, 10.0], rays=30_000)
    for k, H in enumerate((0.0, 0.5, 1.0)):
        s = r["trace_3d_sigma"][k]
        assert r["trace_3d"][k] == pytest.approx(relative_illumination_13_6(o, H), abs=3 * s + 5e-3)
        # unvignetted: cos^4 is within the pupil coma's and the distortion's few per cent
        assert abs(r["trace_3d"][k] - r["cos4_vignetting"][k]) <= 0.03
        assert r["trace_3d"][k] == pytest.approx(r["pupil_energy"][k], abs=3 * s + 5e-3)
    n = 1.5168
    assert r["transmission"] == pytest.approx(uncoated_transmission([1.0, n, 1.0]),
                                              abs=3 * r["transmission_sigma"] + 2e-3)
    p = power_3d(o, RADII, 0.0, rays=10_000)
    assert len(p["faces"]) == 2 and p["area"] == pytest.approx(p["power"] * p["beam_area"])


def test_the_beam_covers_a_stop_behind_the_glass():
    o = prescription_optic([(60.0, 4.0, BK7), (-60.0, 6.0, None), (math.inf, 50.0, None)], epd=6.0,
                           field_angles_deg=(0.0, 15.0), wavelengths_um=(0.5876,), stop=3)
    o.image_solve()
    radii = [12.0, 12.0, float(o.paraxial.EPD()) / 2.0 * 0.97]
    cover = covering_beam(o, radii, 15.0)
    assert cover["high"] > cover["low"] and cover["depth"] > 0.0
    aimed = power_3d(o, radii, 15.0, rays=20_000)
    wide = power_3d(o, radii, 15.0, beam_diameter=2.0 * float(o.paraxial.EPD()), rays=40_000)
    assert aimed["area"] == pytest.approx(wide["area"], abs=3 * math.hypot(aimed["sigma"] * aimed["beam_area"],
                                                                           wide["sigma"] * wide["beam_area"]))
    r = relative_illumination_routes(o, radii, [0.0, 15.0], rays=20_000)
    assert r["trace_3d"][1] == pytest.approx(r["pupil_energy"][1], abs=3 * r["trace_3d_sigma"][1] + 5e-3)


def test_refusals():
    o = _singlet()
    with pytest.raises(ValueError):
        pupil_area_share(o, RADII[:2], [0.0])
    with pytest.raises(ValueError):
        pupil_area_share(o, RADII, [0.0], grid=11)
    with pytest.raises(ValueError):
        relative_illumination_routes(o, RADII, [5.0, 10.0])
    with pytest.raises(ValueError):
        covering_beam(o, RADII, 5.0, grid=11)
    with pytest.raises(ValueError):
        chief_ray_heights(o, [12.0])
    finite = prescription_optic([(math.inf, 5.0, None), (60.0, 4.0, BK7), (-60.0, 120.0, None)], epd=6.0,
                                field_heights=(0.0, 5.0), wavelengths_um=(0.5876,), stop=1, object_distance=150.0)
    with pytest.raises(ValueError):
        pupil_area_share(finite, RADII, [0.0])
