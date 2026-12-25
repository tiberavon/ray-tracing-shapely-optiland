"""
Python-specific module: test lens operating -- MTF through focus, the lens stopped down, used conjugates, distortion and OPD by field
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
through_focus_mtf, best_focus, mtf_curves, stopped_to, used_conjugates,
distortion_by_field, opd_by_field
===============================================================================
Made-up lenses: a cemented N-BK7/F2 doublet at infinity, and a symmetric
pair of N-BK7 singlets about a central stop at unit magnification.
- The best focus is the lens's: moving the image first moves the answer by
  as much; the image is put back.
- Stopped to F/16 the doublet's axial MTF is the aberration-free one.
- The symmetric pair at m = -1 has no distortion (the symmetry principle;
  the chief ray, aimed paraxially, misses the stop's centre by a hair);
  its working F-number is the core's F(1 - m/m_p), and the rule F(1 + |m|)
  equals it there, its pupils being equal.
- The OPD's RMS at one wavelength is `lens_evaluation.rms_wavefront`'s.
===============================================================================
"""
import math

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.imaging.layout import working_f_number
from ray_tracing_shapely_optiland.imaging import prescription_optic
from ray_tracing_shapely_optiland.lens_evaluation import rms_wavefront
from ray_tracing_shapely_optiland.lens_operating import (best_focus, distortion_by_field, mtf_curves, opd_by_field,
                                                         stopped_to, through_focus_mtf, used_conjugates)

pytestmark = pytest.mark.filterwarnings("ignore")

BK7, F2 = ("N-BK7", "schott"), ("F2", "schott")
W3 = (0.4861, 0.5876, 0.6563)


def _gap(o):
    s = o.surfaces.surfaces
    k = len(s) - 2
    return k, float(np.ravel(s[k + 1].geometry.cs.z)[0] - np.ravel(s[k].geometry.cs.z)[0])


def _doublet():
    o = prescription_optic([(30.0, 4.0, BK7), (-22.0, 2.0, F2), (-80.0, 45.0, None)], epd=10.0,
                           field_angles_deg=(0.0, 2.0), wavelengths_um=W3, primary_um=0.5876)
    o.image_solve()
    return o


def _symmetric(d):
    rows = [(40.0, 5.0, BK7), (-120.0, 8.0, None), (math.inf, 8.0, None), (120.0, 5.0, BK7), (-40.0, d, None)]
    return prescription_optic(rows, epd=8.0, field_heights=(0.0, 6.0), wavelengths_um=W3, primary_um=0.5876,
                              stop=3, object_distance=d)


def _unit_magnification():
    """The symmetric pair with its object and image distances equal and in focus: m = -1."""
    def miss(d):
        o = _symmetric(d)
        o.image_solve()
        return _gap(o)[1] - d
    a, b = 40.0, 80.0
    fa, fb = miss(a), miss(b)
    for _ in range(40):
        c = b - fb * (b - a) / (fb - fa)
        a, fa, b, fb = b, fb, c, miss(c)
        if abs(fb) < 1e-10:
            break
    return _symmetric(b)


def test_the_best_focus_is_the_lenses_and_the_image_is_put_back():
    o = _doublet()
    k, t0 = _gap(o)
    first = best_focus(o, frequency=40.0, span=0.2, points=7)
    assert _gap(o)[1] == pytest.approx(t0, abs=1e-12)
    o.updater.set_thickness(t0 + 0.05, k)
    moved = best_focus(o, frequency=40.0, span=0.2, points=7)
    assert moved["shift"] == pytest.approx(first["shift"] - 0.05, abs=0.01) and moved["inside"]
    sweep = through_focus_mtf(o, frequency=40.0, shifts=[-0.1, 0.0, 0.1])
    assert len(sweep["tangential"]) == 2 and len(sweep["tangential"][0]) == 3
    with pytest.raises(ValueError):
        through_focus_mtf(o, frequency=40.0, shifts=[])
    with pytest.raises(ValueError):
        best_focus(o, frequency=40.0, points=2)


def test_stopped_down_the_doublet_is_diffraction_limited_on_axis():
    o = _doublet()
    s = stopped_to(o, 16.0)
    assert float(s.paraxial.FNO()) == pytest.approx(16.0)
    assert float(o.paraxial.FNO()) == pytest.approx(o.paraxial.f2() / 10.0)      # the original is untouched
    c = mtf_curves(s, frequencies=[10.0, 40.0, 80.0])
    assert np.allclose(c["tangential"][0], c["limit"], atol=0.03)
    assert np.allclose(c["sagittal"][0], c["limit"], atol=0.03)
    with pytest.raises(ValueError):
        stopped_to(o, 0.0)


def test_a_symmetric_lens_at_unit_magnification_has_no_distortion_and_the_working_f_number_holds():
    o = _unit_magnification()
    u = used_conjugates(o)
    assert u["magnification"] == pytest.approx(-1.0, abs=1e-8)
    assert u["object_distance"] == pytest.approx(u["image_distance"], abs=1e-8)
    assert u["track"] == pytest.approx(2 * u["object_distance"] + u["overall_length"])
    assert u["pupil_magnification"] == pytest.approx(1.0, abs=1e-8)
    assert u["working_f_number"] == pytest.approx(working_f_number(
        u["f_number_infinity"], u["magnification"], pupil_magnification=u["pupil_magnification"]), rel=1e-8)
    assert u["simple_working_f_number"] == pytest.approx(u["working_f_number"], rel=1e-7)
    for r in distortion_by_field(o, [0.5, 1.0]):
        assert abs(r["percent"]) < 1e-3      # zero but for the chief ray's paraxial aiming (4e-5 %)
    with pytest.raises(ValueError):
        used_conjugates(_doublet())


def test_the_opd_rms_at_one_wavelength_is_the_evaluations():
    o = _doublet()
    for H in (0.0, 1.0):
        got = opd_by_field(o, [H], [0.5876], num_rays=48)[0]
        assert got["rms"] == pytest.approx(rms_wavefront(o, H, 0.5876, num_rays=48), rel=1e-6)
        assert got["pv"] >= got["max_abs"] >= got["rms"] > 0.0
