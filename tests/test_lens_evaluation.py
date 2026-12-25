"""
Python-specific module: test lens evaluation -- a lens's image measured by diffraction and by its wave coefficients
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
lens_evaluation; QualityTarget
===============================================================================
A slow singlet at its paraxial focus: the Strehl ratio from Optiland's FFT
point spread function and from the lens's wave coefficients agree, and so do
the real wavefront's RMS and the one its coefficients give; its MTF, nearly
the aberration-free one, follows eq. 9.10. The specification's image-quality
targets survive its JSON (a specification without them keeps the JSON it
had), are read into the design report, and a target that cannot be read is
refused when it is made.
===============================================================================
"""
import math
import warnings
from dataclasses import replace

import pytest

from ray_tracing_shapely.optical_elements.imaging import diffraction_mtf, wavefront_rms
from ray_tracing_shapely_optiland import lens_evaluation as LE
from ray_tracing_shapely_optiland.imaging import D_LINE_UM, prescription_optic, wave_coefficients
from ray_tracing_shapely_optiland.lens_design import DesignReport, QualityTarget, Specification, finish_report
from ray_tracing_shapely_optiland.starting_points import spec_from_dict, spec_to_dict

warnings.simplefilter("ignore")


def _singlet(epd):
    o = prescription_optic([(51.68, 4.0, ("N-BK7", "schott")), (math.inf, 97.0, None)], epd=epd,
                           field_angles_deg=[0.0, 1.0], wavelengths_um=[D_LINE_UM])
    o.updater.image_solve()
    return o


def test_the_strehl_ratio_by_diffraction_and_by_the_wave_coefficients_agree():
    for epd in (5.0, 10.0):                          # about 0.005 and 0.09 waves RMS
        o = _singlet(epd)
        assert LE.strehl_fft(o) == pytest.approx(LE.strehl_seidel(o), abs=0.01)
        W = {k: v for k, v in wave_coefficients(o).items() if k != "W220P"}
        assert LE.rms_wavefront(o) == pytest.approx(wavefront_rms(W, 0.0), rel=0.03, abs=1e-3)


def test_a_nearly_perfect_lens_has_the_diffraction_mtf():
    o = _singlet(5.0)
    lim = LE.diffraction_limit(o)
    assert lim["f_number"] == pytest.approx(20.0, rel=1e-6)
    m = LE.mtf_at(o, 0.0, [10.0, 40.0])
    for q, t, s in zip([10.0, 40.0], m["T"], m["S"]):
        assert t == pytest.approx(s, abs=1e-6)                                   # on axis, T = S
        assert t == pytest.approx(diffraction_mtf(q, lim["wavelength_um"], lim["f_number"]), abs=0.02)
    with pytest.raises(ValueError, match="outside the MTF's range"):
        LE.mtf_at(o, 0.0, [1e5])


def test_the_sine_condition_and_the_encircled_energy():
    o = _singlet(10.0)
    osc = [r["offence"] for r in LE.sine_condition(o)]
    assert all(0.0 < a < b for a, b in zip(osc, osc[1:]))                        # grows with the pupil, as ρ²
    assert osc[1] / osc[3] == pytest.approx(0.25, abs=0.01)
    assert 0.0 < LE.ee_radius_um(o, 0.0, 0.5) < LE.ee_radius_um(o, 0.0, 0.8)
    near = prescription_optic([(51.68, 4.0, ("N-BK7", "schott")), (math.inf, 97.0, None)], epd=1.0,
                              object_distance=500.0, field_heights=[0.0, 1.0], wavelengths_um=[D_LINE_UM])
    with pytest.raises(ValueError, match="at infinity"):
        LE.sine_condition(near)


def test_quality_targets_survive_the_json_and_reach_the_report():
    spec = Specification("singlet", 100.0, 10.0, 1.0, (D_LINE_UM,), D_LINE_UM)
    assert "quality" not in spec_to_dict(spec)                                   # the JSON it had
    spec = replace(spec, quality=(QualityTarget("strehl", 0.0, 0.7), QualityTarget("mtf", 0.0, 0.99, 40.0, "T"),
                                  QualityTarget("ee80", 1.0, 50.0)))
    assert spec_from_dict(spec_to_dict(spec)) == spec
    rep = finish_report(_singlet(10.0), DesignReport(spec=spec, construction={}))
    assert [q["ok"] for q in rep.quality] == [True, False, True]
    assert "Strehl ratio ≥ 0.7, field 0" in rep.to_markdown() and "**not met**" in rep.to_markdown()


@pytest.mark.parametrize("args, match", [
    (("contrast", 0.0, 0.5), "kind is one of"),
    (("mtf", 0.0, 0.5), "positive frequency"),
    (("mtf", 0.0, 0.5, 30.0, "X"), "direction is one of"),
    (("strehl", 0.0, 0.8, 30.0), "only an MTF target"),
    (("strehl", 1.5, 0.8), "normalised"),
    (("strehl", 0.0, 1.5), r"in \(0, 1\]"),
    (("ee80", 0.0, 0.0), "positive"),
])
def test_a_target_that_cannot_be_read_is_refused(args, match):
    with pytest.raises(ValueError, match=match):
        QualityTarget(*args)
