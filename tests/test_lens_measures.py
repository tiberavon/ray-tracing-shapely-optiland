"""
Python-specific module: test lens measures -- fans, ring MTF and Conrady's D - D on an Optiland lens, each beside Optiland's own: functional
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
Lens measures: it works
===============================================================================
On a made-up triplet: the wavefront integrated from a fan is Optiland's
wavefront, sagittal and tangential, off axis; the ring MTF is Optiland's
geometric MTF; Conrady's D - D over a narrow band is Optiland's wavefront
difference; a fan along another axis is refused. Textbook lenses are read in
the notebook `notebooks/48_kidger_fundamental_optical_design/48_p3_aberrations_measured`.
===============================================================================
"""
import numpy as np
import pytest

from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic
from ray_tracing_shapely_optiland.lens_measures import (chromatic_opd_difference, conrady_fan, fan_wavefront,
                                                        ray_fan, ring_mtf)

R = [40.0, -300.0, -35.0, 42.0, 600.0, -32.0]
T = [4.0, 9.0, 2.0, 9.0, 4.5, 86.0]                        # near its best focus: the measures want a few waves
GLASS = [(1.62, 60.0), None, (1.60, 36.0), None, (1.62, 60.0), None]
W = (0.4861327, 0.5875618, 0.6562725)


@pytest.fixture(scope="module")
def triplet():
    rows = [(r, t, None if g is None else abbe_glass(*g)) for r, t, g in zip(R, T, GLASS)]
    op = prescription_optic(rows, epd=16.0, field_angles_deg=[0.0, 15.0], wavelengths_um=list(W),
                            primary_um=W[1], stop=4)
    op.paraxial.f2()                                       # fails loudly if the optic did not build
    return op


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_fan_integrates_to_optilands_wavefront(triplet, axis):
    f = fan_wavefront(triplet, 0.7, axis=axis, num=81)
    pv = np.ptp(f["optiland"])
    assert pv > 1e-4
    assert np.max(np.abs(f["integrated"] - f["optiland"])) < 0.03 * pv


def test_the_ring_mtf_is_optilands_geometric_mtf(triplet):
    from optiland.mtf import GeometricMTF
    fr = np.array([10.0, 20.0, 40.0])
    m = ring_mtf(triplet, 0.0, fr, rings=40)
    g = GeometricMTF(triplet, fields=[(0.0, 0.0)], num_rays=120, num_points=512, max_freq=60)
    ref = np.interp(fr, np.asarray(g.freq), np.asarray(g.mtf[0][0]))
    assert np.max(np.abs(m["tangential"] - ref)) < 0.02
    assert np.allclose(m["tangential"], m["sagittal"], atol=0.02)   # on axis


def test_conrady_is_optilands_difference_over_a_narrow_band(triplet):
    r = np.linspace(0.0, 1.0, 11)
    s, lo = W[1] - 0.01, W[1] + 0.01
    c = conrady_fan(triplet, 0.0, 0 * r, r, short_um=s, long_um=lo)
    o = chromatic_opd_difference(triplet, 0.0, 0 * r, r, short_um=s, long_um=lo)
    assert np.ptp(o) > 1e-5
    assert np.max(np.abs(c - o)) < 0.02 * np.ptp(o)


def test_a_fan_along_another_axis_is_refused(triplet):
    with pytest.raises(ValueError):
        ray_fan(triplet, 0.0, axis="z")
