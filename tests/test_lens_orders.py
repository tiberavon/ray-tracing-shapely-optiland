"""
Python-specific module: test lens orders -- aberrations by order fitted to real rays, the stop shift, the astigmatic foci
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
order_coefficients, third_order_sums, natural_stop, stop_shifted, astigmatic_foci
===============================================================================
Made-up lenses: a BK7 meniscus and a glass block with its image inside.
- The fitted third order is Optiland's sums; the fit's residual and spread are
  small; moving the image plane changes no coefficient.
- The stop-shift equations give the sums of the lens with its stop moved, to
  rounding, and the natural stop has no coma.
- The block's foci: with the stop at the centre of curvature the two foci are
  one; with the stop at the surface the tangential is three times as far from
  the Petzval focus as the sagittal, near the axis. Optiland's field curves
  read the same foci: the image surface has the glass behind it.
===============================================================================
"""
import math

import numpy as np
import pytest

from ray_tracing_shapely_optiland.imaging import prescription_optic
from ray_tracing_shapely_optiland.lens_orders import (THIRD, astigmatic_foci, natural_stop, order_coefficients,
                                                      stop_shifted, third_order_sums)

pytestmark = pytest.mark.filterwarnings("ignore")

INF = math.inf
BK7 = ("N-BK7", "schott")
W = 0.5876
COLOURS = [0.4861, W, 0.6563]


def _focused(o):
    y, u = (np.ravel(np.asarray(a, float)) for a in o.paraxial.marginal_ray())
    o.set_thickness(float(-y[-2] / u[-2]), o.surfaces.num_surfaces - 2)
    return o


def _meniscus(stop_distance=0.0, back=80.0):
    rows = ([(INF, stop_distance, None)] if stop_distance else []) + [(45.0, 6.0, BK7), (160.0, back, None)]
    return prescription_optic(rows, epd=16.0, field_angles_deg=(0.0, 12.0), wavelengths_um=COLOURS, primary_um=W,
                              stop=1)


def test_the_fitted_third_order_is_optilands_and_settled():
    o = _focused(_meniscus())
    fit = order_coefficients(o)
    sums = third_order_sums(o)
    for name in THIRD:
        assert fit.coefficients[name] == pytest.approx(sums[name], abs=1e-6), name
    assert max(fit.residual_rms.values()) < 1e-10
    assert max(fit.spread.values()) < 1e-4
    assert fit.paraxial_height == pytest.approx(o.paraxial.f2() * math.tan(math.radians(12.0)), rel=1e-6)


def test_moving_the_image_plane_changes_no_coefficient():
    near = order_coefficients(_focused(_meniscus()))
    far = order_coefficients(_meniscus(back=95.0))
    for name, value in near.coefficients.items():
        assert far.coefficients[name] == pytest.approx(value, abs=1e-8), name


def test_the_stop_shift_equations_give_the_lens_with_its_stop_moved():
    at_lens = third_order_sums(_focused(_meniscus()))
    for d in (8.0, 30.0):
        moved = _focused(_meniscus(stop_distance=d))
        ybar = float(np.ravel(np.asarray(moved.paraxial.chief_ray()[0], float))[2])
        y = float(np.ravel(np.asarray(moved.paraxial.marginal_ray()[0], float))[2])
        predicted, got = stop_shifted(at_lens, ybar / y), third_order_sums(moved)
        for name in ("SA3", "TCO", "TAS", "SAG", "PTZ", "DIS", "AXC", "LAC"):
            assert got[name] == pytest.approx(predicted[name], abs=1e-12), (d, name)
    Q = natural_stop(at_lens)
    assert stop_shifted(at_lens, Q)["TCO"] == pytest.approx(0.0, abs=1e-14)


def test_natural_stop_and_order_coefficients_refuse_what_they_cannot_do():
    with pytest.raises(ValueError, match="no spherical aberration"):
        natural_stop({"SA3": 0.0, "TCO": 0.1, "TAS": 0.0, "SAG": 0.0, "PTZ": 0.0, "DIS": 0.0})
    o = _focused(_meniscus())
    with pytest.raises(ValueError, match="scale"):
        order_coefficients(o, scale=0.0)
    with pytest.raises(ValueError, match="degree"):
        order_coefficients(o, degree=8)
    on_axis = prescription_optic([(45.0, 6.0, BK7), (160.0, 80.0, None)], epd=16.0, field_angles_deg=(0.0,),
                                 wavelengths_um=[W], primary_um=W, stop=1)
    with pytest.raises(ValueError, match="no field"):
        order_coefficients(on_axis)


def _block(stop_at_centre):
    """A BK7 block, its first face R 80, its image (the paraxial focus) inside the glass."""
    o = prescription_optic([(80.0, 80.0, BK7), (INF, 100.0, BK7)], epd=12.0, field_angles_deg=(0.0, 20.0),
                           wavelengths_um=[W], primary_um=W, stop=2 if stop_at_centre else 1)
    return _focused(o)


def test_the_blocks_foci_are_one_at_the_centre_and_three_to_one_at_the_surface():
    small = math.tan(math.radians(2.0)) / math.tan(math.radians(20.0))
    t_c, s_c = astigmatic_foci(_block(True), small)
    assert t_c == pytest.approx(s_c, rel=1e-3)          # the rays 1e-3 off the chief ray see some spherical
    t_s, s_s = astigmatic_foci(_block(False), small)
    assert (t_s - t_c) / (s_s - s_c) == pytest.approx(3.0, rel=0.01)
    t_far, s_far = astigmatic_foci(_block(True), 1.0)
    assert t_far == pytest.approx(s_far, rel=1e-3) and t_far < 20 * t_c < 0
    with pytest.raises(ValueError, match="delta"):
        astigmatic_foci(_block(True), 0.5, delta=0.0)


def test_optilands_field_curves_on_an_image_in_glass_are_the_foci():
    from optiland.analysis import FieldCurvature
    o = _block(False)
    assert o.surfaces.surfaces[-1].material_post.n(W) == pytest.approx(o.surfaces.surfaces[-2].material_post.n(W))
    curves = FieldCurvature(o, wavelengths=[W], num_points=5)
    tangential, sagittal = (np.ravel(np.asarray(a, float)) for a in curves.data[0])
    for i, h in enumerate(np.linspace(0.0, 1.0, 5)[1:], start=1):
        field = math.tan(math.radians(20.0 * h)) / math.tan(math.radians(20.0))   # Optiland's field is linear in angle
        t, s = astigmatic_foci(o, field)
        assert tangential[i] == pytest.approx(t, rel=2e-3) and sagittal[i] == pytest.approx(s, rel=2e-3)
