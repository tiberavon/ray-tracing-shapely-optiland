"""
Python-specific module: test lens afocal -- angular aberrations of an image at infinity by two routes, and the vergence: functional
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
Angular aberrations: it works
===============================================================================
On a made-up Galilean telescope with its stop at the eye: the direction
cosines and a perfect lens behind give the same angles; the vergence on the
axis is the paraxial marginal ray's own; the slopes' cubic term at small
apertures is the core's third order from the Seidel sums; a lens that Optiland
would trace backwards, and bad inputs, are refused. On a made-up beam expander:
its wavefront from a plane is a perfect lens's wavefront behind it, and its
sine-condition height is the paraxial one at a small aperture. Textbook telescopes,
eyepieces and a magnifier are read in the notebook
`notebooks/48_kidger_fundamental_optical_design/48_p7_eyepieces_and_afocal`.
===============================================================================
"""
import math

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.imaging import angular_aberrations, seidel_table
from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic
from ray_tracing_shapely_optiland.lens_afocal import (afocal_wavefront, angular_fan, perfect_lens_fan,
                                                      sine_condition_height, vergence)
from ray_tracing_shapely_optiland.lens_measures import opd_at

R = [60.0, -200.0, -40.0, 80.0, math.inf]
T = [4.0, 25.0, 2.0, 8.0]
N = [1.0, 1.5168, 1.0, 1.62, 1.0, 1.0]
V = [64.17, None, 36.37, None, None]


@pytest.fixture(scope="module")
def galilean():
    rows = [(R[k], T[k] if k < 4 else 0.0, None if N[k + 1] == 1.0 else abbe_glass(N[k + 1], V[k])) for k in range(5)]
    return prescription_optic(rows, epd=10.0, field_angles_deg=[0.0, 2.0], wavelengths_um=[0.4861, 0.5876, 0.6563],
                              primary_um=0.5876, stop=5)


def _paraxial(op):
    y, u = op.paraxial.marginal_ray()
    return float(np.ravel(y)[op.surfaces.stop_index]), float(np.ravel(u)[-1])


def test_two_routes_give_the_same_angles(galilean):
    for axis in ("y", "x"):
        a = angular_fan(galilean, 1.0, [-1.0, -0.5, 0.5, 1.0], axis=axis)
        b = perfect_lens_fan(galilean, 1.0, [-1.0, -0.5, 0.5, 1.0], axis=axis, focal_mm=500.0)
        assert np.all(a["passes"]) and np.max(np.abs(a["angle"])) > 1e-3
        assert np.max(np.abs(a["angle"] - b["angle"])) < 1e-12
        assert np.max(np.abs(a["slope"] - b["slope"])) < 1e-12


def test_the_vergence_and_the_third_order(galilean):
    y_p, u_p = _paraxial(galilean)
    assert vergence(galilean, 0.0) == pytest.approx(-1000.0 * u_p / y_p, rel=1e-4)
    assert vergence(galilean, 0.0, axis="x") == pytest.approx(vergence(galilean, 0.0), rel=1e-9)
    f = angular_fan(galilean, 0.0, np.linspace(0.02, 0.1, 15))
    h = f["height"]
    lin, cubic, _ = np.linalg.lstsq(np.vstack([h, h ** 3, h ** 5]).T, f["slope"], rcond=None)[0]
    assert lin == pytest.approx(u_p / y_p, rel=1e-9)
    c = [0.0 if math.isinf(r) else 1.0 / r for r in R]
    sums = seidel_table(c, T, N, 4, field=2.0, epd=10.0).sums
    third = angular_aberrations(sums, pupil_height=y_p, u_prime=u_p)
    assert cubic * y_p ** 3 == pytest.approx(third["spherical"], rel=1e-4)


def test_refusals(galilean):
    with pytest.raises(ValueError, match="section"):
        angular_fan(galilean, 0.0, [0.5], axis="z")
    with pytest.raises(ValueError, match="focal length"):
        perfect_lens_fan(galilean, 0.0, [0.5], focal_mm=0.0)
    # a single lens with its stop 80 mm behind: the entrance pupil is 133 mm in front, past the rays' start
    rows = [(51.68, 4.0, abbe_glass(1.5168, 64.17)), (-51.68, 80.0, None), (math.inf, 0.0, None)]
    far = prescription_optic(rows, epd=10.0, field_angles_deg=[0.0, 2.0], wavelengths_um=[0.5876], primary_um=0.5876,
                             stop=3)
    with pytest.raises(ValueError, match="backwards"):
        angular_fan(far, 0.0, [0.5])


def _expander(epd):
    from optiland.materials import IdealMaterial

    from ray_tracing_shapely.optical_elements.imaging import abcd_matrix
    g = IdealMaterial(n=1.5)
    # the last curvature that makes it afocal (the power is linear in it)
    power = lambda c4: abcd_matrix([-1 / 8.0, -1 / 30.0, 1 / 400.0, c4], [2.0, 55.0, 4.0],  # noqa: E731
                                   [1.0, 1.5, 1.0, 1.5, 1.0])[1, 0]
    c4 = -power(0.0) / (power(1.0) - power(0.0))
    rows = [(-8.0, 2.0, g), (-30.0, 55.0, None), (400.0, 4.0, g), (1 / c4, 0.0, None), (math.inf, 0.0, None)]
    return prescription_optic(rows, epd=epd, field_angles_deg=[0.0, 0.2], wavelengths_um=[0.6], stop=1)


def test_an_expanders_wavefront_from_a_plane_and_its_sine_condition_height():
    import copy
    o = _expander(3.0)  # a wavefront of a few tenths of a wave: the perfect lens is exact to its square
    py = np.linspace(-1.0, 1.0, 9)
    for field in (0.0, 1.0):
        w = afocal_wavefront(o, field, np.zeros_like(py), py)
        op = copy.deepcopy(o)
        op.add_surface(index=op.surfaces.num_surfaces - 1, surface_type="paraxial", f=1000.0, thickness=1000.0)
        ref = opd_at(op, field, np.zeros_like(py), py)
        assert np.nanmax(np.abs(w)) > 1e-5
        assert np.nanmax(np.abs(w - ref)) < 0.02 * np.nanmax(np.abs(w))
    assert afocal_wavefront(o, 1.0, [0.0], [0.0])[0] == pytest.approx(0.0, abs=1e-12)
    h = sine_condition_height(o)
    assert h.offence == pytest.approx(h.real / h.paraxial - 1.0) and abs(h.offence) > 1e-3
    small = sine_condition_height(_expander(0.05))
    assert abs(small.offence) < 1e-5
