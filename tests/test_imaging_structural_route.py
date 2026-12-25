"""
Python-specific module: test imaging structural route -- structural coefficients against Optiland's Seidel sums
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
Two routes to the same Seidel sums: functional
===============================================================================
The core's structural coefficients (`optical_elements.imaging`) are algebra,
with no ray tracer. Optiland traces paraxial rays surface by surface. One case
for each code path, built both ways: a thin lens with a remote stop, a thin
lens at finite conjugates, two separated thin lenses, a mirror with a remote
stop. The same check over every case the book's tables cover (more shapes,
stops and conics) is `notebooks/45_imaging_lens_design/45_p2_two_routes`.
Each lens is 10⁻⁶ mm thick. The book's sums (Optiland's negated) agree to
10⁻⁶ relative to the largest of them; the thickness alone leaves a few 10⁻⁸.

𝒦 and the ray heights are read from Optiland's paraxial rays, the book's way:
𝒦 = n(ū y − u ȳ) at the first surface.
===============================================================================
"""
import math

import numpy as np
import pytest
from optiland.materials import IdealMaterial

from ray_tracing_shapely.optical_elements.imaging import (
    Component, combine, conjugate_factor, conjugate_factor_from_slopes, reflecting_surface, stop_shift_parameter,
    thin_lens, thin_lens_curvatures)
from ray_tracing_shapely_optiland.imaging import prescription_optic

T = 1e-6  # mm, a thin lens's thickness
WAVE = [0.55]


def _rays(optic):
    y, u = (np.ravel(a) for a in optic.paraxial.marginal_ray())
    yb, ub = (np.ravel(a) for a in optic.paraxial.chief_ray())
    return y, u, yb, ub


def _K(optic):
    y, u, yb, ub = _rays(optic)
    return ub[0] * y[1] - u[0] * yb[1]


def _book_sums(optic):
    return -np.ravel(optic.aberrations.seidels())


def _agree(optic, structural, *, y_p, phi, K):
    expected = np.array(structural.seidel_sums(y_p=y_p, phi=phi, K=K).as_tuple()[:5])
    got = _book_sums(optic)
    assert got == pytest.approx(expected, abs=1e-6 * np.max(np.abs(expected)))


def _lens_rows(n, f, X, after):
    c1, c2 = thin_lens_curvatures(1.0 / f, n, X)
    r = [math.inf if c == 0 else 1.0 / c for c in (c1, c2)]
    return [(r[0], T, IdealMaterial(n)), (r[1], after, None)]


def test_a_thin_lens_with_a_remote_stop():
    n, X, d = 1.6, 0.7, 30.0
    optic = prescription_optic([(math.inf, d, None)] + _lens_rows(n, 100.0, X, 95.0), epd=20.0,
                               field_angles_deg=[0.0, 5.0], wavelengths_um=WAVE)
    y, _, yb, _ = _rays(optic)
    K = _K(optic)
    _agree(optic, thin_lens(n, X, 1.0).stop_shifted(stop_shift_parameter(y[2], yb[2], 0.01, K)),
           y_p=10.0, phi=0.01, K=K)


def test_a_thin_lens_at_finite_conjugates():
    n, f, m, X = 1.5, 100.0, -0.5, 0.4
    s, s_prime = f * (1 - 1 / m), f * (1 - m)  # object and image distances, m = −s′/s
    optic = prescription_optic(_lens_rows(n, f, X, s_prime), epd=20.0, wavelengths_um=WAVE,
                               object_distance=s, field_heights=[0.0, 5.0])
    y, *_ = _rays(optic)
    _agree(optic, thin_lens(n, X, conjugate_factor(m)), y_p=y[1], phi=1 / f, K=_K(optic))


def test_two_separated_thin_lenses_combine():
    (n1, f1, X1), (n2, f2, X2), gap = (1.6, 80.0, 0.5), (1.7, -150.0, -1.2), 20.0
    rows = _lens_rows(n1, f1, X1, gap) + _lens_rows(n2, f2, X2, 100.0)
    optic = prescription_optic(rows, epd=16.0, field_angles_deg=[0.0, 4.0], wavelengths_um=WAVE)
    y, u, yb, _ = _rays(optic)
    K, phi = _K(optic), 1.0 / float(np.ravel(optic.paraxial.f2())[0])
    parts = [Component(thin_lens(n1, X1, 1.0), 1 / f1, y[1], yb[1]),
             Component(thin_lens(n2, X2, conjugate_factor_from_slopes(u[2], u[4])), 1 / f2, y[3], yb[3])]
    _agree(optic, combine(parts, phi=phi, y_p=8.0, K=K), y_p=8.0, phi=phi, K=K)


def test_a_conic_mirror_with_a_remote_stop():
    d = 100.0
    optic = prescription_optic([(math.inf, d, None), (-200.0, -100.0, "mirror", -0.3)], epd=20.0,
                               field_angles_deg=[0.0, 2.0], wavelengths_um=WAVE)
    y, _, yb, _ = _rays(optic)
    K = _K(optic)
    _agree(optic, reflecting_surface(-0.3, 1.0, stop_shift_parameter(y[2], yb[2], 0.01, K)),
           y_p=10.0, phi=0.01, K=K)
