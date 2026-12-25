"""
Python-specific module: test lens colour -- where each colour focuses: paraxial, best and zonal foci: functional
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
Lens colour: it works
===============================================================================
On a made-up cemented doublet: each colour's paraxial focus is the one a
y-nu matrix gives from the glasses' indices; the zonal foci tend to it as the
zone shrinks and spread with spherical aberration; the best focus lies
between the paraxial and the marginal focus, with a smaller spot than at
either; a search too narrow is refused. Real lenses are in the notebook
`notebooks/49_kidger_intermediate_optical_design/49_p4_secondary_spectrum`.
===============================================================================
"""
import math

import numpy as np
import pytest

from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic
from ray_tracing_shapely_optiland.lens_colour import best_foci, paraxial_foci, secondary, zonal_foci

R = [60.0, -45.0, -150.0]
T = [6.0, 2.5]
GL = [abbe_glass(1.52, 64.0), abbe_glass(1.62, 36.0)]
F_LINE, D_LINE, C_LINE = 0.4861327, 0.5875618, 0.6562725


def _back_focus(w):
    M = np.eye(2)
    nb = 1.0
    for k, r in enumerate(R):
        n = float(np.ravel(GL[k].n(w))[0]) if k < 2 else 1.0
        M = np.array([[1.0, 0.0], [-(n - nb) / r, 1.0]]) @ M
        nb = n
        if k < 2:
            M = np.array([[1.0, T[k] / n], [0.0, 1.0]]) @ M
    return -M[0, 0] / M[1, 0]


def _optic(image_distance):
    rows = [(R[0], T[0], GL[0]), (R[1], T[1], GL[1]), (R[2], image_distance, None)]
    return prescription_optic(rows, epd=20.0, field_angles_deg=(0.0, 1.0), wavelengths_um=(D_LINE, F_LINE, C_LINE),
                              primary_um=D_LINE, stop=1)


def test_each_colours_paraxial_zonal_and_best_focus():
    bf = _back_focus(D_LINE)
    o = _optic(bf)
    f, d, c = paraxial_foci(o, (F_LINE, D_LINE, C_LINE))
    assert d == pytest.approx(0.0, abs=1e-5)
    assert f == pytest.approx(_back_focus(F_LINE) - bf, abs=1e-5)
    assert c == pytest.approx(_back_focus(C_LINE) - bf, abs=1e-5)
    assert secondary(f, d, c) == pytest.approx(d - (f + c) / 2)
    # zones: the small one is paraxial, the rim's focus is moved by spherical aberration
    zones = zonal_foci(o, D_LINE, [0.01, 0.5, 1.0])
    assert zones[0] == pytest.approx(d, abs=1e-4)
    assert abs(zones[2]) > abs(zones[1]) > abs(zones[0])
    # the best focus lies between the paraxial and the marginal focus, and beats both
    (best,) = best_foci(o, [D_LINE], span=3.0)
    assert min(0.0, zones[2]) < best.shift < max(0.0, zones[2])
    o2 = _optic(bf + best.shift)
    (again,) = best_foci(o2, [D_LINE], span=3.0)
    assert again.shift == pytest.approx(0.0, abs=1e-4) and again.rms == pytest.approx(best.rms, rel=1e-3)
    with pytest.raises(ValueError, match="widen"):
        best_foci(_optic(bf + 5.0), [D_LINE], span=1.0)
    with pytest.raises(ValueError, match="zone 0"):
        zonal_foci(o, D_LINE, [0.0])
    assert math.isfinite(best_foci(o, [D_LINE], field=1.0, span=3.0)[0].rms)
