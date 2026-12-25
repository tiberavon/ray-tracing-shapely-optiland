"""
Python-specific module: test imaging constructions -- the colour, temperature and aplanatic constructions on catalogue glass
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
The core's thin-lens constructions, fed from Optiland's catalogue: functional
===============================================================================
- `glass_numbers` gives the Abbe number and the opto-thermal coefficient by
  their definitions, and `glass_index` at the d line gives its n_d;
- `thickened_optic` restores the focal length it is asked for;
- equation 8.2 as derived (the core's `thin_doublet`) gives the Seidel sums
  Optiland traces for the same thin doublet.
The book's numbers (Table 7.2, the secondary-spectrum sags, the triplet,
Table 8.1, the aplanatic doublets thickened) are checked in the notebooks
`notebooks/45_imaging_lens_design/` (`45_p3_achromat`, `45_p3_secondary_spectrum`,
`45_p3_temperature`, `45_p4_thin_doublet`).
===============================================================================
"""
import math

import numpy as np
import pytest
from optiland.materials import IdealMaterial

from ray_tracing_shapely.optical_elements.imaging import (
    achromat_powers, aplanatic_doublets, doublet_curvatures, thin_doublet, thin_lens_curvatures)
from ray_tracing_shapely_optiland.imaging import (
    D_LINE_UM, glass_index, glass_numbers, paraxial_summary, prescription_optic, thickened_optic)


@pytest.mark.parametrize("name", ["N-BK7", "F2"])
def test_glass_numbers_by_their_definitions(name):
    g = glass_numbers(name)
    assert g["v_d"] == pytest.approx((g["n_d"] - 1) / (g["n_F"] - g["n_C"]), rel=1e-12)
    assert g["gamma"] == pytest.approx(g["dn_dT"] / (g["n_d"] - 1) - g["alpha"], rel=1e-12)
    assert glass_index(name, D_LINE_UM) == pytest.approx(g["n_d"], rel=1e-12)


def test_thickened_optic_restores_the_focal_length():
    a, b = glass_numbers("N-BK7"), glass_numbers("F2")
    d = aplanatic_doublets(a["n_d"], a["v_d"], b["n_d"], b["v_d"])[0]
    optic = thickened_optic(doublet_curvatures(0.01, d), [("N-BK7", "schott"), ("F2", "schott")],
                            focal_length=100.0, epd=20.0, field_angles_deg=[0.0, 3.0],
                            wavelengths_um=[D_LINE_UM], primary_um=D_LINE_UM)
    s = paraxial_summary(optic)
    assert s["efl"] == pytest.approx(100.0, abs=1e-6) and s["fno"] == pytest.approx(5.0, abs=1e-6)


def test_the_thin_doublet_against_optiland():
    n1, v1, n2, v2 = 1.5168, 64.17, 1.62004, 36.37
    X1, X2 = 1.0, -0.5
    rho1, rho2 = achromat_powers(1.0, v1, v2)
    c = (*thin_lens_curvatures(rho1 * 0.01, n1, X1), *thin_lens_curvatures(rho2 * 0.01, n2, X2))
    r = [math.inf if x == 0 else 1 / x for x in c]
    rows = [(r[0], 1e-6, IdealMaterial(n1)), (r[1], 1e-6, None), (r[2], 1e-6, IdealMaterial(n2)), (r[3], 95.0, None)]
    optic = prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 3.0], wavelengths_um=[0.55])
    y, u = (np.ravel(a) for a in optic.paraxial.marginal_ray())
    yb, ub = (np.ravel(a) for a in optic.paraxial.chief_ray())
    K = ub[0] * y[1] - u[0] * yb[1]
    traced = -np.ravel(optic.aberrations.seidels())
    derived = np.array(thin_doublet(n1, v1, X1, n2, v2, X2).seidel_sums(y_p=10.0, phi=0.01, K=K).as_tuple()[:5])
    assert traced == pytest.approx(derived, abs=1e-6 * np.max(np.abs(derived)))
