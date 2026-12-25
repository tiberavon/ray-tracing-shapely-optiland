"""
Python-specific module: test lens tables -- the aimed chief ray read from Optiland against the core's own trace: functional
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
Lens tables: it works
===============================================================================
On a made-up triplet with its stop behind the middle lens, Optiland's aimed
chief ray starts where the core's meridional trace finds it, and the two
Seidel tables agree; an object at a finite distance and a field beyond the
optic's are refused. Textbook listings are read in the notebook
`notebooks/48_kidger_fundamental_optical_design/48_p1_seidel_tables`.
===============================================================================
"""
import math

import pytest

from ray_tracing_shapely.optical_elements.imaging.seidel_tables import aimed_chief_start as core_start
from ray_tracing_shapely.optical_elements.imaging.seidel_tables import seidel_table
from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic
from ray_tracing_shapely_optiland.lens_tables import aimed_chief_start, seidel_table_from_optic

R = [40.0, -300.0, -35.0, 42.0, math.inf, 600.0, -32.0]
T = [4.0, 9.0, 2.0, 1.5, 7.5, 4.5, 80.0]
ND = [1.62, None, 1.60, None, None, 1.62, None]
VD = [60.0, None, 36.0, None, None, 60.0, None]
STOP, FIELD, EPD = 5, 18.0, 20.0                           # the stop counted from 1 here, as Optiland's
D_LINE = 0.5875618


def _optic():
    rows = [(r, t, None if n is None else abbe_glass(n, v)) for r, t, n, v in zip(R, T, ND, VD)]
    return prescription_optic(rows, epd=EPD, field_angles_deg=(0.0, FIELD), wavelengths_um=(0.4861327, D_LINE,
                              0.6562725), primary_um=D_LINE, stop=STOP)


def _listing():
    c = [0.0 if math.isinf(r) else 1.0 / r for r in R]
    n = [1.0] + [1.0 if x is None else x for x in ND]
    return c, T[:-1], n


def test_optiland_aims_the_chief_ray_where_the_core_does():
    optic = _optic()
    c, t, n = _listing()
    yb, ub = aimed_chief_start(optic, FIELD)
    cy, cu = core_start(c, t, n, STOP - 1, field=FIELD)
    assert ub == pytest.approx(cu, rel=1e-12)
    assert yb == pytest.approx(cy, abs=1e-5)
    a = seidel_table_from_optic(optic, c, t, n, STOP - 1, field_deg=FIELD, epd=EPD)
    b = seidel_table(c, t, n, STOP - 1, field=FIELD, epd=EPD, aimed=True)
    for f in ("S_I", "S_II", "S_III", "S_IV", "S_V"):
        assert getattr(a.sums, f) == pytest.approx(getattr(b.sums, f), abs=1e-6)
    assert a.aimed and a.stop_shift == pytest.approx(b.stop_shift, abs=1e-6)
    # Optiland's own ray aiming is left as it was
    assert optic.ray_tracer.ray_aiming_config["mode"] == "paraxial"


def test_refusals():
    optic = _optic()
    with pytest.raises(ValueError, match="beyond"):
        aimed_chief_start(optic, FIELD + 1.0)
    near = prescription_optic([(50.0, 5.0, abbe_glass(1.5, 60.0)), (-50.0, 60.0, None)], epd=10.0,
                              wavelengths_um=(D_LINE,), object_distance=200.0, field_heights=(0.0, 5.0))
    with pytest.raises(ValueError, match="infinity"):
        aimed_chief_start(near, 1.0)
