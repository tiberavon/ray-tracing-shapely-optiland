"""
Python-specific module: test lens merit -- a merit function item by item from real rays: the rays from their cosines, the focal lines, the edges and the items: functional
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
Lens merit: it works
===============================================================================
On a made-up triplet: a ray traced from a pupil point is found again from
its image-space cosines; the focal lines are Optiland's field curvature at the
largest field; a plano-convex element's edge is its axial thickness less the
sag; the items come in order, numbered with the chief rays, and their running
sum is the merit function; Conrady's sum from given dispersions is the one
from the materials' indices; a limit counts only when broken. A printed merit
function is recomputed in the notebook
`notebooks/49_kidger_intermediate_optical_design/49_p2_optimisation`.
===============================================================================
"""
import math

import numpy as np
import pytest
from optiland.analysis import FieldCurvature

from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic
from ray_tracing_shapely_optiland.lens_merit import (FieldRays, MeritItem, edge_thicknesses, focal_lines,
                                                     kidger_items, limit_items, merit_table, merit_value,
                                                     pupil_for_cosines, ray_heights)

R = [40.0, -300.0, -35.0, 42.0, math.inf, 600.0, -32.0]
T = [4.0, 9.0, 2.0, 1.5, 7.5, 4.5, 80.0]
ND = [1.62, None, 1.60, None, None, 1.62, None]
VD = [60.0, None, 36.0, None, None, 60.0, None]
STOP, FIELD, EPD = 5, 18.0, 20.0
D_LINE, F_LINE, C_LINE = 0.5875618, 0.4861327, 0.6562725


def _optic():
    rows = [(r, t, None if n is None else abbe_glass(n, v)) for r, t, n, v in zip(R, T, ND, VD)]
    return prescription_optic(rows, epd=EPD, field_angles_deg=(0.0, FIELD), wavelengths_um=(D_LINE, F_LINE, C_LINE),
                              primary_um=D_LINE, stop=STOP)


def _last(o, Px, Py, angle):
    o.trace_generic(0.0, angle / FIELD, Px, Py, D_LINE)
    return float(np.ravel(o.surfaces.L[-1])[0]), float(np.ravel(o.surfaces.M[-1])[0])


def test_a_ray_is_found_again_from_its_cosines():
    o = _optic()
    L, M = _last(o, 0.3, 0.6, 12.0)
    assert np.allclose(pupil_for_cosines(o, 12.0, L, M, start=(0.2, 0.5)), (0.3, 0.6), atol=1e-8)
    L, M = _last(o, 0.0, -0.8, FIELD)
    assert np.allclose(pupil_for_cosines(o, FIELD, 0.0, M, start=(0.0, -0.6)), (0.0, -0.8), atol=1e-8)
    with pytest.raises(ValueError):
        pupil_for_cosines(o, FIELD, 0.0, M + 0.2, start=(0.0, -0.6))


def test_the_focal_lines_are_optilands_field_curvature():
    o = _optic()
    tan, sag = (np.ravel(np.asarray(a))[-1] for a in FieldCurvature(o, wavelengths=[D_LINE], num_points=3).data[0])
    S, T_ = focal_lines(o, FIELD)
    assert S == pytest.approx(float(sag), abs=2e-4) and T_ == pytest.approx(float(tan), abs=2e-4)
    with pytest.raises(ValueError):
        focal_lines(o, 0.0)


def test_an_edge_is_the_axial_thickness_less_the_sags():
    o = prescription_optic([(50.0, 5.0, abbe_glass(1.5, 64.0)), (math.inf, 40.0, None)], epd=20.0,
                           field_angles_deg=(0.0, 5.0), wavelengths_um=(D_LINE,), primary_um=D_LINE, stop=1)
    h = ray_heights(o, [FieldRays(0.0, ((0.0, 1.0),), (1.0,), (1.0,))])
    assert h[1] == pytest.approx(10.0, abs=1e-9)
    e = edge_thicknesses(o, h)
    assert e[1] == pytest.approx(5.0 - (50.0 - math.sqrt(50.0 ** 2 - h[1] ** 2)), abs=1e-9)
    lim = limit_items(o, h, edges={1: 4.5}, radii={1: 9.0, 2: 20.0}, weight=10.0)
    assert [it.name for it in lim] == ["EDGE, SPACE 1", "HT, SURF 1", "HT, SURF 2"]
    assert lim[0].value == pytest.approx(4.5 - e[1]) and lim[1].value == pytest.approx(h[1] - 9.0)
    assert lim[2].value == 0.0 and lim[1].contribution == pytest.approx((10.0 * (h[1] - 9.0)) ** 2)


def test_the_items_their_order_and_their_sum():
    o = _optic()
    fields = [FieldRays(0.0, ((0.0, 1.0), (0.0, 0.7)), (10.0, 20.0), (300.0, 600.0)),
              FieldRays(FIELD, ((0.0, 0.8), (0.0, -0.8), (0.9, 0.0)), (5.0, 5.0, 6.0), (100.0, 100.0, 50.0), 1.5, 80.0)]
    items = kidger_items(o, fields, efl=float(o.paraxial.f2()), short_um=F_LINE, long_um=C_LINE)
    assert [it.name for it in items] == [
        "DY, RAY 2", "COLOR", "DY, RAY 3", "COLOR", "SAGITTAL 4", "TANGENTIAL 4", "DISTORTION", "DY, RAY 5", "COLOR",
        "DY, RAY 6", "COLOR", "DX, RAY 7", "DY, RAY 7", "COLOR"]
    table = merit_table(items)
    assert table[-1][2] == pytest.approx(merit_value(items)) and table[0][1] == items[0].contribution
    assert items[5].value == pytest.approx(focal_lines(o, FIELD)[1])
    o.trace_generic(0.0, 1.0, 0.0, 0.0, D_LINE)
    y = float(np.ravel(o.surfaces.y[-1])[0])
    assert items[6].value == pytest.approx(y / (float(o.paraxial.f2()) * math.tan(math.radians(FIELD))) - 1.0)
    # Conrady's sum from a DISPN column is the one from the materials
    dn = [float(np.ravel(o.surfaces[i].material_post.n(F_LINE))[0]) - float(np.ravel(o.surfaces[i].material_post.n(
        C_LINE))[0]) for i in range(1, len(o.surfaces) - 1)]
    given = kidger_items(o, fields, efl=float(o.paraxial.f2()), dispersions=dn)
    assert np.allclose([it.value for it in given], [it.value for it in items], atol=1e-12)
    assert abs(items[1].value) > 1e-6
    with pytest.raises(ValueError):
        kidger_items(o, fields, efl=100.0, dispersions=dn[:-1])
    with pytest.raises(ValueError):
        kidger_items(o, [FieldRays(0.0, ((0.0, 1.0),), (1.0,), (1.0,), 1.0)], efl=100.0)
    assert MeritItem("X", 2.0, 0.5, 3.0).contribution == pytest.approx(20.25)
