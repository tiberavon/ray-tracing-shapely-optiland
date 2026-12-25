"""
Python-specific module: test lens staged -- variables with solves, named rays, the minimum ray set, RMS spot and wavefront, a stage minimised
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
LensVariables, ray_error, axial_rays, minimum_ray_set, ray_set_errors,
axial_rms_spot, rms_wavefront_errors, optimise_stage
===============================================================================
Made-up lenses: a cemented N-BK7/F2 doublet of f 50 at F/4, and a perfect
(paraxial) lens.
- The angle solve holds the focal length whatever the free curvatures; the
  defocus variable moves the image from the paraxial focus by exactly its value.
- The first stage (axial colour and third-order spherical to zero, two free
  curvatures) has two solutions, reached from two starts.
- Shannon's three rays are corrected exactly by the same two curvatures.
- The quadrature RMS spot on the axis is Optiland's spot over a dense grid.
- A perfect lens has no ray errors; defocused, its RMS wavefront is W020/√12.
===============================================================================
"""
import math

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.imaging.image_quality import defocus_waves
from ray_tracing_shapely_optiland import lens_staged as st
from ray_tracing_shapely_optiland.imaging import prescription_optic
from ray_tracing_shapely_optiland.lens_orders import third_order_sums

pytestmark = pytest.mark.filterwarnings("ignore")

BK7, F2 = ("N-BK7", "schott"), ("F2", "schott")
W = 0.5876
COLOURS = (0.4861, W, 0.6563)
F, EPD = 50.0, 12.5
U = -EPD / (2 * F)


def _doublet(r1=25.0, r2=-25.0, r3=-400.0):
    return prescription_optic([(r1, 4.0, BK7), (r2, 2.0, F2), (r3, 47.0, None)], epd=EPD, field_angles_deg=(0.0, 3.0),
                              wavelengths_um=COLOURS, primary_um=W)


def _staged(o, *extra):
    lens = st.LensVariables(o, [st.Variable("curvature", 1), st.Variable("curvature", 2), *extra], angle_solve=(3, U))
    lens.set(lens.get())
    return lens


def _perfect(dz=0.0):
    from optiland.optic import Optic
    o = Optic()
    o.surfaces.add(index=0, thickness=math.inf)
    o.surfaces.add(index=1, surface_type="paraxial", f=F, thickness=F + dz, is_stop=True)
    o.surfaces.add(index=2)
    o.set_aperture(aperture_type="EPD", value=EPD)
    o.fields.set_type(field_type="angle")
    o.fields.add(y=0.0)
    o.fields.add(y=2.0)
    o.wavelengths.add(value=W, is_primary=True)
    return o


def test_the_angle_solve_holds_the_focal_length_and_the_defocus_moves_the_image():
    o = _doublet()
    lens = _staged(o, st.Variable("defocus"))
    for x in ([1 / 30.0, -1 / 22.0, 0.0], [1 / 60.0, -1 / 35.0, 0.0]):
        lens.set(x)
        assert float(o.paraxial.f2()) == pytest.approx(F, rel=1e-9)
    back = float(o.surfaces[3].thickness)
    lens.set([1 / 60.0, -1 / 35.0, -0.2])
    assert float(o.surfaces[3].thickness) == pytest.approx(back - 0.2, abs=1e-12)
    assert lens.get()[2] == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        st.LensVariables(o, [st.Variable("curvature", 3)], angle_solve=(3, U))
    with pytest.raises(ValueError):
        st.Variable("defocus", 2)
    with pytest.raises(ValueError):
        st.LensVariables(o, [st.Variable("thickness", 9)])


def test_the_first_stage_has_two_solutions_reached_from_two_starts():
    found = []
    for start in ([1 / 25.0, -1 / 25.0], [0.0, -1 / 15.0]):
        o = _doublet()
        lens = _staged(o)
        lens.set(start)

        def defects(op):
            s = third_order_sums(op)
            return np.array([s["AXC"], s["SA3"]]) * 1e3

        result = st.optimise_stage(lens, defects)
        assert result.converged and result.merit < 1e-9
        assert float(o.paraxial.f2()) == pytest.approx(F, rel=1e-9)
        found.append(lens.radii())
    assert abs(found[0][0] - found[1][0]) > 10.0          # two different bendings, both corrected


def test_shannons_three_rays_are_corrected_by_two_curvatures():
    o = _doublet()
    lens = _staged(o)
    before = np.abs(st.axial_rays(o)).max()
    result = st.optimise_stage(lens, st.axial_rays)
    assert before > 1e-3 and result.merit < 1e-9
    assert st.ray_error(o, 1.0, W) == pytest.approx(0.0, abs=1e-9)


def test_the_quadrature_rms_spot_is_the_spot_over_a_dense_grid():
    o = _doublet(28.0, -22.0, -120.0)
    o.updater.image_solve()
    mine = float(np.linalg.norm(st.axial_rms_spot(o, nodes=12)))
    g = (np.arange(81) + 0.5) / 81 * 2 - 1                  # a uniform grid of real rays inside the pupil
    PX, PY = (a.ravel() for a in np.meshgrid(g, g))
    inside = PX ** 2 + PY ** 2 <= 1
    PX, PY = PX[inside], PY[inside]
    sq = []
    for w in COLOURS:
        o.trace_generic(np.zeros_like(PX), np.zeros_like(PX), PX, PY, w)
        sq.append(np.mean(np.asarray(o.surfaces.x, float)[-1] ** 2 + np.asarray(o.surfaces.y, float)[-1] ** 2))
    dense = math.sqrt(np.mean(sq))
    assert mine == pytest.approx(dense, rel=0.01)          # the grid's own error


def test_a_perfect_lens_has_no_ray_errors_and_its_defocus_is_w020_over_root_12():
    o = _perfect()
    rays = st.minimum_ray_set((0.0, 0.7, 1.0))
    assert len(rays) == 2 + 6 + 6
    assert np.abs(st.ray_set_errors(o, rays)).max() < 1e-9
    dz = 0.02
    w020 = defocus_waves(dz, W, F / EPD)
    rms = float(np.linalg.norm(st.rms_wavefront_errors(_perfect(dz), samples=48)))
    # 8λF² is paraxial: at F/4 the real defocus wave, (dz/2)·sin²u, is 1.5 % smaller.
    assert rms == pytest.approx(w020 / math.sqrt(12.0), rel=0.03)
    with pytest.raises(ValueError):
        st.axial_rays(o, zone=1.2)


def test_test_plate_fitting_one_surface_at_a_time():
    o = _doublet()
    rays = st.minimum_ray_set((0.0, 1.0))
    plates = [10.0 * 1.03 ** k for k in range(200)] + [math.inf]
    fit = st.fit_test_plates(o, lambda op: st.ray_set_errors(op, rays), plates, angle_solve=(3, U), maxiter=15)
    assert fit.efl == pytest.approx(F)
    assert [s.surface for s in fit.steps][-1] == 3 and sorted(s.surface for s in fit.steps) == [1, 2, 3]
    for s in fit.steps:
        r = float(o.surfaces[s.surface].geometry.radius)
        assert r == pytest.approx(s.plate) and (abs(r) in plates or math.isinf(r))
    # the focal length is held until the surface that held it goes on its plate
    assert all(s.efl == pytest.approx(F) for s in fit.steps[:-1])
    assert fit.steps[-1].efl == pytest.approx(float(o.paraxial.f2()))
    with pytest.raises(ValueError, match="no test plates"):
        st.fit_test_plates(_doublet(), lambda op: st.ray_set_errors(op, rays), [])
    with pytest.raises(ValueError, match="among the surfaces"):
        st.fit_test_plates(_doublet(), lambda op: st.ray_set_errors(op, rays), plates, surfaces=[1, 2],
                           angle_solve=(3, U))
