"""
Python-specific module: test lens mirrors -- mirror systems in Optiland by the core and by Optiland: functional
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
lens_mirrors
===============================================================================
Mirror systems in Optiland: the core's sums from Optiland's rays against Optiland's own, distortion from the real
chief ray, aspheres read back, and the refusals.
"""
import math
import warnings

import pytest

pytest.importorskip("optiland")

from ray_tracing_shapely.optical_elements.imaging.mirrors import (  # noqa: E402
    MirrorSystem, TwoMirror, offner, two_mirror_conics, two_mirror_structural)
from ray_tracing_shapely_optiland.imaging import prescription_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_mirrors import (  # noqa: E402
    TERMS, core_seidel_sums, mirror_optic, paraxial_mirror_surfaces, real_w311, seidel_routes, two_mirror_optic,
    two_mirror_system)

warnings.simplefilter("ignore")
T = TwoMirror(1000.0, 6.0, 0.7)
FIELD = 0.3


def _scale(r):
    return max(abs(v) for v in r.values())


@pytest.mark.parametrize("kind", ["cassegrain", "ritchey_chretien"])
def test_two_mirrors_by_the_table_the_core_and_optiland(kind):
    K = two_mirror_conics(kind, T.m, T.L)
    o = two_mirror_optic(T, K, epd=100.0, field_deg=[0.0, FIELD])
    r = seidel_routes(o)
    s = two_mirror_structural(T.m, T.L, *K).seidel_sums(y_p=50.0, phi=1.0 / T.focal_length,
                                                        K=50.0 * math.tan(math.radians(FIELD)))
    tol = 1e-9 * _scale(r["core"])
    for name, a, b in zip(TERMS, s.as_tuple()[:5], (r["core"][t] for t in TERMS)):
        assert a == pytest.approx(b, abs=tol), name
    for name in TERMS[:4]:
        assert r["optiland"][name] == pytest.approx(r["core"][name], abs=tol), name
    assert 2.0 * real_w311(o) == pytest.approx(r["core"]["S_V"], rel=1e-4)


def test_optilands_distortion_wants_a_surface_before_the_first_mirror():
    K = two_mirror_conics("cassegrain", T.m, T.L)
    r1, r2 = T.radii
    bare = two_mirror_optic(T, K, epd=100.0, field_deg=[0.0, FIELD])
    plane = prescription_optic([(math.inf, 50.0, None), (r1, -T.separation, "mirror", K[0]),
                                (r2, T.back, "mirror", K[1])], epd=100.0, field_angles_deg=[0.0, FIELD],
                               wavelengths_um=[0.55], stop=2)
    core = core_seidel_sums(bare).S_V
    assert seidel_routes(plane)["optiland"]["S_V"] == pytest.approx(core, rel=1e-9)
    assert seidel_routes(bare)["optiland"]["S_V"] != pytest.approx(core, rel=0.1)


def test_a_finite_object_and_an_asphere():
    o = mirror_optic(offner(500.0), field_heights=[0.0, 20.0], object_na=0.05)
    r = seidel_routes(o)
    assert all(abs(r[route][t]) < 1e-12 for route in r for t in TERMS)
    sys = MirrorSystem(radii=(-2000.0, -800.0), thicknesses=(-700.0,), conics=(0.0, 0.0), stop=0,
                       image_distance=900.0, a4=(0.0, 3e-11))
    oa = mirror_optic(sys, epd=200.0, field_deg=[0.0, 0.2])
    _, conics, a4 = paraxial_mirror_surfaces(oa)
    assert a4 == [0.0, 3e-11] and conics == [0.0, 0.0]
    ra = seidel_routes(oa)
    for name in TERMS[:4]:
        assert ra["optiland"][name] == pytest.approx(ra["core"][name], rel=1e-9, abs=1e-15), name
    assert two_mirror_system(T, (0.0, 0.0)).image_distance == T.back


def test_refusals():
    with pytest.raises(ValueError, match="finite distance takes object_na"):
        mirror_optic(offner(500.0), field_heights=[1.0])
    with pytest.raises(ValueError, match="infinity takes epd"):
        mirror_optic(two_mirror_system(T, (0.0, 0.0)))
    with pytest.raises(ValueError, match="for an object at infinity"):
        real_w311(mirror_optic(offner(500.0), field_heights=[0.0, 1.0], object_na=0.05))
    with pytest.raises(ValueError, match="no field off the axis"):
        real_w311(two_mirror_optic(T, (0.0, 0.0), epd=100.0, field_deg=[0.0]))
