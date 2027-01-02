"""
Python-specific module: test lenses on the light a nonimaging optic hands over: the gate as a specification, the accepted étendue, real conic lenses traced and shaped on the light (C-LIGHT-04, C-LIGHT-05, C-LIGHT-07)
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
specification_from_gate, the gate in the specification's JSON, accepted_etendue, ConicSinglet, trace_light,
lenses_on_light
===============================================================================
- An F/2.8 gate of radius 5.62 mm asks for f = 40 mm at ±8°; the gate
  survives the specification's JSON, and a specification without one keeps
  the JSON it had.
- Ideal paraxial lenses: a telecentric stop accepts about 0.97 of an even
  gate's étendue (sin against tan), the stop at the lens about 0.5 at the
  gate's edge, and the best field lens has tilt about −1/f; a gate tilted so
  is accepted as the field lens would be.
- A plano-hyperbolic singlet of conic −n² focuses collimated rays exactly;
  a face that ends before its rim cannot be made; a rim cuts rays.
- Two lenses 1 mm apart on the axis whose faces bulge towards each other
  meet before their rims: the air is measured at every height, and the
  first gap from the plane the light comes from.
- Shaping two lenses on an ideal gate never ends worse than its start, and
  every gap keeps its air at every height, even from a start whose lenses
  cross at their rims.
- Lenses kept after an optic score the light on the optic's own plane as
  `lenses_on_light` scored it on its plane, a spot read past the lenses; the
  same lenses moved by a plane's height score the light carried back to the
  plane below the same, and leave the optic the room below the first lens.
The cup's zoom is the notebook `52_p4_design_on_light`.
===============================================================================
"""

import math

import numpy as np
import pytest

from ray_tracing_shapely.analysis.plane_light import Gate, PlaneLight
from ray_tracing_shapely_optiland.lens_design import Specification, specification_from_gate
from ray_tracing_shapely_optiland.lens_radiometry import accepted_etendue
from ray_tracing_shapely_optiland.light_lenses import (
    MIN_AIR,
    N_PMMA,
    ConicSinglet,
    LensesAfter,
    lens_train,
    lenses_on_light,
    rim_clearance,
    trace_light,
)
from ray_tracing_shapely_optiland.starting_points import spec_from_dict, spec_to_dict

S28 = 1 / 5.6  # sin θ of F/2.8


def _ideal(f=40.0, F=2.8, field=8.0, telecentric=True):
    from optiland.optic import Optic

    op = Optic()
    op.surfaces.add(index=0, thickness=np.inf)
    if telecentric:
        op.surfaces.add(index=1, thickness=f, is_stop=True)
        op.surfaces.add(index=2, thickness=f, surface_type="paraxial", f=f)
    else:
        op.surfaces.add(index=1, thickness=f, surface_type="paraxial", f=f, is_stop=True)
    op.surfaces.add(index=len(op.surfaces.surfaces))
    op.set_aperture(aperture_type="EPD", value=f / F)
    op.wavelengths.add(value=0.5876, is_primary=True)
    op.set_field_type("angle")
    op.fields.add(y=0)
    op.fields.add(y=field)
    return op


def test_a_gate_asks_for_its_lens_and_survives_the_json():
    gate = Gate(40 * math.tan(math.radians(8)), S28)
    spec = specification_from_gate("gate", gate, 8.0)
    assert spec.focal_length == pytest.approx(40) and spec.f_number == pytest.approx(2.8)
    back = spec_from_dict(spec_to_dict(spec))
    assert back.gate == gate and back == spec
    plain = Specification("plain", 40, 2.8, 8)
    assert "gate" not in spec_to_dict(plain) and spec_from_dict(spec_to_dict(plain)) == plain


def test_ideal_lenses_accept_what_their_pupil_allows():
    gate = Gate(40 * math.tan(math.radians(8)), S28)
    tele = accepted_etendue(_ideal(), gate, grid=31)
    assert tele.as_given == pytest.approx(0.966, abs=0.01)
    near = accepted_etendue(_ideal(telecentric=False), gate, grid=31)
    assert near.shares[-1] == pytest.approx(0.505, abs=0.02)
    assert near.field_lens_tilt_per_mm == pytest.approx(-1 / 40, rel=0.1)
    assert near.field_lens > 0.9 > near.as_given
    tilted = accepted_etendue(_ideal(telecentric=False), Gate(gate.radius_mm, S28, tilt_per_mm=-1 / 40), grid=31)
    assert tilted.as_given == pytest.approx(near.field_lens, abs=0.02)


def test_a_plano_hyperbolic_singlet_focuses_collimated_light_exactly():
    f = 50.0
    lens = ConicSinglet(0.0, 0.0, -1 / ((N_PMMA - 1) * f), -N_PMMA ** 2, 10.0)
    assert lens.buildable and lens.thickness >= lens.centre
    rng = np.random.default_rng(1)
    r, a = 8 * np.sqrt(rng.random(500)), 2 * np.pi * rng.random(500)
    light = PlaneLight(np.c_[r * np.cos(a), r * np.sin(a)], np.tile([0.0, 0.0, 1.0], (500, 1)), np.ones(500))
    p, d, ok = trace_light(lens_train([lens], [f]), light, 5.0, [10.0])
    assert ok.all() and np.abs(p).max() < 1e-6
    cut = trace_light(lens_train([lens], [f]), light, 5.0, [6.0])[2]
    assert cut.sum() == (r <= 6.0).sum() or abs(cut.mean() - (r <= 6).mean()) < 0.01
    assert not ConicSinglet(0.2, 0.0, 0.0, 0.0, 10.0).buildable      # a sphere of radius 5 ends before 10


def test_the_air_between_two_lenses_is_measured_out_to_their_rims():
    rim = 0.02 * 100 / (1 + math.sqrt(1 - 0.04))                # a face of curvature 0.02 sags 1.0025 mm at r = 10
    hollow_back = ConicSinglet(0.0, 0.0, 0.02, 0.0, 10.0)       # its rim reaches forward
    hollow_front = ConicSinglet(-0.02, 0.0, 0.0, 0.0, 10.0)     # its rim reaches back
    first, between = rim_clearance([hollow_back, hollow_front], [3.0, 1.0])
    assert first == pytest.approx(3.0)                          # a plano front keeps the gap everywhere
    assert between == pytest.approx(1.0 - 2 * rim, abs=1e-6)    # 1 mm on the axis, crossed at the rims
    biconvex = ConicSinglet(0.02, 0.0, -0.02, 0.0, 10.0)
    assert rim_clearance([biconvex, biconvex], [3.0, 1.0]) == pytest.approx((3.0, 1.0))   # nearest on the axis
    assert rim_clearance([hollow_front], [0.5])[0] == pytest.approx(0.5 - rim, abs=1e-6)  # back past the plane
    small = ConicSinglet(-0.02, 0.0, 0.0, 0.0, 5.0)
    assert rim_clearance([hollow_back, small], [3.0, 1.0])[1] > between                    # to the smaller rim
    with pytest.raises(ValueError, match="one gap before each lens"):
        rim_clearance([biconvex], [1.0, 2.0])


def test_shaping_lenses_on_light_never_ends_worse():
    from ray_tracing_shapely.analysis.light_merit import ZoomLayout

    light = PlaneLight.ideal_gate(6.0, 3.0, rays=400, seed=4)
    thin = ZoomLayout((30.0, -30.0), ((10.0, 15.0), (10.0, 25.0)), (6.0, 12.0), (0, 0), (0, 0), (0, 0), (0, 0),
                      (25.0, 35.0), 0.0)
    r = lenses_on_light(light, thin, radii=(12.0, 12.0), rays=400, maxfev=150, bendings=(0.0,))
    assert r.value >= r.start_value
    assert all(0 <= s <= 1 for s in r.shares) and len(r.gaps) == 2
    assert min(min(c) for c in r.clearances) >= MIN_AIR - 1e-9
    tight = ZoomLayout((30.0, -30.0), ((0.6, 0.6), (0.6, 0.6)), (6.0, 12.0), (0, 0), (0, 0), (0, 0), (0, 0),
                       (25.0, 35.0), 0.0)                       # 0.6 mm on the axis: the rims would cross
    r = lenses_on_light(light, tight, radii=(12.0, 12.0), rays=400, maxfev=60, bendings=(1.0,))
    assert min(min(c) for c in r.clearances) >= MIN_AIR - 1e-9
    with pytest.raises(ValueError, match="one radius per lens"):
        lenses_on_light(light, thin, radii=(12.0,))


def test_lenses_kept_after_an_optic_score_the_light_on_its_plane():
    from ray_tracing_shapely.analysis.light_merit import LightMerit, ZoomLayout

    light = PlaneLight.ideal_gate(6.0, 3.0, rays=400, seed=4)
    targets = (LightMerit(spot_radius_mm=60.0, distances_mm=(1000.0,), evenness_weight=0.0),
               LightMerit(spot_radius_mm=60.0, distances_mm=(2500.0,), evenness_weight=0.0))
    thin = ZoomLayout((-30.0, 60.0), ((5.0, 30.0), (10.0, 35.0)), (), (0, 0), (0, 0), (0, 0), (0, 0),
                      (35.0, 45.0), 0.0, targets)
    r = lenses_on_light(light, thin, radii=(10.0, 16.0), rays=400, maxfev=80, bendings=(0.0,))
    assert r.targets == targets and r.value >= r.start_value
    after = LensesAfter.from_design(r)
    v = after(light.points, light.directions, light.power)
    assert [float(row @ light.power) / light.power.sum() for row in after.inside(light.points, light.directions)] \
        == pytest.approx(r.shares, abs=1e-12)
    assert v.share == pytest.approx(sum(r.shares) / 2, abs=1e-12)
    # the same lenses 12 mm further on, the light given 12 mm before its own plane: the same light through them
    below = PlaneLight(light.points - 12.0 * light.slopes, light.directions, light.power)
    moved = LensesAfter.from_design(r, 12.0)
    assert moved.targets[0].distances_mm == (1012.0,) and moved.gaps[0][0] == pytest.approx(r.gaps[0][0] + 12.0)
    assert moved(below.points, below.directions, below.power).share == pytest.approx(v.share, abs=1e-9)
    front = r.singlets[0]
    bow = min(0.0, min(front.c1 * h * h / (1 + math.sqrt(1 - (1 + front.k1) * front.c1 ** 2 * h * h))
                       for h in np.linspace(0.0, front.radius, 49)))
    assert moved.room_mm == pytest.approx(min(g[0] for g in moved.gaps) + bow - MIN_AIR, abs=1e-9)
    assert LensesAfter.from_dict(moved.as_dict()) == moved
    beams = ZoomLayout((-30.0, 60.0), ((5.0, 30.0),), (5.0,), (0,), (0,), (0,), (0,), (35.0,), 0.0)
    with pytest.raises(ValueError, match="no targets"):
        LensesAfter.from_design(lenses_on_light(light, beams, radii=(10.0, 16.0), rays=200, maxfev=10,
                                                bendings=(0.0,)))

