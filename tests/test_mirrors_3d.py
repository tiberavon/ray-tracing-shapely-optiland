"""
Python-specific module: test mirrors 3d -- mirror systems revolved and traced in 3D against the sequential trace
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
to_3d, trace_3d, spot_3d on mirror systems
===============================================================================
Two made-up mirror systems. A two-mirror telescope's holed primary is two
half-profiles in the section; revolved, it is one part, a ring whose inner
radius is the hole. Its rays meet the primary, then the secondary, and land
where the sequential trace puts the same rays, to 1e-9 mm. Light passing the
secondary's shadow straight to the image is sky light, counted as ghost.

No reflected ray meets the holed primary again where it left it (the cut
conic's self-hit threshold scales with the coordinates).

A Schmidt-like camera's detector sits inside the beam facing the mirror: the
light that crosses its back on the way in is obscured (obscured_watts), not
part of the spot, and the spot that remains is the sequential one.
===============================================================================
"""
import math
import warnings

import numpy as np
import pytest

from optiland.optic import Optic

from ray_tracing_shapely_optiland.blocks import spot_3d, to_3d, trace_3d
from ray_tracing_shapely_optiland.lens_section import _np, lit_section, section_of

pytestmark = pytest.mark.filterwarnings("ignore")

WL = 0.5876
BK7 = ("N-BK7", "schott")


def _telescope():
    o = Optic()
    o.add_surface(index=0, thickness=math.inf)
    o.add_surface(index=1, radius=-400.0, thickness=-140.0, material="mirror", is_stop=True, conic=-1.05)
    o.add_surface(index=2, radius=-120.0, thickness=200.0, material="mirror", conic=-3.0)
    o.add_surface(index=3)
    o.set_aperture("EPD", 60.0)
    o.set_field_type("angle")
    o.add_field(y=0)
    o.add_field(y=0.3)
    o.add_wavelength(WL, is_primary=True)
    return o


def _schmidt(r=-400.0):
    o = Optic()
    o.add_surface(index=0, thickness=math.inf)
    o.add_surface(index=1, thickness=5.0, material=BK7, is_stop=True)
    o.add_surface(index=2, thickness=-r, surface_type="even_asphere", radius=math.inf, conic=0.0,
                  coefficients=[0.0, 1.0 / (4 * (1.5168 - 1) * abs(r) ** 3)])
    o.add_surface(index=3, radius=r, thickness=r / 2, material="mirror")
    o.add_surface(index=4)
    o.set_aperture("EPD", 50.0)
    o.set_field_type("angle")
    o.add_field(y=0)
    o.add_field(y=2.0)
    o.add_wavelength(WL, is_primary=True)
    return o


@pytest.fixture(scope="module")
def telescope():
    o = _telescope()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s3 = to_3d(lit_section(o, (0.0,)), "revolve")
        res = trace_3d(s3, rays=2000)
    return o, s3, res


def test_the_holed_primary_revolves_as_one_ring_around_its_hole(telescope):
    o, s3, _ = telescope
    names = [p.get("name") for p in s3.parts]
    assert names.count("M1") == 1 and "M2" in names
    m1 = next(p for p in s3.parts if p.get("name") == "M1")
    pts = np.asarray(m1["profile"]["points"], float)
    hole = section_of(o).hole(0)
    assert hole > 0
    assert abs(np.min(np.abs(pts[:, 1])) - hole) < 1e-6
    assert abs(np.max(np.abs(pts[:, 1])) - 30.0) < 0.1


def test_its_rays_land_where_the_sequential_trace_puts_them(telescope):
    o, _, res = telescope
    image_x = 60.0                      # the primary at 0, the secondary at -140, the image 200 beyond it
    pupil, hits = [], []
    for r in res.trace.records:
        if tuple(f.split(".")[0] for f in r.faces) != ("M1", "M2"):
            continue
        pupil.append((r.points[0][1] / 30.0, r.points[0][2] / 30.0))
        p, d = np.asarray(r.points[-1]), np.asarray(r.directions[-1])
        hits.append(p + (image_x - p[0]) / d[0] * d)
    pupil, hits = np.array(pupil), np.array(hits)
    assert len(pupil) > 1000
    seq = o.trace_generic(np.zeros(len(pupil)), np.zeros(len(pupil)), pupil[:, 0], pupil[:, 1], WL)
    worst = np.max(np.hypot(_np(seq.x) - hits[:, 1], _np(seq.y) - hits[:, 2]))
    assert worst < 1e-9


def test_no_ray_meets_the_holed_primary_again_where_it_left_it(telescope):
    # a reflected ray once found the face it had just left a few ulps ahead, and crossed the mirror unreflected
    _, _, res = telescope
    again = [r for r in res.trace.records if any(r.faces[k] == r.faces[k - 1] for k in range(1, len(r.faces)))]
    assert again == []


def test_sky_light_past_the_secondary_is_ghost(telescope):
    o, _, res = telescope
    sp = spot_3d(res, "image")
    sec = section_of(o)
    shadow = max(sec.semi_diameters[1], sec.hole(0)) / 30.0
    # the direct light is the annulus outside the secondary's shadow; the hole's ring beyond it is sky light
    assert sp["watts"] == pytest.approx(1.0 - shadow ** 2, abs=0.03)
    sky = (sec.hole(0) / 30.0) ** 2 - (sec.semi_diameters[1] / 30.0) ** 2
    assert sky > 0.02
    assert sp["ghost_watts"] == pytest.approx(sky, abs=0.02)
    assert sp["obscured_watts"] == pytest.approx(0.0, abs=1e-12)


def test_a_detector_inside_the_beam_obscures_it_and_the_spot_is_the_sequential_one():
    o = _schmidt()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = spot_3d(trace_3d(to_3d(lit_section(o, (0.0,)), "revolve"), rays=2000), "image")
    assert sp["obscured_watts"] > 0
    assert sp["watts"] + sp["obscured_watts"] + sp["ghost_watts"] <= 1.0 + 1e-9
    g = np.linspace(-1, 1, 60)
    X, Y = np.meshgrid(g, g)
    m = X ** 2 + Y ** 2 <= 1
    seq = o.trace_generic(np.zeros(m.sum()), np.zeros(m.sum()), X[m], Y[m], WL)
    x, y = _np(seq.x), _np(seq.y)
    rms = float(np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2)))
    assert sp["rms_mm"] == pytest.approx(rms, rel=0.1)
    assert sp["rms_mm"] < 1e-3
