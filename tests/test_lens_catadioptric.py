"""
Python-specific module: test lens catadioptric -- faces used twice, holes, silvered zones and obscuration: functional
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
Catadioptric lenses: it works
===============================================================================
On made-up systems: a thin Mangin built from one record per face has the
focal length of its silvered face in glass, lists its front face twice and is
drawn with two faces; two passes of one face that have drifted apart are
refused; a Cassegrain and a plate whose back face carries the secondary block
the share of the pupil their silvered zones cover. Textbook catadioptric
systems are read in the notebook
`notebooks/48_kidger_fundamental_optical_design/48_p9_catadioptric`.
===============================================================================
"""
import math

import matplotlib
import pytest

matplotlib.use("Agg")

from ray_tracing_shapely_optiland.imaging import abbe_glass  # noqa: E402
from ray_tracing_shapely_optiland.lens_catadioptric import (  # noqa: E402
    PickupError, catadioptric_optic, draw_faces, face_extents, faces_of, obscured_share)


def _mangin(n=1.5, r=-200.0, t=0.5):
    return catadioptric_optic({"front": (math.inf,), "back": (r,)},
                              [("front", abbe_glass(n, 60.0), t), ("back", "mirror", -t), ("front", "air", -60.0)],
                              epd=20.0, field_deg=(0.0, 1.0))


def test_a_mangin_built_from_one_record_per_face_lists_its_front_face_twice_and_is_drawn_once():
    m = _mangin()
    assert m.paraxial.f2() == pytest.approx(-200.0 / (2 * 1.5), rel=1e-5)
    faces = faces_of(m)
    assert [(f.passes, f.reflects) for f in faces] == [((1, 3), ()), ((2,), (2,))]
    ext = face_extents(m, faces)
    assert ext["F1"].silvered == 0.0 and ext["F2"].silvered == ext["F2"].rim
    _, _, counts = draw_faces(m, extents=ext)
    assert counts["faces"] == 2 and counts["surfaces"] == 3
    assert obscured_share(m, extents=ext, pupil=21)["share"] == 0.0


def test_two_passes_of_one_face_drifted_apart_are_refused():
    m = catadioptric_optic({"front": (1000.0,), "back": (-200.0,), "front again": (1000.2,)},
                           [("front", abbe_glass(1.5, 60.0), 2.0), ("back", "mirror", -2.0),
                            ("front again", "air", -60.0)], epd=20.0)
    with pytest.raises(PickupError, match="drifted apart"):
        faces_of(m)


def test_a_cassegrain_and_a_plate_carrying_its_secondary_block_what_their_silvered_zones_cover():
    c = catadioptric_optic({"P": (-400.0, -1.0), "S": (-150.0, -3.0)},
                           [("P", "mirror", -150.0), ("S", "mirror", 250.0)], epd=80.0, field_deg=(0.0, 0.2))
    assert c.paraxial.f2() == pytest.approx(600.0, rel=1e-9)
    ext = face_extents(c)
    assert 0.0 < ext["F1"].hole < ext["F2"].rim                 # the primary's hole lies inside the shadow
    share = obscured_share(c, extents=ext)["share"]
    assert share == pytest.approx((ext["F2"].silvered / 40.0) ** 2, abs=0.005)

    w = catadioptric_optic({"A": (math.inf,), "B": (math.inf,), "P": (-300.0, -1.0)},
                           [("A", abbe_glass(1.5, 60.0), 5.0), ("B", "air", 100.0), ("P", "mirror", -100.0),
                            ("B", "mirror", 50.0)], stop=3, epd=60.0, field_deg=(0.0, 0.5))
    faces = faces_of(w)
    assert [f.passes for f in faces] == [(1,), (2, 4), (3,)]
    ext = face_extents(w, faces)
    assert 0.0 < ext["F2"].silvered < ext["F2"].rim             # a silvered spot on a face light also crosses
    share = obscured_share(w, extents=ext)["share"]
    assert share == pytest.approx((ext["F2"].silvered / 30.0) ** 2, abs=0.01)
    _, _, counts = draw_faces(w, extents=ext)
    assert counts["faces"] == 3 and counts["surfaces"] == 4
