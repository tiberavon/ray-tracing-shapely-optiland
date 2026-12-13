"""
Python-specific module: test sequential freeform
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
Exported faces in Optiland's sequential engine (C-BRIDGE-21)
===============================================================================
- A paraboloid mirror (a quadratic: a cubic B-spline holds it exactly) as a
  NURBS, light falling along -z in the design's own frame: every ray meets
  the focus; as a Forbes Q2D, to its export's residual.
- The XR Köhler's mirror, folded on x = 0 and y = 0, as one NURBS: each
  quadrant's rays meet that quadrant's focus.
- A beam wider than the face: the rays beyond it are not valid and are
  counted on the face they left; the rest still meet the focus.
===============================================================================
"""

from __future__ import annotations

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements import manufacturing as mfg
from ray_tracing_shapely.optical_elements.freeform import BSplineSurface, design_xr_kohler, nurbs_net
from ray_tracing_shapely_optiland.freeform_export import export_forbes_q2d
from ray_tracing_shapely_optiland.sequential_freeform import (SequentialFace, face_grid, sequential_system,
                                                              trace_sequential)

FOCAL = 1.0
DOMAIN = ((-0.8, 0.8), (-0.7, 0.7))


def _paraboloid():
    return BSplineSurface.from_function(lambda x, y: (x * x + y * y) / (4 * FOCAL), DOMAIN, (9, 9))


def _down(half, n=400, z=0.5, seed=1):
    rng = np.random.default_rng(seed)
    o = np.stack([rng.uniform(-half[0], half[0], n), rng.uniform(-half[1], half[1], n), np.full(n, z)], axis=1)
    return o, np.tile([0.0, 0.0, -1.0], (n, 1))


def test_c_bridge_21_a_paraboloid_focuses_as_a_nurbs_and_as_a_forbes():
    face = _paraboloid()
    forbes = export_forbes_q2d(face, mfg.PhysicalScale.from_lengths("aperture", "16 mm", 1.6))
    bound = 2.0 * forbes.slope_max_urad * 1e-6 * 1.2 * FOCAL                # a mirror doubles a normal's error
    for mirror in (SequentialFace.nurbs("M", nurbs_net(face), "mirror"),
                   SequentialFace.forbes("M", forbes, face.domain, "mirror")):
        faces = [mirror, SequentialFace.plane("F", FOCAL)]
        tr = trace_sequential(sequential_system(faces, 1.0), faces, *_down((0.75, 0.65)))
        assert tr.valid.all() and tr.left() == {"M": 0, "F": 0}
        exact = mirror.surface["surface_type"] == "nurbs"
        on_face = np.abs(tr.points[0, :, 2] - face.sag(tr.points[0, :, 0], tr.points[0, :, 1])).max()
        assert on_face < (1e-12 if exact else 1e-6)                            # the Forbes: its fit's residual
        assert np.hypot(tr.ends[:, 0], tr.ends[:, 1]).max() < (1e-9 if exact else bound)
        assert np.all(tr.directions[:, 2] > 0)                                 # reflected, going up


def test_c_bridge_21_a_folded_mirror_focuses_each_quadrant():
    design = design_xr_kohler()
    mirror = design.primary_surface().surface
    focus = {(sx, sy): design.focus(sx, sy) for sx in (1, -1) for sy in (1, -1)}
    zf = float(next(iter(focus.values()))[2])
    faces = [SequentialFace.nurbs("M", nurbs_net(mirror), "mirror"), SequentialFace.plane("F", zf)]
    o, d = _down((0.95, 0.95), n=800, z=zf + 1.0)
    keep = (np.abs(o[:, 0]) > 0.02) & (np.abs(o[:, 1]) > 0.02)             # off the folds themselves
    tr = trace_sequential(sequential_system(faces, zf + 2.0), faces, o[keep], d[keep])
    assert tr.valid.all()
    for (sx, sy), F in focus.items():
        q = (np.sign(o[keep, 0]) == sx) & (np.sign(o[keep, 1]) == sy)
        assert q.sum() > 100
        assert np.abs(tr.ends[q, :2] - F[:2]).max() < 1e-9


@pytest.mark.validation
def test_c_bridge_21_a_ray_off_the_face_is_counted_not_traced_silently():
    face = _paraboloid()
    faces = [SequentialFace.nurbs("M", nurbs_net(face), "mirror"), SequentialFace.plane("F", FOCAL)]
    o, d = _down((1.0, 0.9), n=600)
    tr = trace_sequential(sequential_system(faces, 1.0), faces, o, d)
    off = (np.abs(o[:, 0]) > 0.8) | (np.abs(o[:, 1]) > 0.7)
    assert np.array_equal(~tr.valid, off) and tr.left() == {"M": int(off.sum()), "F": 0}
    assert np.hypot(tr.ends[tr.valid, 0], tr.ends[tr.valid, 1]).max() < 1e-9
    # the clamp put the others on the patch's edge, where they reflect as if it went on
    assert np.median(np.hypot(tr.ends[~tr.valid, 0], tr.ends[~tr.valid, 1])) > 0.01
    with pytest.raises(ValueError, match="at least two faces"):
        sequential_system(faces[:1], 1.0)


def test_face_grid_reads_the_traced_geometry_back_in_the_design_frame():
    face = _paraboloid()
    faces = [SequentialFace.nurbs("M", nurbs_net(face), "mirror", region=lambda x, y: x * x + y * y <= 0.25),
             SequentialFace.plane("F", FOCAL)]
    op = sequential_system(faces, 0.5)
    X, Y, Z = face_grid(op, faces, 0, n=21)
    on = np.isfinite(Z)
    assert 0 < on.sum() < Z.size and not on[0, 0]                     # the region kept, the corners left out
    assert np.max(np.abs(Z[on] - face.sag(X[on], Y[on]))) < 1e-12
    with pytest.raises(ValueError):
        face_grid(op, faces, 1)                                       # a plane has no domain of its own
    assert np.allclose(face_grid(op, faces, 1, n=3, extent=((-1, 1), (-1, 1)))[2], FOCAL)
