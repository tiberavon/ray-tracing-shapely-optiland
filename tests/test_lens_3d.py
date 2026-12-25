"""
Python-specific module: test lens 3d -- a lens section revolved about its axis and traced in 3D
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
cemented_faces, components_3d
===============================================================================
A lens section's scene revolves about its own axis, its stop a ring. A
cemented doublet's inner face is one face in 3D: each glass sees the other
outside it there, so the light crossing it loses only that face's reflection.
The doublet then delivers the product of its three faces' transmittances, as a
singlet delivers its two. Two glasses 0.01 mm apart are not cemented. A stop
smaller than the beam passes its share of the beam's area.

A group of glasses moved off the axis (decentred, tilted) in Optiland's lens
reads back as it was set, is moved alike in the 2D section (the two traces
still agree to 10 nm), survives the lens's JSON, and moves the 3D image as it
moves the sequential one. A group moved apart, or a surface outside a group
moved, is refused.
===============================================================================
"""
import math
import warnings

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.imaging import LensSection
from ray_tracing_shapely_optiland.blocks import reading_3d, spot_3d, to_3d, trace_3d
from ray_tracing_shapely_optiland.compare_jobs import cemented_faces
from ray_tracing_shapely_optiland.imaging import D_LINE_UM, prescription_optic
from ray_tracing_shapely_optiland.lens_section import (TOLERANCE_MM, compare_section, field_pupils, glass_groups,
                                                       group_offsets, lit_section, moved_optic, section_of)

N1, N2 = 1.5168, 1.6727


def _scene(radii, gaps, indices, stop_semi=13.0):
    sec = LensSection(radii, gaps, indices, (stop_semi,) + (13.0,) * (len(radii) - 1), stop=1)
    return sec.lit_scene([0.0], 20.0, ray_density=0.5)


def _parts(sc):
    return [p for p in to_3d(sc, "revolve").parts if "n" in p]


def _t(n_a, n_b):
    return 1.0 - ((n_a - n_b) / (n_a + n_b)) ** 2


def test_the_section_revolves_about_its_own_axis_its_stop_one_ring():
    parts = to_3d(_scene((61.0, -44.0, -128.0), (6.0, 2.5, 94.0), (N1, N2, 1.0)), "revolve").parts
    assert [p["name"] for p in parts] == ["E1", "E2", "stop_upper"]
    assert parts[2]["reflectance"] == 0.0 and parts[2]["profile"]["symmetry"]["kind"] == "revolve"


def test_a_cemented_face_is_found_and_a_gap_is_not():
    doublet = _scene((61.0, -44.0, -128.0), (6.0, 2.5, 94.0), (N1, N2, 1.0))
    assert cemented_faces(_parts(doublet)) == {"E1": {"S2": "E2"}, "E2": {"S1": "E1"}}
    gap = _scene((61.0, -44.0, -44.0, -128.0), (6.0, 0.01, 2.5, 94.0), (N1, 1.0, N2, 1.0))
    assert cemented_faces(_parts(gap)) == {}


def test_a_cemented_doublet_loses_only_its_three_faces_reflections():
    warnings.simplefilter("ignore")
    got = reading_3d(trace_3d(to_3d(_scene((61.0, -44.0, -128.0), (6.0, 2.5, 94.0), (N1, N2, 1.0)), "revolve"),
                              rays=3000), "image")
    fresnel = _t(1.0, N1) * _t(N1, N2) * _t(N2, 1.0)                     # 0.894; with air in the face, 0.64
    assert got["fraction"] == pytest.approx(fresnel, abs=max(0.02, 3 * got["sigma_w"]))


def test_a_stop_smaller_than_the_beam_passes_its_share():
    warnings.simplefilter("ignore")
    got = reading_3d(trace_3d(to_3d(_scene((61.0, -44.0, -128.0), (6.0, 2.5, 94.0), (N1, N2, 1.0), stop_semi=6.0),
                                    "revolve"), rays=3000), "image")
    share = (6.0 / 10.0) ** 2 * _t(1.0, N1) * _t(N1, N2) * _t(N2, 1.0)    # 0.322
    assert got["fraction"] == pytest.approx(share, abs=max(0.02, 3 * got["sigma_w"]))


BK7, F2 = ("N-BK7", "schott"), ("F2", "schott")


def _doublet_optic():
    rows = [(math.inf, 5.0, None), (61.07, 4.0, BK7), (-44.5, 2.5, F2), (-128.7, 95.0, None)]
    return prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 3.5, 5.0], stop=1, wavelengths_um=[D_LINE_UM],
                              primary_um=D_LINE_UM)


def test_a_moved_group_reads_back_and_the_two_traces_still_agree():
    optic = _doublet_optic()
    assert glass_groups(optic) == [[2, 3, 4]] and group_offsets(optic) == [(0.0, 0.0)]
    moved = moved_optic(optic, [(0.05, -0.2)])
    assert group_offsets(optic) == [(0.0, 0.0)]                              # a copy
    (d, t), = group_offsets(moved)
    assert d == pytest.approx(0.05, abs=1e-12) and t == pytest.approx(-0.2, abs=1e-12)
    assert section_of(moved).offsets[0] == pytest.approx((0.05, -0.2))
    assert section_of(moved).semi_diameters == section_of(optic).semi_diameters   # its rims kept
    got = compare_section(moved)
    assert got["agree"] and got["worst_mm"] < TOLERANCE_MM and got["one_stopped"] == 0
    on_axis = compare_section(optic)["table"][2]["optiland_mm"]
    assert got["table"][2]["optiland_mm"] - on_axis < -0.04                  # moved down, the image with it


def test_a_group_moved_apart_or_an_air_surface_moved_is_refused():
    moved = moved_optic(_doublet_optic(), [(0.05, 0.0)])
    moved.surfaces[3].geometry.cs.y = 0.0
    with pytest.raises(ValueError, match="one rigid piece"):
        group_offsets(moved)
    stop_moved = _doublet_optic()
    stop_moved.surfaces[1].geometry.cs.y = 0.1
    with pytest.raises(ValueError, match="in no group"):
        group_offsets(stop_moved)
    with pytest.raises(ValueError, match="one \\(decenter, tilt_deg\\) per group"):
        moved_optic(_doublet_optic(), [])


def test_a_decentred_doublet_moves_the_3d_image_as_the_sequential_one():
    warnings.simplefilter("ignore")
    optic, moved = _doublet_optic(), moved_optic(_doublet_optic(), [(0.2, 0.0)])

    def centroids(o):
        from optiland.analysis import SpotDiagram
        seq = float(np.mean(SpotDiagram(o, fields=[(0.0, 0.0)], wavelengths=[D_LINE_UM], num_rings=12).data[0][0].y))
        s3 = to_3d(section_of(o).lit_scene([0.0], 20.0, ray_density=0.5), "revolve")
        spot = spot_3d(trace_3d(s3, rays=4000), "image")
        return seq, spot["centroid_mm"][0], spot["rms_mm"] / math.sqrt(spot["rays"])
    (s0, c0, e0), (s1, c1, e1) = centroids(optic), centroids(moved)
    assert s1 - s0 == pytest.approx(-0.2143, abs=1e-3)                       # the sequential trace's shift
    assert (c1 - c0) == pytest.approx(s1 - s0, abs=max(0.02, 4 * math.hypot(e0, e1)))


def test_the_beams_are_the_lens_own_pupils():
    optic = _doublet_optic()
    on, edge = field_pupils(optic, (0.0, 1.0))
    assert on["angle_deg"] == pytest.approx(0.0, abs=1e-12) and (on["low"], on["high"]) == pytest.approx((-10.0, 10.0))
    assert edge["angle_deg"] == pytest.approx(5.0, abs=1e-9)                 # the stop is in front: the full pupil
    assert edge["high"] - edge["low"] == pytest.approx(20.0, abs=1e-9)
    assert on["depth"] == pytest.approx(20.0) and edge["depth"] == pytest.approx(20.0)   # out of the plane: the pupil
    wide = prescription_optic([(math.inf, 5.0, None), (61.07, 4.0, BK7), (-44.5, 2.5, F2), (-128.7, 95.0, None)],
                              epd=20.0, field_angles_deg=[0.0, 30.0], stop=1, wavelengths_um=[D_LINE_UM],
                              primary_um=D_LINE_UM)
    far = field_pupils(wide, (1.0,))[0]                                       # across the oblique beam: an ellipse
    across = (far["high"] - far["low"]) * math.cos(math.radians(far["angle_deg"]))
    assert far["depth"] / across == pytest.approx(1.0 / math.cos(math.radians(30.0)), rel=1e-9)
    beams = [o for o in lit_section(wide, (0.0, 1.0)).objs if str(getattr(o, "name", "")).startswith("field_")]
    assert [b.depth_3d for b in beams] == pytest.approx([20.0, 20.0])
    beam = next(o for o in lit_section(optic, (1.0,)).objs if getattr(o, "name", None) == "field_1")
    width = math.hypot(beam.p2["x"] - beam.p1["x"], beam.p2["y"] - beam.p1["y"])
    assert width == pytest.approx(20.0 * math.cos(math.radians(5.0)), abs=1e-9)
