"""
Python-specific module: test lens zoom -- a zoom's positions solved, as configurations, and one lens optimised over several: functional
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
lens_zoom, lens_configurations
===============================================================================
A two-group NP lens made up here (a negative N-BK7 singlet, then a stop and two
positive singlets; not a book's lens). Each zoom position has the focal length
asked for, its image at focus, its F-number and its field for the image
height; the core's thick-group layout places the groups where Optiland's solve
does; the positions are Optiland configurations with their cam table. One
element moved by nothing is the nominal lens, moved across the axis it changes
the field's two sides oppositely; a problem over configurations reaches its
target; Table 10.8's configurations are made; element tolerances reach
Optiland's tolerancing. A made-up zoom listing with positions (one an object
at a finite distance) built per position: Optiland's focal length and image
the core record's, the aspheric surface carried. Refusals. The book's zoom and the desensitised Cooke
triplet are in `notebooks/46_lens_evaluation_and_systems/46_p6_zoom_and_configurations`.
===============================================================================
"""
import math
import warnings

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.imaging.zoom import ListingPosition, ZoomListing, two_group_position
from ray_tracing_shapely_optiland.imaging import D_LINE_UM, prescription_optic
from ray_tracing_shapely_optiland.lens_configurations import (Configuration, ConfigurationProblem, desensitising,
                                                              element_moved, elements, focal_length_residual,
                                                              nominal, nominal_only, wavefront_residuals)
from ray_tracing_shapely_optiland.lens_tolerance import build_tolerancing
from ray_tracing_shapely_optiland.lens_zoom import (cam_table, groups_of, listing_optic, listing_optics,
                                                  rms_across_field, zoom, zoom_position)

warnings.simplefilter("ignore")
BK7 = ("N-BK7", "schott")
ROWS = [(-60.0, 2.0, BK7), (60.0, 30.0, None), (math.inf, 2.0, None), (40.0, 5.0, BK7), (-40.0, 2.0, None),
        (30.0, 4.0, BK7), (200.0, 30.0, None)]
GAP, BACK = 2, 7


def _lens():
    return prescription_optic(ROWS, epd=8.0, field_angles_deg=[0.0, 5.0, 10.0], wavelengths_um=[D_LINE_UM],
                              primary_um=D_LINE_UM, stop=3)


def _efl(o):
    return float(np.ravel(o.paraxial.f2())[0])


def test_a_position_has_its_focal_length_image_f_number_and_field():
    z = zoom_position(_lens(), GAP, BACK, 27.0, image_height=4.0, f_number=4.0)
    assert _efl(z) == pytest.approx(27.0, rel=1e-9)
    y = np.ravel(z.paraxial.marginal_ray()[0])
    assert abs(float(y[-1])) < 1e-9                                       # the image at paraxial focus
    assert float(np.ravel(z.paraxial.FNO())[0]) == pytest.approx(4.0)
    assert float(z.fields.max_y_field) == pytest.approx(math.degrees(math.atan(4.0 / 27.0)))


def test_the_core_places_the_groups_where_optiland_does():
    o = _lens()
    a, b = groups_of(o, GAP)
    assert a.power < 0 < b.power
    for f in (24.0, 27.0, 30.0):
        row = cam_table([zoom_position(o, GAP, BACK, f)], GAP, BACK)[0]
        p = two_group_position(a, b, f)
        assert (row["gap"], row["back"]) == pytest.approx((p.gap, p.back), abs=1e-6)


def test_a_zoom_is_configurations_with_a_cam_table():
    mc = zoom(_lens(), GAP, BACK, [24.0, 27.0, 30.0])
    table = cam_table(mc.configurations, GAP, BACK)
    assert [round(r["focal_length"], 9) for r in table] == [24.0, 27.0, 30.0]
    assert table[0]["gap"] > table[1]["gap"] > table[2]["gap"]            # NP: longer, the groups closer
    assert table[0]["back"] < table[2]["back"]
    spots = rms_across_field(mc.configurations[1], [0.0, 1.0])
    assert all(math.isfinite(s) and s > 0 for s in spots)


def test_an_element_moved_and_a_problem_over_configurations():
    o = _lens()
    o.image_solve()
    wf = wavefront_residuals(((0.0, 0.0), (0.0, 1.0), (0.0, -1.0)))
    base = np.array(wf(o))
    assert np.array_equal(np.array(wf(element_moved("decenter", (4, 5), 0.0)(o))), base)
    moved = np.array(wf(element_moved("decenter", (4, 5), 0.05)(o))) - base
    assert abs(moved[1]) > 1e-4 and moved[1] * moved[2] < 0                # the field's two sides change oppositely
    p = ConfigurationProblem(o, [(6, "radius")], [Configuration(nominal, [focal_length_residual(23.0)], "f")],
                             image_solve=True)
    out = p.solve(max_nfev=50)
    assert _efl(p.optic) == pytest.approx(23.0, rel=1e-6) and out["merit_after"] < out["merit_before"]
    d = desensitising(o, [(1, "radius")])
    assert [c.label for c in d.configurations] == ["nominal"] + [
        f"element S{a}-{b} {k} {v:g}" for k, v in (("decenter", 0.025), ("tilt", 0.05)) for a, b in elements(o)]
    assert len(nominal_only(d).configurations) == 1


def test_element_tolerances_reach_optilands_tolerancing():
    t = build_tolerancing(_lens(), {"element_decenter": 0.02, "element_tilt_deg": 0.05})
    assert len(t.perturbations) == len(elements(_lens())) * 2 * 2
    with pytest.raises(ValueError, match="under tilts or decentres"):
        build_tolerancing(_lens(), {"element_decenter": 0.02}, compensator="quick_focus")


def test_refusals():
    o = _lens()
    with pytest.raises(ValueError, match="1 <= gap < back"):
        zoom_position(o, 5, 3, 27.0)
    with pytest.raises(ValueError, match="the compensator is the image distance"):
        zoom_position(o, 2, 4, 27.0)
    with pytest.raises(ValueError, match="no gap from"):
        zoom_position(o, GAP, BACK, 60.0)
    with pytest.raises(ValueError, match="moved by one of"):
        element_moved("roll", (1, 2), 0.1)


def test_a_zoom_listing_built_at_each_position():
    # a made-up minus-plus listing: the gap after surface 2 and the image distance move; position 2 brings the
    # object in to 500 mm; surface 1 aspheric (paraxially nothing)
    z = ZoomListing(radii=(80.0, 20.0, 30.0, -60.0), thicknesses=(2.0, 30.0, 4.0, 40.0), indices=(1.6, 1.0, 1.5, 1.0),
                    stop=3, abbe=(40.0, 0.0, 0.0, 0.0), conics={1: -1.0}, aspherics={1: (1e-6,)},
                    clear=(12.0, 9.0, 8.0, 8.0),
                    positions=(ListingPosition({2: 30.0}), ListingPosition({2: 10.0, 4: 55.0}),
                               ListingPosition({0: 500.0, 2: 10.0, 4: 55.0})))
    optics = listing_optics(z, fields=(0.0,), wavelengths_um=(D_LINE_UM,))    # the Abbe glass is exact at d
    assert len(optics) == 3
    for k, o in enumerate(optics[:2]):
        assert _efl(o) == pytest.approx(z.efl(k), rel=1e-9)
    near = listing_optic(z, 2, fields=(0.0, 1.0), wavelengths_um=(D_LINE_UM,))
    assert float(np.ravel(near.surfaces.surfaces[0].thickness)[0]) == pytest.approx(500.0)
    # the paraxial image of the near object: a marginal ray's height on a plane at the core's back focus
    near.updater.set_thickness(z.back_focus(2), 4)
    r = near.trace_generic(0.0, 0.0, 0.0, 0.001, D_LINE_UM)
    assert abs(float(np.ravel(r.y)[0])) < 1e-6
    assert near.surfaces.surfaces[1].geometry.k == pytest.approx(-1.0)
    with_epd = listing_optic(z, 0, epd=6.0)
    assert float(with_epd.aperture.value) == pytest.approx(6.0)
    with pytest.raises(ValueError):
        listing_optic(z, 3)
    with pytest.raises(ValueError):
        listing_optic(ZoomListing(radii=(50.0,), thicknesses=(5.0,), indices=(1.5,), stop=1,
                                  positions=(ListingPosition({}),)), 0)
