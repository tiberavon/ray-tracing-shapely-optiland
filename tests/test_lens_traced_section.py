"""
Python-specific module: test lens traced section -- a lens's 2D section run into an agent context of its own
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
traced_section, the lens_section block's traced run, trace_lens_section
===============================================================================
A made-up cemented doublet behind its own stop, run by the 2D simulator into
a context named after it: the active context left as it was, every object
and face mapped to its surface, the direct light through surfaces 2, 3 and 4,
a ghost's two reflections named by surface, nothing at the image beside the
glasses. Its clear semi-diameters, when the record has them, are the rims: a
last face narrowed sends the direct light onto the glass's edge and onto that
surface's mount ring.
The block returns the same run, and the tool its envelope or an error.
===============================================================================
"""
import math

import pytest

from ray_tracing_shapely.analysis.agentic_tools import clear_context, get_context, list_contexts
from ray_tracing_shapely.blocks.types import BlockTypeError
from ray_tracing_shapely_optiland import lens_agentic, lens_design
from ray_tracing_shapely_optiland.imaging import C_LINE_UM, D_LINE_UM, F_LINE_UM, prescription_optic
from ray_tracing_shapely_optiland.lens_blocks import Lens, lens_section
from ray_tracing_shapely_optiland.lens_section import traced_section

BK7, F2 = ("N-BK7", "schott"), ("F2", "schott")
SPEC = lens_design.Specification("doublet", 100.0, 5.0, 3.0)


def _doublet(clear=None):
    rows = [(math.inf, 5.0, None), (61.07, 4.0, BK7), (-44.5, 2.5, F2), (-128.7, 95.0, None)]
    optic = prescription_optic(rows, epd=20.0, field_angles_deg=[0.0, 3.5, 5.0], stop=1,
                               wavelengths_um=[F_LINE_UM, D_LINE_UM, C_LINE_UM], primary_um=D_LINE_UM)
    if clear is not None:
        from optiland.physical_apertures import RadialAperture
        for k, h in enumerate(clear, start=1):
            optic.surfaces[k].aperture = RadialAperture(r_max=h)
    return optic


@pytest.fixture
def no_context():
    clear_context()
    yield
    clear_context()


def _q(ctx, sql):
    return get_context(ctx)["db"].execute(sql).fetchall()


def test_a_traced_doublet_goes_into_a_context_of_its_own_its_faces_named(no_context):
    run = traced_section(_doublet(), ray_density=1.0, overfill=1.3)
    listed = list_contexts()["data"]
    assert run["context"] == "lens (2D)" and run["context"] in [c["name"] for c in listed["contexts"]]
    assert listed["active"] != run["context"]                                          # left as it was
    assert run["semi_diameters"] == "rays" and run["field_hy"] == [0.0, 0.7, 1.0] and run["barrel"]
    assert run["tables"]["image_paths"] == run["image_rays"] > 0
    ctx = run["context"]
    assert _q(ctx, "SELECT DISTINCT surfaces FROM image_paths WHERE reflections = 0") == [("2 3 4",)]
    pairs = {p for (p,) in _q(ctx, "SELECT DISTINCT reflected_at FROM image_paths WHERE reflections = 2")}
    assert pairs and all(int(a) > int(b) for a, b in (p.split(",") for p in pairs))      # back, then forward
    assert _q(ctx, "SELECT COUNT(*) FROM image_paths WHERE met_lens = 0") == [(0,)]     # none beside the glasses
    stopped = {n for (n,) in _q(ctx, "SELECT DISTINCT object_name FROM surface_hits WHERE outcome = ''")}
    assert "stop_upper" in stopped and "stop_lower" in stopped                        # overfilled: the stop stops


def test_the_record_s_clear_semi_diameters_are_the_rims_and_a_narrow_face_stops_its_rays(no_context):
    run = traced_section(_doublet(clear=[10.0, 11.0, 11.5, 7.0]), (0.0,), ray_density=2.0, context_name="narrow")
    assert run["semi_diameters"] == "record" and run["context"] == "narrow"
    bright = "r.brightness_total > 0.5 * (SELECT MAX(brightness_total) FROM rays)"
    met = {(n, lab) for n, lab in _q("narrow", f"""SELECT DISTINCT h.object_name, h.label FROM surface_hits h
        JOIN rays r ON r.uuid = h.ray_uuid WHERE {bright}""")}
    assert ("E2", "RIM") in met                         # its edge, sloping from 11.5 mm down to the 7 mm face
    assert ("mount_4_upper", None) in met and ("mount_4_lower", None) in met     # and the ring outside 7 mm
    narrowed = _q("narrow", "SELECT COUNT(*) FROM image_paths WHERE reflections = 0")[0][0]
    full = traced_section(_doublet(clear=[10.0, 11.0, 11.5, 11.0]), (0.0,), ray_density=2.0, context_name="full")
    assert full["semi_diameters"] == "record"
    assert narrowed < _q("full", "SELECT COUNT(*) FROM image_paths WHERE reflections = 0")[0][0]
    with pytest.raises(ValueError, match="positive"):
        traced_section(_doublet(), overfill=0.0)


def test_the_block_returns_the_run_and_the_tool_its_envelope(no_context):
    lens = Lens(SPEC, _doublet(), [lens_design._snapshot(_doublet(), SPEC, "typed")])
    got = lens_section(lens, ray_density=0.5)
    assert got["traced"] == {}
    got = lens_section(lens, ray_density=0.5, traced=True, overfill=1.2)
    assert got["traced"]["context"] == "doublet (2D)" and got["traced"]["overfill"] == 1.2
    assert "faces" not in got["traced"] and got["check"]["agree"]
    with pytest.raises(BlockTypeError, match="positive"):
        lens_section(lens, traced=True, overfill=-1.0)
    assert lens_agentic.trace_lens_section()["status"] == "error"              # no lens set
    lens_agentic.set_lens_context(lens)
    out = lens_agentic.trace_lens_section(ray_density=0.5)
    assert out["status"] == "ok" and out["data"]["context"] == "doublet (2D)"
    assert lens_agentic.trace_lens_section("doublet", overfill=0.0)["status"] == "error"
