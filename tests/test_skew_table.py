"""
Python-specific module: test the skew table and a light guide's ends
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
Rays sorted by the skew invariant they were launched with, and how each band
ended.
===============================================================================
"""

import numpy as np
import pytest
from optiland.materials import IdealMaterial
from optiland.nonsequential.materials.nsq_material import NSQMaterial

from ray_tracing_shapely.analysis.common_setups import RaySet
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.core.scene_objs import Glass
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.invariants import GUIDE_ENDS, guide_end, skew_table
from ray_tracing_shapely_optiland.revolve import RevolvedProfileSolid, scene_placement
from ray_tracing_shapely_optiland.setup_trace import trace_setup_3d

REVOLVE = {"kind": "revolve", "axis": {"point": [0.0, 0.0], "direction": [1.0, 0.0]}}


def _rod():
    path = [{"x": x, "y": y, "arc": False} for x, y in ((0, -5), (40, -5), (40, 5), (0, 5))]
    prof = export_profile(Glass(Scene(), {"path": path, "refIndex": 1.41}), symmetry=REVOLVE, physical_params={},
                          numerical_params={}, mechanisms="refract")
    face_in = next(sp["short_label"] for sp in prof["spans"]
                   if all(abs(p[0]) < 1e-12 for p in prof["points"][sp["index_start"]:sp["index_end"]]))
    solid = RevolvedProfileSolid("rod", prof, NSQMaterial(optiland_material=IdealMaterial(n=1.41)),
                                 cs=scene_placement(prof))
    return solid, prof, f"rod.{face_in}"


def test_the_skew_table_bands_rays_by_their_launch_h():
    solid, prof, face_in = _rod()
    rng = np.random.default_rng(5)
    n = 600
    r, ph = 4.0 * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    pos = np.c_[np.full(n, -0.01), r * np.cos(ph), r * np.sin(ph)]
    tilt = np.radians(30.0) * rng.random(n)
    meridional = np.arange(n) < n // 3                       # in the plane through the axis and the point
    az = np.where(meridional, ph, 2 * np.pi * rng.random(n))
    d = np.c_[np.cos(tilt), np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az)]
    trace = trace_setup_3d([solid], RaySet(pos, d, np.full(n, 1.0 / n), 3, "led", 1.0), max_depth=60)
    table = skew_table(trace.records, prof["symmetry"], [0, 0.01, 1, 2, 3], lambda rec: guide_end(rec, face_in))
    assert table.kind == "h" and table.ends == GUIDE_ENDS
    assert table.rays.sum() == n and table.flux.sum() == pytest.approx(1.0)
    h = np.abs(pos[:, 1] * d[:, 2] - pos[:, 2] * d[:, 1])        # h = n (r x d) . a, n = 1 in air
    assert table.rays[0] == int((h < 0.01).sum()) >= meridional.sum()      # a meridional ray has h = 0
    ends = {guide_end(rec, face_in) for rec in trace.records}
    assert {"never", "out"} <= ends <= set(GUIDE_ENDS)
    sh = table.shares()
    assert np.allclose(sh.sum(axis=1)[table.rays > 0], 1.0)
    rows = table.rows(among=("back", "out"))
    assert len(rows) == 4 and rows[0]["rays"] == table.rays[0]
    with pytest.raises(ValueError, match="end class"):
        skew_table(trace.records, prof["symmetry"], [0, 1], lambda rec: "sideways")
