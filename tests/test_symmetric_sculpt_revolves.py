"""
Python-specific module: test a symmetrically sculpted lens revolved in 3D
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
A sculpted RR lens whose edits kept its symmetry revolves into a 3D solid
===============================================================================
The core declares a sculpted glass revolvable exactly when its edits keep
every constraint its base declares (C-SYM-03). Here the bridge takes such a
glass: symmetric edits on both surfaces, its profile exported with the
declaration it gives, built in 3D as a solid of revolution. With one edit
declared a break, the declaration is free, and a revolve export is refused
naming the broken pair.
===============================================================================
"""

import pytest

from ray_tracing_shapely.analysis.sculpted_glass import SculptedGlass
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.compare_jobs import check_profile, components_3d

RR = {"e1": [-1.0, 2.0], "e2": [1.0, 2.0], "r1": [-0.5, -2.0], "r2": [0.5, -2.0],
      "seed_n_angle_deg": 303.3, "seed_x_angle_deg": 42.7}
SYMMETRIC = [{"edge": "N", "index": 10, "kind": "position", "delta": 0.002, "symmetric": True},
             {"edge": "X", "index": 20, "kind": "normal", "delta": 0.3, "symmetric": True}]


def _sculpted(edits):
    return SculptedGlass(Scene(), {"recipe": "RRLens", "args": RR}, edits, name="lens")


def test_a_symmetrically_sculpted_lens_is_built_as_a_solid_of_revolution():
    glass = _sculpted(SYMMETRIC)
    declaration = glass.profile_symmetry()
    assert declaration["kind"] == "revolve"
    profile = export_profile(glass, symmetry=declaration, physical_params={"n": 1.5}, numerical_params={})
    assert check_profile(profile, "lens") == "revolve"
    (solid,) = components_3d([{"name": "lens", "profile": profile, "n": 1.5}])
    assert type(solid).__name__ == "RevolvedProfileSolid"


def test_a_declared_break_is_not_revolved():
    glass = _sculpted(SYMMETRIC + [{"edge": "N", "index": 5, "kind": "position", "delta": 0.001,
                                    "symmetric": False}])
    assert glass.profile_symmetry()["kind"] == "free"
    with pytest.raises(ValueError, match=r"symmetric:lens/N/5~lens/N/46@axis"):
        export_profile(glass, symmetry={"kind": "revolve", "axis": {"point": [0.0, 0.0], "direction": [0.0, 1.0]}},
                       physical_params={"n": 1.5}, numerical_params={})
