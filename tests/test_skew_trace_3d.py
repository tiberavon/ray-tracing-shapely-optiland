"""
Python-specific module: test skew trace 3d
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
A skew ray traced in the 2D section is the 3D bridge's ray (C-GRIN-03)
===============================================================================
One ray, as a one-record rayfile, through the solid the bridge revolves from
the element's profile; its section trace (`skew_trace.trace_skew`) meets the
same faces in the same order at the same points. The bridge splits a ray at a
refracting face by Fresnel's odds, so the rays compared are its records that
took the transmitted branch every time (the section trace follows that one).
A revolved singlet; the RXI (Figure 9.70) through its mirrors, a total internal
reflection and its spline faces.
===============================================================================
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import IrradianceDetectorConfig, NSQMaterial, NSQScene
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.generators import Revolve
from ray_tracing_shapely.optical_elements.lenses import SingletLens
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely.optical_elements.prisms.rxi_direct import RXIOpticDirect
from ray_tracing_shapely.optical_elements.skew_trace import trace_skew
from ray_tracing_shapely.optical_elements.sources.rayfile import Rayfile
from ray_tracing_shapely.optical_elements.sources.source_spec import source_axes
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.revolve import RevolvedProfileSolid, scene_placement
from ray_tracing_shapely_optiland.sources import add_rayfile_source_3d, scene_to_world

_AX = source_axes({"direction_deg": 0.0, "roll_deg": 0.0})
_FILE = np.column_stack([scene_to_world(_AX["e_out"]), scene_to_world(_AX["e_in"]), scene_to_world(_AX["n"])])
_S2W = np.column_stack([scene_to_world(v) for v in np.eye(3)])        # scene (a, b, c) -> world
_W2S = np.linalg.inv(_S2W)


def _bridge(element, axis, start, direction, copies=40):
    """The bridge's records of one ray (``copies`` times over), in the scene frame: (faces, points)."""
    profile = export_profile(element, symmetry={"kind": "revolve", "axis": axis}, physical_params={},
                             numerical_params={})
    mirrors = {s["short_label"]: 1.0 for s in profile["spans"] if s["mechanism"] == "reflect"}
    scene = NSQScene()
    scene.component_registry.add("E", RevolvedProfileSolid("E", profile, NSQMaterial(IdealMaterial(n=1.5)),
                                                           reflectances=mirrors or None,
                                                           cs=scene_placement(profile)))
    d = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    ray = Rayfile(positions=(_FILE.T @ (_S2W @ np.asarray(start, dtype=float)))[None, :],
                  directions=(_FILE.T @ (_S2W @ d))[None, :], flux=np.array([1.0]))
    add_rayfile_source_3d(scene, "ray", ray, (0.0, 0.0), 0.0, wavelength_um=0.55)
    scene.add_detector("far", CoordinateSystem(x=1e4, ry=math.pi / 2),
                       IrradianceDetectorConfig(width=1.0, height=1.0, num_pixels_x=1, num_pixels_y=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = scene.trace(num_rays=copies, seed=1, max_depth=40, backend=NumpyBackend(seed=1), record_paths=True)
    return [(r.faces, np.array([_W2S @ q for q in r.points])) for r in split_rays(res.ray_paths["events"])]


def _compare(element, axis, start, direction, **kw):
    tr = trace_skew(element, np.asarray(start, dtype=float), np.asarray(direction, dtype=float),
                    generator=Revolve(tuple(axis["point"]), tuple(axis["direction"])), **kw)
    want = tuple("E." + label for label in tr.labels)
    same = [pts for faces, pts in _bridge(element, axis, start, direction) if faces[:len(want)] == want]
    assert same, f"no bridge record took the path {want}"
    worst = max(np.abs(pts[1:1 + len(tr.events)] - np.array([ev.point for ev in tr.events])).max() for pts in same)
    return tr, worst


@pytest.mark.validation
def test_c_grin_03_a_revolved_singlet():
    lens = SingletLens(Scene(), radius_front=60.0, radius_back=-20.0, thickness=5.0, semi_diameter=10.0, n=1.5)
    tr, worst = _compare(lens, lens.revolve_axis(), (-20.0, 3.0, 4.0), (1.0, -0.1, -0.15))
    assert tr.labels == ("S1", "S2") and abs(tr.invariant) > 0.04 and worst < 1e-9


@pytest.fixture(scope="module")
def rxi():
    return RXIOpticDirect(Scene(), (-1.0, 0.0), (1.0, 0.0), theta_deg=10.0, n=1.5, edges="spline")


@pytest.mark.validation
@pytest.mark.parametrize("start, kinds", [
    ((4.5, 3.0, 0.0), ["refract", "reflect", "tir", "refract"]),          # top, MB, TIR at the top, cavity
    ((3.0, 3.0, 2.5), ["refract", "reflect", "reflect", "refract"]),      # top, MB, MT, cavity
])
def test_c_grin_03_the_rxis_skew_rays(rxi, start, kinds):
    a = math.radians(5.0)
    direction = (0.6 * math.sin(a), -math.cos(a), 0.8 * math.sin(a))
    tr, worst = _compare(rxi, {"point": [0.0, 0.0], "direction": [0.0, 1.0]}, start, direction,
                         end=lambda q: q[1] if abs(q[0]) < 1.4 else 1.0)
    assert [ev.kind for ev in tr.events] == kinds and abs(tr.invariant) > 0.05 and worst < 1e-9
