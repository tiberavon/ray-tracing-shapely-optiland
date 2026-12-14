"""
Python-specific module: test a span's scatter and the refused absorbing solid (C-BRIDGE-24)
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
A span's declared scatter reaches its face; a solid with no transmitting span is
refused.
===============================================================================
"""

import math

import numpy as np
import pytest
from optiland.materials import IdealMaterial
from optiland.nonsequential.materials.nsq_material import NSQMaterial

from ray_tracing_shapely.analysis.common_setups import RaySet
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.manufacturing.finishes import LambertianFinish
from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.revolve import RevolvedProfileSolid, scene_placement
from ray_tracing_shapely_optiland.scene_bridge import ExtrudedPolygonSolid
from ray_tracing_shapely_optiland.setup_trace import trace_setup_3d
from ray_tracing_shapely_optiland.span_scatter import check_transmitting

GLASS = NSQMaterial(optiland_material=IdealMaterial(n=1.5))
REVOLVE = {"kind": "revolve", "axis": {"point": [0.0, 0.0], "direction": [1.0, 0.0]}}


def _plate(front_scatter=None):
    """A plate 2 thick and 20 across, its front face at a = 0; every span refracts."""
    prism = BasePrism.from_vertices(Scene(), [(0, -10), (2, -10), (2, 10), (0, 10)], n=1.5)
    prof = export_profile(prism, symmetry=REVOLVE, physical_params={}, numerical_params={})
    for sp in prof["spans"]:
        sp["mechanism"] = "refract"
        pts = prof["points"][sp["index_start"]:sp["index_end"]]
        if front_scatter is not None and all(abs(p[0]) < 1e-12 for p in pts):
            sp["scatter"] = front_scatter
    return prof


def _beam(n, seed=3):
    rng = np.random.default_rng(seed)
    r, ph = 4.0 * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    pos = np.c_[np.full(n, -1.0), r * np.cos(ph), r * np.sin(ph)]
    return RaySet(pos, np.tile([1.0, 0.0, 0.0], (n, 1)), np.full(n, 1.0 / n), 3, "beam", 1.0)


def _after_front(prof, n=4000):
    solid = RevolvedProfileSolid("plate", prof, GLASS, cs=scene_placement(prof))
    trace = trace_setup_3d([solid], _beam(n), max_depth=6)
    return solid, [r for r in trace.records if len(r.directions) > 2]


def test_c_bridge_24_a_lambertian_span_scatters_its_fraction():
    f = 0.4
    solid, recs = _after_front(_plate({"model": "lambertian", "fraction": f, "transmissive_fraction": 0.0}))
    front = next(k for k, v in solid.scatter.items())
    assert solid.scatter[front] == {"model": "lambertian", "scatter_fraction": f, "transmissive_fraction": 0.0}
    assert solid.build_report == {"absorbing": [], "scattering": solid.scatter}
    d = np.array([r.directions[2] for r in recs])          # the direction leaving the front face
    axial = np.abs(np.abs(d[:, 0]) - 1.0) < 1e-9
    share = 1.0 - axial.mean()
    assert share == pytest.approx(f, abs=4 * math.sqrt(f * (1 - f) / len(recs)))


def test_c_bridge_24_a_lambertian_lobe_is_cos_theta():
    """Every hit scattered back into air: the share within θ of the normal is sin²θ."""
    _, recs = _after_front(_plate({"model": "lambertian", "fraction": 1.0, "transmissive_fraction": 0.0}))
    d = np.array([r.directions[-1] for r in recs if r.end == "escaped"])
    assert len(d) > 3500 and np.all(d[:, 0] < 0)            # all back into the incident hemisphere
    cos_t = -d[:, 0]
    sigma = math.sqrt(0.25 / len(d))
    for theta in (30.0, 45.0, 60.0):
        assert (cos_t > math.cos(math.radians(theta))).mean() == pytest.approx(
            math.sin(math.radians(theta)) ** 2, abs=4 * sigma)
    assert cos_t.mean() == pytest.approx(2.0 / 3.0, abs=4 * math.sqrt(1 / 18 / len(d)))


def test_c_bridge_24_the_2d_finish_reaches_the_3d_face():
    prism = BasePrism.from_vertices(Scene(), [(0, -10), (2, -10), (2, 10), (0, 10)], n=1.5)
    labels = [s["short_label"] for s in export_profile(prism, symmetry=REVOLVE, physical_params={},
                                                       numerical_params={})["spans"]]
    if labels[0] is None:
        pytest.skip("from_vertices gives no labels to set a finish by")
    prism.set_finish(labels[0], LambertianFinish(0.7, transmissive_fraction=0.5))
    prof = export_profile(prism, symmetry=REVOLVE, physical_params={}, numerical_params={})
    prof["spans"] = [dict(sp, mechanism="refract") for sp in prof["spans"]]
    solid = RevolvedProfileSolid("p", prof, GLASS)
    face = solid.face(labels[0])
    assert face.scatter_fraction == pytest.approx(0.7) and face.bsdf.transmissive_fraction == 0.5


def test_c_bridge_24_refusals(tmp_path):
    bare = _plate()
    for sp in bare["spans"]:
        sp["mechanism"] = None
    with pytest.raises(ValueError, match="every span of the profile has mechanism null"):
        RevolvedProfileSolid("x", bare, GLASS)
    with pytest.raises(ValueError, match="stray_3d.bare_glass"):
        check_transmitting(bare, "x")
    one_null = _plate()
    one_null["spans"][-1]["mechanism"] = None                # one absorber stays, and is reported
    solid = RevolvedProfileSolid("y", one_null, GLASS)
    assert len(solid.build_report["absorbing"]) == 1
    bad = _plate({"model": "glitter", "fraction": 0.5})
    with pytest.raises(ValueError, match="scatter model 'glitter'"):
        RevolvedProfileSolid("z", bad, GLASS)
    blk = _plate({"model": "lambertian", "fraction": 0.5})
    next(sp for sp in blk["spans"] if sp.get("scatter"))["mechanism"] = None
    with pytest.raises(ValueError, match="cannot scatter"):
        RevolvedProfileSolid("w", blk, GLASS)
    extr = export_profile(BasePrism.from_vertices(Scene(), [(0, 0), (2, 0), (2, 3), (0, 3)], n=1.5),
                          symmetry={"kind": "extrude", "plane_axes": ["x", "z"], "extrude_axis": "y",
                                    "length": 5.0}, physical_params={}, numerical_params={})
    with pytest.raises(ValueError, match="ExtrudedPolygonSolid"):
        ExtrudedPolygonSolid("e", extr, GLASS)


def test_c_bridge_24_a_tabulated_span_reads_its_table_from_the_profile_folder(tmp_path):
    (tmp_path / "frost.csv").write_text("\n".join(f"{ti}, {ts}, {1 / math.pi}" for ti in (0.0, 90.0)
                                                for ts in range(0, 91, 10)), encoding="utf-8")
    prof = _plate({"model": "tabulated", "path": "frost.csv", "fraction": 0.3, "transmissive_fraction": 0.5})
    solid = RevolvedProfileSolid("t", prof, GLASS, base_dir=tmp_path)
    (entry,) = solid.scatter.values()
    assert entry["path"] == str(tmp_path / "frost.csv") and entry["scatter_fraction"] == 0.3
