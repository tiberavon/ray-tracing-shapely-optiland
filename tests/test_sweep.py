"""
Python-specific module: test the swept pipe, its torus sections and its invariants (C-BRIDGE-25)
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
"""


import math

import numpy as np
import pytest

pytest.importorskip("optiland")

from optiland.materials import IdealMaterial
from optiland.nonsequential.components.volume import NonWatertightVolumeError
from optiland.nonsequential.materials.nsq_material import NSQMaterial

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.light_pipe import LightPipe
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.eye_jobs import lambertian_disc_rays
from ray_tracing_shapely_optiland.geometry import TorusSectionGeometry
from ray_tracing_shapely_optiland.invariants import Frame, guide_end, sweep_invariants
from ray_tracing_shapely_optiland.revolve import RevolvedProfileSolid, scene_placement
from ray_tracing_shapely_optiland.setup_trace import trace_setup_3d
from ray_tracing_shapely_optiland.sweep import SweptProfileSolid

GLASS = NSQMaterial(optiland_material=IdealMaterial(n=1.41))
BENT = [("line", 60), ("arc", 30, 90), ("line", 10)]


def _profile(centre_line, kind="sweep", **kw):
    pipe = LightPipe(Scene(), centre_line=centre_line, diameter=10, **kw)
    sym = pipe.sweep_symmetry() if kind == "sweep" else {"kind": "revolve", "axis": pipe.revolve_axis()}
    return export_profile(pipe, symmetry=sym, physical_params={}, numerical_params={})


def _first_root(g, o, d, t_max=200.0, steps=40001):
    """The first crossing within the section, by sampling the torus equation and bisecting."""
    ts = np.linspace(1e-6, t_max, steps)
    f = g.residual(o + ts[:, None] * d)
    for k in np.nonzero(f[:-1] * f[1:] <= 0.0)[0]:
        lo, hi = ts[k], ts[k + 1]
        for _ in range(60):
            m = 0.5 * (lo + hi)
            if g.residual(o + lo * d)[0] * g.residual(o + m * d)[0] <= 0.0:
                hi = m
            else:
                lo = m
        t = 0.5 * (lo + hi)
        if g.in_section(o + t * d)[0]:
            return t
    return math.inf


def test_c_bridge_25_the_torus_intersection_is_exact():
    g = TorusSectionGeometry(30.0, 5.0, math.pi / 2)
    rng = np.random.default_rng(3)
    n = 300
    o = np.c_[rng.uniform(-40, 40, (n, 2)), rng.uniform(-8, 8, n)]
    phi = rng.uniform(0.0, math.pi / 2, n // 2)                    # half start inside the tube
    rr = 30.0 + 4.9 * np.sqrt(rng.random(n // 2)) * np.cos(rng.uniform(0, 2 * math.pi, n // 2))
    o[: n // 2] = np.c_[rr * np.cos(phi), rr * np.sin(phi), rng.uniform(-3, 3, n // 2)]
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t, normals, hit, n_geom = g.ray_intersect(o, d)
    brute = np.array([_first_root(g, o[i], d[i]) for i in range(n)])
    assert np.array_equal(hit, np.isfinite(brute)) and hit.sum() > 100
    assert np.abs(t[hit] - brute[hit]).max() < 1e-9
    p = o[hit] + t[hit, None] * d[hit]
    assert np.abs(g.residual(p)).max() < 1e-9                       # on the torus, its normal exact
    rho = np.hypot(p[:, 0], p[:, 1])
    centre = np.c_[30.0 * p[:, 0] / rho, 30.0 * p[:, 1] / rho, np.zeros(len(p))]
    assert np.allclose(n_geom[hit], (p - centre) / 5.0, atol=1e-9)
    assert np.all(np.sum(normals[hit] * d[hit], axis=1) <= 0.0)     # facing the ray


def test_c_bridge_25_grazing_rays_along_the_inner_wall():
    """Rays inside the tube that skim the bend's inner wall (the hard case of a quartic)."""
    g = TorusSectionGeometry(30.0, 5.0, math.pi / 2)
    rows = []
    for k, gap in enumerate((1e-2, 1e-3, 1e-4)):
        phi0 = math.radians(5.0 + 10.0 * k)
        rho = 25.0 + gap                                            # just inside the inner wall
        o = np.array([rho * math.cos(phi0), rho * math.sin(phi0), 0.0])
        d = np.array([-math.sin(phi0), math.cos(phi0), 0.0])        # along the wall, tangent to the circle rho
        t, _, hit, _ = g.ray_intersect(o[None, :], d[None, :])
        rows.append((bool(hit[0]), float(t[0]), _first_root(g, o, d)))
    for got, t, brute in rows:
        assert got == math.isfinite(brute)
        if got:
            assert abs(t - brute) < 1e-8


@pytest.mark.parametrize("tip, params", [("flat", {}), ("concave", {"sag": 2.0}), ("notch", {"w": 3.0, "h": 3.0})])
def test_c_bridge_25_a_straight_sweep_is_the_revolve(tip, params):
    line = [("line", 60), ("line", 10)]
    sw = _profile(line, tip=tip, tip_params=params)
    rv = _profile(line, kind="revolve", tip=tip, tip_params=params)
    swept = SweptProfileSolid("pipe", sw, GLASS)
    revolved = RevolvedProfileSolid("pipe", rv, GLASS, cs=scene_placement(rv))
    assert set(swept.surface_kinds) == set(revolved.surface_kinds)
    t1 = trace_setup_3d([swept], lambertian_disc_rays(2000, 4.9, 89.0, 1), max_depth=200, seed=1)
    t2 = trace_setup_3d([revolved], lambertian_disc_rays(2000, 4.9, 89.0, 1), max_depth=200, seed=1)
    same = [len(a.points) == len(b.points) and np.allclose(a.points, b.points, atol=1e-7)
            for a, b in zip(t1.records, t2.records)]
    assert sum(same) >= 0.998 * len(same)                          # round-off may split a ray after many bounces
    assert Frame.of(sw["symmetry"]) == Frame.of(rv["symmetry"])     # a straight sweep keeps one h


def test_c_bridge_25_a_bent_pipe_is_watertight_and_keeps_h_along_each_run():
    sw = _profile(BENT)
    pipe = SweptProfileSolid("pipe", sw, GLASS)
    assert pipe.surface_kinds == {"IN": "disc", "W1": "frustum", "W2": "torus", "W3": "frustum", "TIP": "disc"}
    assert np.allclose(pipe.end_centre, [90.0, 0.0, 40.0]) and np.allclose(pipe.end_direction, [0, 0, 1], atol=1e-12)
    trace = trace_setup_3d([pipe], lambertian_disc_rays(1000, 4.9, 89.0, 1), max_depth=200, seed=1)
    ends = [guide_end(r, "pipe.IN") for r in trace.records]
    assert ends.count("out") > 0.7 * len(ends)
    drift, both, changed = 0.0, 0, 0
    for r in trace.records:
        h = sweep_invariants(r, sw["symmetry"], 1.41)
        drift = max([drift] + [float(np.ptp(p)) for ps in h.values() for p in ps])
        if 0 in h and 2 in h:
            both += 1
            changed += abs(abs(h[0][0][0]) - abs(h[2][0][0])) > 1e-3
    assert drift < 1e-9                                             # conserved along a straight run
    assert both > 300 and changed > 0.9 * both                      # not through the bend
    with pytest.raises(ValueError, match="each straight run"):
        Frame.of(sw["symmetry"])


def test_c_bridge_25_refusals():
    sw = _profile(BENT)
    with pytest.raises(NonWatertightVolumeError):                   # a tip of another size: its rim meets nothing
        SweptProfileSolid("pipe", {**sw, "symmetry": {**sw["symmetry"], "diameter": 9.0}}, GLASS)
    with pytest.raises(ValueError, match="no span has"):
        SweptProfileSolid("pipe", {**sw, "symmetry": {**sw["symmetry"], "walls": ["W1", "W2", "W9"]}}, GLASS)
    with pytest.raises(ValueError, match="mechanism null"):
        SweptProfileSolid("pipe", {**sw, "spans": [dict(s, mechanism=None) for s in sw["spans"]]}, GLASS)
    with pytest.raises(ValueError, match="not a sweep"):
        SweptProfileSolid("pipe", _profile([("line", 60)], kind="revolve"), GLASS)
