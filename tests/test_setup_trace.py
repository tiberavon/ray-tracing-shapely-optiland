"""
Python-specific module: test a common setup traced through 3D parts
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

The concentrator setup's sunlight through a revolved CPC (θ = 30°, the 3 mm receiver), in 3D: within the
acceptance nearly all of it reaches the receiver, past it none; every ray is traced once and keeps its watts;
the receiver's power is the rays' that ``arriving`` marks; the parts and their rays render from four sides. A
moulded reflector's reflectance (C-MFG-20) is the trace's: each reflection keeps that share of the watts. An
immersed receiver (a face of a revolved PMMA slab) gets the light Fresnel lets through, each ray counted once;
one embedded inside the slab (no face there) gets it too, crossed the right way, and none from its back.
"""

import numpy as np
import pytest

from ray_tracing_shapely.analysis.common_setups import ConcentratorSetup
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements import generators as gn
from ray_tracing_shapely.optical_elements.flowline import CPC
from ray_tracing_shapely.optical_elements.mirrors.spline import SplineMirror
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile, export_sheet_profile
from ray_tracing_shapely_optiland.compare_jobs import components_3d
from ray_tracing_shapely_optiland.setup_trace import (arrivals_3d, arriving, crossings_3d, delivered_3d,
                                                      exit_rays_3d, render_setup_3d, trace_setup_3d)


def _sheet(reflectance):
    s = Scene()
    c = CPC(s, 3.0, 30.0, name="cpc")
    arms = [SplineMirror.from_conic(s, m, 33) for m in c.mirrors]
    gn.declare(c, gn.Revolve((0.0, 0.0), (0.0, 1.0)))
    profile = export_sheet_profile(arms, symmetry=gn.generator_of(c).to_profile(), physical_params={},
                                   numerical_params={})
    (sheet,) = components_3d([{"name": "cpc", "profile": profile, "reflectance": reflectance}])
    return sheet, c.aperture


@pytest.fixture(scope="module")
def cpc():
    return _sheet(1.0)


def _trace(cpc, tilt, n=600):
    sheet, (d, c) = cpc
    rays = ConcentratorSetup().rays(abs(c[0] - d[0]), (0.0, d[1]), -90.0, tilt_deg=tilt, n_rays=n, lead_mm=0.5,
                                    seed=int(tilt))
    return trace_setup_3d([sheet], rays)


@pytest.mark.validation
def test_cpc_accepts_within_its_angle_and_not_past_it(cpc):
    inside = _trace(cpc, 15.0)
    got = delivered_3d(inside, (0.0, 0.0), -90.0, 3.0)
    assert len(inside.records) == inside.rays.n_rays
    assert got.of_w == pytest.approx(inside.rays.power_w)
    assert got.fraction > 0.97
    assert int(arriving(inside, (0.0, 0.0), -90.0, 3.0).sum()) == got.rays_in
    # the rays that left, as delivered_3d reads them: on the receiver's plane, within its disc, the same watts
    p, d, f = exit_rays_3d(inside)
    down = d[:, 1] < 0
    t = -p[down, 1] / d[down, 1]
    hit = p[down] + t[:, None] * d[down]
    on = np.hypot(hit[:, 0], hit[:, 2]) <= 1.5
    assert f[down][on].sum() == pytest.approx(got.power_w)
    outside = delivered_3d(_trace(cpc, 40.0), (0.0, 0.0), -90.0, 3.0)
    assert outside.power_w == 0.0


def test_render_setup_3d(cpc):
    pytest.importorskip("vtk")
    import matplotlib
    matplotlib.use("Agg")
    tr = _trace(cpc, 10.0, n=40)
    fig = render_setup_3d(tr, arrived=arriving(tr, (0.0, 0.0), -90.0, 3.0), n_show=20, end_length=1.0,
                          views=("oblique", "side"), title="cpc")
    assert len(fig.axes) == 2 and np.asarray(fig.axes[0].images[0].get_array()).size > 0


@pytest.mark.validation
def test_a_moulded_reflectors_reflectance_is_the_traces(cpc):
    from ray_tracing_shapely.optical_elements.manufacturing.shell import REFLECTANCE

    sheet, (d, c) = _sheet(REFLECTANCE.value)
    rays = ConcentratorSetup().rays(abs(c[0] - d[0]), (0.0, d[1]), -90.0, tilt_deg=15.0, n_rays=600, lead_mm=0.5,
                                    seed=15)
    ideal = delivered_3d(_trace(cpc, 15.0), (0.0, 0.0), -90.0, 3.0)
    coated = trace_setup_3d([sheet], rays)
    got = delivered_3d(coated, (0.0, 0.0), -90.0, 3.0)
    bounces = [sum(1 for f in r.faces if f) for r in coated.records]
    expected = sum(REFLECTANCE.value ** k for k in bounces) / len(bounces) * ideal.fraction
    assert got.fraction == pytest.approx(expected, abs=0.01)
    assert got.fraction < ideal.fraction


def _slab_trace(n, seed=3, n_rays=3000):
    from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism
    from ray_tracing_shapely.optical_elements.roles import Mechanism

    slab = BasePrism.from_vertices(Scene(), [(-5.0, 0.0), (5.0, 0.0), (5.0, 4.0), (-5.0, 4.0)], n=n)
    slab._edge_mechanisms = {str(k): Mechanism.REFRACT for k in range(4)}
    slab.name = "slab"
    gn.declare(slab, gn.Revolve((0.0, 0.0), (0.0, 1.0)))
    profile = export_profile(slab, physical_params={"n": n}, numerical_params={})
    (solid,) = components_3d([{"name": "slab", "profile": profile, "n": n}])
    rays = ConcentratorSetup().rays(6.0, (0.0, 4.0), -90.0, n_rays=n_rays, sun=False, seed=seed)
    return trace_setup_3d([solid], rays)


def test_a_receiver_inside_a_part_counts_its_records():
    """On 200 rays (the shares are the validation test's): a receiver inside the slab facing down gets none, and
    each reading counts the records `arriving` finds."""
    tr = _slab_trace(1.491, n_rays=200)
    assert crossings_3d(tr, (0.0, 2.0), 90.0, 6.0).power_w == 0.0
    quarter = crossings_3d(tr, (0.0, 2.0), -90.0, 3.0)
    assert 0.0 < quarter.fraction <= 1.0
    assert int(arriving(tr, (0.0, 2.0), -90.0, 3.0, receiver="inside").sum()) == quarter.rays_in
    assert int(arriving(tr, (0.0, 0.0), -90.0, 6.0, receiver="face").sum()) == arrivals_3d(tr, (0.0, 0.0), -90.0,
                                                                                            6.0).rays_in


@pytest.mark.validation
def test_a_receiver_inside_a_part_counts_each_ray_at_its_first_crossing():
    n = 1.491
    tr = _slab_trace(n)
    fresnel = ((n - 1) / (n + 1)) ** 2
    sigma = (fresnel * (1 - fresnel) / tr.rays.n_rays) ** 0.5
    # the light comes down through the top: a receiver facing up, inside the slab, gets what the top lets through
    got = crossings_3d(tr, (0.0, 2.0), -90.0, 6.0)
    assert abs(got.fraction - (1 - fresnel)) < 5 * sigma
    # facing down, it gets none: every ray meets its back first, the light reflected from the bottom included
    assert crossings_3d(tr, (0.0, 2.0), 90.0, 6.0).power_w == 0.0
    # a disc of half the width takes a quarter of the light
    quarter = crossings_3d(tr, (0.0, 2.0), -90.0, 3.0)
    assert quarter.fraction == pytest.approx(0.25 * (1 - fresnel), abs=0.03)
    # the records it counts are arriving's, inside; the face's at the bottom are arrivals_3d's
    assert int(arriving(tr, (0.0, 2.0), -90.0, 3.0, receiver="inside").sum()) == quarter.rays_in
    assert int(arriving(tr, (0.0, 0.0), -90.0, 6.0, receiver="face").sum()) == arrivals_3d(tr, (0.0, 0.0), -90.0,
                                                                                            6.0).rays_in


@pytest.mark.validation
def test_an_immersed_receiver_counts_each_ray_once():
    from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism
    from ray_tracing_shapely.optical_elements.roles import Mechanism

    n = 1.491
    slab = BasePrism.from_vertices(Scene(), [(-5.0, 0.0), (5.0, 0.0), (5.0, 4.0), (-5.0, 4.0)], n=n)
    slab._edge_mechanisms = {str(k): Mechanism.REFRACT for k in range(4)}
    slab.name = "slab"
    gn.declare(slab, gn.Revolve((0.0, 0.0), (0.0, 1.0)))
    profile = export_profile(slab, physical_params={"n": n}, numerical_params={})
    (solid,) = components_3d([{"name": "slab", "profile": profile, "n": n}])
    rays = ConcentratorSetup().rays(6.0, (0.0, 4.0), -90.0, n_rays=3000, sun=False, seed=3)
    tr = trace_setup_3d([solid], rays)
    got = arrivals_3d(tr, (0.0, 0.0), -90.0, 6.0)
    fresnel = ((n - 1) / (n + 1)) ** 2
    # each ray takes Fresnel's branch at random: the share through the top is 1 - R within the sampling
    sigma = (fresnel * (1 - fresnel) / rays.n_rays) ** 0.5
    assert abs(got.fraction - (1 - fresnel)) < 5 * sigma
    assert got.rays_in <= rays.n_rays


@pytest.mark.validation
def test_a_coated_faces_loss_reaches_a_receiver_after_it():
    # a PMMA slab, its bottom a mirror; a narrow beam at 30° comes down through the top, reflects and goes back up:
    # a receiver where only the reflected light passes gets the mirror's reflectance of it, inside the slab
    # (crossings_3d) and on its top face (arrivals_3d)
    from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism
    from ray_tracing_shapely.optical_elements.roles import Mechanism

    n = 1.491
    slab = BasePrism.from_vertices(Scene(), [(-5.0, 0.0), (5.0, 0.0), (5.0, 4.0), (-5.0, 4.0)], n=n)
    slab._edge_mechanisms = {str(k): Mechanism.REFRACT for k in range(4)}
    slab._edge_mechanisms["0"] = Mechanism.REFLECT
    slab.name = "slab"
    gn.declare(slab, gn.Revolve((0.0, 0.0), (0.0, 1.0)))
    profile = export_profile(slab, physical_params={"n": n}, numerical_params={})
    rays = ConcentratorSetup().rays(0.5, (-1.0, 4.0), -90.0, tilt_deg=30.0, n_rays=2000, sun=False, seed=3)
    got = {}
    for reflectance in (1.0, 0.5):
        (solid,) = components_3d([{"name": "slab", "profile": profile, "n": n, "reflectance": reflectance}])
        tr = trace_setup_3d([solid], rays)
        # refracted at 19.6°: down through y = 2 at x0 + 0.71, up through it at x0 + 2.14, out of the top at x0 + 2.85
        got[reflectance] = (crossings_3d(tr, (1.14, 2.0), 90.0, 0.6), arrivals_3d(tr, (1.85, 4.0), 90.0, 0.6))
    for k in range(2):
        assert got[1.0][k].fraction > 0.9
        assert got[0.5][k].fraction == pytest.approx(0.5 * got[1.0][k].fraction, rel=1e-9)
