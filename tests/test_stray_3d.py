"""
Python-specific module: test_stray_3d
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
A TIR collimator revolved, with and without a lip on its exit face; a rough
face (C-MFG-09, C-MFG-18)
===============================================================================
The design paths (12b, 12a; 22b, 22c, 22a) carry most of the light to the
detector; the paths add up to the detected flux; the lip's front carries
design light (its twin path, 22b, 22c, 22a-lip). Given the faces, each event
has its kind, read from the logged directions: the design paths match by
kind (22c a TIR), and a Fresnel ghost is a reflection. The lip's sides, built
by the bridge as absorbing (no mechanism), take the flange light; made bare
glass, as the 2D scene traces them, they give the 2D trace's flange TIR path
(22b, TIR at 22c, TIR at FL-out, out through the lip's front) at its 2D
share. A plano face given a Harvey finish and lit at normal incidence
scatters its TIS.
===============================================================================
"""

from __future__ import annotations

import json
import math
import warnings

import pytest
from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import (CollimatedSourceConfig, IrradianceDetectorConfig, NSQMaterial, NSQScene,
                                    PointSourceConfig, Spectrum)
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely_optiland.revolve import RevolvedProfileSolid, scene_placement
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.stray_3d import (bare_glass, design_events, design_faces, event_kinds, faces_of,
                                                   harvey_face, lobe_in_hemisphere, stray_paths_3d)

ray_tracing_shapely = pytest.importorskip("ray_tracing_shapely")

from ray_tracing_shapely.analysis.stray import add_lip  # noqa: E402
from ray_tracing_shapely.core.scene import Scene  # noqa: E402
from ray_tracing_shapely.optical_elements.lenses import SingletLens, TIRCollimator  # noqa: E402
from ray_tracing_shapely.optical_elements.manufacturing.finishes import HarveyFinish  # noqa: E402
from ray_tracing_shapely.optical_elements.manufacturing.scatter import tis  # noqa: E402
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile  # noqa: E402

F = (100.0, 30.0)                 # away from the world origin (KW-OPTILAND-05)


def _scan(lip: bool, kinds: bool = False, bare: bool = False):
    s = Scene()
    t = TIRCollimator(s, position=F)
    axis = t.revolve_axis()
    element = add_lip(t, "22a", fraction=0.4, depth=3.0, scene=s) if lip else t
    profile = export_profile(element, symmetry={"kind": "revolve", "axis": axis}, physical_params={},
                             numerical_params={})
    profile = bare_glass(profile) if bare else profile
    solid = RevolvedProfileSolid("L", profile, NSQMaterial(IdealMaterial(n=1.49)), cs=scene_placement(profile))
    scene = NSQScene()
    scene.add_source("S", CoordinateSystem(x=F[0], y=0.0, z=F[1], ry=math.pi / 2),
                     PointSourceConfig(Spectrum.monochromatic(0.55), total_flux=1.0, half_angle_deg=90.0))
    scene.component_registry.add(solid.name, solid)
    scene.add_detector("D", CoordinateSystem(x=F[0] + 300.0, y=0.0, z=F[1], ry=math.pi / 2),
                       IrradianceDetectorConfig(width=4000, height=4000, num_pixels_x=2, num_pixels_y=2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = scene.trace(num_rays=4000, seed=3, max_depth=20, backend=NumpyBackend(seed=3), record_paths=True)
    if kinds:
        return stray_paths_3d(res.ray_paths["events"], design_events("L", element.design_paths()),
                              emitted=res.total_flux_in, detected=res.total_flux_detected, faces=faces_of(solid))
    return stray_paths_3d(res.ray_paths["events"], design_faces("L", element.design_paths()),
                          emitted=res.total_flux_in, detected=res.total_flux_detected)


@pytest.fixture(scope="module")
def scans():
    return _scan(False), _scan(True)


def test_the_paths_add_up_to_the_detected_flux(scans):
    for sc in scans:
        assert sc.closes
        json.dumps(sc.as_dict())
        assert "closes" in sc.describe()


@pytest.mark.validation
def test_the_design_paths_carry_the_most(scans):
    plain, _ = scans
    top = {p.faces for p in plain.paths[:2]}
    assert top == {("L.22b", "L.22c", "L.22a"), ("L.12b", "L.12a")}
    assert plain.flux_of("design") > 0.4 and plain.through("L.FL-in") == 0.0


@pytest.mark.validation
def test_the_lip_front_carries_design_light(scans):
    plain, lipped = scans
    twin = next(p for p in lipped.paths if p.faces == ("L.22b", "L.22c", "L.22a-lip"))
    ring = next(p for p in lipped.paths if p.faces == ("L.22b", "L.22c", "L.22a"))
    assert twin.kind == "design" and twin.order == 0
    whole = next(p for p in plain.paths if p.faces == ("L.22b", "L.22c", "L.22a"))
    # the exit face, split by the lip; the lip's sides take some of the ring's light (it ends there)
    assert 0.85 * whole.flux < twin.flux + ring.flux < whole.flux


def test_no_design_is_refused():
    with pytest.raises(ValueError, match="no path"):
        stray_paths_3d([], [])


@pytest.fixture(scope="module")
def kinded():
    return _scan(False, kinds=True), _scan(True, kinds=True)


@pytest.fixture(scope="module")
def bare():
    """The lipped part with its sides glass: for the validation test only."""
    return _scan(True, kinds=True, bare=True)


def test_the_events_have_kinds_and_the_design_matches_by_kind(kinded):
    plain, lipped = kinded
    assert plain.closes
    top = {(p.faces, p.kinds) for p in plain.paths[:2]}
    assert top == {(("L.22b", "L.22c", "L.22a"), ("refract", "tir", "refract")),
                   (("L.12b", "L.12a"), ("refract", "refract"))}
    assert all(p.kind == "design" for p in plain.paths[:2])
    # a Fresnel ghost: Optiland draws the reflection for some rays at an interface
    assert plain.through("L.22b", "reflect") > 0
    # a TIR at the exit face, through the TIR wall's faces, is stray, though its faces are a design path's
    odd = next(p for p in plain.paths if p.kinds[:2] == ("refract", "tir") and p.faces[1] == "L.22a")
    assert odd.kind == "stray"
    assert lipped.through("L.FL-out") == 0.0


@pytest.mark.validation
def test_the_flange_tir_path_is_met_once_its_sides_are_glass(kinded, bare):
    _, lipped = kinded
    assert bare.closes
    flange = next(p for p in bare.paths if p.faces == ("L.22b", "L.22c", "L.FL-out", "L.22a-lip"))
    assert flange.kinds == ("refract", "tir", "tir", "refract") and flange.kind == "stray" and flange.order == 1
    assert 0.004 < flange.share < 0.015                     # the 2D trace's 0.82 % of the emitted
    assert lipped.flux_of("design") == pytest.approx(bare.flux_of("design"), rel=0.05)


def test_c_mfg_18_a_rough_face_is_set_its_tis_and_a_short_trace_closes():
    lens = SingletLens(Scene(), radius_front=None, radius_back=-21.6, thickness=6.0, semi_diameter=10.0, n=1.5)
    profile = export_profile(lens, symmetry={"kind": "revolve", "axis": lens.revolve_axis()},
                             physical_params={}, numerical_params={})
    plain = [sp["short_label"] for sp in profile["spans"] if sp.get("mechanism") is None]
    assert plain
    assert [sp["mechanism"] for sp in bare_glass(profile)["spans"] if sp["short_label"] in plain] == \
        ["refract"] * len(plain)
    assert [sp["mechanism"] for sp in bare_glass(profile, keep=plain)["spans"] if sp["short_label"] in plain] == \
        [None] * len(plain)
    assert [sp.get("mechanism") for sp in profile["spans"] if sp["short_label"] in plain] == [None] * len(plain)
    solid = RevolvedProfileSolid("L", profile, NSQMaterial(IdealMaterial(n=1.5)), cs=scene_placement(profile))
    info = harvey_face(solid.face("S1"), HarveyFinish(300.0), n=1.5, wavelength_um=0.55)
    assert info["tis"] == tis(300.0, 0.55, 1.5) and info["lobe_in_hemisphere"] == lobe_in_hemisphere(0.01, 2.0)
    assert info["scatter_fraction"] == min(info["tis"] / info["lobe_in_hemisphere"], 1.0)
    assert solid.face("S1").scatter_fraction == info["scatter_fraction"]
    scene = NSQScene()
    scene.add_source("C", CoordinateSystem(x=-20.0, ry=math.pi / 2),
                     CollimatedSourceConfig(Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=5.0))
    scene.component_registry.add(solid.name, solid)
    scene.add_detector("D", CoordinateSystem(x=200.0, ry=math.pi / 2),
                       IrradianceDetectorConfig(width=4000, height=4000, num_pixels_x=2, num_pixels_y=2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = scene.trace(num_rays=1000, seed=5, max_depth=20, backend=NumpyBackend(seed=5), record_paths=True)
    sc = stray_paths_3d(res.ray_paths["events"], design_events("L", lens.design_paths()), emitted=res.total_flux_in,
                        detected=res.total_flux_detected, faces=faces_of(solid))
    assert sc.closes
    events = res.ray_paths["events"]
    records = split_rays(events)
    kinds = event_kinds(records, faces_of(solid), {int(i): float(w) for i, w in zip(events["ray_id"],
                                                                                    events["wavelength"])})
    assert "scatter" in {kinds[r.ray_id][0] for r in records if r.path and r.path[0] == "L.S1"}


@pytest.mark.validation
def test_c_mfg_18_a_rough_face_scatters_its_tis():
    """A plano face lit at normal incidence: its TIS, Optiland's lobe beyond β = 1 made up."""
    lens = SingletLens(Scene(), radius_front=None, radius_back=-21.6, thickness=6.0, semi_diameter=10.0, n=1.5)
    profile = export_profile(lens, symmetry={"kind": "revolve", "axis": lens.revolve_axis()},
                             physical_params={}, numerical_params={})
    solid = RevolvedProfileSolid("L", profile, NSQMaterial(IdealMaterial(n=1.5)), cs=scene_placement(profile))
    info = harvey_face(solid.face("S1"), HarveyFinish(300.0), n=1.5, wavelength_um=0.55)
    assert info["tis"] == pytest.approx(tis(300.0, 0.55, 1.5))
    assert info["lobe_in_hemisphere"] == pytest.approx(lobe_in_hemisphere(0.01, 2.0)) and 0.85 < info["lobe_in_hemisphere"] < 0.9
    scene = NSQScene()
    scene.add_source("C", CoordinateSystem(x=-20.0, ry=math.pi / 2),
                     CollimatedSourceConfig(Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=5.0))
    scene.component_registry.add(solid.name, solid)
    scene.add_detector("D", CoordinateSystem(x=200.0, ry=math.pi / 2),
                       IrradianceDetectorConfig(width=4000, height=4000, num_pixels_x=2, num_pixels_y=2))
    n = 20_000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = scene.trace(num_rays=n, seed=5, max_depth=20, backend=NumpyBackend(seed=5), record_paths=True)
    sc = stray_paths_3d(res.ray_paths["events"], design_events("L", lens.design_paths()), emitted=res.total_flux_in,
                        detected=res.total_flux_detected, faces=faces_of(solid))
    assert sc.closes
    # at the face: the share of its hits that scatter into the hemisphere is its TIS, to the Monte Carlo's noise
    events = res.ray_paths["events"]
    records = split_rays(events)
    kinds = event_kinds(records, faces_of(solid), {int(i): float(w) for i, w in zip(events["ray_id"],
                                                                                    events["wavelength"])})
    at_s1 = [kinds[r.ray_id][0] for r in records if r.path and r.path[0] == "L.S1"]
    share = at_s1.count("scatter") / len(at_s1)
    assert share == pytest.approx(info["tis"], abs=4.0 * math.sqrt(info["tis"] / len(at_s1)))
    assert set(at_s1) == {"refract", "reflect", "scatter"}
    # on the detector, less: the widest scatter leaves by the rim
    assert 0.5 * info["tis"] < sc.through("L.S1", "scatter") < info["tis"]
