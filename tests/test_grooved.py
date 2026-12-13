"""
Python-specific module: test mirrors cut into radial V grooves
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
Grooved mirrors (`grooved`, `C-RETRO-01`)
===============================================================================
- eq. 12.11's direction, and the share that meets one wall, are those of a V
  of two flat mirrors, ray by ray;
- an ellipse's image of an off-axis point is turned over across the meridian
  plane of each ray's mirror point (Fig. 12.85): together, a ring;
- the light of one wall, and two walls' losses, are accounted for;
- what cannot be grooved is refused.
===============================================================================
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import ExtendedSourceConfig, IrradianceDetectorConfig, NSQMaterial, NSQScene, Spectrum
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.bsdf.lambertian import LambertianBSDF
from optiland.nonsequential.components.geometry.analytic.conic import ConicGeometry
from optiland.nonsequential.components.reflective import ReflectiveComponent

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely.optical_elements.prisms.rxi_direct import RXIOpticDirect
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.grooved import GroovedReflective, groove, groove_directions
from ray_tracing_shapely_optiland.revolve import RevolvedProfileSolid, scene_placement


def _v_groove(i, x):
    """A ray (s, t, n) onto a V 1 wide, its edge on t: in at s = x, level with the rims. Out: direction, walls."""
    p, d, walls = np.array([x, 0.0, 0.5]), np.array(i, dtype=float), 0
    normals = {1: np.array([-1.0, 0.0, 1.0]) / math.sqrt(2.0), -1: np.array([1.0, 0.0, 1.0]) / math.sqrt(2.0)}
    while True:
        best = None
        for side, m in normals.items():                            # the wall n = side * s
            rate = d @ m
            if rate < 0.0:
                t = -(p @ m) / rate
                q = p + t * d
                if t > 1e-12 and 0.0 <= side * q[0] <= 0.5 and (best is None or t < best[0]):
                    best = (t, q, m)
        if best is None:
            return d, walls
        _, p, m = best
        d, walls = d - 2.0 * (d @ m) * m, walls + 1


@pytest.mark.validation
def test_c_retro_01_the_law_and_the_single_wall_share_are_a_v_grooves():
    n, s = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    for across, along in ((0.0, 0.4), (0.2, 0.0), (-0.35, 0.5), (0.7, -0.3)):
        i = np.array([across, along, -1.0])
        i /= np.linalg.norm(i)
        two, one, share = groove_directions(i[None], n, s)
        assert share[0] == pytest.approx(abs(across))               # tan psi
        out = [_v_groove(i, x) for x in (np.arange(1000) + 0.5) / 1000 - 0.5]
        assert {w for _, w in out} <= {1, 2}
        for d, walls in out:
            assert d == pytest.approx((one if walls == 1 else two)[0], abs=1e-12)
        assert np.mean([w == 1 for _, w in out]) == pytest.approx(share[0], abs=0.002)
    assert groove_directions(np.array([[0.8, 0.0, -0.6]]), n, s)[2][0] == 1.0     # past 45 degrees


F1, F2 = 2.0, 6.0                                                   # the foci, above the ellipse's vertex


def _ellipse():
    e = (F2 - F1) / (F2 + F1)
    return ConicGeometry(2.0 * F1 * F2 / (F1 + F2), -e * e, 1.0)


def _traced(mirror, x=0.1, n_rays=1500):
    scene = NSQScene()
    scene.component_registry.add("m", SimpleNamespace(name="m", surfaces=[mirror]))
    scene.add_source("p", CoordinateSystem(x=x, z=F1, rx=math.pi), ExtendedSourceConfig(
        spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, width=1e-9, height=1e-9, half_angle_deg=24.0))
    scene.add_detector("away", CoordinateSystem(z=-500.0), IrradianceDetectorConfig(width=1e-3, height=1e-3,
                                                                                     num_pixels_x=1, num_pixels_y=1))
    res = scene.trace(num_rays=n_rays, seed=4, max_depth=10, backend=NumpyBackend(seed=4), record_paths=True)
    rays = split_rays(res.ray_paths["events"])
    m, d = np.array([r.points[1] for r in rays]), np.array([r.directions[2] for r in rays])    # as it left the mirror
    assert all(r.faces[0] == "m" for r in rays)
    return m, (m + d * ((F2 - m[:, 2]) / d[:, 2])[:, None])[:, :2], rays


@pytest.mark.validation
def test_c_retro_01_an_off_axis_points_image_is_turned_over_across_each_meridian_into_a_ring():
    m, smooth, _ = _traced(ReflectiveComponent(CoordinateSystem(), _ellipse(), 1.0, name="m"))
    at, law, _ = _traced(GroovedReflective(CoordinateSystem(), _ellipse(), 1.0, name="m", single="law"))
    assert at == pytest.approx(m, abs=1e-12)
    u = m[:, :2] / np.linalg.norm(m[:, :2], axis=1)[:, None]
    over = 2.0 * np.sum(smooth * u, axis=1)[:, None] * u - smooth
    assert law == pytest.approx(over, abs=1e-9)
    assert np.linalg.norm(law, axis=1) == pytest.approx(np.linalg.norm(smooth, axis=1), abs=1e-9)
    # the spot is one blob; the ring has light all the way round
    assert np.ptp(np.arctan2(smooth[:, 1], -smooth[:, 0])) < 1.5
    assert (np.histogram(np.arctan2(law[:, 1], law[:, 0]), bins=12, range=(-math.pi, math.pi))[0] > 40).all()


def test_c_retro_01_a_coarse_trace_is_turned_over_and_its_losses_booked():
    mirror = GroovedReflective(CoordinateSystem(), _ellipse(), 0.9, name="m")
    with pytest.raises(ValueError, match="no light"):
        mirror.report()
    m, smooth, _ = _traced(ReflectiveComponent(CoordinateSystem(), _ellipse(), 1.0, name="m"), n_rays=60)
    at, law, _ = _traced(GroovedReflective(CoordinateSystem(), _ellipse(), 1.0, name="m", single="law"), n_rays=60)
    assert at == pytest.approx(m, abs=1e-12)
    u = m[:, :2] / np.linalg.norm(m[:, :2], axis=1)[:, None]
    assert law == pytest.approx(2.0 * np.sum(smooth * u, axis=1)[:, None] * u - smooth, abs=1e-9)
    _, walls, rays = _traced(mirror, n_rays=60)
    strayed = np.linalg.norm(walls - law, axis=1) > 1e-6
    r = mirror.report(index=1.5)
    assert set(r) >= {"single", "total"} and 0.0 <= r["single"] <= 1.0
    one_meeting = np.array([list(x.faces) == ["m"] for x in rays])
    left = np.array([x.flux[-1] for x in rays]) * len(rays)
    assert left[one_meeting & strayed] == pytest.approx(0.9) and left[one_meeting & ~strayed] == pytest.approx(0.81)
    mirror.clear()
    assert mirror.hits == []


@pytest.mark.validation
def test_c_retro_01_what_meets_one_wall_is_reported_and_each_wall_takes_its_share():
    mirror = GroovedReflective(CoordinateSystem(), _ellipse(), 0.9, name="m")
    with pytest.raises(ValueError, match="no light"):
        mirror.report()
    m, walls, rays = _traced(mirror)
    _, law, _ = _traced(GroovedReflective(CoordinateSystem(), _ellipse(), 1.0, name="m", single="law"))
    r = mirror.report(index=1.5)
    strayed = np.linalg.norm(walls - law, axis=1) > 1e-6
    a, b, _ = mirror.hits[0]                                        # the first meeting: light of one wall meets more
    assert 0.01 < r["single"] < 0.15 and strayed.mean() == pytest.approx(np.mean(b / a), abs=0.012)
    assert r["total"] == pytest.approx(1.0) and mirror.report(index=1.2)["total"] < 1.0
    one_meeting = np.array([list(x.faces) == ["m"] for x in rays])
    left = np.array([x.flux[-1] for x in rays]) * len(rays)
    assert left[one_meeting & strayed] == pytest.approx(0.9) and left[one_meeting & ~strayed] == pytest.approx(0.81)
    if hasattr(mirror, "coating_loss"):                             # not in Optiland 0.6.3
        assert mirror.coating_loss == pytest.approx(1.0 - left.mean(), abs=1e-9)
    mirror.clear()
    assert mirror.hits == []


def test_c_retro_01_a_revolved_optics_mirror_is_grooved_in_place_and_nothing_else():
    rxi = RXIOpticDirect(Scene(), (-1.0, 0.0), (1.0, 0.0), theta_deg=10.0, n=1.5, top_mirror=False)
    profile = export_profile(rxi, symmetry={"kind": "revolve", "axis": {"point": [0, 0], "direction": [0, 1]}},
                             physical_params={}, numerical_params={})
    assert {s["short_label"] for s in profile["spans"] if s["mechanism"] == "reflect"} == {"MB"}
    solid = RevolvedProfileSolid("rxi", profile, NSQMaterial(IdealMaterial(n=1.5)), cs=scene_placement(profile),
                                 reflectances={"MB": 0.95})
    smooth = solid.face("MB")
    face = groove(solid, "MB")
    assert solid.face("MB") is face and face in solid.surfaces and smooth not in solid.surfaces
    assert solid.label_of(face) == "MB" and face.name == "rxi.MB" and face.reflectance == 0.95
    assert face.material_front is smooth.material_front and any(f is face for f in solid.volume.boundary)
    for label in ("MB", "TOP"):
        with pytest.raises(ValueError, match="not a smooth mirror"):
            groove(solid, label)
    with pytest.raises(KeyError):
        groove(solid, "NOPE")
    with pytest.raises(ValueError, match="single is one of"):
        GroovedReflective(CoordinateSystem(), _ellipse(), 1.0, single="some")
    with pytest.raises(ValueError, match="no BSDF"):
        GroovedReflective(CoordinateSystem(), _ellipse(), 1.0, bsdf=LambertianBSDF())
