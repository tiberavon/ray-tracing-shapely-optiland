"""
Python-specific module: test the revolved Köhler RX -- its hotspot against the aplanatic RX's, and the aplanat's sagittal acceptance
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
The radially symmetric Köhler integrator (Chaves §12.3, Fig. 12.23-12.29)
===============================================================================
Example 11.1's aplanatic RX (n = 1.5, receiver 1 wide, +-6 degrees) and the
same RX with Köhler channels (``KohlerRX``), each exported as a revolve
profile and revolved by the bridge into one closed solid, its mirror coated.
A sun of half-angle theta_s, straight down, lights the whole aperture; the
receiver is the disc of radius 0.5 at R, facing the mirror.

- The aplanat images the sun: all its light is in the sun's image, the disc of
  radius 0.5 sin(theta_s) / sin(theta), whose irradiance over the receiver's
  mean is (sin(theta) / sin(theta_s))^2, Fig. 12.23.
- The Köhler RX lowers that hotspot to about theta / theta_s: the ratio
  falls by about 2 when theta_s doubles, against 4 for the aplanat.
- The aplanat's sagittal acceptance is its meridional one (eq. 11.14): a plane
  wave tilted by t lands at 0.5 sin(t) / sin(theta) entering in either plane.
===============================================================================
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import (CollimatedSourceConfig, ExtendedSourceConfig, IrradianceDetectorConfig,
                                    NSQMaterial, NSQScene, Spectrum)
from optiland.nonsequential.backends.numpy_backend import NumpyBackend

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.prisms.aplanatic import AplanaticOptic
from ray_tracing_shapely.optical_elements.prisms.kohler_rx import KohlerRX
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.irradiance import disc_profile
from ray_tracing_shapely_optiland.revolve import RevolvedProfileSolid, scene_placement

THETA = 6.0
AXIS = {"kind": "revolve", "axis": {"point": [0.0, 0.0], "direction": [0.0, 1.0]}}


def _profile(kind):
    s = Scene()
    e = (AplanaticOptic(s, "RX", (0.0, 0.0), (0.0, 2.5), (0.0, -5.0), 1.0, THETA, alpha_max_deg=80.0, name="rx")
         if kind == "rx" else KohlerRX(s, (0.0, 0.0), (0.0, 2.5), (0.0, -5.0), 1.0, THETA, name="krx"))
    return json.loads(json.dumps(export_profile(e, symmetry=AXIS, physical_params={}, numerical_params={})))


@pytest.fixture(scope="module")
def profiles():
    return {k: _profile(k) for k in ("rx", "krx")}


def _scene(p, source, tilt_deg=0.0):
    sc = NSQScene()
    mirrors = {s["short_label"]: 1.0 for s in p["spans"] if s["mechanism"] == "reflect"}
    sc.component_registry.add("E", RevolvedProfileSolid("E", p, NSQMaterial(IdealMaterial(n=1.5)),
                                                        reflectances=mirrors, cs=scene_placement(p)))
    sc.add_source("S", CoordinateSystem(z=3.5, rx=math.pi + math.radians(tilt_deg)), source)
    sc.add_detector("R", CoordinateSystem(z=0.0), IrradianceDetectorConfig(width=1.2, height=1.2, num_pixels_x=4,
                                                                           num_pixels_y=4))
    return sc


def _sun(p, half_deg, rays):
    src = ExtendedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=7.4,
                               half_angle_deg=half_deg)
    res = _scene(p, src).trace(num_rays=rays, seed=1, max_depth=40, backend=NumpyBackend(seed=1), record_paths=True)
    rs = 0.5 * math.sin(math.radians(half_deg)) / math.sin(math.radians(THETA))
    return disc_profile(res.ray_paths["events"], radius=0.5, rings=10, hot_radius=rs)


def test_the_profiles_revolve_into_closed_solids_their_mirror_coated(profiles):
    for kind, (top, mirror) in (("rx", ("R", "X")), ("krx", ("KT", "KB"))):
        spans = {s["short_label"]: s for s in profiles[kind]["spans"]}
        assert spans[top]["mechanism"] == "refract" and spans[mirror]["mechanism"] == "reflect"
        assert spans[top]["curve"]["type"] == "spline" and spans[mirror]["curve"]["type"] == "spline"
        solid = RevolvedProfileSolid("E", profiles[kind], NSQMaterial(IdealMaterial(n=1.5)),   # checked closed
                                     reflectances={mirror: 1.0})
        assert {solid.label_of(f) for f in solid.surfaces} >= {top, mirror, "RIM"}


@pytest.mark.validation
def test_the_kohler_rx_lowers_the_hotspot_from_the_square_of_theta_over_theta_s_to_about_it(profiles):
    got = {(k, h): _sun(profiles[k], h, 12000) for k in ("rx", "krx") for h in (1.0, 2.0)}
    for h in (1.0, 2.0):
        square = (math.sin(math.radians(THETA)) / math.sin(math.radians(h))) ** 2
        assert got["rx", h].hotspot == pytest.approx(square, rel=0.05)              # the sun's image, Fig. 12.23
        assert got["krx", h].hotspot < 1.5 * THETA / h < 0.6 * square               # about theta / theta_s
        assert 0.9 < got["krx", h].received / got["rx", h].received < 1.0
    # doubling the sun: the aplanat's hotspot falls 4 times, the Köhler RX's about 2 times
    assert got["rx", 1.0].hotspot / got["rx", 2.0].hotspot == pytest.approx(4.0, rel=0.05)
    assert 1.6 < got["krx", 1.0].hotspot / got["krx", 2.0].hotspot < 2.8
    assert got["krx", 1.0].hotspot > 4.0
    # the Köhler RX's pattern falls from the centre (Fig. 12.29, curve a); the aplanat's is the sun's disc
    prof = got["krx", 1.0].profile
    assert prof[0] > prof[3] > prof[-1] > 0.1
    assert all(v == 0.0 for v in got["rx", 1.0].profile[1:])


@pytest.mark.validation
def test_the_aplanats_sagittal_acceptance_is_its_meridional_one(profiles):
    for tilt in (3.0, 5.5):
        a = math.radians(tilt)
        sc = _scene(profiles["rx"], CollimatedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0,
                                                           aperture_radius=7.0), tilt)
        res = sc.trace(num_rays=6000, seed=1, max_depth=40, backend=NumpyBackend(seed=1), record_paths=True)
        rows = np.array([(r.points[1][0], r.points[1][1], r.points[-1][0], r.points[-1][1])
                         for r in split_rays(res.ray_paths["events"])
                         if r.end == "detector" and r.directions[-1][2] > 0 and len(r.points) > 2])
        want = 0.5 * math.sin(a) / math.sin(math.radians(THETA))
        far = np.hypot(rows[:, 0], rows[:, 1]) > 1.5
        sagittal = rows[far & (np.abs(rows[:, 1]) < 0.3)]
        meridional = rows[far & (np.abs(rows[:, 0]) < 0.3)]
        assert len(sagittal) > 100 and len(meridional) > 100
        assert abs(sagittal[:, 3].mean() - want) < 1e-3 and sagittal[:, 3].std() < 1e-3      # eq. 11.14
        assert abs(meridional[:, 3].mean() - want) < 0.01 * want + 2e-3                    # eq. 11.13


def test_disc_profile_refuses():
    with pytest.raises(ValueError, match="positive radius"):
        disc_profile([], radius=0.0)
    with pytest.raises(ValueError, match="hot_radius"):
        disc_profile([], radius=1.0, hot_radius=2.0)
    with pytest.raises(ValueError, match="no light on the disc"):
        disc_profile([], radius=1.0)
