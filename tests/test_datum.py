"""
Python-specific module: test datum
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
A scene axis as a 3D datum, elements placed on it, h per element
===============================================================================
- with every offset zero, an element placed on the datum is where
  scene_placement puts its profile (an RR lens and a CPC exported together);
- the six offsets have the 2D signs in the section (decenter to the right,
  tilt counter-clockwise) and read back through offsets_of;
- moving the datum moves every element placed on it;
- Optiland's save and load copies a shared datum per component (registered
  upstream); relink makes them share it again;
- the skew invariant along rays through the assembly: round-off at every
  component when coaxial; with the lens decentred out of the section, a
  spread at the lens and round-off at the CPC.
===============================================================================
"""

import math
import warnings

import numpy as np
import pytest
from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import IrradianceDetectorConfig, NSQMaterial, NSQScene
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.base import _get_transform

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements import symmetry as sym
from ray_tracing_shapely.optical_elements.flowline import CPC
from ray_tracing_shapely.optical_elements.prisms.profile_export import export_assembly
from ray_tracing_shapely.optical_elements.prisms.rr_lens import RRLens
from ray_tracing_shapely_optiland.datum import assembly_invariants, datum_cs, offsets_of, place, relink
from ray_tracing_shapely_optiland.events import split_rays
from ray_tracing_shapely_optiland.revolve import RevolvedProfileSheet, RevolvedProfileSolid, scene_placement
from ray_tracing_shapely_optiland.sources import build_source_3d

AXIS = {"point": [0.3, -1.0], "direction": [0.0, 1.0]}


@pytest.fixture(scope="module")
def assembly():
    s = Scene()
    s.add_object(RRLens(s, (-1.0, 2.0), (1.0, 2.0), (-0.5, -2.0), (0.5, -2.0), seed_n_angle_deg=303.3,
                        seed_x_angle_deg=42.7, name="lens"))
    c = CPC(s, 1.0, 20.0, position=(0.0, 3.0), name="cpc")
    s.add_object(c)
    for m in c.mirrors:
        s.add_object(m)
    sym.add_axis(s, point=tuple(AXIS["point"]), direction=tuple(AXIS["direction"]))
    sym.attach(s, "lens")
    sym.attach(s, "cpc")
    return s, export_assembly(s, physical_params={}, numerical_params={})


def test_zero_offsets_put_each_element_where_scene_placement_does(assembly):
    _, profiles = assembly
    datum = datum_cs(AXIS)
    for p in profiles.values():
        a, b = _get_transform(scene_placement(p)), _get_transform(place(datum))
        assert np.abs(a[0] - b[0]).max() < 1e-12 and np.abs(a[1] - b[1]).max() < 1e-12


@pytest.mark.validation
def test_the_offsets_have_the_section_signs_and_read_back():
    datum = datum_cs({"point": [0.0, 0.0], "direction": [0.0, 1.0]})
    t0 = _get_transform(datum)[0]
    t, R = _get_transform(place(datum, decenter=(0.05, 0.0)))
    assert t - t0 == pytest.approx([0.05, 0.0, 0.0], abs=1e-12)            # right of an upward axis: world +x
    t, R = _get_transform(place(datum, decenter=(0.0, 0.02)))
    assert t - t0 == pytest.approx([0.0, 0.02, 0.0], abs=1e-12)            # out of the section: world +y
    t, R = _get_transform(place(datum, along=0.7))
    assert t - t0 == pytest.approx([0.0, 0.0, 0.7], abs=1e-12)             # the scene's y is world z
    phi = math.radians(2.0)
    _, R = _get_transform(place(datum, tilt_deg=(2.0, 0.0)))
    assert R[:, 2] == pytest.approx([-math.sin(phi), 0.0, math.cos(phi)], abs=1e-12)   # counter-clockwise in x-z
    placed = place(datum, decenter=(0.05, -0.01), tilt_deg=(0.3, 0.2), roll_deg=5.0, pivot_along=1.0, along=0.4)
    got = offsets_of(placed, datum, pivot_along=1.0)
    assert got["decenter"] == pytest.approx((0.05, -0.01), abs=1e-12)
    assert got["tilt_deg"] == pytest.approx(math.hypot(0.3, 0.2), rel=1e-3) and got["along"] == pytest.approx(0.4)


def _components(profiles, datum, lens_decenter=(0.0, 0.0)):
    lens = RevolvedProfileSolid("lens", profiles["lens"], NSQMaterial(IdealMaterial(n=1.5)),
                                cs=place(datum, decenter=lens_decenter))
    cpc = RevolvedProfileSheet("cpc", profiles["cpc"], 1.0, cs=place(datum))
    return lens, cpc


def test_moving_the_datum_moves_every_element(assembly):
    _, profiles = assembly
    datum = datum_cs(AXIS)
    lens, cpc = _components(profiles, datum)
    p_lens, p_cpc = lens.to_world((0.3, -0.8)), cpc.to_world((0.8, 4.0))
    datum.x = float(datum.x.item()) + 1.0
    datum.y = float(datum.y.item()) - 0.5
    assert lens.to_world((0.3, -0.8)) - p_lens == pytest.approx([1.0, -0.5, 0.0], abs=1e-12)
    assert cpc.to_world((0.8, 4.0)) - p_cpc == pytest.approx([1.0, -0.5, 0.0], abs=1e-12)


def test_a_saved_scene_comes_back_with_copies_of_the_datum_and_relink_shares_it_again():
    """KW-OPTILAND-10: Optiland's serialization writes each component's reference_cs chain in full."""
    from optiland.nonsequential.components.configs import MirrorConfig
    from optiland.nonsequential.components.mirror import Mirror
    from optiland.nonsequential.serialization import scene_from_dict, scene_to_dict
    datum = datum_cs({"point": [0.0, 0.0], "direction": [0.0, 1.0]})
    scene = NSQScene()
    for k in range(2):
        scene.component_registry.add(f"m{k}", Mirror(f"m{k}", place(datum, along=float(k)),
                                                     MirrorConfig(radius=10.0, reflectance=1.0, aperture_radius=1.0)))
    back = scene_from_dict(scene_to_dict(scene))
    comps = [back.component_registry.get(f"m{k}") for k in range(2)]
    assert comps[0]._cs.reference_cs is not comps[1]._cs.reference_cs           # the upstream behaviour
    assert relink(comps, datum) == 2 and all(c._cs.reference_cs is datum for c in comps)
    assert relink(comps, datum) == 0


def _trace(components, specs):
    scene = NSQScene()
    for spec in specs:
        cs, config = build_source_3d(spec)
        scene.add_source(spec["name"], cs, config)
    for comp in components:
        scene.component_registry.add(comp.name, comp)
    scene.add_detector("__parked", CoordinateSystem(y=1e6),
                       IrradianceDetectorConfig(width=1e-6, height=1e-6, num_pixels_x=1, num_pixels_y=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = scene.trace(num_rays=len(specs), seed=1, max_depth=60, backend=NumpyBackend(seed=1),
                             record_paths=True)
    return split_rays(result.ray_paths["events"])


def _pencils(count, seed=5):
    """Skew pencils from the CPC's mouth (scene y about 8.3), down through it toward the lens."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        x, z = rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)
        angle = -90.0 + rng.uniform(-12.0, 12.0)
        out.append({"name": f"p{k}", "kind": "pencil", "position": [0.3 + x, 8.2, z], "direction_deg": angle,
                    "wavelength_um": 0.55})
    return out


def _glasses(scene_2d):
    from ray_tracing_shapely.core.glass_spans import outline_coords
    lens = scene_2d.objs[0]
    return [(outline_coords(lens.path), 1.5)]


@pytest.mark.validation
def test_h_is_kept_by_a_coaxial_assembly_and_spread_at_a_decentred_lens(assembly):
    s, profiles = assembly
    owner = lambda name: name.split(".")[0]                                     # noqa: E731
    specs = _pencils(60)
    coaxial = assembly_invariants(_trace(_components(profiles, datum_cs(AXIS)), specs), AXIS, _glasses(s), owner)
    assert coaxial.largest > 0.1 and coaxial.events.get("lens", 0) > 5 and coaxial.events.get("cpc", 0) > 20
    assert max(coaxial.spread.values()) < 1e-9
    off = assembly_invariants(_trace(_components(profiles, datum_cs(AXIS), lens_decenter=(0.0, 0.05)), specs),
                              AXIS, _glasses(s), owner)
    assert off.spread["lens"] > 1e-3 and off.spread.get("cpc", 0.0) < 1e-9


def test_offsets_read_back_and_a_few_pencils_keep_h_exactly(assembly):
    datum = datum_cs({"point": [0.0, 0.0], "direction": [0.0, 1.0]})
    placed = place(datum, decenter=(0.05, -0.01), along=0.4, pivot_along=1.0)
    got = offsets_of(placed, datum, pivot_along=1.0)
    assert got["decenter"] == pytest.approx((0.05, -0.01), abs=1e-12) and got["along"] == pytest.approx(0.4)
    assert got["tilt_deg"] == pytest.approx(0.0, abs=1e-12)
    assert got["decenter_magnitude"] == pytest.approx(math.hypot(0.05, 0.01), abs=1e-12)
    s, profiles = assembly
    records = _trace(_components(profiles, datum_cs(AXIS)), _pencils(6))
    inv = assembly_invariants(records, AXIS, _glasses(s), lambda name: name.split(".")[0])
    assert inv.rays == len(records) == 6 and set(inv.events) <= {"lens", "cpc"}
    assert inv.as_dict()["events"] == inv.events
    assert max(inv.spread.values(), default=0.0) < 1e-9 and inv.worst_drift < 1e-9
