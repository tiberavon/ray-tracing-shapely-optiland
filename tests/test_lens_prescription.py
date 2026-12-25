"""
Python-specific module: test lens prescription -- every builder's lens is its record's lens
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
lens_prescription: functional checks (C-IMG-46)
===============================================================================
Made-up lenses from each of the bridge's builders (rows, conics and aspheres,
an Abbe glass, a decentred listing, a Mangin mirror and a Cassegrain, a
first-order layout, a zoom listing at each position, a mirror system, stock
parts, a group moved off the axis, Sweatt's model and printed indices): each
read back as a record, the record through JSON, and the record's optic
compared with the builder's, record for record, Seidel sums and real rays
exactly. The core's adapters (rows, listing, mirror system, decentred
listing) give the record the builder's optic reads back. A lens carries its
record in its JSON form, and the two record blocks. What the record cannot
hold is refused by name.
===============================================================================
"""
import json
import math
import warnings

import numpy as np
import pytest

from ray_tracing_shapely.optical_elements.imaging import Layout, ListingPosition, ZoomListing, layout_chief, layout_marginal
from ray_tracing_shapely.optical_elements.imaging.decentred import DecentredSurface as S
from ray_tracing_shapely.optical_elements.imaging.mirrors import MirrorSystem
from ray_tracing_shapely.optical_elements.imaging.prescription import LensPrescription, PrescriptionError

pytest.importorskip("optiland")

from ray_tracing_shapely_optiland import lens_design  # noqa: E402
from ray_tracing_shapely_optiland.catalogue import printed_glass  # noqa: E402
from ray_tracing_shapely_optiland.imaging import SweattMaterial, abbe_glass, prescription_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_blocks import Lens, lens_from_prescription, prescription_of_lens  # noqa: E402
from ray_tracing_shapely_optiland.lens_catadioptric import catadioptric_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_decentred import decentred_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_layout import layout_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_miniature import aspheric_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_mirrors import mirror_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_prescription import optic_of, prescription_of  # noqa: E402
from ray_tracing_shapely_optiland.lens_section import group_offsets, moved_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_stock import Custom, Stop, stock_optic  # noqa: E402
from ray_tracing_shapely_optiland.lens_zoom import listing_optic  # noqa: E402

BK7 = ("N-BK7", "schott")
FdC = [0.4861, 0.5876, 0.6563]
DECENTRED = [S(0.0, 10.0, mirror=True, alpha=45.0), S(1 / 50.0, 0.0, dy=-20.0, alpha=-90.0), S(-1 / 50.0, 5.0, index=1.5),
             S(0.0, 40.0)]
ZOOM = ZoomListing(radii=(80.0, 20.0, 30.0, -60.0), thicknesses=(2.0, 30.0, 4.0, 40.0), indices=(1.6, 1.0, 1.5, 1.0),
                   stop=3, abbe=(40.0, 0.0, 0.0, 0.0), conics={1: -1.0}, aspherics={1: (1e-6,)},
                   clear=(12.0, 9.0, 8.0, 8.0),
                   positions=(ListingPosition({2: 30.0}), ListingPosition({2: 10.0, 4: 55.0}),
                              ListingPosition({0: 500.0, 2: 10.0, 4: 55.0})))
MIRRORS = MirrorSystem(radii=(-400.0, -150.0), thicknesses=(-150.0,), conics=(-1.0, -3.0), stop=0, image_distance=250.0,
                       a4=(0.0, 1e-9))


def _np(x):
    import optiland.backend as be
    return np.ravel(np.asarray(be.to_numpy(x), dtype=float))


def _rays_at_image(optic):
    optic.trace(Hx=0.0, Hy=1.0, wavelength=float(optic.primary_wavelength), distribution="hexapolar", num_rays=3)
    return np.concatenate([_np(optic.surfaces.x[-1]), _np(optic.surfaces.y[-1])])


def _assert_same_lens(built):
    record = prescription_of(built)
    assert LensPrescription.from_dict(json.loads(json.dumps(record.to_dict()))) == record
    again = optic_of(record)
    assert prescription_of(again) == record
    assert np.array_equal(_rays_at_image(built), _rays_at_image(again), equal_nan=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            seidel = _np(built.aberrations.seidels())
        except Exception:                      # a decentred lens has no Seidel sums; its rays are compared above
            return record
    assert np.array_equal(seidel, _np(again.aberrations.seidels()))
    return record


def _stock():
    return stock_optic([Stop(5.0), Custom((26.0, math.inf), (4.0,), (BK7,), 2.0, label="front"),
                        Custom((40.0, math.inf), (3.5,), (BK7,), 40.0, label="rear")],
                       epd=6.0, field_angles_deg=[0.0, 5.0], wavelengths_um=FdC).optic


def _layout():
    lay = Layout((0.02, -0.04, 0.025), (8.0, 8.0, 40.0), stop=2)
    return layout_optic(lay, layout_marginal(lay, stop_semi=5.0), layout_chief(lay, nu_bar=0.15))


def _moved():
    base = prescription_optic([(50.0, 5.0, BK7), (-50.0, 10.0, None), (-40.0, 3.0, BK7), (math.inf, 40.0, None)],
                              epd=10.0, field_angles_deg=[0.0, 5.0], wavelengths_um=[0.5876])
    return moved_optic(base, [(0.1, 0.5), (0.0, 0.0)])


BUILDERS = {
    "rows at infinity": lambda: prescription_optic([(50.0, 5.0, BK7), (-50.0, 45.0, None)], epd=10.0,
                                                   field_angles_deg=[0.0, 5.0], wavelengths_um=FdC),
    "rows at a distance": lambda: prescription_optic([(50.0, 5.0, BK7), (-50.0, 45.0, None)], epd=10.0,
                                                     field_heights=[0.0, 5.0], wavelengths_um=[0.5876],
                                                     object_distance=200.0),
    "conic and asphere": lambda: aspheric_optic([(10.0, 2.0, BK7, -0.5, (1e-4, 2e-6)), (-30.0, 15.0, None)], epd=4.0,
                                                field_angles_deg=[0.0, 10.0], wavelengths_um=[0.5876]),
    "Abbe glass": lambda: prescription_optic([(80.0, 4.0, abbe_glass(1.62, 36.0)), (-80.0, 40.0, None)], epd=8.0,
                                             field_angles_deg=[0.0, 3.0], wavelengths_um=[0.5876]),
    "decentred listing": lambda: decentred_optic(DECENTRED, epd=10.0).optic,
    "Mangin mirror": lambda: catadioptric_optic({"front": (math.inf,), "back": (-200.0,)},
                                                [("front", abbe_glass(1.5, 60.0), 5.0), ("back", "mirror", -5.0),
                                                 ("front", "air", -90.0)], epd=20.0),
    "Cassegrain": lambda: catadioptric_optic({"P": (-400.0, -1.0), "S": (-150.0, -3.0)},
                                             [("P", "mirror", -150.0), ("S", "mirror", 250.0)], epd=80.0,
                                             field_deg=(0.0, 0.2)),
    "first-order layout": _layout,
    "zoom position 0": lambda: listing_optic(ZOOM, 0, fields=(0.0, 1.0)),
    "zoom position 2": lambda: listing_optic(ZOOM, 2, fields=(0.0, 1.0)),
    "mirror system": lambda: mirror_optic(MIRRORS, epd=80.0, field_deg=(0.0, 0.2)),
    "stock parts": _stock,
    "group moved": _moved,
    "Sweatt surface": lambda: prescription_optic([(math.inf, 1.0, SweattMaterial()), (-1e5, 50.0, None)], epd=10.0,
                                                 field_angles_deg=[0.0], wavelengths_um=[0.5876]),
    "printed indices": lambda: prescription_optic(
        [(50.0, 5.0, printed_glass("F2", {0.4861: 1.632, 0.5876: 1.62, 0.6563: 1.615}, source="made-up")),
         (-50.0, 45.0, None)], epd=10.0, field_angles_deg=[0.0], wavelengths_um=FdC),
}


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_builder_s_lens_is_its_record_s_lens(name):
    _assert_same_lens(BUILDERS[name]())


def test_the_core_adapters_give_the_record_the_builder_s_optic_reads_back():
    rows = [(50.0, 5.0, BK7), (-50.0, 2.0, None, -1.0), (30.0, 4.0, BK7), (math.inf, 40.0, None)]
    from_rows = LensPrescription.from_rows(rows, aperture=("epd", 10.0), wavelengths_um=FdC, field_angles_deg=(0.0, 5.0))
    assert from_rows == prescription_of(prescription_optic(rows, epd=10.0, field_angles_deg=[0.0, 5.0],
                                                           wavelengths_um=FdC))
    listing = LensPrescription.from_listing(ZOOM, field_angles_deg=(0.0, 1.0))
    for k in range(3):
        assert listing.at(k) == prescription_of(listing_optic(ZOOM, k, fields=(0.0, 1.0)))
    assert optic_of(listing).surfaces.num_surfaces == 6                       # at its first position
    assert (LensPrescription.from_mirror_system(MIRRORS, epd=80.0, field_angles_deg=(0.0, 0.2))
            == prescription_of(mirror_optic(MIRRORS, epd=80.0, field_deg=(0.0, 0.2))))
    assert LensPrescription.from_decentred(DECENTRED, epd=10.0) == prescription_of(decentred_optic(DECENTRED, epd=10.0).optic)


def test_a_moved_group_keeps_its_nominal_layout_and_a_semi_diameter_clips():
    record = prescription_of(_moved())
    assert record.placed and [s.thickness for s in record.surfaces] == [5.0, 10.0, 3.0, 40.0]
    assert group_offsets(optic_of(record)) == [pytest.approx((0.1, 0.5)), (0.0, 0.0)]
    from dataclasses import replace
    rec = prescription_of(BUILDERS["rows at infinity"]())
    clipped = replace(rec, surfaces=(replace(rec.surfaces[0], semi_diameter=2.0),) + rec.surfaces[1:])
    o = optic_of(clipped)
    assert prescription_of(o) == clipped and float(o.surfaces[1].aperture.r_max) == 2.0


def test_a_lens_carries_its_record_and_the_record_blocks_wire_it():
    spec = lens_design.Specification(name="made-up", focal_length=100.0, f_number=10.0, half_field_deg=3.0)
    optic = prescription_optic([(61.07, 4.0, BK7), (-44.5, 2.5, ("F2", "schott")), (-128.7, 92.0, None)], epd=spec.epd,
                               field_angles_deg=[0.0, 2.1, 3.0], wavelengths_um=list(spec.wavelengths_um),
                               primary_um=spec.primary_um)
    optic.fields.fields[2].vy = 0.1
    lens = Lens(spec, optic, [lens_design._snapshot(optic, spec, "typed")])
    d = json.loads(json.dumps(lens.to_dict()))
    assert d["prescription"]["vignetting"][2] == [0.0, 0.1] and d["prescription"]["name"] == "made-up"
    assert Lens.from_dict(d).prescription == lens.prescription
    record = prescription_of_lens(lens)
    again = lens_from_prescription(record, spec)
    assert again.prescription == record and again.steps[0]["step"] == "from a prescription"


def test_what_the_record_cannot_hold_is_refused_by_name():
    o = prescription_optic([(50.0, 5.0, BK7), (-50.0, 45.0, None)], epd=10.0, field_angles_deg=[0.0, 5.0],
                           wavelengths_um=[0.5876])
    o.fields.fields[1].x = 1.0
    with pytest.raises(PrescriptionError, match="off the y axis"):
        prescription_of(o)
    from optiland.materials import AbbeMaterial
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        poly = prescription_optic([(50.0, 5.0, AbbeMaterial(n=1.5, abbe=60.0, model="polynomial")), (-50.0, 45.0, None)],
                                  epd=10.0, field_angles_deg=[0.0], wavelengths_um=[0.5876])
    with pytest.raises(PrescriptionError, match="Buchdahl"):
        prescription_of(poly)
