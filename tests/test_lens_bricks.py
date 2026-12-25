"""
Python-specific module: test lens bricks -- each brick's lens in Optiland, its Seidel sums Optiland's own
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
Bricks in Optiland: the property seen by a program the bricks do not use
===============================================================================
Each brick that stands as a lens of its own is built in Optiland from its
record (`lens_prescription.optic_of`), and Optiland's Seidel sums are set
beside the core's: they agree, and the sums the brick guarantees are zero in
Optiland's too. Optiland's S_V is skipped where the first surface is a mirror
(`lens_mirrors`: Optiland's distortion sum is wrong there). Made-up systems.
===============================================================================
"""
from __future__ import annotations

import pytest

pytest.importorskip("optiland")

from ray_tracing_shapely.optical_elements.imaging.bricks import SUMS, brick, first_order, lens_terms  # noqa: E402
from ray_tracing_shapely_optiland.lens_mirrors import optiland_seidel_sums  # noqa: E402
from ray_tracing_shapely_optiland.lens_prescription import optic_of  # noqa: E402

CROWN, FLINT = {"n": 1.58, "v": 60.0}, {"n": 1.67, "v": 32.0}

CASES = {
    "thin_lens": dict(focal_length=90.0, medium=CROWN, shape="zero_coma"),
    "achromat": dict(focal_length=120.0, crown=CROWN, flint=FLINT),
    "flattening_meniscus": dict(radius=-25.0, thickness=12.0, medium=CROWN),
    "symmetric_pair": dict(half=[[28.0, 5.0, CROWN], [-90.0, 0.0, None]], stop_space=7.0),
    "cooke_triplet": dict(focal_length=60.0, glasses=[{"n": 1.61, "v": 58.0}, {"n": 1.61, "v": 37.0},
                                                      {"n": 1.61, "v": 58.0}], petzval=-0.3),
    "schmidt_camera": dict(focal_length=150.0, medium={"n": 1.5, "v": 65.0}, plate_thickness=4.0),
    "paraboloid": dict(focal_length=400.0),
    "two_mirror": dict(form="ritchey_chretien", focal_length=1800.0, magnification=4.5, back_focal_distance=140.0),
}


@pytest.mark.parametrize("kind", sorted(CASES))
def test_optiland_sees_each_brick_s_guaranteed_sums_zero(kind):
    b = brick(kind, **CASES[kind])
    assert b.holds
    core = [sum(getattr(t, n) for t in lens_terms(b.lens)) for n in SUMS[:5]]
    theirs = optiland_seidel_sums(optic_of(b.lens)).as_tuple()[:5]
    scale = max(abs(x) for x in core)
    named = SUMS[:4] if b.lens.surfaces[0].mirror else SUMS[:5]
    for name, ours, other in zip(SUMS, core, theirs):
        if name in named:
            assert abs(ours - other) < 1e-9 * scale, (kind, name, ours, other)
    for c in b.checks:
        if c.quantity in named and c.target == 0.0:
            assert abs(theirs[SUMS.index(c.quantity)]) < 1e-9 * scale, (kind, c.quantity)


def test_optiland_reads_each_first_order_group_s_focal_length():
    for kind, args in (("telephoto", dict(focal_length=150.0, track=120.0)),
                       ("retrofocus", dict(focal_length=28.0, back_focal_distance=40.0)),
                       ("petzval_group", dict(focal_length=80.0))):
        b = brick(kind, **args)
        optic = optic_of(b.lens)
        assert float(optic.paraxial.f2()) == pytest.approx(args["focal_length"], rel=1e-9), kind
        assert first_order(list(b.lens.surfaces))["focal_length"] == pytest.approx(args["focal_length"], rel=1e-12)
