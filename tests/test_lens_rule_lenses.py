"""
Python-specific module: test lens rule lenses -- the core's rule lenses read by Optiland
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
A rule lens checked by an independent code
===============================================================================
The core's rule lens (`optical_elements.imaging.rule_lenses`) traced by
Optiland: its focal length, its coma and astigmatism (zero, since every
surface is C or A, both of which leave them), and its real-ray
RMS spot at the core's best focus against Optiland's on a dense grid; then
each model index swapped for the nearest catalogue glass (`choose_glass`).
===============================================================================
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("optiland")

from ray_tracing_shapely.optical_elements.imaging import rule_lenses as rl  # noqa: E402
from ray_tracing_shapely_optiland.lens_general import choose_glass, lens_from_listing  # noqa: E402
from ray_tracing_shapely_optiland.lens_mirrors import optiland_seidel_sums  # noqa: E402
from ray_tracing_shapely_optiland.lens_prescription import optic_of  # noqa: E402

#: A made-up rule lens: f 80 mm, F/5, 6 degrees, three elements with the stop after the first.
TARGET = rl.RuleTarget(80.0, 5.0, 6.0)
LAYOUT, DISTANCES, INDICES = "CC S AC AA", [1.0, 14.0, 9.0, 12.0, 15.0, 1.0], [1.7, 1.75, 1.6]


def _optiland_rms(optic, H):
    import optiland.backend as be
    rays = optic.trace(0.0, float(H), float(optic.primary_wavelength), 120, "uniform")
    x, y = np.ravel(be.to_numpy(rays.x)), np.ravel(be.to_numpy(rays.y))
    assert np.isfinite(x).all()
    return float(np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2)))


def test_optiland_sees_the_rule_lens_the_core_made():
    lens = rl.rule_lens(LAYOUT, DISTANCES, INDICES, TARGET)
    sp = rl.spot(LAYOUT, DISTANCES, INDICES, TARGET, rings=40)
    assert sp.passed
    s = list(lens.surfaces)
    s[-1] = replace(s[-1], thickness=s[-1].thickness + sp.focus_shift[0])     # the image at the core's best focus
    optic = optic_of(replace(lens, surfaces=tuple(s)))
    assert float(optic.paraxial.f2()) == pytest.approx(TARGET.focal_length, rel=1e-9)
    for H, core in zip(rl.FIELD_FRACTIONS, sp.rms_mm):
        assert _optiland_rms(optic, H) == pytest.approx(core, rel=0.02)
    # every surface is C or A, and both leave coma and astigmatism at zero: so does the lens, by Optiland's sums
    sums = optiland_seidel_sums(optic_of(lens)).as_tuple()[:5]
    big = max(abs(v) for v in sums)
    assert abs(sums[1]) / big < 1e-9 and abs(sums[2]) / big < 1e-9


def test_choose_glass_puts_catalogue_glass_in_a_rule_lens():
    lens = lens_from_listing(rl.rule_lens(LAYOUT, DISTANCES, INDICES, TARGET).to_dict())["lens"]
    out = choose_glass(lens)
    chosen = out["chosen"]
    assert len(chosen["glasses"]) == 3
    for g, n in zip(chosen["glasses"], INDICES):
        assert abs(g["n_d"] - n) < 0.05
    assert chosen["focal_length_after"] == pytest.approx(TARGET.focal_length, rel=1e-6)
