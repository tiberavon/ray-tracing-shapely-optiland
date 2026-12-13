"""
Python-specific module: test kohler patches 3d
Copyright 2026 ray-tracing-shapely authors and contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
===============================================================================
The 3D patch sum and its trace (C-K3D-05)
===============================================================================
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ray_tracing_shapely.analysis.field_3d import polygon_vector_flux
from ray_tracing_shapely.analysis.kohler_patches_3d import (
    CellPatch, PatchIrradiance, _rectangle_flux, cell_patches, patch_irradiance)
from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements.freeform import SeparableKohlerArray
from ray_tracing_shapely.optical_elements.prisms.kohler import PeriodicKohlerLens
from ray_tracing_shapely_optiland.kohler_patches import trace_plate


@pytest.fixture(scope="module")
def array():
    return SeparableKohlerArray(PeriodicKohlerLens.for_beam(Scene(), 5.0, (0.0, 0.0), 1.0, 2, 0.02, 1.5,
                                                            partial_reflect=False))


def test_a_patch_sum_is_never_alone(array):
    patches, e = cell_patches(array, (-3, 3), (-3, 3)), np.linspace(-2, 2, 5)
    with pytest.raises(ValueError, match="C-K3D-05"):
        patch_irradiance(patches, e, e, -20.0, 1.0, None, None)
    with pytest.raises(ValueError, match="C-K3D-05"):
        PatchIrradiance(e, e, -20.0, np.zeros((5, 5)), None, np.zeros((5, 5)), 1.0)
    with pytest.raises(ValueError, match="bins"):
        patch_irradiance(patches, e, e, -20.0, 1.0, np.zeros((3, 4)), np.zeros((3, 4)))
    with pytest.raises(ValueError, match="finite"):
        patch_irradiance(patches, e, e, -20.0, 1.0, np.full((4, 4), np.nan), np.zeros((4, 4)))
    with pytest.raises(ValueError, match="below"):
        patch_irradiance(patches, e, e, -1.0, 1.0, np.zeros((4, 4)), np.zeros((4, 4)))


def test_a_patch_is_the_polygons_field():
    c = CellPatch((0, 0), (-0.3, 0.4), (0.1, 0.5), 2.0, (-9.0, 9.0), (-9.0, 9.0), 1.0)
    want = -polygon_vector_flux(c.corners, [0.2, -0.1, 0.5])[2]
    got = _rectangle_flux(np.array(-0.5), np.array(0.2), np.array(0.2), np.array(0.6), 1.5)
    assert math.isclose(float(got), want, rel_tol=1e-12)
    e = np.array([0.2 - 1e-6, 0.2 + 1e-6])
    f = np.array([-0.1 - 1e-6, -0.1 + 1e-6])
    r = patch_irradiance([c], e, f, 0.5, 3.0, np.zeros((1, 1)), np.zeros((1, 1)))        # the window wide open
    assert math.isclose(r.predicted[0, 0], 3.0 * want, rel_tol=1e-6)


@pytest.mark.validation
def test_the_lit_patch_is_the_sources_picture(array):
    full = cell_patches(array, (-5, 5), (-5, 5))
    assert len(full) == 16 and all(c.share > 0.99 for c in full)
    half = {c.cell: c for c in cell_patches(array, (0, 5), (-5, 5))}         # light going towards +x
    for c in half.values():
        edge = math.floor(c.x[0])
        assert abs(c.share - 0.5) < 0.01
        assert c.x[0] - edge > 0.49                                          # lands on each lens's +x half
    with pytest.raises(ValueError, match="low, high"):
        cell_patches(array, (3, -3), (0, 1))


def test_a_coarse_plate_trace_gives_its_irradiance_and_losses(array):
    """On 300 rays (the agreement with the patches is the validation test's): the traced irradiance and its noise
    on the bins asked for, compared with the patches, and the losses by distance."""
    t = trace_plate(array, (-3, 3), (-3, 3), 300, seed=2)
    patches = cell_patches(array, (-3, 3), (-3, 3))
    z, e = patches[0].z - 2.0, np.linspace(-2.2, 2.2, 5)
    traced, noise = t.irradiance(e, e, z)
    assert traced.shape == noise.shape == (4, 4) and np.all(noise >= 0.0)
    r = patch_irradiance(patches, e, e, z, t.lstar, traced, noise)
    assert r.predicted.shape == (4, 4) and np.isfinite(r.power_ratio)
    loss = t.loss_by_distance(array)
    assert {"total", "loss"} <= set(loss) and 0.0 <= loss["total"] <= 1.0


@pytest.mark.validation
def test_the_patch_sum_is_the_trace_within_the_noise(array):
    t = trace_plate(array, (-3, 3), (-3, 3), 12_000, seed=2)
    patches = cell_patches(array, (-3, 3), (-3, 3))
    for drop, half in ((2.0, 2.2), (30.0, 5.2)):
        z = patches[0].z - drop
        e = np.linspace(-half, half, 17)
        traced, noise = t.irradiance(e, e, z)
        r = patch_irradiance(patches, e, e, z, t.lstar, traced, noise)
        assert 0.98 < r.power_ratio < 1.005
        assert r.difference_share < 1.25 * r.noise_share
    loss = t.loss_by_distance(array)
    assert loss["total"] < 0.01 and np.nanmax(loss["loss"][:4, :4]) < 0.005     # all of it near the junctions
