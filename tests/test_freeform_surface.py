"""
Python-specific module: test the B-spline height field and the free-form plate in Optiland (C-BRIDGE-20)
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
A free-form B-spline surface in the bridge
===============================================================================
- The bridge's evaluator is the library's.
- On a paraboloid (exact at degree 2) the hits and normals are the closed
  form's; a plate with it as its top traces as the same plate with
  Optiland's own k = -1 conic, event for event, placed or not.
- Gradients: the hit and the normal against finite differences at the
  geometry; through a TorchBackend trace, a spatial loss's gradient in a
  control height against central differences with common random numbers
  (Optiland's own criterion, 5 %).
===============================================================================
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from optiland.coordinate_system import CoordinateSystem
from optiland.materials.ideal import IdealMaterial
from optiland.nonsequential import (VACUUM, CollimatedSourceConfig, IrradianceDetectorConfig, NSQMaterial, NSQScene,
                                    Spectrum)
from optiland.nonsequential.backends.numpy_backend import NumpyBackend
from optiland.nonsequential.components.geometry.analytic.conic import ConicGeometry
from optiland.nonsequential.components.refractive import RefractiveComponent

from ray_tracing_shapely.optical_elements.freeform import BSplineSurface
from ray_tracing_shapely_optiland.freeform import PLATE_FACES, FreeformPlateSolid
from ray_tracing_shapely_optiland.geometry import BSplineSurfaceGeometry

R = 5.0
GLASS = NSQMaterial(IdealMaterial(n=1.5))
DOMAIN = ((-2.0, 2.0), (-1.5, 1.5))


def _paraboloid():
    return BSplineSurface.from_function(lambda x, y: (x ** 2 + y ** 2) / (2 * R), DOMAIN, (7, 7), (2, 2))


def _cubic():
    return BSplineSurface.from_function(
        lambda x, y: 0.1 * x ** 2 - 0.05 * x * y + 0.08 * y ** 2 + 0.02 * x ** 3 + 0.03 * np.sin(2 * y),
        DOMAIN, (8, 7), (3, 3))


def _rays(n, seed=1, spread=0.1):           # within the domain at the surface
    rng = np.random.default_rng(seed)
    o = np.column_stack([rng.uniform(-1.6, 1.6, n), rng.uniform(-1.1, 1.1, n), np.full(n, 3.0)])
    d = np.column_stack([rng.uniform(-spread, spread, n), rng.uniform(-spread, spread, n), -np.ones(n)])
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def test_c_bridge_20_the_bridges_evaluator_is_the_librarys():
    s = _cubic()
    g = BSplineSurfaceGeometry.from_dict(s.to_dict())
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-2.0, 2.0, 200), rng.uniform(-1.5, 1.5, 200)
    x[:2], y[:2] = 2.0, -1.5                                        # the domain's corner
    for dx, dy in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
        assert np.abs(g.sag(x, y, dx, dy) - s.sag(x, y, dx, dy)).max() < 1e-12
    # doubled interior knots (a curvature jump, as a fitted Hermite section has), uneven spans
    tx = [-2.0] * 4 + [-0.7, -0.7, 0.1, 0.4, 0.4, 1.3] + [2.0] * 4
    ty = [-1.5] * 4 + [0.0, 0.0, 0.6] + [1.5] * 4
    s = BSplineSurface(tx, ty, rng.normal(size=(len(tx) - 4, len(ty) - 4)))
    g = BSplineSurfaceGeometry.from_dict(s.to_dict())
    x[2:6], y[2:6] = [-0.7, 0.4, 0.1, -2.0], [0.0, 0.0, 0.6, 1.5]  # on the knots
    for dx, dy in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
        assert np.abs(g.sag(x, y, dx, dy) - s.sag(x, y, dx, dy)).max() < 1e-10


def test_c_bridge_20_hits_and_normals_on_a_paraboloid_are_the_closed_forms():
    g = BSplineSurfaceGeometry.from_dict(_paraboloid().to_dict())
    o, d = _rays(400)
    t, normals, hit, n_geom = g.ray_intersect(o, d)
    assert hit.all()
    a = (d[:, 0] ** 2 + d[:, 1] ** 2) / (2 * R)
    b = (o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1]) / R - d[:, 2]
    c = (o[:, 0] ** 2 + o[:, 1] ** 2) / (2 * R) - o[:, 2]
    q = -0.5 * (b + np.sign(b) * np.sqrt(b * b - 4 * a * c))           # the stable roots
    roots = np.column_stack([q / a, c / q])
    want = np.where(roots > 0, roots, np.inf).min(axis=1)
    assert np.abs(t - want).max() < 1e-12
    p = o + t[:, None] * d
    ref = np.column_stack([-p[:, 0] / R, -p[:, 1] / R, np.ones(len(p))])
    assert np.abs(n_geom - ref / np.linalg.norm(ref, axis=1, keepdims=True)).max() < 1e-12
    assert np.all(np.sum(normals * d, axis=1) < 0.0)
    outside = g.ray_intersect(np.array([[3.0, 0.0, 3.0]]), np.array([[0.0, 0.0, -1.0]]))[2]
    assert not outside.any()                                          # beyond the domain: no surface


def _conic_plate(cs=None):
    plate = FreeformPlateSolid("F", _paraboloid().to_dict(), -2.0, GLASS, name_prefix="F.", cs=cs)
    top_cs = CoordinateSystem(reference_cs=cs) if cs is not None else CoordinateSystem()
    # Optiland's conic: n_geom towards +z, out of the glass
    plate._faces["TOP"] = RefractiveComponent(top_cs, ConicGeometry(R, -1.0, 3.0), material_front=GLASS,
                                              material_back=VACUUM, name="F.TOP")
    return plate


def _events(plate, cs=None):
    sc = NSQScene()
    sc.component_registry.add(plate.name, plate)
    sc.add_source("S", CoordinateSystem(x=0.3, z=3.0, rx=math.pi + 0.1, reference_cs=cs),
                  CollimatedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=1.2))
    sc.add_detector("R", CoordinateSystem(z=-40.0), IrradianceDetectorConfig(width=1e-3, height=1e-3,
                                                                             num_pixels_x=1, num_pixels_y=1))
    res = sc.trace(num_rays=1500, seed=2, max_depth=20, backend=NumpyBackend(seed=2), record_paths=True)
    return res.ray_paths["events"]


def test_c_bridge_20_a_paraboloid_plate_traces_as_with_optilands_conic():
    for cs in (None, CoordinateSystem(x=4.0, y=-1.0, z=2.0, rx=0.3, rz=0.7)):
        ours = _events(FreeformPlateSolid("F", _paraboloid().to_dict(), -2.0, GLASS, name_prefix="F.", cs=cs), cs)
        ref = _events(_conic_plate(cs), cs)
        assert len(ours) == len(ref) > 4000
        assert (ours["component_name"] == ref["component_name"]).all()
        assert {"F.TOP", "F.BOTTOM"} <= set(ours["component_name"])
        for field in ("x", "y", "z", "L", "M", "N"):
            assert np.abs(ours[field] - ref[field]).max() < 1e-12


def test_c_bridge_20_the_plate_is_closed_and_refuses_a_bottom_above_its_top():
    plate = FreeformPlateSolid("F", _cubic().to_dict(), -1.0, GLASS)
    assert [f.name for f in plate.surfaces] == list(PLATE_FACES)
    assert plate.face("SIDE_X+") is plate.surfaces[3]
    # a ray inside the glass, any direction, meets a face
    rng = np.random.default_rng(5)
    for _ in range(40):
        start = np.array([rng.uniform(-1.9, 1.9), rng.uniform(-1.4, 1.4), -0.9])
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        met = []
        for face in plate.surfaces:
            from optiland.nonsequential.components.base import _get_transform
            t_vec, rot = _get_transform(face.cs)
            t, _, hit, _ = face.geometry.ray_intersect(((start - t_vec) @ rot)[None], (d @ rot)[None])
            if hit[0]:
                met.append(float(t[0]))
        assert met, "a ray inside the plate escaped through a gap"
    with pytest.raises(ValueError, match="below every control height"):
        FreeformPlateSolid("F", _cubic().to_dict(), 0.0, GLASS)
    with pytest.raises(ValueError, match="not a 'bspline_sag'"):
        FreeformPlateSolid("F", {**_cubic().to_dict(), "type": "nurbs"}, -1.0, GLASS)


# --- gradients ----------------------------------------------------------------------


@pytest.fixture
def torch_backend():
    torch = pytest.importorskip("torch")
    import optiland.backend as be

    be.set_backend("torch")
    be.set_precision("float64")
    yield torch
    be.set_backend("numpy")


def test_c_bridge_20_the_hit_and_normal_are_differentiable_at_the_geometry(torch_backend):
    torch = torch_backend
    d0 = _cubic().to_dict()
    heights = np.array(d0["heights"])
    o, d = _rays(40, seed=3)
    rng = np.random.default_rng(4)
    w1, w3 = torch.tensor(rng.normal(size=40)), torch.tensor(rng.normal(size=(40, 3)))

    def loss(h, origins):
        t, _, hit, n_geom = BSplineSurfaceGeometry.from_dict(d0, heights=h).ray_intersect(origins, torch.tensor(d))
        assert bool(hit.all())
        return (w1 * t).sum() + (w3 * n_geom).sum()

    h = torch.tensor(heights, requires_grad=True)
    origins = torch.tensor(o, requires_grad=True)
    loss(h, origins).backward()
    step = 1e-6
    for i, j in ((2, 3), (4, 1), (0, 0)):
        up, down = heights.copy(), heights.copy()
        up[i, j] += step
        down[i, j] -= step
        fd = (float(loss(torch.tensor(up), torch.tensor(o))) - float(loss(torch.tensor(down), torch.tensor(o)))) / (2 * step)
        assert float(h.grad[i, j]) == pytest.approx(fd, rel=1e-6, abs=1e-8)   # abs: the differences' round-off
    for k, axis in ((3, 0), (7, 1), (11, 2)):
        up, down = o.copy(), o.copy()
        up[k, axis] += step
        down[k, axis] -= step
        fd = (float(loss(torch.tensor(heights), torch.tensor(up)))
              - float(loss(torch.tensor(heights), torch.tensor(down)))) / (2 * step)
        assert float(origins.grad[k, axis]) == pytest.approx(fd, rel=1e-6, abs=1e-8)   # abs: the differences' round-off


@pytest.mark.validation
def test_c_bridge_20_a_traces_spatial_loss_is_differentiable_in_a_control_height(torch_backend):
    torch = torch_backend
    d0 = BSplineSurface.from_function(lambda x, y: (x ** 2 + y ** 2) / (2 * R) + 0.05 * x ** 3, DOMAIN, (7, 7),
                                      (3, 3)).to_dict()
    heights = np.array(d0["heights"])
    half, npix = 6.0, 24
    edges = np.linspace(-half, half, npix + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    xx, yy = np.meshgrid(centres, centres)
    weights = torch.tensor((xx ** 2 + 3 * yy ** 2 + xx).ravel())

    def loss(h):
        sc = NSQScene()
        sc.component_registry.add("F", FreeformPlateSolid("F", d0, -2.0, GLASS, heights=h))
        sc.add_source("S", CoordinateSystem(z=3.0, rx=math.pi),
                      CollimatedSourceConfig(spectrum=Spectrum.monochromatic(0.55), total_flux=1.0,
                                             aperture_radius=1.2))
        sc.add_detector("R", CoordinateSystem(z=-20.0), IrradianceDetectorConfig(
            width=2 * half, height=2 * half, num_pixels_x=npix, num_pixels_y=npix, splat="bilinear"))
        data = sc.trace(num_rays=2000, seed=5, max_depth=8).detectors["R"].data
        return (data * weights).sum() / (data.sum() + 1e-30)

    h = torch.tensor(heights, requires_grad=True)
    value = loss(h)
    assert value.requires_grad
    value.backward()
    step = 1e-3
    with torch.no_grad():
        up, down = heights.copy(), heights.copy()
        up[3, 1] += step
        down[3, 1] -= step
        fd = (float(loss(torch.tensor(up))) - float(loss(torch.tensor(down)))) / (2 * step)
    assert abs(float(h.grad[3, 1]) - fd) < 0.05 * abs(fd)


def test_c_bridge_20_the_3d_renderer_draws_the_top_as_a_grid_at_its_heights():
    vtk = pytest.importorskip("vtk")
    from ray_tracing_shapely_optiland.visualization.renderers import BSPLINE_GRID, FreeformPlateRenderer3D

    plate = FreeformPlateSolid("F", _cubic().to_dict(), -1.0, GLASS, cs=CoordinateSystem(z=5.0))
    renderer = vtk.vtkRenderer()
    FreeformPlateRenderer3D().render(plate, renderer)
    actors = renderer.GetActors()
    actors.InitTraversal()
    polys = []
    while (actor := actors.GetNextActor()) is not None:
        polys.append(actor.GetMapper().GetInput())
    assert [p.GetNumberOfCells() for p in polys] == [BSPLINE_GRID ** 2, 1, 1, 1, 1, 1]
    pts = np.array([polys[0].GetPoint(i) for i in range(polys[0].GetNumberOfPoints())])
    assert np.abs(pts[:, 2] - 5.0 - _cubic().sag(pts[:, 0], pts[:, 1])).max() < 1e-12   # on the surface, placed
