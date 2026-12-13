"""
Python-specific module: test freeform export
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
A designed face as a Forbes surface, read back through Optiland (C-MFG-19)
===============================================================================
- A sphere exports as its base sphere, its Q2D terms nil, at the first rung;
  in mm every length times the scale, the geometry's sag too.
- A folded face (the XR Köhler's mirror) is refused, its folds named; with
  accept it is returned marked.
- A tighter tolerance refuses with the numbers; a check coarser than the fit,
  a vertex off the face and too few points for the orders are refused; a
  region cuts the points.
- A face of revolution: a sphere exports as itself with no Q terms, a
  parabola within tolerance on one term; the RR's faces are refused with
  their sag and normal.
===============================================================================
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ray_tracing_shapely.core.scene import Scene
from ray_tracing_shapely.optical_elements import manufacturing as mfg
from ray_tracing_shapely.optical_elements.freeform import BSplineSurface, design_xr_kohler
from ray_tracing_shapely.optical_elements.lenses.profile_scan import ExportError
from ray_tracing_shapely.optical_elements.lenses.singlet import SingletLens
from ray_tracing_shapely.optical_elements.manufacturing.perturb import profile_of, replace_faces
from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism
from ray_tracing_shapely.optical_elements.prisms.rr_lens import RRLens
from ray_tracing_shapely_optiland.freeform_export import export_forbes_q, export_forbes_q2d

SCALE = mfg.PhysicalScale.from_lengths("aperture", "20 mm", 2.0)          # 10 mm per unit
RADIUS = 3.0


def _sphere_face():
    def sag(x, y):
        r2 = x * x + y * y
        return r2 / (RADIUS * (1.0 + np.sqrt(1.0 - r2 / RADIUS ** 2)))
    return BSplineSurface.from_function(sag, ((-0.9, 0.9), (-0.8, 0.8)), (61, 61))


@pytest.mark.validation
def test_c_mfg_19_a_sphere_is_its_base_sphere():
    face = _sphere_face()
    e = export_forbes_q2d(face, SCALE, face="S")
    assert e.within and e.orders == (2, 4) and e.radius == pytest.approx(RADIUS, rel=1e-6)
    assert max(abs(c) for c in e.coefficients.values()) < 1e-5          # the interpolant's own error
    assert e.sag_max_um < 0.01 and e.slope_max_urad < 5.0 and e.check_points > e.fit_points
    x, y = np.array([0.3, -0.5]), np.array([0.2, 0.6])
    g, gmm = e.geometry(), e.geometry(units="mm")
    assert np.allclose(np.asarray(gmm.sag(10 * x, 10 * y)), 10 * np.asarray(g.sag(x, y)), rtol=0, atol=1e-12)
    d = e.to_dict()
    assert d["type"] == "forbes_q2d" and d["units"] == "mm" and d["radius"] == pytest.approx(10 * RADIUS, rel=1e-6)
    kw = e.surface_kwargs(flip=True)
    assert kw["surface_type"] == "forbes_q2d" and kw["radius"] == pytest.approx(-RADIUS, rel=1e-6)


def test_c_mfg_19_a_fold_is_not_a_polynomial():
    mirror = design_xr_kohler().primary_surface().surface
    with pytest.raises(ExportError, match=r"a fold at x = 0, a fold at y = 0.*nurbs_net"):
        export_forbes_q2d(mirror, SCALE, face="M", ladder=((2, 4), (4, 6)))
    e = export_forbes_q2d(mirror, SCALE, face="M", ladder=((2, 4), (4, 6)), accept=True)
    assert not e.within and "OUTSIDE" in e.describe() and "fold at x = 0" in e.describe()
    assert len(e.candidates) == 2


@pytest.mark.validation
def test_c_mfg_19_tolerances_and_refusals():
    face = _sphere_face()
    with pytest.raises(ExportError, match=r"departs from the design by [0-9.e-]+ µm \(tolerance 1e-09\)"):
        export_forbes_q2d(face, SCALE, ladder=((2, 4),), sag_tolerance_um=1e-9)
    with pytest.raises(ExportError, match="at least as fine"):
        export_forbes_q2d(face, SCALE, fit_points=(41, 41), check_points=(101, 31))
    with pytest.raises(ExportError, match="outside the face's domain"):
        export_forbes_q2d(face, SCALE, vertex=(1.0, 0.0))
    with pytest.raises(ExportError, match="fit points cannot hold"):
        export_forbes_q2d(face, SCALE, orders=(12, 14), fit_points=(9, 9), check_points=(11, 11))
    disc = export_forbes_q2d(face, SCALE, region=lambda x, y: x * x + y * y <= 0.64)
    whole = export_forbes_q2d(face, SCALE)
    assert disc.fit_points < whole.fit_points and disc.norm_radius == pytest.approx(0.8, rel=1e-3)


R = 60.0
SCALE_2D = mfg.PhysicalScale.from_lengths("aperture", "48 mm", 24.0)       # 2 mm per unit


def _singlet():
    return SingletLens(Scene(), radius_front=R, radius_back=-R, thickness=8.0, semi_diameter=12.0)


@pytest.mark.validation
def test_c_mfg_19_a_face_of_revolution():
    for f in ("S1", "S2"):
        e = export_forbes_q(_singlet(), f, SCALE_2D)
        assert e.kind == "q" and e.terms == 0 and e.within
        assert abs(e.radius) * e.mm_per_unit == pytest.approx(2 * R, rel=1e-7) and e.sag_max_um < 1e-4
    prof = profile_of(_singlet())
    z = 12.0 ** 2 / (2 * R)
    replace_faces(prof, {0: ((z, 12.0), (z, -12.0), {"type": "conic", "vertex": [0.0, 0.0], "axis": [1.0, 0.0],
                                                     "radius": R, "conic": -1.0})})
    parabola = BasePrism.from_profile(Scene(), prof, n=1.5, normal_tol=1e-4, sag_tol=1e-6)
    e = export_forbes_q(parabola, "S1", SCALE_2D)
    assert e.within and e.terms == 1 and e.sag_max_um < 1e-3
    assert e.candidates[0][2] > 1.0                                        # the base sphere alone is not
    rr = RRLens(Scene(), (-1.0, 2.0), (1.0, 2.0), (-0.5, -2.0), (0.5, -2.0), seed_n_angle_deg=303.3,
                seed_x_angle_deg=42.7, name="rr")
    with pytest.raises(ExportError, match=r"Forbes Q departs .* µm .* µrad"):
        export_forbes_q(rr, "N", mfg.PhysicalScale.from_lengths("aperture", "5 mm", 1.0))
    with pytest.raises(ExportError, match="at least as many points"):
        export_forbes_q(_singlet(), "S1", SCALE_2D, fit_points=41, check_points=21)
    assert math.isfinite(e.radius)


def test_c_mfg_19_the_exports_forms_and_refusals():
    """The exact parts of the sphere, tolerance and revolution tests (their residuals are the validation tests'):
    the orders and kind chosen, the units, the dictionary and keyword forms, and every refusal."""
    face = _sphere_face()
    e = export_forbes_q2d(face, SCALE, face="S")
    assert e.orders == (2, 4) and e.check_points > e.fit_points
    x, y = np.array([0.3, -0.5]), np.array([0.2, 0.6])
    g, gmm = e.geometry(), e.geometry(units="mm")
    assert np.allclose(np.asarray(gmm.sag(10 * x, 10 * y)), 10 * np.asarray(g.sag(x, y)), rtol=0, atol=1e-12)
    assert e.to_dict()["type"] == "forbes_q2d" and e.to_dict()["units"] == "mm"
    assert e.surface_kwargs(flip=True)["surface_type"] == "forbes_q2d"
    with pytest.raises(ExportError, match=r"departs from the design by [0-9.e-]+ µm \(tolerance 1e-09\)"):
        export_forbes_q2d(face, SCALE, ladder=((2, 4),), sag_tolerance_um=1e-9)
    with pytest.raises(ExportError, match="at least as fine"):
        export_forbes_q2d(face, SCALE, fit_points=(41, 41), check_points=(101, 31))
    with pytest.raises(ExportError, match="outside the face's domain"):
        export_forbes_q2d(face, SCALE, vertex=(1.0, 0.0))
    with pytest.raises(ExportError, match="fit points cannot hold"):
        export_forbes_q2d(face, SCALE, orders=(12, 14), fit_points=(9, 9), check_points=(11, 11))
    disc = export_forbes_q2d(face, SCALE, region=lambda x, y: x * x + y * y <= 0.64)
    assert disc.fit_points < e.fit_points
    q = export_forbes_q(_singlet(), "S1", SCALE_2D)
    assert q.kind == "q" and q.terms == 0 and q.within
    with pytest.raises(ExportError, match="at least as many points"):
        export_forbes_q(_singlet(), "S1", SCALE_2D, fit_points=41, check_points=21)
