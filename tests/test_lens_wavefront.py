"""
Python-specific module: test lens wavefront -- the Zernike terms each surface adds to the real wavefront: functional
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
Lens wavefront: it works
===============================================================================
On a made-up triplet: the surfaces and the image shift add up to the whole
lens, which is Optiland's ZernikeOPD; at a tenth of the aperture and field
each surface's terms are its Seidel terms. The Seidel-to-Zernike forms are
Optiland's own fit of each polynomial. A concave mirror's spherical term is
its Seidel term; a collimated space is read against a plane and a
telecentric one against the sphere at infinity; what is not read is
refused. Kidger's triplet, Optiland's sample lenses and the microscope
objectives are in the notebook `45_p13_wavefront_by_surface`.
===============================================================================
"""
import copy
import math

import numpy as np
import pytest

from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic, wave_coefficients_per_surface
from ray_tracing_shapely_optiland.lens_wavefront import (TERMS, paraxial_field, seidel_as_zernike,
                                                         wavefront_by_surface)

R = [40.0, -300.0, -35.0, 42.0, math.inf, 600.0, -32.0]
T = [4.0, 9.0, 2.0, 1.5, 7.5, 4.5]
ND = [1.62, None, 1.60, None, None, 1.62, None]
VD = [60.0, None, 36.0, None, None, 60.0, None]
STOP, FIELD, EPD = 5, 18.0, 20.0
D_LINE = 0.5875618


def _triplet(scale=1.0):
    glass = [None if n is None else abbe_glass(n, v) for n, v in zip(ND, VD)]
    rows = [(r, t, g) for r, t, g in zip(R, T + [80.0], glass)]
    o = prescription_optic(rows, epd=EPD * scale, field_angles_deg=(0.0, FIELD * scale), wavelengths_um=(D_LINE,),
                           stop=STOP)
    y, u = (np.ravel(np.asarray(a, dtype=float)) for a in o.paraxial.marginal_ray())
    rows[-1] = (R[-1], -y[-2] / u[-2], None)                # the image at the paraxial focus
    return prescription_optic(rows, epd=EPD * scale, field_angles_deg=(0.0, FIELD * scale),
                              wavelengths_um=(D_LINE,), stop=STOP)


def _zernike_opd(optic, hy):
    from optiland.wavefront import ZernikeOPD
    z = ZernikeOPD(optic, (0.0, hy), D_LINE, num_rings=12, zernike_type="noll", num_terms=37)
    return np.asarray(z.coeffs, dtype=float)


def test_surfaces_add_up_to_the_whole_lens_which_is_optilands():
    o = _triplet()
    for hy in (0.0, 1.0):
        r = wavefront_by_surface(o, hy)
        assert r.surface_numbers == (1, 2, 3, 4, 5, 6, 7) and r.spaces.shape == (7, 37)
        np.testing.assert_allclose(r.surfaces.sum(axis=0) + r.image_shift, r.total, atol=1e-12)
        np.testing.assert_allclose(r.total, _zernike_opd(o, hy), atol=1e-9)
        assert np.max(np.abs(r.image_shift)) < 1e-6           # the image is at the paraxial focus
        assert np.all(np.abs(r.surfaces[STOP - 1]) < 1e-9)    # the plane stop adds nothing
        assert r.rays == r.rays_traced
    s = r.summary()
    assert s["unit"] == "waves RMS" and "book sign" in s["sign"] and set(s["per_surface"]) == set("1234567")
    assert s["terms"]["coma"] == "Zernike n=3, m=-1" and s["rms"] == pytest.approx(r.rms(), abs=1e-4)


def test_near_the_axis_each_surface_is_its_seidel_terms():
    o = _triplet(scale=0.1)
    r = wavefront_by_surface(o, 1.0)
    W = wave_coefficients_per_surface(o)
    H = paraxial_field(o, 1.0)
    for k in range(len(r.surface_numbers)):
        seidel = seidel_as_zernike({t: W[t][k] for t in W}, H)
        scale = max(abs(v) for v in seidel.values())
        for name, value in seidel.items():
            assert r.surfaces[k][r.column(name)] == pytest.approx(value, abs=0.02 * scale + 1e-9)


@pytest.mark.parametrize("term, poly", [
    ("spherical", lambda p, f: p ** 4), ("coma", lambda p, f: p ** 3 * np.sin(f)),
    ("astigmatism", lambda p, f: (p * np.sin(f)) ** 2), ("focus", lambda p, f: p ** 2)])
def test_the_seidel_forms_are_optilands_fit(term, poly):
    import optiland.backend as be
    from optiland.zernike.fit import ZernikeFit
    p, f = np.meshgrid(np.sqrt(np.linspace(1e-4, 1.0, 120)), np.linspace(0, 2 * np.pi, 48, endpoint=False))
    x, y = (p * np.cos(f)).ravel(), (p * np.sin(f)).ravel()
    fit = ZernikeFit(x, y, poly(p, f).ravel(), "noll", 37)
    c = dict(zip((tuple(int(v) for v in i) for i in fit.zernike.indices), np.asarray(be.to_numpy(fit.coeffs))))
    W = {"spherical": {"W040": 1.0}, "coma": {"W131": 1.0}, "astigmatism": {"W222": 1.0}, "focus": {"W220": 1.0}}[term]
    ours = seidel_as_zernike(W, 1.0)
    for name in ours:
        assert ours[name] == pytest.approx(float(c[TERMS[name]]), abs=1e-3)


def test_a_concave_mirror_is_its_seidel_spherical_term():
    rows = [(-400.0, -200.0, "mirror")]
    o = prescription_optic(rows, epd=40.0, field_angles_deg=(0.0, 0.1), wavelengths_um=(D_LINE,), stop=1)
    r = wavefront_by_surface(o, 0.0)
    W040 = wave_coefficients_per_surface(o)["W040"][0]
    assert r.surfaces[0][r.column("spherical")] == pytest.approx(W040 / (6 * math.sqrt(5)), rel=5e-3)
    np.testing.assert_allclose(r.total, _zernike_opd(o, 0.0), atol=1e-9)


GLASS = (1.5168, 64.17)
F50 = 25.84                                                 # a plano-convex lens of f 50 in this glass, curved side first


def _at_focus(rows, **kw):
    """The prescription with its last gap set to the paraxial image."""
    o = prescription_optic(rows, **kw)
    y, u = (np.ravel(np.asarray(a, dtype=float)) for a in o.paraxial.marginal_ray())
    return prescription_optic(rows[:-1] + [(rows[-1][0], -y[-2] / u[-2], None)], **kw)


def _relay(finite: bool):
    """Two f 50 plano-convex lenses 120 apart, a finite object at the first's front focus (a collimated space
    between them); or the object at infinity and the stop a plane at the first's front focus (a telecentric space
    between them)."""
    g = abbe_glass(*GLASS)
    lenses = [(F50, 6.0, g), (math.inf, 120.0, None), (F50, 6.0, g), (math.inf, 40.0, None)]
    if finite:
        return _at_focus(lenses, epd=4.0, field_heights=(0.0, 2.0), wavelengths_um=(D_LINE,), stop=1,
                         object_distance=50.0)
    return _at_focus([(math.inf, 50.0, None)] + lenses, epd=4.0, field_angles_deg=(0.0, 2.0),
                     wavelengths_um=(D_LINE,), stop=1)


@pytest.mark.parametrize("finite, kind, spaces", [(True, "plane", (1, 2)), (False, "sphere at infinity", (2, 3))])
def test_collimated_and_telecentric_spaces(finite, kind, spaces):
    o = _relay(finite)
    r = wavefront_by_surface(o, 1.0)
    # the beam stays collimated (or the chief ray parallel) through the first lens's plane back
    assert [k for k, ref in zip(r.surface_numbers, r.references) if ref == kind] == list(spaces)
    np.testing.assert_allclose(r.surfaces.sum(axis=0) + r.image_shift, r.total, atol=1e-12)
    np.testing.assert_allclose(r.total, _zernike_opd(o, 1.0), atol=1e-9)


def test_fringe_and_standard_put_the_terms_where_noll_does():
    o = _triplet()
    noll = wavefront_by_surface(o, 1.0, num_terms=36)             # 36: every order through 7, in either order
    std = wavefront_by_surface(o, 1.0, zernike_type="standard", num_terms=36)
    fringe = wavefront_by_surface(o, 1.0, zernike_type="fringe")
    for name in ("coma", "astigmatism", "spherical", "focus"):
        assert std.total[std.column(name)] == pytest.approx(noll.total[noll.column(name)], abs=1e-9)
        assert abs(fringe.total[fringe.column(name)]) > 0
    assert fringe.rms() is None and fringe.summary()["unit"].startswith("waves (fringe")


def test_what_is_not_read_is_refused():
    o = _triplet()
    with pytest.raises(ValueError, match="0.1 to 20"):
        wavefront_by_surface(o, 1.0, 587.6)
    with pytest.raises(ValueError, match="zernike_type"):
        wavefront_by_surface(o, 1.0, zernike_type="zemax")
    tilted = copy.deepcopy(o)
    tilted.surfaces[2].geometry.cs.rx = 0.01
    with pytest.raises(ValueError, match="decentred or tilted"):
        wavefront_by_surface(tilted, 1.0)
    collimator = prescription_optic([(F50, 6.0, abbe_glass(*GLASS)), (math.inf, 10.0, None)], epd=4.0,
                                    field_heights=(0.0, 1.0), wavelengths_um=(D_LINE,), stop=1, object_distance=50.0)
    with pytest.raises(ValueError, match="afocal"):
        wavefront_by_surface(collimator, 1.0)
    with pytest.raises(KeyError, match="not among"):
        wavefront_by_surface(o, 1.0, num_terms=10).column("secondary_spherical")
