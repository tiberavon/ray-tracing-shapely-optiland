"""
Python-specific module: lens_mirrors -- mirror systems as Optiland optics, their Seidel sums from Optiland's rays, and distortion from the real chief ray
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
PYTHON-SPECIFIC MODULE: mirror systems in Optiland (Sasián, ch. 16)
===============================================================================
- `mirror_optic(system, ...)`: the core's `mirrors.MirrorSystem` (radii,
  distances, conics, A₄, the stop) as an Optiland ``Optic`` of mirrors;
  `two_mirror_optic` for a `mirrors.TwoMirror` with its conics.
- `paraxial_mirror_surfaces(optic)`: Optiland's paraxial rays as the core's
  `ParaxialSurface`, the index signed after each reflection (Optiland keeps
  it positive), with each surface's conic and A₄: the core's
  `mirror_seidel_sums` of them is the second route beside Optiland's sums.
- `seidel_routes(optic)`: the Seidel sums by both routes, side by side.
- `real_w311(optic)`: distortion from the real chief ray (its height against
  the paraxial one at small fields, the cubic term), as W311.

**Optiland's distortion sum when the first surface is a mirror.** With a
mirror as the first surface after the object, Optiland's S_V is wrong: on a
Cassegrain it gives W311 2.8 times the real chief ray's, of the opposite sign.
A plane surface anywhere in front of the mirror (as Optiland's own Hubble
sample has) makes it right, equal to the core's sum and to the real ray. Its
S_I to S_IV agree with the core's either way. `mirror_optic` builds the system
as given, without a plane in front: read S_V from `core_seidel_sums` or
`real_w311` (`KW-OPTILAND-12`).
===============================================================================
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.mirrors import MirrorSystem, TwoMirror, mirror_seidel_sums
from ray_tracing_shapely.optical_elements.imaging.stress import ParaxialSurface
from ray_tracing_shapely.optical_elements.imaging.structural import SeidelSums

from .imaging import OPTILAND_TO_WAVE_SIGN

TERMS = ("S_I", "S_II", "S_III", "S_IV", "S_V")


def _f(x: Any) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def mirror_optic(system: MirrorSystem, *, epd: Optional[float] = None, field_deg: Sequence[float] = (0.0,),
                 field_heights: Sequence[float] = (), object_na: Optional[float] = None,
                 wavelength_um: float = 0.55) -> Any:
    """The mirror system as an Optiland ``Optic``: each mirror with its conic and A₄ (an even asphere), the stop,
    the image at ``system.image_distance``. An object at infinity takes ``epd`` and ``field_deg``; at a finite
    distance, ``field_heights`` and ``object_na`` (the object-space numerical aperture).

    Raises:
        ValueError: the object's description not matching its distance.
    """
    from optiland.optic import Optic  # noqa: PLC0415
    finite = math.isfinite(system.object_distance)
    if finite and (object_na is None or not field_heights):
        raise ValueError("an object at a finite distance takes object_na and field_heights")
    if not finite and epd is None:
        raise ValueError("an object at infinity takes epd and field_deg")
    o = Optic()
    o.surfaces.add(index=0, thickness=float(system.object_distance) if finite else np.inf)
    k = len(system.radii)
    gaps = list(system.thicknesses) + [system.image_distance]
    a4 = list(system.a4) or [0.0] * k
    for i in range(k):
        kw: Dict[str, Any] = {"index": i + 1, "radius": float(system.radii[i]), "thickness": float(gaps[i]),
                              "material": "mirror", "conic": float(system.conics[i])}
        if a4[i]:
            kw.update(surface_type="even_asphere", coefficients=[0.0, float(a4[i])])
        if i == system.stop:
            kw["is_stop"] = True
        o.surfaces.add(**kw)
    o.surfaces.add(index=k + 1)
    if finite:
        o.set_aperture(aperture_type="objectNA", value=float(object_na))
        o.fields.set_type(field_type="object_height")
        for h in field_heights:
            o.fields.add(y=float(h))
    else:
        o.set_aperture(aperture_type="EPD", value=float(epd))
        o.fields.set_type(field_type="angle")
        for a in field_deg:
            o.fields.add(y=float(a))
    o.wavelengths.add(value=float(wavelength_um), is_primary=True)
    return o


def two_mirror_system(t: TwoMirror, conics: Tuple[float, float]) -> MirrorSystem:
    """A `mirrors.TwoMirror` with its conics as a `MirrorSystem`: the stop at the primary, the image at the back
    focal distance."""
    r1, r2 = t.radii
    return MirrorSystem(radii=(r1, r2), thicknesses=(-t.separation,), conics=tuple(conics), stop=0,
                        image_distance=t.back)


def two_mirror_optic(t: TwoMirror, conics: Tuple[float, float], *, epd: float,
                     field_deg: Sequence[float] = (0.0,), wavelength_um: float = 0.55) -> Any:
    """A two-mirror telescope as an Optiland ``Optic`` (`two_mirror_system`, `mirror_optic`)."""
    return mirror_optic(two_mirror_system(t, conics), epd=epd, field_deg=field_deg, wavelength_um=wavelength_um)


def _signed_indices(optic: Any) -> List[float]:
    raw = np.ravel(np.asarray(optic.surfaces.n(float(optic.primary_wavelength)), dtype=float))
    out, sign = [], 1.0
    for k, surf in enumerate(optic.surfaces.surfaces):
        if getattr(surf.interaction_model, "is_reflective", False):
            sign = -sign
        out.append(sign * abs(float(raw[k])))
    return out


def _surface_terms(surf: Any) -> Tuple[float, float, float]:
    g = surf.geometry
    r = _f(g.radius)
    c = 0.0 if math.isinf(r) else 1.0 / r
    K = _f(getattr(g, "k", 0.0))
    coeffs = [_f(x) for x in getattr(g, "coefficients", [])]
    a4 = coeffs[1] if len(coeffs) > 1 else 0.0          # Optiland's even asphere: C_i r^(2i), C_2 on r^4
    return c, K, a4


def paraxial_mirror_surfaces(optic: Any) -> Tuple[List[ParaxialSurface], List[float], List[float]]:
    """Optiland's paraxial marginal and chief rays at each surface (not the object or the image) as the core's
    `ParaxialSurface`, the index negative after an odd number of reflections; and each surface's conic and A₄."""
    y, u = (np.ravel(np.asarray(a, dtype=float)) for a in optic.paraxial.marginal_ray())
    yb, ub = (np.ravel(np.asarray(a, dtype=float)) for a in optic.paraxial.chief_ray())
    n = _signed_indices(optic)
    surfaces = optic.surfaces.surfaces
    out, conics, a4s = [], [], []
    for i in range(1, len(surfaces) - 1):
        c, K, a4 = _surface_terms(surfaces[i])
        out.append(ParaxialSurface(c=c, n=n[i - 1], n_prime=n[i], y=float(y[i]), u=float(u[i - 1]),
                                   u_prime=float(u[i]), ybar=float(yb[i]), ubar=float(ub[i - 1])))
        conics.append(K)
        a4s.append(a4)
    return out, conics, a4s


def core_seidel_sums(optic: Any) -> SeidelSums:
    """The Seidel sums by the core from Optiland's paraxial rays (`paraxial_mirror_surfaces`), book sign."""
    s, K, a4 = paraxial_mirror_surfaces(optic)
    return mirror_seidel_sums(s, K, a4)


def optiland_seidel_sums(optic: Any) -> SeidelSums:
    """Optiland's own Seidel sums, in the book's sign."""
    S = np.ravel(np.asarray(optic.aberrations.seidels(), dtype=float))
    return SeidelSums(*(OPTILAND_TO_WAVE_SIGN * float(x) for x in S[:5]))


def seidel_routes(optic: Any) -> Dict[str, Dict[str, float]]:
    """The Seidel sums by both routes, each term named: ``{"core": {...}, "optiland": {...}}``."""
    return {"core": dict(zip(TERMS, core_seidel_sums(optic).as_tuple()[:5])),
            "optiland": dict(zip(TERMS, optiland_seidel_sums(optic).as_tuple()[:5]))}


def real_w311(optic: Any, *, shares: Sequence[float] = (0.1, 0.2)) -> float:
    """W311 (the lens's length unit) from the real chief ray, an object at infinity.

    On a copy with its image at the paraxial focus, the real chief ray's height on the image plane less the
    paraxial one (at tan θ) is read at small shares of the largest field angle and scaled as a cubic in tan θ to
    the full field: ε. Then W311 = n′u′ε, n′u′ the marginal ray's reduced slope in image space (book sign; the
    sign is the one that matches Optiland's sum and the core's on refracting lenses, where they agree).

    Raises:
        ValueError: an object at a finite distance, a curved image surface, or no field.
    """
    import copy  # noqa: PLC0415
    if math.isfinite(_f(optic.surfaces.surfaces[0].thickness)):
        raise ValueError("real_w311 is for an object at infinity")
    if math.isfinite(_f(optic.surfaces.surfaces[-1].geometry.radius)):
        raise ValueError("real_w311 reads the chief ray on a plane image: this image surface is curved")
    full = _f(optic.fields.max_y_field)
    if full == 0.0:
        raise ValueError("the optic has no field off the axis")
    base = copy.deepcopy(optic)
    base.updater.image_solve()
    wl = float(base.primary_wavelength)
    yb, _ = base.paraxial.chief_ray()                       # Optiland's paraxial chief ray is at tan(full field)
    y_full = _f(np.ravel(np.asarray(yb, dtype=float))[-1])
    eps = []
    for s in shares:
        o = copy.deepcopy(base)
        o.trace_generic(0.0, float(s), 0.0, 0.0, wl)
        scale = math.tan(math.radians(float(s) * full)) / math.tan(math.radians(full))
        eps.append((_f(o.surfaces.y[-1]) - scale * y_full) / scale ** 3)
    _, u = base.paraxial.marginal_ray()
    nu = _signed_indices(base)[-1] * float(np.ravel(np.asarray(u, dtype=float))[-1])
    return nu * float(np.mean(eps))


__all__ = ["TERMS", "core_seidel_sums", "mirror_optic", "optiland_seidel_sums", "paraxial_mirror_surfaces",
           "real_w311", "seidel_routes", "two_mirror_optic", "two_mirror_system"]
