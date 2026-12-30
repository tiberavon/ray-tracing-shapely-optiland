"""
Python-specific module: lens wavefront -- the Zernike terms each surface adds to the real wavefront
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
The real wavefront, surface by surface
===============================================================================
The Seidel sums say what each surface adds to the third order; `lens_buchdahl`
says what it adds to the fifth, as Taylor coefficients of the ray aberration.
This module says what each surface adds to the whole real wavefront, as
Zernike terms, from one trace of real rays.

The construction is the one `lens_buchdahl` uses, on the wavefront instead of
the ray aberration: the wavefront in each space between two surfaces is
measured against a reference of that space, fitted, and a surface's terms are
the fit after it less the fit before it. In the object space the wavefront
is the reference itself, so the first surface's terms are the fit after it.

- One grid of rays (Optiland's hexapolar pupil, ``num_rings`` rings) and the
  chief ray are traced once; each space's rays are the straight lines leaving
  its surface, followed forward or back as far as the reference.
- The reference of a space is the sphere centred where the real chief ray of
  that space meets the space's paraxial image plane (where the paraxial
  marginal ray crosses the axis), through the centre of the space's paraxial
  pupil (where the paraxial chief ray crosses it). The wavefront is the
  optical path to that sphere, less the chief ray's, in waves.
- A space whose paraxial image is at infinity (the marginal ray parallel to
  the axis: a collimated space) is measured against the plane through the
  pupil's centre, square to the chief ray: the sphere's limit. A space whose
  pupil is at infinity (telecentric) is measured against the sphere of
  infinite radius, Optiland's `TelecentricSphericalReference` limit.
- A ray meets a sphere twice. Inside the lens the pupil's side is taken: the
  intersection on the same side of the centre as the pupil (the far side
  when the pupil lies past the image point along the light, as it does
  whenever a diverging space has a virtual image upstream). In the image
  space, Optiland's rule is taken (from the image surface, the first
  intersection back along the ray), so that the whole lens is Optiland's
  `ZernikeOPD` exactly. The two rules differ only when the exit pupil lies
  beyond a real image (some microscope objectives); the last surface then
  carries the difference.
- The fit's coordinates are the rays' normalised entrance-pupil coordinates
  (Px, Py), the same in every space, so that "after less before" compares
  the same terms whatever the pupil's distortion inside the lens. Rays that
  do not reach the image (vignetted) are left out of every space's fit.

A gap adds nothing by itself: its rays are straight and its reference is its
neighbour surface's. What a surface adds contains what it induces because the
wavefront reaching it is already aberrated (Sasián's extrinsic aberration),
which is why at a large aperture or field the real terms of a surface can be
far from its Seidel terms though the sums agree; the Seidel terms of a
surface are its intrinsic third order only.

The whole lens is measured as Optiland measures it: the sphere centred where
the real chief ray meets the image surface, through Optiland's exit-pupil
point. When the image surface is not at the paraxial image (a focus shift, a
curved image surface), the difference between that and the last space is
``image_shift``. So surfaces + image shift = whole lens, exactly.

The sign is the book's: a positive thin lens has positive spherical
aberration. It is the sign of `lens_aberrations` and of Optiland's own
`ZernikeOPD`, and opposite to Optiland's ``seidels()``.

Units. With ``zernike_type="noll"`` (the default) or ``"standard"`` each
coefficient is a root-mean-square error over the pupil, in waves at the
wavelength used; ``"fringe"`` coefficients are not normalised. They are not
the wave coefficients W040, W131... of `lens_aberrations`, which are heights
at the edge of the pupil: `seidel_as_zernike` puts those in the same RMS
terms. Only centred systems are read; an afocal image space is refused.
===============================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging import wavelength_mm

from .lens_buchdahl import _check_centred

__all__ = ["FAR_FACTOR", "TERMS", "WAVEFRONT_SIGN_NOTE", "WavefrontBySurface", "seidel_as_zernike", "wavefront_by_surface"]

#: The named terms, as (n, m) with the field along y: m < 0 the sine terms (y-symmetric about the meridian's
#: normal), m >= 0 the cosine terms. These are the ones a centred lens with its field along y can have, of the
#: lower orders.
TERMS: Dict[str, Tuple[int, int]] = {
    "tilt": (1, -1),
    "focus": (2, 0),
    "astigmatism": (2, 2),
    "coma": (3, -1),
    "trefoil": (3, -3),
    "spherical": (4, 0),
    "secondary_astigmatism": (4, 2),
    "secondary_coma": (5, -1),
    "secondary_spherical": (6, 0),
}

#: The sign of the coefficients, said in every answer.
WAVEFRONT_SIGN_NOTE = ("book sign, as lens_aberrations and Optiland's ZernikeOPD: a positive thin lens has positive "
                       "spherical aberration. Optiland's seidels() has the opposite sign")

_RMS_TYPES = ("noll", "standard")

#: A paraxial image or pupil farther from its surface than this many times the beam's size there is taken at
#: infinity: the plane (or the sphere of infinite radius) then differs from the far sphere by about size / (2 FAR)
#: of the size, below 1e-4 waves for a beam of 10 mm, while the far sphere's own arithmetic would lose more.
FAR_FACTOR = 1.0e7


def _np(a: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.asarray(be.to_numpy(a), dtype=float)


@dataclass(frozen=True)
class WavefrontBySurface:
    """What `wavefront_by_surface` found.

    Attributes:
        spaces: One row per space, after each surface in ``surface_numbers``; one column per term in ``indices``.
            Each row is the wavefront of that space against its own reference, in waves.
        image_shift: The whole lens less the last space: what the image surface's place (or shape) adds.
        surface_numbers: The surfaces, from 1 to the last before the image.
        indices: Each column's (n, m).
        references: Each space's reference: ``"sphere"`` (its near side), ``"sphere, far side"`` (the pupil lies
            past the image point along the light, as for a virtual image in a diverging space), ``"plane"`` (image at
            infinity) or ``"sphere at infinity"`` (pupil at infinity); the last space follows Optiland's rule
            (``"image space"``).
        wavelength_um, field_hy, zernike_type: What was measured.
        rays: The rays fitted (those reaching the image), of ``rays_traced``.
    """

    spaces: np.ndarray
    image_shift: np.ndarray
    surface_numbers: Tuple[int, ...]
    indices: Tuple[Tuple[int, int], ...]
    references: Tuple[str, ...]
    wavelength_um: float
    field_hy: float
    zernike_type: str
    rays: int
    rays_traced: int

    @property
    def surfaces(self) -> np.ndarray:
        """What each surface adds: one row per surface; the rows and ``image_shift`` add up to ``total``."""
        return np.diff(np.vstack([np.zeros(self.spaces.shape[1]), self.spaces]), axis=0)

    @property
    def total(self) -> np.ndarray:
        """The whole lens, as Optiland's ``ZernikeOPD`` gives it."""
        return self.spaces[-1] + self.image_shift

    def column(self, term: Any) -> int:
        """A term's column, by name (``TERMS``) or by (n, m)."""
        nm = TERMS[term] if isinstance(term, str) else tuple(int(v) for v in term)
        if nm not in self.indices:
            raise KeyError(f"term {term!r} {nm} is not among the {len(self.indices)} fitted")
        return self.indices.index(nm)

    def rms(self, row: Optional[np.ndarray] = None) -> Optional[float]:
        """The RMS of the fitted terms without piston and tilt, of ``row`` (the whole lens by default), in waves;
        None for fringe coefficients, which are not normalised."""
        if self.zernike_type not in _RMS_TYPES:
            return None
        row = self.total if row is None else np.asarray(row, dtype=float)
        keep = [j for j, (n, _) in enumerate(self.indices) if n >= 2]
        return float(np.sqrt(np.sum(row[keep] ** 2)))

    def summary(self, names: Optional[Tuple[str, ...]] = None, digits: int = 4) -> Dict[str, Any]:
        """The named terms of each surface, the image shift and the whole lens, with the unit, the sign and what
        each name is: the answer of the agent tool ``lens_wavefront_by_surface``."""
        names = tuple(n for n in TERMS if n != "tilt") if names is None else tuple(names)
        cols = {n: self.column(n) for n in names}

        def named(row: np.ndarray) -> Dict[str, float]:
            return {n: round(float(row[j]), digits) for n, j in cols.items()}

        rms = self.rms()
        return {
            "unit": "waves RMS" if self.zernike_type in _RMS_TYPES else "waves (fringe coefficients, not RMS)",
            "wavelength_um": self.wavelength_um,
            "field_hy": self.field_hy,
            "zernike_type": self.zernike_type,
            "sign": WAVEFRONT_SIGN_NOTE,
            "terms": {n: f"Zernike n={TERMS[n][0]}, m={TERMS[n][1]}" for n in names},
            "per_surface": {str(s): named(r) for s, r in zip(self.surface_numbers, self.surfaces)},
            "image_shift": named(self.image_shift),
            "total": named(self.total),
            "rms": None if rms is None else round(rms, digits),
            "rms_note": "the whole lens, all fitted terms but piston and tilt",
            "references": dict(zip((str(s) for s in self.surface_numbers), self.references)),
        }


def seidel_as_zernike(coefficients: Mapping[str, float], field_hy: float = 1.0) -> Dict[str, float]:
    """Wave coefficients (W040, W131, W222, W220, at full field, in waves at the edge of the pupil, the book's sign,
    as `lens_aberrations` gives them) as Noll Zernike terms at a fraction of the field, in waves RMS, comparable with
    `wavefront_by_surface`'s.

    W040 ρ⁴ + W131 H ρ³ cos θ + W222 H² ρ² cos² θ + W220 H² ρ², θ from the meridian, gives:

    - spherical (4, 0): W040 / (6√5);
    - coma (3, -1): W131 H / (3√8), and tilt (1, -1): W131 H / 3;
    - astigmatism (2, 2): -W222 H² / (2√6);
    - focus (2, 0): W040 / (2√3) + W222 H² / (4√3) + W220 H² / (2√3).

    Distortion (W311) is left out: the real wavefront is measured against a sphere centred on the real chief ray,
    which removes it.

    Args:
        coefficients: The wave coefficients by name; missing ones count as 0.
        field_hy: The normalised field H of the Seidel terms, paraxial: for an angle field, tan of the angle over
            tan of the largest (`paraxial_field` converts Optiland's Hy, the angle over the largest).
    """
    W = {k: float(coefficients.get(k, 0.0)) for k in ("W040", "W131", "W222", "W220")}
    H = float(field_hy)
    r3, r5, r6, r8 = math.sqrt(3.0), math.sqrt(5.0), math.sqrt(6.0), math.sqrt(8.0)
    return {
        "tilt": W["W131"] * H / 3.0,
        "focus": W["W040"] / (2 * r3) + W["W222"] * H ** 2 / (4 * r3) + W["W220"] * H ** 2 / (2 * r3),
        "astigmatism": -W["W222"] * H ** 2 / (2 * r6),
        "coma": W["W131"] * H / (3 * r8),
        "spherical": W["W040"] / (6 * r5),
    }


def paraxial_field(optic: Any, field_hy: float) -> float:
    """Optiland's normalised field (the angle over the largest, for an angle field) as the paraxial field fraction
    H of the Seidel terms (tan of the angle over tan of the largest); an object height is the same in both.

    Raises:
        ValueError: A field type other than angles or object heights, or no field away from the axis.
    """
    kind = type(optic.fields.require_definition()).__name__
    hmax = float(optic.fields.max_field)
    if hmax <= 0:
        raise ValueError("the lens has no field away from the axis")
    if kind == "AngleField":
        return math.tan(math.radians(field_hy * hmax)) / math.tan(math.radians(hmax))
    if kind == "ObjectHeightField":
        return float(field_hy)
    raise ValueError(f"fields of type {kind!r} are not read: use angles or object heights")


def _to_sphere(P: np.ndarray, D: np.ndarray, C: np.ndarray, R: float, beyond: bool) -> Tuple[np.ndarray, float]:
    """The distance along each ray (positions P, unit directions D, 3 x rays) from P to the sphere (centre C,
    radius R), less R on the near side, plus R on the far side (a constant common to all rays, kept out for
    precision when R is large), and the largest |D x (P - C)|² / R² (above 1: a ray misses the sphere)."""
    v = P - C[:, None]
    h = np.sum(D * v, axis=0)
    if not math.isfinite(R):
        return -h, 0.0
    q = np.sum(np.cross(D.T, v.T).T ** 2, axis=0)
    root = np.sqrt(np.maximum(R * R - q, 0.0))
    off = q / (R + root)
    return (-h - off if beyond else -h + off), float(np.max(q) / (R * R)) if R > 0 else math.inf


def _far(height: float, slope: float, size: float) -> bool:
    """Whether the axis crossing of a paraxial ray (its height and slope at a surface) is at infinity."""
    return slope == 0.0 or abs(height / slope) > FAR_FACTOR * size


def _to_plane(P: np.ndarray, D: np.ndarray, Q: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The distance along each ray from P to the plane through Q square to ``normal``."""
    return ((Q[:, None] - P) * normal[:, None]).sum(axis=0) / (D * normal[:, None]).sum(axis=0)


def wavefront_by_surface(optic: Any, field_hy: float = 1.0, wavelength_um: Optional[float] = None, *,
                         num_rings: int = 12, num_terms: int = 37, zernike_type: str = "noll") -> WavefrontBySurface:
    """The Zernike terms each surface adds to the real wavefront at one field, from one trace (see the module
    docstring for the references and the sides of the spheres).

    Args:
        optic: An Optiland ``Optic``, centred.
        field_hy: The field, normalised as Optiland's Hy (the angle over the largest, for an angle field), along y.
        wavelength_um: The wavelength, µm; the primary by default.
        num_rings: The hexapolar pupil's rings, as Optiland's ``ZernikeOPD``.
        num_terms: The Zernike terms fitted.
        zernike_type: ``"noll"`` (each coefficient an RMS), ``"standard"`` (the same, ANSI order) or ``"fringe"``
            (not normalised).

    Raises:
        ValueError: A decentred or tilted surface, an afocal image space, a wavelength that is not light in µm,
            an unknown Zernike type, too few terms or rings, no ray reaching the image, or a space whose image is so
            close to its pupil that rays miss its reference sphere.
    """
    import optiland.backend as be  # noqa: PLC0415
    from optiland.distribution import create_distribution  # noqa: PLC0415
    from optiland.wavefront.strategy import ChiefRayStrategy, chief_reference_sphere  # noqa: PLC0415
    from optiland.zernike.fit import ZERNIKE_CLASSES  # noqa: PLC0415

    if zernike_type not in ZERNIKE_CLASSES:
        raise ValueError(f"zernike_type is one of {sorted(ZERNIKE_CLASSES)}, got {zernike_type!r}")
    if int(num_terms) < 4 or int(num_rings) < 2:
        raise ValueError(f"at least 4 terms and 2 rings, got {num_terms} terms and {num_rings} rings")
    _check_centred(optic)
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    wave_mm = wavelength_mm(w)
    hy = float(field_hy)
    S = optic.surfaces
    ns = S.num_surfaces
    y, u = (_np(a).ravel() for a in optic.paraxial.marginal_ray())
    yb, ub = (_np(a).ravel() for a in optic.paraxial.chief_ray())
    size = np.maximum(np.abs(y), np.abs(yb))
    if _far(y[ns - 2], u[ns - 2], size[ns - 2]):
        raise ValueError("the image space is afocal: its wavefront is not read here")
    zv = _np(S.positions).ravel()
    n = np.abs(_np(S.n(w)).ravel())

    dist = create_distribution("hexapolar")
    dist.generate_points(num_rings=int(num_rings))
    strategy = ChiefRayStrategy(optic, dist)
    keys = ("x", "y", "z", "L", "M", "N", "opd")
    chief = optic.trace_generic(0.0, hy, 0.0, 0.0, w, retain_launch=True)
    cg = {a: _np(getattr(S, a))[:, 0].copy() for a in keys}
    rays = optic.trace(0.0, hy, w, None, dist, retain_launch=True)
    g = {a: _np(getattr(S, a)) for a in keys}
    phase = _np(strategy._restore_launch_phase(rays, be.zeros_like(rays.opd), w, chief))
    rays._launch_state = chief._launch_state = None
    intensity = _np(S.intensity)[-1]

    rows, refs = [], []
    for k in range(1, ns - 2):
        P = np.array([g["x"][k], g["y"][k], g["z"][k]])
        D = np.array([g["L"][k], g["M"][k], g["N"][k]])
        Pc = np.array([cg["x"][k], cg["y"][k], cg["z"][k]])
        Dc = np.array([cg["L"][k], cg["M"][k], cg["N"][k]])
        z_pupil = math.inf if _far(yb[k], ub[k], size[k]) else zv[k] - yb[k] / ub[k]
        if _far(y[k], u[k], size[k]):                       # image at infinity: the plane through the pupil
            Q = np.array([0.0, 0.0, z_pupil if math.isfinite(z_pupil) else zv[k]])
            s, sc = _to_plane(P, D, Q, Dc), _to_plane(Pc[:, None], Dc[:, None], Q, Dc)[0]
            refs.append("plane")
        else:
            z_image = zv[k] - y[k] / u[k]
            C = Pc + (z_image - Pc[2]) / Dc[2] * Dc
            if math.isfinite(z_pupil):
                R = math.sqrt(C[0] ** 2 + C[1] ** 2 + (C[2] - z_pupil) ** 2)
                beyond = (z_pupil - C[2]) * Dc[2] > 0
            else:
                R, beyond = math.inf, False
            s, worst = _to_sphere(P, D, C, R, beyond)
            sc = _to_sphere(Pc[:, None], Dc[:, None], C, R, beyond)[0][0]
            if worst > 1.0 + 1e-9:
                raise ValueError(f"the space after surface {k} has its paraxial image {abs(z_image - z_pupil):.3g} "
                                 "from its pupil: rays miss its reference sphere")
            refs.append("sphere at infinity" if not math.isfinite(R) else "sphere, far side" if beyond else "sphere")
        opl = g["opd"][k] + n[k] * s + phase
        rows.append((cg["opd"][k] + n[k] * sc - opl) / wave_mm)

    # The image space, by Optiland's rule: centred on the chief ray at the paraxial image plane, then (the whole
    # lens) at the image surface.
    n_image = float(_np(S.n(optic.primary_wavelength)).ravel()[-1])
    xp = optic.paraxial.exit_pupil_point_gcs()
    k = ns - 2
    Pc = np.array([cg["x"][k], cg["y"][k], cg["z"][k]])
    Dc = np.array([cg["L"][k], cg["M"][k], cg["N"][k]])
    C = Pc + ((zv[k] - y[k] / u[k]) - Pc[2]) / Dc[2] * Dc
    for centre in (tuple(be.asarray(float(c)) for c in C), (chief.x, chief.y, chief.z)):
        geo = chief_reference_sphere(centre, xp, chief.opd, n_image)
        ref = _np(chief.opd - geo._relative_path_length(chief, n_image)).ravel()[0]
        opd = _np(rays.opd - geo._relative_path_length(rays, n_image)).ravel() + phase
        rows.append((ref - opd) / wave_mm)
    refs.append("image space")

    W = np.array(rows)
    mask = (intensity > 0) & np.all(np.isfinite(W), axis=0)
    if not np.any(mask):
        raise ValueError("no ray reaches the image")
    px, py = _np(dist.x).ravel()[mask], _np(dist.y).ravel()[mask]
    Z = ZERNIKE_CLASSES[zernike_type](be.ones([int(num_terms)]))
    A = np.stack([_np(t).ravel() for t in Z.terms(be.asarray(np.hypot(px, py)), be.asarray(np.arctan2(py, px)))],
                 axis=1)
    c, *_ = np.linalg.lstsq(A, W[:, mask].T, rcond=None)
    c = c.T
    return WavefrontBySurface(spaces=c[:-1], image_shift=c[-1] - c[-2], surface_numbers=tuple(range(1, ns - 1)),
                              indices=tuple((int(a), int(b)) for a, b in Z.indices), references=tuple(refs),
                              wavelength_um=w, field_hy=hy, zernike_type=zernike_type, rays=int(mask.sum()),
                              rays_traced=int(mask.size))
