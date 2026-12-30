"""
Python-specific module: lens_system -- pupil aberrations of an Optiland lens, and lenses joined into a system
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
PYTHON-SPECIFIC MODULE: lens systems (Sasián, *Introduction to Lens Design*, chapter 13)
===============================================================================
A lens's pupil aberrations, read by two routes, and two lenses joined as one
system with their images and pupils matched to first order:

- `pupil_coefficients(optic)`: W̄040 … W̄311 in waves, from the exchanged
  rays (core `pupils`) and from the image coefficients by Table A2.1.
- `pupil_colour(optic)`: C̄_L and C̄_T, and the exit pupil's shift between two
  wavelengths, traced and predicted from the surfaces after the stop.
- `seidel_waves(optic)`: the primary wave coefficients from the core's sums,
  also for a lens that images to infinity (Optiland's read NaN there).
- `relative_illumination_13_6(optic, H)`: eq. 13.6 for the lens.
- `optic_rows(optic)`: a lens's prescription read back as rows
  (`imaging.prescription_optic`'s), its glasses as they stand.
- `external_stop(optic)`: the lens with its stop at its front focal point, in
  air: telecentric in image space (Fig. 13.10).
- `reversed_optic(optic)`: the lens turned round and used from its former
  image: telecentric in object space when the lens was in image space.
- `join(first, second)`: one ``Optic`` from two, the first's image the
  second's object and its exit pupil the second's entrance pupil, at a
  finite image or in collimated space between them; refused with the mismatch
  named when the apertures, the field or the pupils do not meet.
===============================================================================
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.pupils import (lagrange_invariant, pupil_chromatic,
                                                                 pupil_coefficients as _exchanged_coefficients,
                                                                 pupil_coefficients_mm,
                                                                 pupil_from_image, relative_illumination, seidel_sums,
                                                                 slopes, ubar_prime)
from ray_tracing_shapely_optiland.imaging import prescription_optic
from ray_tracing_shapely_optiland.lens_stress import paraxial_surfaces

#: How closely two systems must meet to be joined: relative to the quantity compared.
JOIN_RTOL = 1e-3


class JoinError(ValueError):
    """Two systems that do not meet to first order: the mismatch is named."""


def _f(x: Any) -> float:
    import optiland.backend as be  # noqa: PLC0415
    return float(np.asarray(be.to_numpy(x), dtype=float).ravel()[0])


def _primary_um(optic: Any) -> float:
    return float(optic.primary_wavelength)


#: The coefficients odd in the field: they change sign when the field is taken on the other side of the axis.
ODD_TERMS = ("W131", "W311")


def _field_up(w: Dict[str, float], K: float) -> Dict[str, float]:
    """The coefficients with the field on the side that makes 𝒦 positive (the frame Optiland's sums are in):
    a lens read with 𝒦 < 0, such as one turned round, has its odd coefficients' signs flipped."""
    return {k: (-v if K < 0 and k in ODD_TERMS else v) for k, v in w.items()}


# --- pupil aberrations --------------------------------------------------------------------------------------

def pupil_coefficients(optic: Any) -> Dict[str, Any]:
    """The pupil coefficients of a lens, in waves at its primary wavelength, by two routes.

    Returns:
        ``exchanged`` (W̄040, W̄131, W̄222, W̄220, W̄311: the Seidel sums of the rays exchanged), ``identities``
        (W̄131, W̄222, W̄220, W̄311 from the image coefficients by Table A2.1), ``image`` (W040 … W311 from the
        same rays), ``K`` (mm) and the ``slopes`` in object and image space. The field is on the side that makes
        𝒦 positive (`seidel_waves`).

    Raises:
        ValueError: a surface moved off the axis.
    """
    surfaces, _ = paraxial_surfaces(optic, finite_object=True)
    lam = _primary_um(optic)
    image = seidel_sums(surfaces).wave_coefficients(lam)
    K = lagrange_invariant(surfaces)
    sl = slopes(surfaces)
    return {"exchanged": _field_up(_exchanged_coefficients(surfaces, lam), K),
            "identities": _field_up(pupil_from_image(image, K, wavelength_um=lam, **sl), K),
            "image": _field_up({k: image[k] for k in ("W040", "W131", "W222", "W220", "W311")}, K), "K": abs(K),
            "slopes": sl}


def seidel_waves(optic: Any) -> Dict[str, float]:
    """The lens's primary wave coefficients (W040 … W311, waves at its primary wavelength, the book's sign) from
    the core's Seidel sums of its paraxial rays. Optiland's own (`imaging.wave_coefficients`) are scaled by the
    image-space marginal slope, so a lens that images to infinity reads NaN there; these do not use it. The field
    is taken on the side that makes 𝒦 positive, as Optiland's are."""
    surfaces, _ = paraxial_surfaces(optic, finite_object=True)
    w = seidel_sums(surfaces).wave_coefficients(_primary_um(optic))
    return _field_up({k: w[k] for k in ("W040", "W131", "W222", "W220", "W311")}, lagrange_invariant(surfaces))


def relative_illumination_13_6(optic: Any, H: float = 1.0) -> float:
    """Eq. 13.6 for the lens: 1 − (2ū′² − 4W̄131/𝒦)H², ū′ the chief ray's slope in image space."""
    surfaces, _ = paraxial_surfaces(optic, finite_object=True)
    W131 = pupil_coefficients_mm(surfaces)["W131"]
    return relative_illumination(H, slopes(surfaces)["ubar_prime"], W131, lagrange_invariant(surfaces))


def _rows_media(optic: Any) -> Tuple[List[float], List[float], List[Any]]:
    s = optic.surfaces.surfaces
    radii = [_f(s[i].geometry.radius) for i in range(1, len(s) - 1)]
    thick = [_f(s[i].thickness) for i in range(1, len(s) - 1)]
    return radii, thick, [s[i].material_post for i in range(1, len(s) - 1)]


def _trace(optic: Any, wavelength_um: float, y: float, u: float, start: int) -> Tuple[float, float]:
    """A paraxial ray from surface ``start`` (0 = the first surface, its height ``y`` there and its slope ``u``
    before it) to the last surface: its height there and its slope after."""
    radii, thick, _ = _rows_media(optic)
    n = np.asarray(_numpy(optic.surfaces.n(wavelength_um)), dtype=float).ravel()
    for k in range(start, len(radii)):
        c = 0.0 if math.isinf(radii[k]) else 1.0 / radii[k]
        u = (n[k] * u - y * c * (n[k + 1] - n[k])) / n[k + 1]
        if k < len(radii) - 1:
            y += thick[k] * u
    return y, u


def _numpy(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.asarray(be.to_numpy(x), dtype=float)


def pupil_colour(optic: Any, short_um: float, long_um: float) -> Dict[str, float]:
    """The pupil's chromatic sums between two wavelengths, and the exit pupil's shift, traced and predicted.

    Returns:
        ``C_L``, ``C_T`` (Table A2.2, the whole lens: the entrance pupil to the exit pupil, mm); ``C_L_rear`` (the
        surfaces after the stop: the stop to the exit pupil); ``shift`` (the exit pupil at ``short_um`` less at
        ``long_um``, from the last surface, traced from the stop's centre) and ``predicted`` (−C̄_L,rear/(n′ū′²)).
    """
    surfaces, stop = paraxial_surfaces(optic, finite_object=True)
    n_s = _numpy(optic.surfaces.n(short_um)).ravel()
    n_l = _numpy(optic.surfaces.n(long_um)).ravel()
    d = n_s - n_l
    dn = [float(d[i]) for i in range(len(surfaces))]
    dn_prime = [float(d[i + 1]) for i in range(len(surfaces))]
    whole = pupil_chromatic(surfaces, dn, dn_prime)
    rear = pupil_chromatic(surfaces[stop:], dn[stop:], dn_prime[stop:])

    def exit_pupil(w: float) -> float:
        y, u = _trace(optic, w, 0.0, 0.1, stop)
        return -y / u

    last = surfaces[-1]
    return {"C_L": whole["C_L"], "C_T": whole["C_T"], "C_L_rear": rear["C_L"],
            "shift": exit_pupil(short_um) - exit_pupil(long_um),
            "predicted": -rear["C_L"] / (last.n_prime * ubar_prime(last) ** 2)}


# --- lenses as rows, turned round, given an external stop ---------------------------------------------------

def optic_rows(optic: Any) -> Tuple[List[Tuple[Any, ...]], int]:
    """The lens's prescription as `imaging.prescription_optic` rows ``(radius, thickness, material[, conic])``,
    its glasses as Optiland's material objects (copied; ``None`` for air), and its stop's number (from 1)."""
    s = optic.surfaces.surfaces
    radii, thick, media = _rows_media(optic)
    rows: List[Tuple[Any, ...]] = []
    for i, (r, t, m) in enumerate(zip(radii, thick, media), start=1):
        medium = None if _is_air(m) else copy.deepcopy(m)
        k = _f(getattr(s[i].geometry, "k", 0.0))
        rows.append((r, t, medium, k) if k else (r, t, medium))
    return rows, int(optic.surfaces.stop_index)


def _is_air(material: Any) -> bool:
    name = type(material).__name__
    return material is None or (name in ("IdealMaterial", "Air") and abs(_f(material.n(0.55)) - 1.0) < 1e-12)


def _waves(optic: Any) -> Tuple[List[float], float]:
    return [float(w.value) for w in optic.wavelengths.wavelengths], float(optic.primary_wavelength)


def _fields(optic: Any) -> List[float]:
    return [_f(f.y) for f in optic.fields.fields]


def _finite_object(optic: Any) -> bool:
    return math.isfinite(_f(optic.surfaces.surfaces[0].thickness))


def _build(rows: Sequence[Tuple[Any, ...]], stop: int, *, wavelengths: Sequence[float], primary: float,
           object_distance: float = math.inf, fields: Sequence[float], epd: Optional[float] = None,
           object_na: Optional[float] = None) -> Any:
    finite = math.isfinite(object_distance)
    optic = prescription_optic(rows, epd=epd if epd is not None else 1.0, stop=stop, wavelengths_um=wavelengths,
                               primary_um=primary, object_distance=object_distance,
                               **({"field_heights": list(fields)} if finite else {"field_angles_deg": list(fields)}))
    if object_na is not None:
        optic.set_aperture(aperture_type="objectNA", value=float(object_na))
        optic.fields.set_telecentric(True)
    return optic


def external_stop(optic: Any, *, air_after: Optional[float] = None) -> Any:
    """The lens with a stop at its front focal point, in air in front of it: its chief rays leave parallel to
    the axis (telecentric in image space, Fig. 13.10). The image is put at the paraxial focus; ``air_after``
    keeps a given last distance instead.

    Raises:
        ValueError: an object at a finite distance, or a front focal point inside or behind the first surface
            (no room for a stop in front).
    """
    if _finite_object(optic):
        raise ValueError("external_stop is for a lens with its object at infinity")
    front = -_f(optic.paraxial.F1())
    if not front > 0.0:
        raise ValueError(f"the front focal point is {-front:g} mm from the first surface, not in front of it: "
                         "no room for an external stop")
    rows, _ = optic_rows(optic)
    waves, primary = _waves(optic)
    out = _build([(math.inf, front, None)] + rows, 1, wavelengths=waves, primary=primary,
                 fields=_fields(optic), epd=_f(optic.paraxial.EPD()))
    if air_after is None:
        out.updater.image_solve()
    else:
        out.updater.set_thickness(float(air_after), out.surfaces.num_surfaces - 2)
    return out


def reversed_optic(optic: Any, *, image_distance: float = 0.0) -> Any:
    """The lens turned round, its object at the lens's paraxial image (the image heights of its fields) and
    its rays the lens's reversed: the stop keeps its surface, the aperture is the image-space cone. When the lens
    is telecentric in image space, this one is in object space (its aperture an object NA). ``image_distance``:
    after the last surface (the reversed lens's image is at infinity when the lens's object was).

    Raises:
        ValueError: an object at a finite distance.
    """
    if _finite_object(optic):
        raise ValueError("reversed_optic turns round a lens with its object at infinity")
    rows, stop = optic_rows(optic)
    surfaces, _ = paraxial_surfaces(optic, finite_object=True)
    last = surfaces[-1]
    image_dist = rows[-1][1]
    media = [r[2] for r in rows]
    rev: List[Tuple[Any, ...]] = []
    for j in range(len(rows) - 1, -1, -1):
        radius = -rows[j][0] if math.isfinite(rows[j][0]) else math.inf
        thickness = rows[j - 1][1] if j > 0 else float(image_distance)
        medium = media[j - 1] if j > 0 else None
        conic = rows[j][3] if len(rows[j]) == 4 else None
        rev.append((radius, thickness, medium) if conic is None else (radius, thickness, medium, conic))
    waves, primary = _waves(optic)
    chief = _numpy(optic.paraxial.chief_ray()[0]).ravel()[-1]
    full = max(abs(x) for x in _fields(optic))
    heights = [abs(chief) * math.tan(math.radians(abs(f))) / math.tan(math.radians(full)) for f in _fields(optic)]
    telecentric = abs(ubar_prime(last)) < 1e-9
    return _build(rev, len(rows) + 1 - stop, wavelengths=waves, primary=primary, object_distance=image_dist,
                  fields=heights, object_na=abs(last.n_prime * math.sin(math.atan(last.u_prime))) if telecentric
                  else None, epd=None if telecentric else _f(optic.paraxial.XPD()))


# --- two systems joined -------------------------------------------------------------------------------------

def _close(a: float, b: float, rtol: float) -> bool:
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-12)


def _exit(optic: Any) -> Dict[str, float]:
    """The first system's image space: the marginal ray's slope and height at the last surface, the chief ray's
    slope and height there, all at the full field and the full aperture."""
    y, u = (_numpy(a).ravel() for a in optic.paraxial.marginal_ray())
    yb, ub = (_numpy(a).ravel() for a in optic.paraxial.chief_ray())
    return {"y": y[-2], "u": u[-2], "ybar": yb[-2], "ubar": ub[-2], "image_y": yb[-1]}


def _entry(optic: Any) -> Dict[str, float]:
    """The second system's object space: the marginal and chief rays' slopes and heights at its first surface."""
    y, u = (_numpy(a).ravel() for a in optic.paraxial.marginal_ray())
    yb, ub = (_numpy(a).ravel() for a in optic.paraxial.chief_ray())
    return {"y": y[1], "u": u[0], "ybar": yb[1], "ubar": ub[0], "object_y": yb[0]}


def join(first: Any, second: Any, *, rtol: float = JOIN_RTOL) -> Any:
    """One ``Optic``: the first system, then the second where the first's image is the second's object and the
    first's exit pupil the second's entrance pupil (first-order image and pupil matching, §13.1, §13.2).

    Either the first images to infinity and the second's object is at infinity (they meet in collimated space,
    the gap set where the pupils coincide), or both are finite (the gap the first's image distance plus the
    second's object distance). The joined system keeps the first's object, aperture, fields, wavelengths and
    stop; the second's stop becomes a plain surface.

    Raises:
        JoinError: the beam's size or slope, the field, or the pupil's place differ by more than ``rtol``, or
            a negative gap (the lenses would overlap). The message names the mismatch and both values.
    """
    a, b = _exit(first), _entry(second)
    rows_a, stop_a = optic_rows(first)
    rows_b, _ = optic_rows(second)
    collimated = abs(a["u"]) < 1e-12 * max(1.0, abs(a["y"]))
    if collimated != (not _finite_object(second)):
        raise JoinError("the first system images to "
                        f"{'infinity' if collimated else 'a finite distance'} and the second's object is at "
                        f"{'a finite distance' if collimated else 'infinity'}: the image is not the object")
    if collimated:
        if not _close(abs(a["y"]), abs(b["y"]), rtol):
            raise JoinError(f"the beam's radius: {abs(a['y']):.6g} mm leaving the first, the second's entrance pupil "
                            f"{abs(b['y']):.6g} mm")
        if not _close(abs(a["ubar"]), abs(b["ubar"]), rtol):
            raise JoinError(f"the field: the first's chief ray leaves at slope {abs(a['ubar']):.6g}, the second's "
                            f"full field is at slope {abs(b['ubar']):.6g}")
        exit_pupil = -a["ybar"] / a["ubar"] if a["ubar"] else math.inf
        entrance_pupil = -b["ybar"] / b["ubar"] if b["ubar"] else math.inf
        gap = exit_pupil - entrance_pupil
    else:
        d1, d2 = rows_a[-1][1], _f(second.surfaces.surfaces[0].thickness)
        if not _close(abs(a["u"]), abs(b["u"]), rtol):
            raise JoinError(f"the cone: the first's image-space marginal slope is {abs(a['u']):.6g}, the second's "
                            f"object-space slope {abs(b['u']):.6g}")
        if not _close(abs(a["image_y"]), abs(b["object_y"]), rtol):
            raise JoinError(f"the field: the first's image height is {abs(a['image_y']):.6g} mm, the second's "
                            f"object height {abs(b['object_y']):.6g} mm")
        # each pupil's place as a reciprocal distance from the image (object) plane: 0 is telecentric
        xp = a["ubar"] / (a["image_y"] - 0.0) if a["image_y"] else 0.0
        ep = b["ubar"] / b["object_y"] if b["object_y"] else 0.0
        if not abs(xp - ep) <= rtol * max(abs(xp), abs(ep), 1.0 / max(d1 + d2, 1.0)):
            raise JoinError(f"the pupils: the first's exit pupil is {_dist(xp)} from its image, the second's "
                            f"entrance pupil {_dist(ep)} from its object")
        gap = d1 + d2
    if gap < 0.0:
        raise JoinError(f"the gap between the systems is {gap:.6g} mm: the lenses would overlap")
    rows = rows_a[:-1] + [(*rows_a[-1][:1], gap, *rows_a[-1][2:])] + rows_b
    waves, primary = _waves(first)
    finite = _finite_object(first)
    telecentric = bool(first.obj_space_telecentric)
    ap = first.aperture
    return _build(rows, stop_a, wavelengths=waves, primary=primary,
                  object_distance=_f(first.surfaces.surfaces[0].thickness) if finite else math.inf,
                  fields=_fields(first), epd=None if telecentric else _f(first.paraxial.EPD()),
                  object_na=_f(ap.value) if telecentric else None)


def _dist(reciprocal: float) -> str:
    return "at infinity" if reciprocal == 0.0 else f"{1.0 / reciprocal:.6g} mm"


__all__ = ["JOIN_RTOL", "JoinError", "external_stop", "join", "optic_rows", "pupil_coefficients", "pupil_colour",
           "relative_illumination_13_6", "reversed_optic", "seidel_waves"]
