"""
Python-specific module: imaging -- a lens prescription as an Optiland Optic, and its primary aberrations as wave coefficients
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
Imaging: a prescription in Optiland, and its wave coefficients
===============================================================================
A lens is given as a lens-design book prints it: one row per surface, with
its radius, the thickness after it and the medium after it. Optiland traces
it. This module adds the two things a designer reads off a book's table:

- `prescription_optic(rows, ...)`: the rows as an Optiland ``Optic``, with an
  entrance-pupil diameter, field angles and wavelengths. A glass is named
  with its catalogue, ``("N-BK7", "schott")``, and resolved **strictly**
  (`catalogue.catalogue_material`): a name the catalogue does not hold
  exactly is refused, never replaced by its nearest neighbour. A glass the
  catalogues no longer hold is given by its n_d and ν_d (`abbe_glass`).
- `wave_coefficients(optic)`: the primary aberrations as the wave
  coefficients W040, W131, W222, W220 and W311, **in waves** at the primary
  wavelength, at the edge of the pupil and the largest field;
  `wave_coefficients_per_surface(optic)` gives each surface's share;
  `petzval_waves(optic)` the Petzval part of W220 alone, W220P = S_IV/4
  (already inside W220: not to be added to it). `WAVE_TERM_MEANINGS` says
  what each term is, for an answer that carries its own meaning.
- `paraxial_summary(optic)`: EFL, F-number, back focal distance and total
  track at the primary wavelength.
- `SweattMaterial`: Sweatt's model of a diffractive surface as a thin lens of
  very high index, n = k·λ (λ in µm, k = 10⁴ by default).
- `glass_numbers(name, catalog)`: n_d, n_F, n_C, ν_d, the expansion, dn/dT
  and the opto-thermal coefficient γ, for the core's thin-lens constructions
  (`optical_elements.imaging`); `glass_index` at a wavelength.
- `thickened_rows` and `thickened_optic`: a thin construction given real
  thicknesses (each element and gap as thin as its edge allows), its focal
  length restored by the last curvature, its image at the paraxial focus.

**The sign.** The wave coefficients follow the usual wave-aberration
convention, in which a positive lens bent for least aberration has positive
spherical aberration W040. Optiland's Seidel sums S_I…S_V carry the opposite
sign, so the conversion is

    W040 = -S_I/8,  W131 = -S_II/2,  W222 = -S_III/2,
    W220 = -(S_III + S_IV)/4,  W311 = -S_V/2,

each divided by the primary wavelength in lens units. Lens units are mm.

The per-surface split needs Optiland 0.7.0 (``seidels_per_surface``). The
sums work from 0.6.3.
===============================================================================
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ray_tracing_shapely_optiland.catalogue import catalogue_material

#: Optiland's Seidel sums are the negatives of the wave-aberration sign used here.
OPTILAND_TO_WAVE_SIGN = -1.0

#: The wave coefficients, in the order `wave_coefficients` gives them.
WAVE_TERMS: Tuple[str, ...] = ("W040", "W131", "W222", "W220", "W311")

#: What each wave coefficient is, with its divisor from the Seidel sums (the book's sign).
WAVE_TERM_MEANINGS: Dict[str, str] = {
    "W040": "spherical aberration, S_I/8",
    "W131": "coma, S_II/2",
    "W222": "astigmatism, S_III/2",
    "W220": "sagittal field curvature, (S_III + S_IV)/4: it holds half of W222",
    "W220P": "Petzval field curvature alone, S_IV/4: already inside W220, do not add the two",
    "W311": "distortion, S_V/2",
}

#: A row's medium: air (None), an Optiland material, a catalogue glass ``(name, catalog)``, or ``"mirror"``.
Medium = Union[None, Any, Tuple[str, str]]


def _base_material() -> type:
    from optiland.materials.base import BaseMaterial  # noqa: PLC0415
    return BaseMaterial


def abbe_glass(n_d: float, nu_d: float) -> Any:
    """A glass from its n_d and ν_d, for one no catalogue still holds.

    Optiland's ``AbbeMaterial`` with its Buchdahl model: exact at the d line, a fitted dispersion elsewhere.
    """
    from optiland.materials import AbbeMaterial  # noqa: PLC0415
    return AbbeMaterial(n=float(n_d), abbe=float(nu_d), model="buchdahl")


def _sweatt_class() -> type:
    import optiland.backend as be  # noqa: PLC0415

    class SweattMaterial(_base_material()):
        """Sweatt's model of a diffractive surface: an index proportional to the wavelength, n = k·λ (λ in µm).

        With k large (10⁴), a plano-convex lens of this material is nearly a plate, and refraction at it
        approximates diffraction into the first order. Its ν_d is negative, about -3.45, whatever k.
        """

        def __init__(self, k_per_um: float = 1.0e4) -> None:
            super().__init__()
            self.k_per_um = float(k_per_um)

        def _cache_state(self) -> tuple:
            return ("sweatt", self.k_per_um)

        def _calculate_n(self, wavelength: Any, **kwargs: Any) -> Any:
            return self.k_per_um * be.asarray(wavelength)

        def _calculate_k(self, wavelength: Any, **kwargs: Any) -> Any:
            return 0.0 * be.asarray(wavelength)

    return SweattMaterial


def SweattMaterial(k_per_um: float = 1.0e4) -> Any:  # noqa: N802 -- it builds a material, read as a class
    """A Sweatt-model material, n = k·λ with λ in µm (the class is made on first use, as Optiland is imported)."""
    return _sweatt_class()(k_per_um)


def _formula_class() -> type:
    import optiland.backend as be  # noqa: PLC0415

    class FormulaMaterial(_base_material()):
        """A glass given by a dispersion formula and its coefficients (the record's formula medium): ``sellmeier``,
        n² = 1 + Σ Bᵢλ²/(λ² − Cᵢ), or ``power_series``, n² = Σ aᵢλ^eᵢ; λ in air, in µm, the index relative to air.
        ``record`` is the core's formula `Medium`, kept so the material reads back as it was written.
        """

        def __init__(self, record: Any) -> None:
            super().__init__()
            if record.kind != "formula":
                raise ValueError(f"a FormulaMaterial needs a formula medium, got {record}")
            self.record = record
            self.name = record.glass or record.formula

        def _cache_state(self) -> tuple:
            return ("formula", self.record.formula, tuple(self.record.coefficients), tuple(self.record.terms))

        def _calculate_n(self, wavelength: Any, **kwargs: Any) -> Any:
            w = be.asarray(wavelength)
            r = self.record
            if r.formula == "sellmeier":
                n2 = 1.0 + 0.0 * w
                for b, c in zip(r.coefficients, r.terms):
                    n2 = n2 + float(b) * w ** 2 / (w ** 2 - float(c))
            else:
                n2 = 0.0 * w
                for a, e in zip(r.coefficients, r.terms):
                    n2 = n2 + float(a) * w ** int(e)
            return be.sqrt(n2)

        def _calculate_k(self, wavelength: Any, **kwargs: Any) -> Any:
            return 0.0 * be.asarray(wavelength)

    return FormulaMaterial


_FORMULA_CLASS: Any = None


def FormulaMaterial(record: Any) -> Any:  # noqa: N802 -- it builds a material, read as a class
    """An Optiland material from a record's formula medium (the class is made on first use, as Optiland is
    imported)."""
    global _FORMULA_CLASS
    if _FORMULA_CLASS is None:
        _FORMULA_CLASS = _formula_class()
    return _FORMULA_CLASS(record)


def _medium(medium: Medium) -> Any:
    if medium is None:
        return None
    if isinstance(medium, tuple):
        if len(medium) != 2 or not all(isinstance(x, str) for x in medium):
            raise ValueError(f"a catalogue glass is (name, catalog), got {medium!r}")
        return catalogue_material(*medium)
    if medium == "mirror":
        return "mirror"
    if isinstance(medium, str):
        raise ValueError(f"name the glass with its catalogue, ({medium!r}, 'schott'): a bare name resolves "
                         "in whichever catalogue Optiland finds first (KW-OPTILAND-11)")
    return medium


def prescription_optic(rows: Sequence[Tuple[Any, ...]], *, epd: float,
                       field_angles_deg: Sequence[float] = (), wavelengths_um: Sequence[float],
                       primary_um: Optional[float] = None, stop: int = 1, object_distance: float = math.inf,
                       field_heights: Sequence[float] = ()) -> Any:
    """A lens prescription as an Optiland ``Optic``, the object at infinity or at a finite distance.

    Args:
        rows: one ``(radius, thickness, medium)`` or ``(radius, thickness, medium, conic)`` per surface, from the
            first: the thickness and medium after the surface. ``math.inf`` is a plane; ``"mirror"`` reflects,
            and the thickness after it is then negative. The last row's thickness is the distance to the image.
        epd: entrance-pupil diameter, mm.
        field_angles_deg: field angles, degrees, the first usually 0; the largest sets the wave coefficients.
            For an object at infinity.
        wavelengths_um: wavelengths, µm.
        primary_um: the primary wavelength; the middle one of ``wavelengths_um`` when omitted.
        stop: the stop surface's number, counted from 1.
        object_distance: from the object to the first surface; finite, the fields are ``field_heights``.
        field_heights: object heights, for an object at a finite distance.

    Raises:
        ValueError: an empty prescription, a stop outside it, a primary wavelength not in the list, fields of the
            wrong kind for the object's distance, or a glass named without its catalogue.
        CatalogueError: a catalogue glass not held exactly by its catalogue.
    """
    from optiland.optic import Optic  # noqa: PLC0415
    if not rows:
        raise ValueError("a prescription needs at least one surface")
    if not 1 <= stop <= len(rows):
        raise ValueError(f"the stop is surface {stop}, outside 1..{len(rows)}")
    waves = [float(w) for w in wavelengths_um]
    primary = waves[len(waves) // 2] if primary_um is None else float(primary_um)
    if not any(math.isclose(primary, w, rel_tol=0, abs_tol=1e-12) for w in waves):
        raise ValueError(f"the primary wavelength {primary} um is not one of {waves}")
    finite = math.isfinite(object_distance)
    if finite and (field_angles_deg or not field_heights):
        raise ValueError("an object at a finite distance takes field_heights, not field_angles_deg")
    if not finite and (field_heights or not field_angles_deg):
        raise ValueError("an object at infinity takes field_angles_deg, not field_heights")
    optic = Optic()
    optic.surfaces.add(index=0, thickness=float(object_distance) if finite else np.inf)
    for i, row in enumerate(rows, start=1):
        if len(row) not in (3, 4):
            raise ValueError(f"row {i} is (radius, thickness, medium[, conic]), got {row!r}")
        radius, thickness, medium = row[:3]
        kw: Dict[str, Any] = {"index": i, "radius": float(radius), "thickness": float(thickness)}
        if len(row) == 4:
            kw["conic"] = float(row[3])
        material = _medium(medium)
        if material is not None:
            kw["material"] = material
        if i == stop:
            kw["is_stop"] = True
        optic.surfaces.add(**kw)
    # The image surface keeps the last space's medium: with air behind it, an image inside glass would be refracted
    # out at the image, and what reads the rays there (Optiland's field curves) would see them in air.
    last = _medium(rows[-1][2]) if rows else None
    optic.surfaces.add(index=len(rows) + 1, **({"material": last} if last not in (None, "mirror") else {}))
    optic.set_aperture(aperture_type="EPD", value=float(epd))
    optic.fields.set_type(field_type="object_height" if finite else "angle")
    for value in (field_heights if finite else field_angles_deg):
        optic.fields.add(y=float(value))
    for w in waves:
        optic.wavelengths.add(value=w, is_primary=math.isclose(w, primary, rel_tol=0, abs_tol=1e-12))
    return optic


def _numpy(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.asarray(be.to_numpy(x), dtype=float)


def _waves(S: np.ndarray, wavelength_um: float) -> np.ndarray:
    S_I, S_II, S_III, S_IV, S_V = S
    W = np.array([S_I / 8.0, S_II / 2.0, S_III / 2.0, (S_III + S_IV) / 4.0, S_V / 2.0])
    return OPTILAND_TO_WAVE_SIGN * W / (wavelength_um * 1e-3)


def wave_coefficients(optic: Any) -> Dict[str, float]:
    """The system's primary aberrations as wave coefficients, in waves at the primary wavelength (see the sign)."""
    S = _numpy(optic.aberrations.seidels()).reshape(5)
    return dict(zip(WAVE_TERMS, (float(w) for w in _waves(S, float(optic.primary_wavelength)))))


def petzval_waves(optic: Any) -> Dict[str, Any]:
    """W220P = S_IV/4, the Petzval part of W220 alone, in waves at the primary wavelength (the book's sign): the
    ``sum`` and, with Optiland 0.7.0 or later, each surface's share (``per_surface``; None before)."""
    lam_mm = float(optic.primary_wavelength) * 1e-3
    S = _numpy(optic.aberrations.seidels()).reshape(5)
    out: Dict[str, Any] = {"sum": float(OPTILAND_TO_WAVE_SIGN * S[3] / 4.0 / lam_mm), "per_surface": None}
    per_surface = getattr(optic.aberrations, "seidels_per_surface", None)
    if per_surface is not None:
        out["per_surface"] = [float(OPTILAND_TO_WAVE_SIGN * x / 4.0 / lam_mm) for x in _numpy(per_surface())[3]]
    return out


def wave_coefficients_per_surface(optic: Any) -> Dict[str, List[float]]:
    """Each surface's wave coefficients, in waves, surfaces 1 to the last; they sum to `wave_coefficients`.

    Raises:
        RuntimeError: the installed Optiland has no per-surface Seidel sums (before 0.7.0).
    """
    per_surface = getattr(optic.aberrations, "seidels_per_surface", None)
    if per_surface is None:
        raise RuntimeError("the per-surface Seidel sums need optiland>=0.7.0")
    S = _numpy(per_surface())
    W = _waves(S, float(optic.primary_wavelength))
    return {term: [float(x) for x in row] for term, row in zip(WAVE_TERMS, W)}


def paraxial_summary(optic: Any) -> Dict[str, float]:
    """EFL, F-number, back focal distance (last surface to the paraxial focus) and total track, mm.

    All at the primary wavelength. The total track runs from the first surface to the image plane, so it
    uses the last row's thickness, which a book may set at best focus rather than at the paraxial one.
    """
    y, u = optic.paraxial.marginal_ray()
    y, u = _numpy(y).ravel(), _numpy(u).ravel()
    return {"efl": float(_numpy(optic.paraxial.f2())), "fno": float(_numpy(optic.paraxial.FNO())),
            "bfd": float(-y[-2] / u[-2]), "total_track": float(_numpy(optic.total_track))}


# --- glass numbers for the thin-lens constructions ----------------------------------------------------------

#: Fraunhofer F, d and C lines, µm.
F_LINE_UM, D_LINE_UM, C_LINE_UM = 0.4861327, 0.5875618, 0.6562725


def _n_at(material: Any, wavelength_um: float, **kwargs: Any) -> float:
    return float(_numpy(material.n(wavelength_um, **kwargs)).ravel()[0])


def glass_numbers(name: str, catalog: str = "schott", *, temperature_c: float = 20.0) -> Dict[str, float]:
    """A catalogue glass's numbers for the thin-lens constructions, from Optiland's data.

    Returns ``{"n_d", "n_F", "n_C", "v_d", "alpha", "dn_dT", "gamma"}``:
    - v_d = (n_d − 1)/(n_F − n_C), from the dispersion formula, not the catalogue's rounded value;
    - alpha, the expansion coefficient (−30 to 70 °C), per K;
    - dn_dT, the index's change per K relative to the surrounding air, at the d line and ``temperature_c``, by a
      central difference of Optiland's own thermal model (Schott's formula, with the air's index);
    - gamma = dn_dT/(n_d − 1) − alpha, the opto-thermal coefficient (eq. 7.16).

    The book's Table 7.2 does not state its basis. This one comes within 1.4·10⁻⁶ per K of it for its seven
    glasses, in the same order; no basis tried (d, e, 632.8 nm or 1014 nm; 20 to 40 °C; absolute or relative)
    reproduces all seven to their printed decimals.

    Raises:
        CatalogueError: no glass of that exact name.
        RuntimeError: the installed Optiland has no thermal model (before 0.7.0), or the glass has no
            thermal data.
    """
    m = catalogue_material(name, catalog)
    n_d, n_F, n_C = (_n_at(m, w) for w in (D_LINE_UM, F_LINE_UM, C_LINE_UM))
    alpha = getattr(m, "thermal_expansion", None)
    if getattr(m, "thermdispcoef", None) is None or alpha is None:
        raise RuntimeError(f"{name}: no thermal data here (it needs optiland>=0.7.0 and a glass that has it)")
    dn = _n_at(m, D_LINE_UM, temperature=temperature_c + 0.5) - _n_at(m, D_LINE_UM, temperature=temperature_c - 0.5)
    return {"n_d": n_d, "n_F": n_F, "n_C": n_C, "v_d": (n_d - 1.0) / (n_F - n_C), "alpha": float(alpha),
            "dn_dT": dn, "gamma": dn / (n_d - 1.0) - float(alpha)}


def glass_index(name: str, wavelength_um: float, catalog: str = "schott") -> float:
    """A catalogue glass's index at a wavelength, relative to air at 20 °C."""
    return _n_at(catalogue_material(name, catalog), wavelength_um)


# --- thickening a thin construction --------------------------------------------------------------------------

def _sag(c: float, h: float) -> float:
    if abs(c * h) >= 1.0:
        raise ValueError(f"a curvature of {c:.4g}/mm cannot reach a semi-diameter of {h:g} mm")
    return c * h * h / (1.0 + math.sqrt(1.0 - (c * h) ** 2))


def _per_element(value: Union[float, Sequence[float]], count: int, what: str) -> List[float]:
    if isinstance(value, (int, float)):
        return [float(value)] * count
    out = [float(v) for v in value]
    if len(out) != count:
        raise ValueError(f"{what}: one per element, {count}, got {len(out)}")
    return out


def thickened_rows(curvatures: Sequence[float], media: Sequence[Medium], *,
                   semi_diameter: Union[float, Sequence[float]], min_center: float = 1.5, min_edge: float = 1.0,
                   min_air: float = 0.1, air_gaps: Optional[Sequence[Optional[float]]] = None,
                   image_distance: float = 100.0) -> List[Tuple[float, float, Medium]]:
    """Thin elements given real thicknesses: each element, and each gap left to it, as thin as allowed.

    Each element's centre is at least ``min_center`` thick and its edge, at its semi-diameter, at least
    ``min_edge``. A gap between elements is at least ``min_air`` at the centre and at the edge (the elements of
    a doublet), or the given air gap if larger (between the groups of a system). An air gap of 0 cements the two
    elements: one surface, at the mean of the two curvatures, with no air between.

    Args:
        curvatures: two per element, front then back, in order.
        media: one per element.
        semi_diameter: one for all elements, or one per element.
        air_gaps: per boundary between elements, a centre gap, 0 to cement, or None for the least the edges
            allow.
        image_distance: the last row's thickness; `thickened_optic` sets it to the paraxial focus.
    """
    if len(curvatures) != 2 * len(media):
        raise ValueError("two curvatures per element")
    gaps = [None] * (len(media) - 1) if air_gaps is None else list(air_gaps)
    if len(gaps) != len(media) - 1:
        raise ValueError("one air gap (or None) per boundary between elements")
    heights = _per_element(semi_diameter, len(media), "semi_diameter")
    cs = [float(c) for c in curvatures]
    for i, g in enumerate(gaps):
        if g is not None and float(g) == 0.0:
            cs[2 * i + 1] = cs[2 * i + 2] = 0.5 * (cs[2 * i + 1] + cs[2 * i + 2])
    rows: List[Tuple[float, float, Medium]] = []
    for i, medium in enumerate(media):
        cf, cb, h = cs[2 * i], cs[2 * i + 1], heights[i]
        t = max(min_center, min_edge + _sag(cf, h) - _sag(cb, h))
        rows.append((math.inf if cf == 0 else 1.0 / cf, t, medium))
        if i + 1 < len(media):
            if gaps[i] is not None and float(gaps[i]) == 0.0:
                continue   # cemented: the next element's front row is this surface
            h_gap = min(h, heights[i + 1])
            gap = max(min_air, min_air + _sag(cb, h_gap) - _sag(cs[2 * i + 2], h_gap))
            if gaps[i] is not None:
                gap = max(gap, float(gaps[i]))
        else:
            gap = float(image_distance)
        rows.append((math.inf if cb == 0 else 1.0 / cb, gap, None))
    return rows


def _split_gap(rows: List[Tuple[float, float, Medium]], element: int,
               fraction: float) -> Tuple[List[Tuple[float, float, Medium]], int]:
    # The air after element ``element``, split at ``fraction`` by a flat stop surface; the stop's row number.
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"the stop's place in its gap is a fraction strictly between 0 and 1; got {fraction}")
    glass_rows = [k for k, (_, _, m) in enumerate(rows) if m is not None]
    if not 0 <= element < len(glass_rows) - 1:
        raise ValueError(f"no gap after element {element}")
    k = glass_rows[element] + 1      # the element's back surface: the air after it
    if k in glass_rows:
        raise ValueError(f"element {element} is cemented to the next: no air to put the stop in")
    r, t, _ = rows[k]
    out = rows[:k] + [(r, fraction * t, None), (math.inf, (1.0 - fraction) * t, None)] + rows[k + 1:]
    return out, k + 2


def thickened_optic(curvatures: Sequence[float], media: Sequence[Medium], *, focal_length: float, epd: float,
                    field_angles_deg: Sequence[float], wavelengths_um: Sequence[float],
                    primary_um: Optional[float] = None,
                    semi_diameter: Optional[Union[float, Sequence[float]]] = None, min_center: float = 1.5,
                    min_edge: float = 1.0, min_air: float = 0.1,
                    air_gaps: Optional[Sequence[Optional[float]]] = None, stop: int = 1,
                    stop_before: Optional[float] = None,
                    stop_in_gap: Optional[Tuple[int, float]] = None) -> Any:
    """A thin construction thickened (`thickened_rows`), its focal length restored, its image at paraxial focus.

    Thickening changes the power. The last curvature is solved to restore ``focal_length``, by the secant
    method: the power is linear in that curvature but for the last element's thickness, which follows its edge.
    The stop is at surface ``stop`` (the first by default); the semi-diameter defaults to 5 % over the entrance
    pupil's, for every element. ``air_gaps`` as in `thickened_rows`.

    A stop away from the lens's surfaces is a flat surface of its own, in place of ``stop``: ``stop_before`` mm
    in front of the first surface, or ``stop_in_gap = (i, t)``: in the air after element i (from 0), at the
    fraction t of that gap.

    Raises:
        RuntimeError: the focal length is not restored to 10⁻⁹ in eight steps.
        ValueError: both ``stop_before`` and ``stop_in_gap``, or a gap that is not air between two elements.
    """
    if stop_before is not None and stop_in_gap is not None:
        raise ValueError("one stop: stop_before or stop_in_gap")
    h = 1.05 * epd / 2.0 if semi_diameter is None else semi_diameter
    kw = dict(epd=epd, field_angles_deg=field_angles_deg, wavelengths_um=wavelengths_um, primary_um=primary_um)

    def build(cs: Sequence[float], image_distance: float = 100.0) -> Any:
        rows = thickened_rows(cs, media, semi_diameter=h, min_center=min_center, min_edge=min_edge,
                              min_air=min_air, air_gaps=air_gaps, image_distance=image_distance)
        at = stop
        if stop_before is not None:
            rows, at = [(math.inf, float(stop_before), None)] + rows, 1
        elif stop_in_gap is not None:
            rows, at = _split_gap(rows, *stop_in_gap)
        return prescription_optic(rows, stop=at, **kw)

    cs = list(curvatures)

    def excess(c_last: float) -> float:
        return 1.0 / paraxial_summary(build(cs[:-1] + [c_last]))["efl"] - 1.0 / focal_length

    c0, c1 = cs[-1], cs[-1] + 1e-3
    e0, e1 = excess(c0), excess(c1)
    for _ in range(8):
        if abs(e1) * focal_length < 1e-9:
            break
        c0, c1 = c1, c1 - e1 * (c1 - c0) / (e1 - e0)
        e0, e1 = e1, excess(c1)
    else:
        raise RuntimeError(f"the focal length was not restored: off by {abs(e1) * focal_length:.3g} of itself")
    cs[-1] = c1
    return build(cs, paraxial_summary(build(cs))["bfd"])


__all__: List[str] = ["C_LINE_UM", "D_LINE_UM", "F_LINE_UM", "FormulaMaterial", "Medium", "OPTILAND_TO_WAVE_SIGN",
                      "SweattMaterial",
                      "WAVE_TERMS", "WAVE_TERM_MEANINGS", "abbe_glass", "glass_index", "glass_numbers", "paraxial_summary",
                      "petzval_waves", "prescription_optic", "thickened_optic", "thickened_rows", "wave_coefficients",
                      "wave_coefficients_per_surface"]
