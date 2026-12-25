"""
Python-specific module: lens miniature -- a phone lens in Optiland: aspheric prescription, sensor specification, moulding and thermal checks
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
Miniature lenses in Optiland (Sasián, *Introduction to Lens Design*, ch. 17)
===============================================================================
The core's `imaging.miniature` holds the arithmetic and the tables; this
module reads them on an Optiland lens:

- `plastic_material(code, source)`: a plastic of Table 17.4 as a model glass
  (n_d and ν, Optiland's ``AbbeMaterial``), or, where Optiland's catalogue
  holds it (`CATALOGUE_PLASTICS`: Zeonex E48R), the catalogue's.
- `aspheric_optic(rows, ...)`: a prescription whose rows carry a conic and
  even aspheric terms (A₄, A₆, ...), a stop row of any surface.
- `focal_length`, `set_radius_for_focal_length` (a radius solved for the
  focal length, by bisection on a bracket), `focus_distance` (the paraxial
  image distance after the last surface), `total_track`,
  `chief_ray_angle_deg` (the real chief ray at the image).
- `SensorSpecification`: the lens's focal length and F-number, a
  `SensorFormat` with its pixel, and the limits of §17.1 (CRA, telephoto
  ratio, relative illumination, distortion); its field follows from the
  sensor's diagonal, its MTF targets from Table 17.2 at the sensor's Nyquist
  frequency (`specification()` gives `lens_design.Specification`);
  `evaluate_sensor(optic, spec)` reads every item on the lens.
- `highest_nyquist(optic)`: the highest Nyquist frequency (so the finest
  pixel) at which the lens meets all of Table 17.2, from one MTF curve per
  field and direction.
- `element_profiles(optic)` and `moulding_check(optic)`: each element's
  thickness over its clear aperture (the real rays' heights), and the book's
  moulding guidelines on it (the manufacturing component's `LENS_RULES`);
  plane-parallel plates are skipped.
- `molded_measures(optic, element, code)` and `molded_review(optic, codes)`:
  an element as the manufacturing component measures a part (its profile,
  cooling wall, wall ratio, gate edge, diameter, process band, its plastic as
  its Table 4.1 family with its own glass code, the cycle where the family has
  thermal data), and every rule of `manufacturing.rules` on each.
- `thermal_focus_shift(optic, gammas, delta_t)`: the focus shift of a
  temperature change by eq. 7.17 (thin elements on the paraxial marginal
  ray) and by Optiland, each element's index moved so its power changes by
  γΔT; the housing is not included.

The MTF is Optiland's FFT MTF at the primary wavelength (`lens_evaluation.mtf_at`).
===============================================================================
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.miniature import (SensorFormat, ThicknessProfile, half_field_deg,
                                                                     moulding_findings, mtf_targets, plastic,
                                                                     telephoto_ratio, thermal_w020,
                                                                     thickness_profile, focus_shift_from_w020)
from ray_tracing_shapely_optiland.catalogue import catalogue_material
from ray_tracing_shapely_optiland.imaging import _medium, abbe_glass
from ray_tracing_shapely_optiland.lens_design import (D_LINE_UM, QualityTarget, Specification, distortion_percent,
                                                      real_semi_diameters, relative_illumination)
from ray_tracing_shapely_optiland.lens_evaluation import mtf_at

#: Table 17.4's plastics that Optiland's catalogue holds: code -> (name, catalogue).
CATALOGUE_PLASTICS: Dict[str, Tuple[str, str]] = {"E48R": ("ZeonexE48R", "ZeonexE48R")}

PLASTIC_SOURCES = ("table", "catalogue")


def plastic_material(code: str, source: str = "table") -> Any:
    """A plastic of Table 17.4 as an Optiland material.

    ``source="table"``: a model glass from the table's n_d and ν (``AbbeMaterial``, Buchdahl). ``"catalogue"``:
    Optiland's catalogue data, for the plastics it holds (`CATALOGUE_PLASTICS`); their dispersion is the data's,
    which need not match the table's ν.

    Raises:
        ValueError: an unknown code or source, or a catalogue Optiland does not hold for that plastic.
    """
    p = plastic(code)
    if source == "table":
        return abbe_glass(p.n_d, p.v)
    if source == "catalogue":
        if code not in CATALOGUE_PLASTICS:
            raise ValueError(f"Optiland's catalogue holds {', '.join(CATALOGUE_PLASTICS)} of Table 17.4, not "
                             f"{code!r}: use source='table'")
        return catalogue_material(*CATALOGUE_PLASTICS[code])
    raise ValueError(f"source is one of {PLASTIC_SOURCES}, got {source!r}")


#: A row: (radius, thickness, medium) and optionally a conic and the aspheric terms (A₄ or (A₄, A₆, ...)).
Row = Tuple[Any, ...]


def aspheric_optic(rows: Sequence[Row], *, epd: float, field_angles_deg: Sequence[float],
                   wavelengths_um: Sequence[float], primary_um: Optional[float] = None, stop: int = 1) -> Any:
    """A prescription with conics and even aspheric terms as an Optiland ``Optic``, the object at infinity.

    Args:
        rows: ``(radius, thickness, medium[, conic[, a4 or (a4, a6, ...)]])`` per surface from the first, the
            thickness and medium after it; ``math.inf`` a plane; a medium is ``None`` (air), an Optiland material
            or ``(name, catalogue)``. The last row's thickness is the distance to the image.
        epd: entrance-pupil diameter, mm.
        field_angles_deg: field angles, degrees.
        wavelengths_um: wavelengths, µm; the primary the middle one unless ``primary_um``.
        stop: the stop surface's number, from 1.

    Raises:
        ValueError: an empty prescription, a row of the wrong length, a stop outside it, a primary wavelength not
            listed, no fields.
    """
    from optiland.optic import Optic  # noqa: PLC0415
    if not rows:
        raise ValueError("a prescription needs at least one surface")
    if not 1 <= stop <= len(rows):
        raise ValueError(f"the stop is surface {stop}, outside 1..{len(rows)}")
    if not field_angles_deg:
        raise ValueError("give at least one field angle")
    waves = [float(w) for w in wavelengths_um]
    primary = waves[len(waves) // 2] if primary_um is None else float(primary_um)
    if not any(math.isclose(primary, w, rel_tol=0, abs_tol=1e-12) for w in waves):
        raise ValueError(f"the primary wavelength {primary} um is not one of {waves}")
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    for i, row in enumerate(rows, start=1):
        if not 3 <= len(row) <= 5:
            raise ValueError(f"row {i} is (radius, thickness, medium[, conic[, aspheric terms]]), got {row!r}")
        kw: Dict[str, Any] = {"index": i, "radius": float(row[0]), "thickness": float(row[1])}
        if len(row) >= 4 and row[3] is not None:
            kw["conic"] = float(row[3])
        if len(row) == 5 and row[4] is not None:
            terms = [float(row[4])] if np.isscalar(row[4]) else [float(a) for a in row[4]]
            if any(terms):
                kw.update(surface_type="even_asphere", coefficients=[0.0] + terms)
        material = _medium(row[2])
        if material is not None:
            kw["material"] = material
        if i == stop:
            kw["is_stop"] = True
        optic.surfaces.add(**kw)
    optic.surfaces.add(index=len(rows) + 1)
    optic.set_aperture(aperture_type="EPD", value=float(epd))
    optic.fields.set_type(field_type="angle")
    for value in field_angles_deg:
        optic.fields.add(y=float(value))
    for w in waves:
        optic.wavelengths.add(value=w, is_primary=math.isclose(w, primary, rel_tol=0, abs_tol=1e-12))
    return optic


def _f(x: Any) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def focal_length(optic: Any) -> float:
    """The paraxial effective focal length, mm."""
    return _f(optic.paraxial.f2())


def set_radius_for_focal_length(optic: Any, surface: int, target: float, bracket: Tuple[float, float], *,
                                tol: float = 1e-10) -> float:
    """Set the radius of ``surface`` so the focal length is ``target``, by bisection within ``bracket``.

    Returns the radius set.

    Raises:
        ValueError: a focal length not reached within the bracket (the same side of the target at both ends).
    """
    def miss(r: float) -> float:
        optic.updater.set_radius(float(r), surface)
        return focal_length(optic) - target

    lo, hi = float(bracket[0]), float(bracket[1])
    m_lo, m_hi = miss(lo), miss(hi)
    if m_lo * m_hi > 0.0:
        raise ValueError(f"the focal length {target:g} is not reached for a radius in {bracket}: "
                         f"{m_lo + target:.6g} and {m_hi + target:.6g} at its ends")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        m = miss(mid)
        if m == 0.0 or abs(hi - lo) < tol:
            break
        if (m < 0.0) == (m_lo < 0.0):
            lo, m_lo = mid, m
        else:
            hi = mid
    optic.updater.set_radius(mid, surface)
    return mid


def _marginal(optic: Any) -> Tuple[np.ndarray, np.ndarray]:
    y, u = optic.paraxial.marginal_ray()
    return np.ravel(np.asarray(y, dtype=float)), np.ravel(np.asarray(u, dtype=float))


def focus_distance(optic: Any) -> float:
    """The paraxial image's distance after the last surface before the image, mm (where the marginal ray
    crosses the axis)."""
    y, u = _marginal(optic)
    k = len(optic.surfaces.surfaces) - 2
    return float(-y[k] / u[k])


def total_track(optic: Any) -> float:
    """From the first surface after the object to the image, mm."""
    s = optic.surfaces.surfaces
    return float(sum(_f(s[k].thickness) for k in range(1, len(s) - 1)))


def max_field_deg(optic: Any) -> float:
    """The lens's largest field angle, degrees (its full field)."""
    return float(max(abs(_f(f.y)) for f in optic.fields.fields))


def chief_ray_angle_deg(optic: Any, Hy: float = 1.0, wavelength_um: Optional[float] = None) -> float:
    """The real chief ray's angle to the axis at the image, degrees, at normalised field ``Hy``."""
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    r = optic.trace_generic(0.0, float(Hy), 0.0, 0.0, w)
    return math.degrees(math.atan2(abs(_f(r.M)), _f(r.N)))


# --- the sensor's specification -----------------------------------------------------------------------

@dataclass(frozen=True)
class SensorSpecification:
    """A phone lens's specification from its sensor (§17.1): the focal length, the F-number, the sensor (with its
    pixel for the MTF targets) and the limits; the half field fills the sensor's diagonal."""

    name: str
    focal_length: float
    f_number: float
    sensor: SensorFormat
    cra_max_deg: Optional[float] = None
    telephoto_max: Optional[float] = None
    ri_min: Optional[float] = None
    distortion_max_pct: Optional[float] = None
    wavelengths_um: Tuple[float, ...] = (0.4861, D_LINE_UM, 0.6563)
    mtf_fields: Tuple[float, ...] = field(default=(0.0, 0.7, 1.0))

    @property
    def half_field_deg(self) -> float:
        return half_field_deg(self.focal_length, self.sensor.diagonal)

    def quality(self) -> Tuple[QualityTarget, ...]:
        """Table 17.2 at the sensor's Nyquist frequency, as quality targets."""
        return tuple(QualityTarget("mtf", f, limit, frequency=q, direction=d)
                     for f, q, d, limit in mtf_targets(self.sensor.nyquist) if f in self.mtf_fields)

    def specification(self) -> Specification:
        ttl = None if self.telephoto_max is None else self.telephoto_max * self.focal_length
        return Specification(self.name, self.focal_length, self.f_number, self.half_field_deg,
                             wavelengths_um=self.wavelengths_um, primary_um=self.wavelengths_um[len(
                                 self.wavelengths_um) // 2], total_track=ttl, quality=self.quality())


def evaluate_sensor(optic: Any, spec: SensorSpecification, *, mtf: bool = True) -> List[Dict[str, Any]]:
    """Every item of ``spec`` read on ``optic``: ``{"item", "value", "limit", "ok"}``; ``ok`` None where the
    specification sets no limit. The field, the CRA, the relative illumination and the distortion are read at the
    lens's own full field, which must cover the sensor's diagonal. The MTF rows follow when ``mtf`` and the
    sensor has a pixel; their fields are the lens's normalised fields."""
    f = focal_length(optic)
    ttl = total_track(optic)
    cra = chief_ray_angle_deg(optic, 1.0)
    ri = relative_illumination(optic)[-1][1]
    field_deg = max_field_deg(optic)
    dist = distortion_percent(optic, field_deg)

    def row(item: str, value: float, limit: Optional[float], at_most: bool) -> Dict[str, Any]:
        ok = None if limit is None else (value <= limit if at_most else value >= limit)
        return {"item": item, "value": float(value), "limit": limit, "ok": ok}

    rows = [row("focal length (mm)", f, None, True),
            row("half field (°), at least the sensor's diagonal", field_deg, spec.half_field_deg, False),
            row("total track (mm)", ttl, None, True),
            row("telephoto ratio", telephoto_ratio(ttl, f), spec.telephoto_max, True),
            row("CRA at full field (°)", cra, spec.cra_max_deg, True),
            row("relative illumination at full field", ri, spec.ri_min, False),
            row("distortion at full field (%)", abs(dist), spec.distortion_max_pct, True)]
    if mtf and spec.sensor.pixel_um is not None:
        for t in spec.quality():
            m = mtf_at(optic, t.field, [float(t.frequency)])
            v = min(m["T"][0], m["S"][0]) if t.direction == "both" else m[t.direction][0]
            rows.append(row(t.words(), v, t.limit, False))
    return rows


def highest_nyquist(optic: Any, *, fields: Sequence[float] = (0.0, 0.7, 1.0), steps: int = 400,
                    upto: Optional[float] = None) -> Dict[str, Any]:
    """The highest Nyquist frequency at which ``optic`` meets every cell of Table 17.2, and the pixel it means.

    One MTF curve per field (``steps`` frequencies up to ``upto``, the diffraction cut-off by default); each cell
    asks MTF(fraction × N_Q) ≥ limit, and N_Q is the highest frequency on the grid at which all hold.

    Returns:
        ``{"nyquist", "pixel_um", "binding"}``: ``binding`` names the cell that limits it.
    """
    from ray_tracing_shapely.optical_elements.imaging.evaluation import cutoff_frequency  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.imaging.miniature import TABLE_17_2, pixel_for_nyquist  # noqa: PLC0415
    top = cutoff_frequency(float(optic.primary_wavelength), _f(optic.paraxial.FNO())) if upto is None else upto
    grid = np.linspace(top / steps, top * 0.999, steps)
    curves = {f: mtf_at(optic, f, list(grid)) for f in fields}

    def value(c: Any, q: float) -> float:
        m = curves[c.field]
        t = float(np.interp(q, grid, m["T"]))
        s = float(np.interp(q, grid, m["S"]))
        return min(t, s) if c.direction == "both" else (t if c.direction == "T" else s)

    best, binding = 0.0, None
    cells = [c for c in TABLE_17_2 if c.field in curves]
    for nq in grid:
        failing = [c for c in cells if value(c, c.fraction * nq) < c.limit]
        if failing:
            binding = failing[0]
            break
        best = float(nq)
    words = None if binding is None else (f"field {binding.field:g}, {binding.direction}, {binding.fraction:g} N_Q "
                                          f"≥ {binding.limit:g}")
    return {"nyquist": best, "pixel_um": pixel_for_nyquist(best) if best > 0 else math.inf, "binding": words}


# --- moulding -------------------------------------------------------------------------------------------

def _face(optic: Any, k: int) -> Tuple[float, float, float]:
    g = optic.surfaces.surfaces[k].geometry
    r = _f(g.radius)
    c = 0.0 if not math.isfinite(r) else 1.0 / r
    k_ = _f(getattr(g, "k", 0.0))
    coeffs = getattr(g, "coefficients", None)
    a4 = 0.0
    if coeffs is not None and len(coeffs) > 1:
        a4 = _f(coeffs[1])
        if any(abs(_f(x)) > 0.0 for x in list(coeffs)[2:]):
            raise ValueError(f"surface {k} has aspheric terms beyond A4, which the moulding profile does not read")
    return c, k_, a4


def element_profiles(optic: Any, *, margin: float = 1.0) -> List[Dict[str, Any]]:
    """Each singlet's thickness over its clear aperture, the larger of its two faces' real ray heights times
    ``margin``: ``{"element", "surfaces", "profile"}``. Plane-parallel plates are skipped.

    Raises:
        ValueError: a cemented group (the guidelines are for one moulded element).
    """
    from .lens_section import glass_groups  # noqa: PLC0415
    heights = real_semi_diameters(optic, margin=margin)
    out = []
    for n, g in enumerate(glass_groups(optic), start=1):
        if len(g) != 2:
            raise ValueError(f"group {n} (surfaces {g}) is cemented: the moulding guidelines are for one element")
        a, b = g
        fa, fb = _face(optic, a), _face(optic, b)
        if fa[0] == 0.0 and fb[0] == 0.0 and fa[2] == 0.0 and fb[2] == 0.0:
            continue
        h = max(heights[a], heights[b])
        t0 = _f(optic.surfaces.surfaces[a].thickness)
        out.append({"element": n, "surfaces": (a, b), "profile": thickness_profile(t0, fa, fb, h)})
    return out


def moulding_check(optic: Any, *, margin: float = 1.0, thresholds: Optional[Mapping[str, Any]] = None
                   ) -> List[Dict[str, Any]]:
    """§17.3's guidelines (the manufacturing component's `LENS_RULES`) on each element: one row per element and
    rule, ``{"element", "shape", "rule", "value", "limit", "ok", "words"}``. ``thresholds``: {rule id:
    `Override`}, a moulder's numbers."""
    rows = []
    for e in element_profiles(optic, margin=margin):
        p: ThicknessProfile = e["profile"]
        for r in moulding_findings(p, f"element {e['element']}", thresholds):
            rows.append({"element": e["element"], "shape": p.shape, **r})
    return rows


def molded_measures(optic: Any, element: int, plastic_code: Optional[str] = None, *, margin: float = 1.0,
                    volume: Optional[float] = None, grade: str = "precision") -> Any:
    """The manufacturing component's `Measures` of one element (numbered as `element_profiles` numbers them):
    its thickness profile over the clear aperture, the cooling wall (its thickest), the wall ratio (thickest over
    thinnest), the edge where a gate would be (the clear aperture's edge: the flange is not modelled), the clear
    aperture's diameter and the thickest wall (for the aspect ratio), a revolved part, the process band; and with
    ``plastic_code`` (Table 17.4) its moulding material (`moulding_material`) and, where the family has thermal
    data, its cycle at ``grade``.

    Raises:
        ValueError: an element `element_profiles` does not list (a plate, or a number out of range).
    """
    from ray_tracing_shapely.optical_elements.imaging.miniature import moulding_material  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.manufacturing.rules import Measures  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.manufacturing.sourced import ManufacturingError  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.manufacturing.thermal import (cycle_estimate,  # noqa: PLC0415
                                                                           process_band)
    found = {e["element"]: e for e in element_profiles(optic, margin=margin)}
    if element not in found:
        raise ValueError(f"no moulded element {element}: the elements are {sorted(found)} (plates are skipped)")
    p: ThicknessProfile = found[element]["profile"]
    ratio = p.thickest / p.thinnest
    notes = ["the gate edge is the thickness at the clear aperture's edge: the flange is not modelled",
             "the diameter is the clear aperture's: the part's, with its flange, is larger"]
    mat = cyc = None
    label = f"element {element}"
    if plastic_code is not None:
        mat = moulding_material(plastic_code)
        label += f" ({plastic_code}, a {mat.key})"
        try:
            cyc = cycle_estimate(p.thickest, mat, grade)
        except ManufacturingError as exc:
            notes.append(f"no cycle band: {exc}")
    return Measures("geometry", label, material=mat, wall_mm=p.thickest, wall_ratio=ratio, gate_edge_mm=p.edge,
                    process=process_band(p.thickest, ratio), cycle=cyc, diameter_mm=2.0 * p.height,
                    thickness_mm=p.thickest, generator="revolve", volume=volume, profile=p, notes=notes)


def molded_review(optic: Any, plastics: Sequence[Optional[str]], *, margin: float = 1.0,
                  volume: Optional[float] = None, thresholds: Optional[Mapping[str, Any]] = None) -> List[Any]:
    """Every rule of the manufacturing component (`RULES` and `LENS_RULES`) on every moulded element: one
    `DfmResult` per element. ``plastics``: one Table 17.4 code per element of `element_profiles` (None for an
    element not moulded in a plastic of the table: it is reviewed without a material).

    Raises:
        ValueError: not one code per element.
    """
    from ray_tracing_shapely.optical_elements.manufacturing.rules import dfm_check  # noqa: PLC0415
    elements = [e["element"] for e in element_profiles(optic, margin=margin)]
    if len(plastics) != len(elements):
        raise ValueError(f"one plastic per moulded element: {len(elements)} elements ({elements}), "
                         f"{len(plastics)} given")
    return [dfm_check(molded_measures(optic, n, code, margin=margin, volume=volume), thresholds=thresholds)
            for n, code in zip(elements, plastics)]


# --- thermal defocus ------------------------------------------------------------------------------------

def thermal_focus_shift(optic: Any, gammas: Sequence[float], delta_t: float) -> Dict[str, float]:
    """The image's shift (mm, positive away from the lens) for a temperature change ``delta_t`` (K), by two
    routes, the housing left out:

    - ``eq_7_17``: ½ Σ y²φγΔT over the elements (thin: φ = (n − 1)(c₁ − c₂), y the paraxial marginal ray's mean
      height on its faces), as a focus shift by `focus_shift_from_w020`;
    - ``optiland``: each element's index moved to n + (n − 1)γΔT (its power changes by γΔT, its shape kept),
      the paraxial focus found again.

    ``gammas``: one per element (`glass_groups`'s order), plates included (their power is zero).

    Raises:
        ValueError: the wrong number of coefficients, or a cemented group.
    """
    from .lens_section import glass_groups  # noqa: PLC0415
    groups = glass_groups(optic)
    if len(gammas) != len(groups):
        raise ValueError(f"one opto-thermal coefficient per element: {len(groups)} elements, {len(gammas)} given")
    w = float(optic.primary_wavelength)
    y, u = _marginal(optic)
    heights, powers = [], []
    for g in groups:
        if len(g) != 2:
            raise ValueError(f"surfaces {g} are cemented: one coefficient per element")
        a, b = g
        n = _f(optic.surfaces.surfaces[a].material_post.n(w))
        ca, cb = _face(optic, a)[0], _face(optic, b)[0]
        powers.append((n - 1.0) * (ca - cb))
        heights.append(0.5 * (y[a] + y[b]))
    k = len(optic.surfaces.surfaces) - 2
    w020 = thermal_w020(heights, powers, gammas, delta_t)
    thin = focus_shift_from_w020(w020, float(u[k]))
    base = focus_distance(optic)
    work = copy.deepcopy(optic)
    for g, gamma in zip(groups, gammas):
        if gamma == 0.0:
            continue
        a = g[0]
        mat = work.surfaces.surfaces[a].material_post
        n_d = _f(mat.n(D_LINE_UM))
        abbe = mat.abbe() if callable(mat.abbe) else mat.abbe  # a catalogue's is a method, a model glass's a value
        work.updater.set_material(abbe_glass(n_d + (n_d - 1.0) * gamma * delta_t, _f(abbe)), a)
    moved = focus_distance(work) - base
    return {"eq_7_17": float(thin), "optiland": float(moved), "w020": float(w020)}


__all__ = ["CATALOGUE_PLASTICS", "PLASTIC_SOURCES", "SensorSpecification", "aspheric_optic", "chief_ray_angle_deg",
           "element_profiles", "evaluate_sensor", "focal_length", "focus_distance", "highest_nyquist", "max_field_deg",
           "molded_measures", "molded_review", "moulding_check", "plastic_material", "set_radius_for_focal_length",
           "thermal_focus_shift", "total_track"]
