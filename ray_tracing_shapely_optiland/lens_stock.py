"""
Python-specific module: lens stock -- off-the-shelf lenses in Optiland: a lens of catalogue parts, the substitution loop, its optimisation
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
Off-the-shelf lenses in Optiland (Sasián, *Introduction to Lens Design*, ch. 15)
===============================================================================
The core's `imaging.stock` reads the stock list and holds the procedure's
steps; this module builds the lens and runs the procedure on it:

- `stock_material(glass)`: a part's glass from Optiland's catalogue, exactly
  as named; where the catalogue does not hold a supplier's name
  (`GLASS_ALIASES`: Corning's C79-80 fused silica, "silica", CaF₂) the
  measured data it stands for (Malitson's silica and calcium fluoride).
  `index_of(wavelength)` gives the core's ``n_of`` from it.
- `stock_optic(items, ...)`: a lens from `Placed` catalogue parts, `Custom`
  elements and a `Stop` (an external stop), each with the air after it; the
  object at infinity, or at a distance with object heights and the object's
  NA when its entrance pupil is far (a telecentric relay). It
  returns a `StockDesign`: the ``Optic`` and its elements, each knowing its
  part (None while custom).
- `element_focal_length`, `fit_part` (an element's surfaces set to a part's
  radii, thicknesses and glasses), `wavefront_rms` (the RMS wavefront per
  field and wavelength, waves, tilt and piston removed, at the image surface
  as it stands: focus included), `rms_summary`, `telecentricity_deg`.
- `optimise(design, ...)`: least squares (scipy) on the RMS wavefront over the
  fields and wavelengths, the variables the air spaces (each at least
  ``min_air``, the image distance among them) and the curvatures of the custom
  elements' curved faces (a plano face stays plano, so a plano part can still
  replace it); optionally the focal length held and the image space
  telecentric.
- `substitute(design, parts, ...)`: §15.1's loop. The strongest custom element
  is replaced by its nearest part (of its sign, shape class and, by default,
  glass; turned the way its shape factor asks), the rest re-optimised, and so on until none is
  custom; ``candidates`` > 1 tries the next nearest parts too and keeps the
  best. Each step is recorded.

The book also lets the lens be scaled; that is not a variable here. A stock
list is the user's (`imaging.stock.load_stock_list`); none is shipped.
===============================================================================
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.stock import (StockGlass, StockLens, nearest_parts, orientation,
                                                                paraxial_focal_length, substitution_order)
from ray_tracing_shapely_optiland.catalogue import CatalogueError, catalogue_material
from ray_tracing_shapely_optiland.imaging import _medium

#: A supplier's glass name that Optiland's catalogue does not hold -> the (name, catalogue) it stands for.
GLASS_ALIASES: Dict[str, Tuple[str, str]] = {
    "c79-80": ("Malitson", "SiO2"), "c7980": ("Malitson", "SiO2"), "silica": ("Malitson", "SiO2"),
    "fused silica": ("Malitson", "SiO2"), "sio2": ("Malitson", "SiO2"), "uvfs": ("Malitson", "SiO2"),
    "caf2": ("Malitson", "CaF2"), "fused_silica": ("Malitson", "SiO2"),
    # The crystals of the open stock catalogue (`stock_sources`), as refractiveindex.info's entries it used.
    "znse": ("Connolly", "ZnSe"), "si": ("Li-293K", "Si"), "silicon": ("Li-293K", "Si"),
    "mgf2": ("Dodge-o", "MgF2"), "sapphire": ("Malitson-o", "Al2O3"),
}


def stock_material(glass: Union[StockGlass, Tuple[str, str], str]) -> Any:
    """A part's glass as an Optiland material: the catalogue's glass of exactly that name, else the alias's
    (`GLASS_ALIASES`).

    Raises:
        CatalogueError: neither.
    """
    if isinstance(glass, str):
        glass = StockGlass(glass)
    elif isinstance(glass, tuple):
        glass = StockGlass(*glass)
    try:
        return catalogue_material(glass.name, glass.catalogue)
    except CatalogueError as exc:
        alias = GLASS_ALIASES.get(glass.name.strip().lower())
        if alias is None:
            raise CatalogueError(f"{exc}; and {glass.name!r} is none of the aliases {sorted(GLASS_ALIASES)}") from None
        return catalogue_material(*alias)


def _n(material: Any, wavelength_um: float) -> float:
    return float(np.ravel(np.asarray(material.n(float(wavelength_um)), dtype=float))[0])


def index_of(wavelength_um: float = 0.5875618) -> Callable[[StockGlass], float]:
    """A glass's index at ``wavelength_um``, as the core's ``n_of``."""
    cache: Dict[StockGlass, float] = {}

    def n_of(g: StockGlass) -> float:
        if g not in cache:
            cache[g] = _n(stock_material(g), wavelength_um)
        return cache[g]
    return n_of


# --- the lens ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Placed:
    """A catalogue part (turn it with ``part.flipped()``), the air after it; ``stop`` puts the stop on its
    first face."""

    part: StockLens
    gap: float
    stop: bool = False


@dataclass(frozen=True)
class Custom:
    """A custom element: radii from the front (``math.inf`` plano), thicknesses, glasses (a `StockGlass`, a
    ``(name, catalogue)`` or an Optiland material), the air after it."""

    radii: Tuple[float, ...]
    thicknesses: Tuple[float, ...]
    glasses: Tuple[Any, ...]
    gap: float
    stop: bool = False
    label: str = ""


@dataclass(frozen=True)
class Stop:
    """An external stop (a plano surface in air), the air after it."""

    gap: float


Item = Union[Placed, Custom, Stop]


@dataclass
class Element:
    """One element of a `StockDesign`: its first and last surface, its part (None while custom)."""

    first: int
    last: int
    part: Optional[StockLens] = None
    label: str = ""

    @property
    def fitted(self) -> bool:
        return self.part is not None


@dataclass
class StockDesign:
    """A lens of catalogue parts and custom elements: the ``Optic`` and its elements, in order, and the air
    spaces (surface numbers whose thickness is air: after each element and the stop, the image distance last)."""

    optic: Any
    elements: List[Element]
    air: List[int]

    def copy(self) -> "StockDesign":
        return copy.deepcopy(self)

    @property
    def custom(self) -> List[int]:
        """The custom elements' indices."""
        return [i for i, e in enumerate(self.elements) if not e.fitted]


def _material(g: Any) -> Any:
    if isinstance(g, (StockGlass, str)) or (isinstance(g, tuple) and len(g) == 2 and all(isinstance(x, str) for x in g)):
        return stock_material(g)
    return _medium(g)


def stock_optic(items: Sequence[Item], *, epd: Optional[float] = None, object_na: Optional[float] = None,
                field_angles_deg: Optional[Sequence[float]] = None,
                wavelengths_um: Sequence[float], primary_um: Optional[float] = None,
                object_distance: float = math.inf, object_heights: Optional[Sequence[float]] = None) -> StockDesign:
    """A lens from catalogue parts, custom elements and a stop, in order from the object.

    Args:
        items: `Placed`, `Custom` and `Stop`, each with the air after it; the last one's is the image distance.
            One item is the stop (`Stop`, or ``stop=True``).
        epd: entrance-pupil diameter, mm; or
        object_na: the object-space numerical aperture (an object at a distance whose entrance pupil is far, a
            telecentric relay's).
        field_angles_deg: field angles, for an object at infinity.
        wavelengths_um: wavelengths; the primary the middle one unless ``primary_um``.
        object_distance: from the object to the first surface, mm (``math.inf``: at infinity).
        object_heights: object heights, mm, for an object at a distance.

    Raises:
        ValueError: no items, not exactly one stop, fields not given the way the object asks, not one aperture.
    """
    from optiland.optic import Optic  # noqa: PLC0415
    if (epd is None) == (object_na is None):
        raise ValueError("give the aperture once: epd or object_na")
    if not items:
        raise ValueError("a lens needs at least one item")
    stops = sum(1 for it in items if isinstance(it, Stop) or getattr(it, "stop", False))
    if stops != 1:
        raise ValueError(f"exactly one stop, got {stops}")
    finite = not math.isinf(object_distance)
    if object_na is not None and not finite:
        raise ValueError("an object NA needs an object at a distance")
    if finite and not object_heights:
        raise ValueError("an object at a distance needs object heights")
    if not finite and not field_angles_deg:
        raise ValueError("an object at infinity needs field angles")
    waves = [float(w) for w in wavelengths_um]
    primary = waves[len(waves) // 2] if primary_um is None else float(primary_um)
    if not any(math.isclose(primary, w, abs_tol=1e-12) for w in waves):
        raise ValueError(f"the primary wavelength {primary} um is not one of {waves}")
    optic = Optic()
    optic.surfaces.add(index=0, thickness=float(object_distance) if finite else np.inf)
    k = 1
    elements: List[Element] = []
    air: List[int] = []
    for it in items:
        if isinstance(it, Stop):
            optic.surfaces.add(index=k, radius=np.inf, thickness=float(it.gap), is_stop=True)
            air.append(k)
            k += 1
            continue
        if isinstance(it, Placed):
            radii, thick, glasses, part, label = it.part.radii, it.part.thicknesses, it.part.glasses, it.part, it.part.part
        else:
            if len(it.radii) != len(it.thicknesses) + 1 or len(it.glasses) != len(it.thicknesses):
                raise ValueError("a custom element has one radius more than thicknesses, one glass per thickness")
            radii, thick, glasses, part, label = it.radii, it.thicknesses, it.glasses, None, it.label
        first = k
        for j, r in enumerate(radii):
            kw: Dict[str, Any] = {"index": k, "radius": float(r)}
            if j < len(thick):
                kw["thickness"] = float(thick[j])
                kw["material"] = _material(glasses[j])
            else:
                kw["thickness"] = float(it.gap)
            if j == 0 and it.stop:
                kw["is_stop"] = True
            optic.surfaces.add(**kw)
            k += 1
        elements.append(Element(first, k - 1, part, label))
        air.append(k - 1)
    optic.surfaces.add(index=k)
    if epd is not None:
        optic.set_aperture(aperture_type="EPD", value=float(epd))
    else:
        optic.set_aperture(aperture_type="objectNA", value=float(object_na))  # type: ignore[arg-type]
    if finite:
        optic.fields.set_type(field_type="object_height")
        for h in object_heights:  # type: ignore[union-attr]
            optic.fields.add(y=float(h))
    else:
        optic.fields.set_type(field_type="angle")
        for a in field_angles_deg:  # type: ignore[union-attr]
            optic.fields.add(y=float(a))
    for w in waves:
        optic.wavelengths.add(value=w, is_primary=math.isclose(w, primary, abs_tol=1e-12))
    return StockDesign(optic, elements, air)


def _f(x: Any) -> float:
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _radius(optic: Any, k: int) -> float:
    return _f(optic.surfaces[k].geometry.radius)


def _thickness(optic: Any, k: int) -> float:
    return _f(optic.surfaces[k].thickness)


def element_focal_length(design: StockDesign, i: int, wavelength_um: Optional[float] = None) -> float:
    """Element ``i``'s paraxial focal length in air, mm, at the primary wavelength by default."""
    o, e = design.optic, design.elements[i]
    w = float(o.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    radii = [_radius(o, k) for k in range(e.first, e.last + 1)]
    thick = [_thickness(o, k) for k in range(e.first, e.last)]
    n = [_n(o.surfaces[k].material_post, w) for k in range(e.first, e.last)]
    return paraxial_focal_length(radii, thick, n)


def element_radii(design: StockDesign, i: int) -> List[float]:
    o, e = design.optic, design.elements[i]
    return [_radius(o, k) for k in range(e.first, e.last + 1)]


def fit_part(design: StockDesign, i: int, part: StockLens) -> None:
    """Set element ``i``'s surfaces to the part's radii, thicknesses and glasses (as the part stands: turn it
    first with ``part.flipped()``), and mark the element fitted.

    Raises:
        ValueError: the part's layers differ from the element's.
    """
    o, e = design.optic, design.elements[i]
    if e.last - e.first != part.layers:
        raise ValueError(f"element {i} has {e.last - e.first} layers, part {part.part} {part.layers}")
    for j, k in enumerate(range(e.first, e.last + 1)):
        o.updater.set_radius(float(part.radii[j]), k)
        if j < part.layers:
            o.updater.set_thickness(float(part.thicknesses[j]), k)
            o.updater.set_material(stock_material(part.glasses[j]), k)
    e.part = part
    e.label = part.part


# --- what the lens does -----------------------------------------------------------------------------------

def wavefront_rms(optic: Any, fields: Sequence[float] = (0.0, 0.7, 1.0), *, num_rays: int = 16) -> np.ndarray:
    """The RMS wavefront, waves, per field (rows: normalised y fields) and wavelength (columns: the lens's), tilt
    and piston removed, referred to the image surface where it stands (so its defocus counts). A field the
    wavefront cannot be read for reads NaN."""
    from optiland.wavefront import Wavefront  # noqa: PLC0415
    waves = [float(w.value) for w in optic.wavelengths.wavelengths]
    out = np.full((len(fields), len(waves)), np.nan)
    try:
        wf = Wavefront(optic, fields=[(0.0, float(h)) for h in fields], wavelengths=waves, num_rays=int(num_rays),
                       distribution="uniform")
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return out
    for a, fl in enumerate(wf.fields):
        for b, w in enumerate(wf.wavelengths):
            opd = np.asarray(wf.fit_and_remove_tilt(wf.get_data(fl, w), remove_piston=True), dtype=float)
            opd = opd[np.isfinite(opd)]
            if opd.size:
                out[a, b] = float(np.sqrt(np.mean(opd ** 2)))
    return out


def rms_summary(optic: Any, fields: Sequence[float] = (0.0, 0.7, 1.0), *, num_rays: int = 16) -> Dict[str, Any]:
    """The RMS wavefront per field (the wavelengths' RMS, equally weighted), their mean and the worst, waves."""
    w = wavefront_rms(optic, fields, num_rays=num_rays)
    by_field = np.sqrt(np.mean(w ** 2, axis=1))
    return {"fields": list(fields), "by_field": [float(v) for v in by_field], "mean": float(np.mean(by_field)),
            "max": float(np.max(by_field)), "table": w.tolist()}


def ray_heights(optic: Any, fields: Sequence[float] = (-1.0, 0.0, 1.0), pupils: Sequence[float] = (-1.0, 0.0, 1.0),
                wavelength_um: Optional[float] = None) -> np.ndarray:
    """The largest |y| of the real meridional rays on each surface (object to image), mm: the rays through
    ``pupils`` (normalised, in y) at ``fields`` (normalised y), at the primary wavelength by default."""
    w = float(optic.primary_wavelength) if wavelength_um is None else float(wavelength_um)
    out = None
    for Hy in fields:
        for Py in pupils:
            optic.trace_generic(0.0, float(Hy), 0.0, float(Py), w)
            y = np.abs(np.ravel(np.asarray(optic.surface_group.y, dtype=float)))
            out = y if out is None else np.fmax(out, y)
    return out  # type: ignore[return-value]


def aperture_excess(design: StockDesign, clear_fraction: float = 0.9, **kwargs: Any) -> List[Dict[str, Any]]:
    """Each part's faces against its clear aperture (``clear_fraction`` of its diameter): the real rays' largest
    height there and by how much it exceeds the clear semi-diameter (0 when inside). Parts without a diameter and
    custom elements are skipped. ``kwargs`` go to `ray_heights`."""
    h = ray_heights(design.optic, **kwargs)
    out = []
    for i, e in enumerate(design.elements):
        if e.part is None or e.part.diameter is None:
            continue
        semi = 0.5 * clear_fraction * e.part.diameter
        for k in range(e.first, e.last + 1):
            out.append({"element": i, "part": e.part.part, "surface": k, "height": float(h[k]), "clear_semi": semi,
                        "excess": float(max(0.0, h[k] - semi)) if np.isfinite(h[k]) else math.inf})
    return out


def telecentricity_deg(optic: Any, Hy: float = 1.0) -> float:
    """The real chief ray's angle to the axis in image space at field ``Hy``, degrees, signed (0: telecentric)."""
    w = float(optic.primary_wavelength)
    r = optic.trace_generic(0.0, float(Hy), 0.0, 0.0, w)
    return math.degrees(math.atan2(_f(r.M), _f(r.N)))


def focal_length(optic: Any) -> float:
    return _f(optic.paraxial.f2())


# --- the optimisation -------------------------------------------------------------------------------------

def _variables(design: StockDesign, vary_air: bool, vary_curvatures: bool, image_distance: bool,
               fixed_air: Sequence[int]) -> List[Tuple[str, int]]:
    v: List[Tuple[str, int]] = []
    if vary_air:
        last = design.air[-1]
        v += [("t", k) for k in design.air if k not in fixed_air and (image_distance or k != last)]
    if vary_curvatures:
        for i in design.custom:
            e = design.elements[i]
            v += [("c", k) for k in range(e.first, e.last + 1) if not math.isinf(_radius(design.optic, k))]
    return v


def optimise(design: StockDesign, *, fields: Sequence[float] = (0.0, 0.7, 1.0), focal_length_target: Optional[float]
             = None, focal_length_weight: float = 100.0, telecentric: bool = False, telecentric_weight: float = 1.0,
             vary_air: bool = True, vary_curvatures: bool = True, image_distance: bool = True,
             fixed_air: Sequence[int] = (), min_air: float = 0.2, max_air: float = 500.0, min_radius: float = 5.0,
             clear_fraction: Optional[float] = None, aperture_weight: float = 10.0,
             num_rays: int = 16, max_nfev: int = 200) -> Dict[str, Any]:
    """Least squares on the RMS wavefront over ``fields`` and every wavelength (scipy's bounded trust region).

    The variables: the air spaces (``min_air`` to ``max_air``; ``fixed_air`` surfaces kept, the image distance
    unless ``image_distance`` is False) and the custom elements' curvatures of their curved faces (radius at
    least ``min_radius``). Held when asked: the focal length (relative miss × weight), the image-space
    telecentricity (the chief ray at full field, in degrees × weight) and, with ``clear_fraction``, every part's
    clear aperture (the real rays' excess over it, mm × ``aperture_weight``; `aperture_excess`). The lens is left at the solution.

    Returns:
        ``{"rms_before", "rms_after"`` (`rms_summary` mean), ``"max_after", "focal_length", "variables",
        "evaluations", "seconds", "status"}``.

    Raises:
        ValueError: nothing to vary.
    """
    from scipy.optimize import least_squares  # noqa: PLC0415
    o = design.optic
    var = _variables(design, vary_air, vary_curvatures, image_distance, fixed_air)
    if not var:
        raise ValueError("nothing to vary: every element is a part and the air spaces are held")

    def get(v: Tuple[str, int]) -> float:
        return _thickness(o, v[1]) if v[0] == "t" else 1.0 / _radius(o, v[1])

    def put(v: Tuple[str, int], x: float) -> None:
        if v[0] == "t":
            o.updater.set_thickness(float(x), v[1])
        else:
            o.updater.set_radius(1.0 / float(x) if x != 0 else np.inf, v[1])

    def residuals(x: Sequence[float]) -> np.ndarray:
        for v, xx in zip(var, x):
            put(v, xx)
        r = list(wavefront_rms(o, fields, num_rays=num_rays).ravel())
        if focal_length_target is not None:
            r.append(focal_length_weight * (focal_length(o) - focal_length_target) / focal_length_target)
        if telecentric:
            try:
                r.append(telecentric_weight * telecentricity_deg(o))
            except (ValueError, FloatingPointError):
                r.append(math.nan)
        if clear_fraction is not None:
            r += [aperture_weight * x["excess"] for x in aperture_excess(design, clear_fraction, fields=(-1.0, 1.0))]
        a = np.asarray(r, dtype=float)
        return np.where(np.isfinite(a), a, 10.0)

    x0 = np.array([get(v) for v in var])
    lo = np.array([min_air if v[0] == "t" else -1.0 / min_radius for v in var])
    hi = np.array([max_air if v[0] == "t" else 1.0 / min_radius for v in var])
    x0 = np.clip(x0, lo + 1e-12, hi - 1e-12)
    before = rms_summary(o, fields, num_rays=num_rays)["mean"]
    t0 = time.perf_counter()
    res = least_squares(residuals, x0, bounds=(lo, hi), method="trf", x_scale="jac", diff_step=1e-5,
                        max_nfev=max_nfev)
    residuals(res.x)
    after = rms_summary(o, fields, num_rays=num_rays)
    return {"rms_before": before, "rms_after": after["mean"], "max_after": after["max"],
            "focal_length": focal_length(o),
            "variables": [{"kind": "air" if v[0] == "t" else "radius", "surface": v[1],
                           "value": float(x) if v[0] == "t" else (1.0 / float(x) if x != 0 else math.inf)}
                          for v, x in zip(var, res.x)],
            "evaluations": int(res.nfev), "seconds": time.perf_counter() - t0, "status": int(res.status)}


# --- the substitution loop --------------------------------------------------------------------------------

def _shape_class(radii: Sequence[float]) -> Tuple[str, ...]:
    """The part shapes that may replace a singlet of these radii: a plano piece by a plano part, any other by
    any singlet."""
    plano = any(math.isinf(r) for r in radii)
    if plano:
        return ("plano-convex", "plano-concave")
    return ("equi-convex", "equi-concave", "bi-convex", "bi-concave", "positive meniscus", "negative meniscus")


def substitute(design: StockDesign, parts: Sequence[StockLens], *, candidates: int = 1, same_glass: bool = True,
               glass_tolerance: float = 2e-3, diameter_margin: Optional[float] = None,
               on_step: Optional[Callable[[Dict[str, Any]], None]] = None, **optimise_kwargs: Any
               ) -> List[Dict[str, Any]]:
    """§15.1's loop, on ``design`` in place: replace the strongest custom element by its nearest part,
    re-optimise (`optimise`, ``optimise_kwargs``), repeat until no element is custom.

    A plano piece is offered plano parts, any other element any singlet; with ``same_glass`` only parts whose
    glass has the element's index at the primary wavelength (within ``glass_tolerance``), as the design's glass
    choice stands. The part is turned the way its shape factor is nearer the element's. ``candidates`` > 1 tries that many nearest parts and keeps the one that
    re-optimises best. ``diameter_margin``: a part must be at least this times the element's paraxial clear
    diameter (twice the marginal plus chief ray heights). ``on_step`` is called with each step's record.

    Returns:
        one record per step: the element, its focal length, the part, turned or not, its focal length and miss,
        the RMS after the re-optimisation and its time.

    Raises:
        ValueError: an element no part fits (no part of its sign, shape class and glass).
    """
    n_of = index_of(float(design.optic.primary_wavelength))
    steps = []
    while design.custom:
        powers = []
        for i, e in enumerate(design.elements):
            powers.append(0.0 if e.fitted else 1.0 / element_focal_length(design, i))
        i = substitution_order(powers, [e.fitted for e in design.elements])[0]
        f_el = 1.0 / powers[i]
        radii = element_radii(design, i)
        clear = None
        if diameter_margin is not None:
            clear = diameter_margin * _clear_diameter(design, i)
        pool = parts
        if same_glass:
            e = design.elements[i]
            n_el = _n(design.optic.surfaces[e.first].material_post, float(design.optic.primary_wavelength))
            pool = [p for p in parts if p.layers == 1 and abs(n_of(p.glasses[0]) - n_el) <= glass_tolerance]
        offers = nearest_parts(pool, f_el, n_of=n_of, shapes=_shape_class(radii), diameter_at_least=clear,
                               count=candidates)
        if not offers:
            raise ValueError(f"no part fits element {i} (f {f_el:.2f} mm, radii {radii})")
        best = None
        for m in offers:
            trial = design.copy()
            turned = orientation(m.part, radii[0], radii[-1])
            fit_part(trial, i, m.part.flipped() if turned else m.part)
            if trial.custom or optimise_kwargs.get("vary_air", True):
                try:
                    out = optimise(trial, **optimise_kwargs)
                except ValueError:
                    out = {"rms_after": rms_summary(trial.optic)["mean"], "seconds": 0.0, "evaluations": 0}
            else:
                out = {"rms_after": rms_summary(trial.optic)["mean"], "seconds": 0.0, "evaluations": 0}
            if best is None or out["rms_after"] < best[2]["rms_after"]:
                best = (trial, m, out, turned)
        trial, m, out, turned = best  # type: ignore[misc]
        design.optic, design.elements = trial.optic, trial.elements
        rec = {"element": i, "element_focal_length": f_el, "part": m.part.part, "turned": turned,
               "part_focal_length": m.focal_length, "miss": m.miss, "rms_after": out["rms_after"],
               "evaluations": out.get("evaluations", 0), "seconds": out.get("seconds", 0.0),
               "tried": [x.part.part for x in offers]}
        steps.append(rec)
        if on_step is not None:
            on_step(rec)
    return steps


def _clear_diameter(design: StockDesign, i: int) -> float:
    o, e = design.optic, design.elements[i]
    y, _ = o.paraxial.marginal_ray()
    yb, _ = o.paraxial.chief_ray()
    y, yb = np.ravel(np.asarray(y, dtype=float)), np.ravel(np.asarray(yb, dtype=float))
    return float(max(2 * (abs(y[k]) + abs(yb[k])) for k in range(e.first, e.last + 1)))


__all__: List[str] = ["Custom", "Element", "GLASS_ALIASES", "Placed", "Stop", "StockDesign", "element_focal_length",
                      "element_radii", "fit_part", "focal_length", "index_of", "optimise", "rms_summary", "aperture_excess", "ray_heights",
                      "stock_material", "stock_optic", "substitute", "telecentricity_deg", "wavefront_rms"]
