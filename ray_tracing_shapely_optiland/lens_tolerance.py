"""
Python-specific module: lens_tolerance -- a sequential lens toleranced by Optiland: sensitivity, Monte Carlo, and a chunked sweep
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
PYTHON-SPECIFIC MODULE: lens tolerancing (Sasián, *Introduction to Lens Design*, chapter 10)
===============================================================================
Optiland's tolerancing does the trials; this states a lens's tolerances the way
a lens drawing does and reads them as the book does:

- `TOLERANCE_KEYS`: ``thickness`` (mm, every gap inside the lens), ``fringes``
  (radius, rings at the test wavelength), ``irregularity`` (figure, rings),
  ``index`` and ``abbe`` (each glass), ``surface_tilt_arcmin`` (each surface,
  about x and y), ``element_decenter`` (mm) and ``element_tilt_deg`` (each
  element, a run of glass between air spaces, along and about x and y:
  Optiland's rigid-element moves); ``glass_thickness`` (mm, each glass's
  centre thickness), ``radius_percent`` (each curved surface's radius, %) and
  ``surface_decenter`` (mm, each curved surface along x and y), the entries a
  moulder's tolerance table gives.
- `from_tolerance_set(set)`: a `manufacturing.tolerances` table (Schaub,
  Pfeffer, Mäkinen) as those tolerances, with the entries it does not map.
- `build_tolerancing(optic, tolerances)`: Optiland's ``Tolerancing``, its
  criterion the RMS wavefront at each field point and wavelength (by default
  the book's five field points: the centre and four at the full field), and
  its compensator the back focal distance at the criterion's best
  (`BackFocusTolerancing`: a parabola through three image distances, moved
  two steps at a time while the best lies beyond, then refined three times;
  about ten evaluations a trial).
- `criterion(values)`: the book's single criterion, the mean of those RMS
  wavefronts.
- `sensitivity(optic, tolerances)`: each tolerance alone at its two limits,
  compensated: the change of the criterion (Table 10.2's columns).
- `monte_carlo(optic, tolerances, trials, seed)`: the as-built criterion over
  trials, its mean and standard deviation.
- `monte_carlo_measure(optic, tolerances, trials, seed, measure)`: the same
  with any measure of the as-built lens (an MTF at its best focus,
  `compensated_rms`: the polychromatic RMS wavefront less each wavelength's
  tilt and one common focus), each tolerance from its own distribution.
- `tolerance_places(optic, key)`: where a tolerance applies; a tolerance is one
  limit for all those places or a ``{place: limit}`` table (``radius_mm``,
  ``abbe_percent`` and ``element_wedge_arcmin`` complete a drawing's columns).
- `ToleranceSweepSpec`: a Monte Carlo as a `flows` sweep, its trials in
  seeded chunks, each kept as it ends (`tolerance_job` is its procedure).
- `as_built(criteria, nominal, ...)`: a Monte Carlo as the design report's
  as-built statistics, with their noise and a yield.
- `rows_to_json` and `optic_from_json`: a prescription as plain data, a
  catalogue glass by name and catalogue, a model glass by n_d and ν_d.

Optiland's quick-focus compensator is for coaxial lenses: under surface tilts
it moves the image away from the best focus. It is refused when tilts are
toleranced.
===============================================================================
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from optiland.tolerancing.core import Tolerancing

from ray_tracing_shapely_optiland.imaging import abbe_glass, prescription_optic

try:  # the sweep spec needs the flows; the rest of this module does not
    from ray_tracing_shapely.flows.executors import Job
    from ray_tracing_shapely.flows.sweep import SweepSpec
except ImportError:  # pragma: no cover
    Job, SweepSpec = None, object  # type: ignore[assignment,misc]

#: The book's field sampling (§10.9): the centre and four points at the full field, (Hx, Hy).
BOOK_FIELDS: Tuple[Tuple[float, float], ...] = ((0.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0))
#: The tolerances `build_tolerancing` reads, with their units.
TOLERANCE_KEYS: Dict[str, str] = {
    "thickness": "mm, each gap inside the lens (not the image distance)",
    "fringes": "rings of radius error, each curved surface",
    "irregularity": "rings of figure error, each surface",
    "index": "each glass's index",
    "abbe": "each glass's Abbe number",
    "surface_tilt_arcmin": "arc minutes, each surface about x and y",
    "element_decenter": "mm, each element along x and y",
    "element_tilt_deg": "degrees, each element about x and y",
    "glass_thickness": "mm, each glass's centre thickness only (a moulder's or a grinder's thickness)",
    "radius_percent": "% of each curved surface's radius",
    "surface_decenter": "mm, each curved surface along x and y (one face against the other)",
    "radius_mm": "mm of each curved surface's radius",
    "abbe_percent": "% of each glass's Abbe number",
    "element_wedge_arcmin": "arc minutes, each element's last surface about x and y (a wedge)",
}
COMPENSATORS = ("back_focus", "quick_focus", "none")
#: The label of the back focus compensator's value in a Monte Carlo's results.
BACK_FOCUS_LABEL = "back_focus: image distance"
DISTRIBUTIONS = ("normal", "uniform", "parabolic", "end_point")
PROCEDURE = "ray_tracing_shapely_optiland.lens_tolerance:tolerance_job"


def _lens_surfaces(optic: Any) -> List[int]:
    return list(range(1, len(optic.surfaces.surfaces) - 1))


def _in_glass(optic: Any) -> List[int]:
    """The surfaces followed by glass: the thickness after each is a glass's centre thickness."""
    w = float(optic.primary_wavelength)
    n = np.ravel(np.asarray(optic.surfaces.n(w), dtype=float))
    return [i for i in _lens_surfaces(optic)[:-1] if abs(n[i] - 1.0) > 1e-9]


def _elements(optic: Any) -> List[Tuple[int, int]]:
    from .lens_section import glass_groups  # noqa: PLC0415
    return [(g[0], g[-1]) for g in glass_groups(optic)]


def criterion(values: Sequence[float]) -> float:
    """The book's single criterion: the mean RMS wavefront over the field points and wavelengths, in waves."""
    return float(np.mean(values))


class BackFocusTolerancing(Tolerancing):
    """Optiland's ``Tolerancing`` with the back focal distance as its compensator: in each trial the last gap goes
    to the least `criterion`, found by a parabola through three image distances ``step`` apart. A move the parabola
    puts beyond two steps is cut to two steps and tried again at the same step (``marches`` such moves at most);
    a move within reach quarters the step, ``rounds`` times. ``reset`` puts the gap back before the perturbations
    are undone.
    """

    def __init__(self, optic: Any, gap: int, *, step: float = 0.05, rounds: int = 3, marches: int = 20) -> None:
        super().__init__(optic)
        self.gap, self.step, self.rounds, self.marches = int(gap), float(step), int(rounds), int(marches)
        self._nominal_gap: Optional[float] = None

    def _thickness(self) -> float:
        s = self.optic.surfaces.surfaces
        return float(np.ravel(s[self.gap + 1].geometry.cs.z)[0] - np.ravel(s[self.gap].geometry.cs.z)[0])

    def _at(self, t: float) -> float:
        self.optic.updater.set_thickness(float(t), self.gap)
        return criterion(self.evaluate())

    def apply_compensators(self) -> Dict[str, float]:
        result = super().apply_compensators()
        t = self._thickness()
        if self._nominal_gap is None:
            self._nominal_gap = t
        h, rounds, marches = self.step, 0, 0
        seen: Dict[float, float] = {}

        def at(x: float) -> float:
            key = round(x, 12)
            if key not in seen:
                seen[key] = self._at(x)
            return seen[key]

        while rounds < self.rounds:
            a, b, c = at(t - h), at(t), at(t + h)
            curve = a - 2.0 * b + c
            move = 0.5 * h * (a - c) / curve if curve > 0.0 else (-2.0 * h if a < c else 2.0 * h)
            if abs(move) >= 2.0 * h and marches < self.marches:
                t += math.copysign(2.0 * h, move)
                marches += 1
                continue
            t += max(-2.0 * h, min(2.0 * h, move))
            h /= 4.0
            rounds += 1
        self.optic.updater.set_thickness(t, self.gap)
        result[BACK_FOCUS_LABEL] = t
        return result

    def reset(self) -> None:
        if self._nominal_gap is not None:
            self.optic.updater.set_thickness(self._nominal_gap, self.gap)
            self._nominal_gap = None
        super().reset()


Limit = Any  # a ± limit for every place, or {place: limit} (the places `tolerance_places` lists)


def tolerance_places(optic: Any, key: str) -> List[int]:
    """Where ``key`` (`TOLERANCE_KEYS`) applies in ``optic``: surface numbers (the surface, the gap after it, or the
    glass after it), or for the element keys each element's first surface.

    Raises:
        ValueError: an unknown key.
    """
    if key not in TOLERANCE_KEYS:
        raise ValueError(f"unknown tolerance {key!r}; the tolerances: {', '.join(TOLERANCE_KEYS)}")
    surfaces = _lens_surfaces(optic)
    if key == "thickness":
        return surfaces[:-1]
    if key == "glass_thickness":
        return _in_glass(optic)
    if key in ("radius_percent", "radius_mm", "surface_decenter", "fringes"):
        return [s for s in surfaces if math.isfinite(float(np.ravel(optic.surfaces.surfaces[s].geometry.radius)[0]))]
    if key in ("index", "abbe", "abbe_percent"):
        return _in_glass(optic)  # each glass, the second of a cemented pair too
    if key in ("element_decenter", "element_tilt_deg", "element_wedge_arcmin"):
        return [first for first, _ in _elements(optic)]
    return surfaces


def _limits(optic: Any, key: str, limit: Limit) -> List[Tuple[int, float]]:
    places = tolerance_places(optic, key)
    if isinstance(limit, dict):
        limit = {int(k): v for k, v in limit.items()}  # JSON keys are text
        wrong = sorted(set(limit) - set(places))
        if wrong:
            raise ValueError(f"{key} applies at {places} in this lens, not at {wrong}")
        pairs = [(int(k), float(v)) for k, v in limit.items()]
    else:
        pairs = [(s, float(limit)) for s in places]
    if any(not (v >= 0.0) for _, v in pairs):
        raise ValueError("a tolerance is a ± limit: zero or more")
    return [(s, v) for s, v in pairs if v]


def build_tolerancing(optic: Any, tolerances: Dict[str, Limit], *,
                      fields: Sequence[Tuple[float, float]] = BOOK_FIELDS,
                      wavelengths_um: Optional[Sequence[float]] = None, num_rays: int = 8,
                      distribution: Any = "normal", compensator: str = "back_focus",
                      test_wavelength_um: float = 0.6328, extra: Sequence[Dict[str, Any]] = ()) -> Any:
    """Optiland's ``Tolerancing`` of ``optic`` with ``tolerances`` (`TOLERANCE_KEYS`): each a ± limit at every
    place it applies, or a ``{place: limit}`` dict for some places, each its own (`tolerance_places`; a lens
    drawing's per-surface table). Fringes and irregularity are counted over a surface's radial aperture when it
    has one, else over Optiland's default (the paraxial marginal and chief ray heights).

    The operands are the RMS wavefront (waves, piston removed) at each field point and wavelength (all the lens's,
    by default); ``num_rays``: the pupil's Gaussian-quadrature rings. ``distribution``: Optiland's (a ``normal`` is
    truncated with the limits at ±2σ), or ``{key: distribution}`` (``normal`` for a key not named).
    ``compensator``: ``back_focus`` sets the last gap at the criterion's best in each trial
    (`BackFocusTolerancing`, the book's compensator); ``quick_focus`` moves the image to the least RMS spot on axis
    (Optiland's; coaxial lenses only); ``none``. ``extra``: Optiland tolerances as they are, each the keywords of
    its ``add_tolerance`` with the type as ``type`` (an element tilted about a pivot of its own, say), the
    distribution ``normal`` unless given.

    Raises:
        ValueError: an unknown tolerance, place, distribution or compensator; a negative limit; quick focus with
            tilts or decentres.
    """
    unknown = sorted(set(tolerances) - set(TOLERANCE_KEYS))
    if unknown:
        raise ValueError(f"unknown tolerances {unknown}; the tolerances: {', '.join(TOLERANCE_KEYS)}")
    named = dict(distribution) if isinstance(distribution, dict) else {}
    if set(named) - set(TOLERANCE_KEYS):
        raise ValueError(f"distributions for unknown tolerances {sorted(set(named) - set(TOLERANCE_KEYS))}")
    for d in ([distribution] if not named else list(named.values())):
        if d not in DISTRIBUTIONS:
            raise ValueError(f"distribution is one of {', '.join(DISTRIBUTIONS)}, got {d!r}")
    if compensator not in COMPENSATORS:
        raise ValueError(f"compensator is one of {', '.join(COMPENSATORS)}, got {compensator!r}")
    places = {key: _limits(optic, key, limit) for key, limit in tolerances.items()}
    if compensator == "quick_focus" and any(places.get(k) for k in _ASYMMETRIC):
        raise ValueError("quick focus is for coaxial lenses: under tilts or decentres it leaves the best focus; "
                         "use the back_focus compensator")
    surfaces = _lens_surfaces(optic)
    t = BackFocusTolerancing(optic, surfaces[-1]) if compensator == "back_focus" else Tolerancing(optic)
    waves = [float(w.value) for w in optic.wavelengths.wavelengths] if wavelengths_um is None else list(wavelengths_um)
    for hx, hy in fields:
        for w in waves:
            t.add_operand("rms_wavefront", input_data={"optic": optic, "Hx": float(hx), "Hy": float(hy),
                                                       "num_rays": int(num_rays), "wavelength": float(w)})
    last = dict(_elements(optic))
    for key, pairs in places.items():
        dist = named.get(key, "normal") if named else distribution

        def add(kind: str, limit: float, **kw: Any) -> None:
            t.add_tolerance(kind, limit, distribution=dist, **kw)
        for s, limit in pairs:
            if key in ("thickness", "glass_thickness"):
                add("thickness", limit, surface_number=s)
            elif key == "radius_percent":
                add("radius", abs(float(np.ravel(optic.surfaces.surfaces[s].geometry.radius)[0])) * limit / 100.0,
                    surface_number=s)
            elif key == "radius_mm":
                add("radius", limit, surface_number=s)
            elif key in ("fringes", "irregularity"):
                clear = _clear_semi(optic, s)
                add(key, limit, surface_number=s, test_wavelength=test_wavelength_um,
                    **({} if clear is None else {"semi_aperture": clear}))
            elif key in ("index", "abbe"):
                add(key, limit, surface_number=s)
            elif key == "abbe_percent":
                add("abbe", _abbe(optic, s) * limit / 100.0, surface_number=s)
            elif key == "surface_decenter":
                for axis in ("x", "y"):
                    add("surface_decenter", limit, surface_number=s, axis=axis)
            elif key == "surface_tilt_arcmin":
                for axis in ("x", "y"):
                    add("surface_tilt", limit / 60.0, surface_number=s, axis=axis)
            elif key == "element_wedge_arcmin":
                for axis in ("x", "y"):
                    add("surface_tilt", limit / 60.0, surface_number=last[s], axis=axis)
            else:
                kind = "element_decenter" if key == "element_decenter" else "element_tilt"
                for axis in ("x", "y"):
                    add(kind, limit, first=s, last=last[s], axis=axis)
    for e in extra:
        kw = dict(e)
        t.add_tolerance(kw.pop("type"), kw.pop("limit"), distribution=kw.pop("distribution", "normal"), **kw)
    if compensator == "quick_focus":
        if extra:
            raise ValueError("quick focus is for coaxial lenses; extra tolerances need the back_focus compensator")
        t.add_compensator("quick_focus")
    return t


def _clear_semi(optic: Any, surface: int) -> Optional[float]:
    """A surface's clear semi-aperture when a radial aperture is set on it (the fringes are counted over it)."""
    r = getattr(getattr(optic.surfaces.surfaces[surface], "aperture", None), "r_max", None)
    return None if r is None else float(np.ravel(r)[0])


def _abbe(optic: Any, surface: int) -> float:
    m = optic.surfaces.surfaces[surface].material_post
    v = m.abbe() if callable(m.abbe) else m.abbe  # a model glass holds it, a catalogue glass computes it
    return float(np.ravel(v)[0])


_ASYMMETRIC = ("surface_tilt_arcmin", "element_decenter", "element_tilt_deg", "surface_decenter",
               "element_wedge_arcmin")


#: How a `manufacturing.tolerances` entry's mode and unit become a tolerance here: {mode: {unit: (key, factor)}}.
_MODE_KEYS: Dict[str, Dict[str, Tuple[str, float]]] = {
    "face_shift": {"mm": ("glass_thickness", 1.0), "µm": ("glass_thickness", 1e-3)},
    "each_face_scale": {"%": ("radius_percent", 1.0), "fringes": ("fringes", 1.0)},
    "face_decenter": {"mm": ("surface_decenter", 1.0), "µm": ("surface_decenter", 1e-3)},
    "face_wedge": {"arcmin": ("surface_tilt_arcmin", 1.0), "deg": ("surface_tilt_arcmin", 60.0)},
    "index_shift": {"1": ("index", 1.0)},
    "dispersion": {"1": ("abbe", 1.0), "%": ("abbe_percent", 1.0)},
    "element_decenter": {"mm": ("element_decenter", 1.0)},
    "element_tilt": {"arcsec": ("element_tilt_deg", 1.0 / 3600.0), "arcmin": ("element_tilt_deg", 1.0 / 60.0)},
}


def from_tolerance_set(tolerance_set: Any, end: str = "loose") -> Tuple[Dict[str, float], List[str]]:
    """A `manufacturing.tolerances.ToleranceSet` (Schaub's Table 4.2, Pfeffer's grades, Mäkinen's sets, Table
    5.5's grades, Sasián's and Shannon's grades) as tolerances for `build_tolerancing`, and the entries it does not
    map, each with why.

    The modes map: ``face_shift`` to ``glass_thickness``, ``each_face_scale`` to ``radius_percent`` (a radius in
    %) or ``fringes`` (power in fringes at 632.8 nm), ``face_decenter`` to ``surface_decenter``, ``face_wedge`` to
    ``surface_tilt_arcmin``, ``index_shift`` and ``dispersion`` to ``index`` and ``abbe`` (or ``abbe_percent``),
    ``element_decenter`` and ``element_tilt`` to theirs, and an ``irregularity`` in fringes (over the face) to
    ``irregularity``. A span's ``end`` (``loose`` or ``tight``) is taken. Not mapped: a derived entry (the focal
    length, a wavefront residual), the diameter (the aperture edge), form and irregularity per unit length (a slope
    field), homogeneity, roughness, cosmetics, groove depths, repeatability, and a unit with no conversion.

    Raises:
        ManufacturingError: ``end`` not ``loose`` or ``tight``.
    """
    out: Dict[str, float] = {}
    skipped: List[str] = []
    for t in tolerance_set.entries:
        if t.name == "irregularity" and t.unit == "fringes":  # over the whole face, as Optiland's irregularity
            out["irregularity"] = t.limit(end)
            continue
        mode = next((m for m in t.modes if m in _MODE_KEYS), None)
        if mode is None:
            skipped.append(f"{t.name} ({t.cell} {t.unit}): mode {', '.join(t.modes)} is not traced here")
            continue
        units = _MODE_KEYS[mode]
        if t.unit not in units:
            skipped.append(f"{t.name} ({t.cell} {t.unit}): no conversion from {t.unit} for mode {mode}")
            continue
        key, factor = units[t.unit]
        out[key] = t.limit(end) * factor
    return out, skipped


def sensitivity(optic: Any, tolerances: Dict[str, float], **kwargs: Any) -> Dict[str, Any]:
    """Each tolerance alone at its minus and plus limits, the compensator re-run: the criterion's change.

    Returns:
        ``nominal`` (the criterion, compensated), ``rows`` (one per tolerance: ``label``, ``minus``, ``plus``,
        ``change_minus``, ``change_plus``) and ``rss`` (eq. 10.4 over each row's larger change).
    """
    from ray_tracing_shapely.optical_elements.imaging.tolerancing import rss  # noqa: PLC0415
    work = copy.deepcopy(optic)
    t = build_tolerancing(work, tolerances, **kwargs)
    t.apply_compensators()
    nominal = criterion(t.evaluate())
    t.reset()
    rows = []
    for p in t.ordered_perturbations():
        changes = []
        for value in (p.minus, p.plus):
            p.apply_value(value)
            t.apply_compensators()
            changes.append(criterion(t.evaluate()) - nominal)
            t.reset()
            p.reset()
        rows.append({"label": p.label, "minus": p.minus, "plus": p.plus, "change_minus": changes[0],
                     "change_plus": changes[1]})
    return {"nominal": nominal, "rows": rows,
            "rss": rss([max(abs(r["change_minus"]), abs(r["change_plus"])) for r in rows])}


def monte_carlo(optic: Any, tolerances: Dict[str, float], trials: int, seed: int, *, workers: int = 1,
                **kwargs: Any) -> Dict[str, Any]:
    """``trials`` as-built lenses, every tolerance drawn at once (Optiland's ``MonteCarlo``, seeded), each
    compensated: the criterion of each, its mean and standard deviation, the nominal, and the back focus moves.

    Raises:
        ValueError: fewer than two trials, or as `build_tolerancing`.
    """
    from optiland.tolerancing.monte_carlo import MonteCarlo  # noqa: PLC0415
    if trials < 2:
        raise ValueError("a Monte Carlo needs two trials at least")
    work = copy.deepcopy(optic)
    t = build_tolerancing(work, tolerances, **kwargs)
    t.apply_compensators()
    nominal = criterion(t.evaluate())
    t.reset()
    mc = MonteCarlo(t)
    mc.run(int(trials), seed=int(seed), workers=int(workers))
    r = mc.get_results()
    cols = [c for c in r.columns if "rms wavefront" in c]
    values = [float(v) for v in r[cols].mean(axis=1)]
    comp = [c for c in r.columns if c in (BACK_FOCUS_LABEL, "quick_focus: image distance")]
    return {"nominal": nominal, "criteria": values, "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "compensator": [float(v) for v in r[comp[0]]] if comp else []}


def compensated_rms(optic: Any, *, field: Tuple[float, float] = (0.0, 0.0),
                    wavelengths: Optional[Sequence[float]] = None, samples: int = 32, focus: bool = True) -> float:
    """The polychromatic RMS wavefront (waves) after the adjustments an assembler makes: each wavelength's piston
    and tilt removed and, with ``focus``, one focus shift common to all wavelengths (a defocus term in ρ² scaled by
    the primary wavelength over each, so longitudinal colour stays). Optiland's wavefront on its ``"uniform"``
    grid of ``samples`` across the pupil, all wavelengths weighted alike."""
    return _wavefront_fit(optic, field, wavelengths, samples, focus)[0]


def _wavefront_fit(optic: Any, field: Tuple[float, float], wavelengths: Optional[Sequence[float]], samples: int,
                   focus: bool) -> Tuple[float, float]:
    """`compensated_rms`, and the common focus term's coefficient (waves of the primary wavelength at the pupil's
    edge; 0 without ``focus``)."""
    from optiland.wavefront import Wavefront  # noqa: PLC0415
    ws = [float(w.value) for w in optic.wavelengths.wavelengths] if wavelengths is None else list(wavelengths)
    primary = float(optic.primary_wavelength)
    blocks, opds = [], []
    n = 3 * len(ws) + (1 if focus else 0)
    for k, w in enumerate(ws):
        d = Wavefront(optic, fields=[tuple(field)], wavelengths=[w], num_rays=int(samples),
                      distribution="uniform").get_data(tuple(field), w)
        a = np.asarray(d.opd, dtype=float).ravel()
        x, y = (np.asarray(v, dtype=float).ravel() for v in (d.pupil_x, d.pupil_y))
        r = float(np.max(np.hypot(x, y))) or 1.0
        x, y = x / r, y / r
        m = np.zeros((a.size, n))
        m[:, 3 * k:3 * k + 3] = np.c_[np.ones_like(a), x, y]
        if focus:
            m[:, -1] = (x * x + y * y) * primary / w
        blocks.append(m)
        opds.append(a)
    a_all, b = np.vstack(blocks), np.concatenate(opds)
    coef = np.linalg.lstsq(a_all, b, rcond=None)[0]
    rest = b - a_all @ coef
    return float(np.sqrt(np.mean(rest ** 2))), (float(coef[-1]) if focus else 0.0)


def _gap(optic: Any) -> Tuple[int, float]:
    s = optic.surfaces.surfaces
    k = len(s) - 2
    return k, float(np.ravel(s[k + 1].geometry.cs.z)[0] - np.ravel(s[k].geometry.cs.z)[0])


def mtf_at_best_focus(optic: Any, *, frequency: float, azimuth: str = "tangential",
                      field_weights: Optional[Sequence[float]] = None, wavelengths: Optional[Sequence[float]] = None,
                      num_rays: int = 128, grid_size: int = 512, step: float = 0.05, rounds: int = 3,
                      marches: int = 10, start: str = "wavefront") -> List[float]:
    """The polychromatic MTF at ``frequency`` (cycles/mm) at each of the lens's fields, ``azimuth`` ``tangential``
    or ``sagittal``, the image moved to where the weighted mean of them is best: the compensator of a lens judged by
    its MTF. The polychromatic MTF is the mean of each wavelength's (Optiland's ``FFTMTF``; ``num_rays`` across
    the pupil sets the frequency step, about 7-8 cycles/mm at F/2 for 128). The focus is found as
    `BackFocusTolerancing` finds it (a parabola through three image distances ``step`` apart), from the better of
    the image distance as found and, with ``start`` ``wavefront``, the image moved by the axial wavefront's focus
    term (`compensated_rms`'s, as a shift 8F²·W₀₂₀, either way): far from focus the MTF is flat and has side
    lobes, and a search started there is lost. (Optiland's quick focus is no start under decentres: it can land
    millimetres away.) The image distance is put back afterwards.

    Raises:
        ValueError: an unknown azimuth or start, or weights not one per field.
    """
    from optiland.mtf import FFTMTF  # noqa: PLC0415
    if azimuth not in ("tangential", "sagittal"):
        raise ValueError(f"azimuth is tangential or sagittal, got {azimuth!r}")
    if start not in ("wavefront", "current"):
        raise ValueError(f"start is wavefront or current, got {start!r}")
    j = 0 if azimuth == "tangential" else 1
    ws = [float(w.value) for w in optic.wavelengths.wavelengths] if wavelengths is None else list(wavelengths)
    nf = len(optic.fields.fields)
    wt = np.ones(nf) if field_weights is None else np.asarray(field_weights, dtype=float)
    if wt.shape != (nf,):
        raise ValueError(f"one weight per field ({nf}), got {wt.shape}")
    gap, nominal = _gap(optic)
    seen: Dict[float, np.ndarray] = {}

    def at(t: float) -> np.ndarray:
        key = round(t, 12)
        if key not in seen:
            optic.updater.set_thickness(float(t), gap)
            m = np.zeros(nf)
            for w in ws:
                f = FFTMTF(optic, fields="all", wavelength=w, num_rays=int(num_rays), grid_size=int(grid_size))
                m += [np.interp(frequency, np.asarray(f.freq[i], float), np.asarray(f.mtf[i][j], float))
                      for i in range(nf)]
            seen[key] = m / len(ws)
        return seen[key]

    def score(t: float) -> float:
        return -float(wt @ at(t)) / float(wt.sum())
    t, h, done, moved = nominal, float(step), 0, 0
    try:
        if start == "wavefront":
            c = _wavefront_fit(optic, (0.0, 0.0), ws, 24, True)[1]
            shift = 8.0 * float(optic.paraxial.FNO()) ** 2 * c * float(optic.primary_wavelength) * 1e-3
            t = min((nominal, nominal + shift, nominal - shift), key=score)
        while done < rounds:
            a, b, c = score(t - h), score(t), score(t + h)
            curve = a - 2.0 * b + c
            move = 0.5 * h * (a - c) / curve if curve > 0.0 else (-2.0 * h if a < c else 2.0 * h)
            if abs(move) >= 2.0 * h and moved < marches:
                t += math.copysign(2.0 * h, move)
                moved += 1
                continue
            t += max(-2.0 * h, min(2.0 * h, move))
            h /= 4.0
            done += 1
        best = min(seen, key=lambda k: score(k))
        return [float(v) for v in seen[best]]
    finally:
        optic.updater.set_thickness(nominal, gap)


def monte_carlo_measure(optic: Any, tolerances: Dict[str, Limit], trials: int, seed: int,
                        measure: Any, *, distribution: Any = "normal", test_wavelength_um: float = 0.6328,
                        extra: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """``trials`` as-built lenses, every tolerance drawn at once from its distribution (seeded), each judged by
    ``measure(optic)``, a number or one per field (which makes its own compensations: `compensated_rms`,
    `mtf_at_best_focus`). The tolerances and distributions are as `build_tolerancing`'s.

    Returns:
        ``nominal`` (the measure of the lens as designed), ``values``, ``changes`` (each less the nominal),
        ``draws`` (each trial's deviations, by Optiland's label).

    Raises:
        ValueError: fewer than two trials, or as `build_tolerancing`.
    """
    if trials < 2:
        raise ValueError("a Monte Carlo needs two trials at least")
    work = copy.deepcopy(optic)
    t = build_tolerancing(work, tolerances, fields=(), compensator="none", distribution=distribution,
                          test_wavelength_um=test_wavelength_um, extra=extra)
    rng = np.random.default_rng(int(seed))
    nominal = _value(measure(work))
    values: List[Any] = []
    draws = []
    order = t.ordered_perturbations()
    for _ in range(int(trials)):
        for p in order:
            p.apply(rng)
        draws.append({p.label: p.value for p in order})
        values.append(_value(measure(work)))
        t.reset()
    changes = [(np.asarray(v) - np.asarray(nominal)).tolist() if isinstance(v, list) else v - nominal for v in values]
    return {"nominal": nominal, "values": values, "changes": changes, "draws": draws}


def _value(v: Any) -> Any:
    return [float(x) for x in v] if np.ndim(v) else float(v)


def as_built(criteria: Sequence[float], nominal: float, *, tolerances: Dict[str, float], seed: int,
             distribution: str = "normal", compensator: str = "back_focus", loss: float = 0.10) -> Dict[str, Any]:
    """A Monte Carlo's result as `lens_design.DesignReport.as_built`: what was drawn and how, the criterion's
    nominal, mean and σ with their noise (σ/√N and σ/√(2(N − 1))), and the yield within ``loss`` of the nominal.

    Raises:
        ValueError: fewer than two trials.
    """
    from ray_tracing_shapely.optical_elements.imaging.tolerancing import share_within  # noqa: PLC0415
    n = len(criteria)
    if n < 2:
        raise ValueError("a Monte Carlo needs two trials at least")
    std = float(np.std(criteria, ddof=1))
    return {"tolerances": dict(tolerances), "distribution": distribution, "compensator": compensator,
            "trials": n, "seed": int(seed), "nominal": float(nominal), "mean": float(np.mean(criteria)),
            "mean_noise": std / math.sqrt(n), "std": std, "std_noise": std / math.sqrt(2.0 * (n - 1)),
            "loss": float(loss), "yield": share_within(list(criteria), nominal, loss)}


# --- prescriptions as data ----------------------------------------------------------------------------------

def _medium_json(medium: Any) -> Any:
    if medium is None:
        return None
    if isinstance(medium, tuple):
        return [medium[0], medium[1]]
    d = medium.to_dict() if hasattr(medium, "to_dict") else {}
    if d.get("type") != "AbbeMaterial":
        raise ValueError(f"a medium is a catalogue glass (name, catalog), a model glass (abbe_glass) or air, "
                         f"got {medium!r}")
    return {"n_d": float(d["index"]), "nu_d": float(d["abbe"])}


def rows_to_json(rows: Sequence[Tuple[Any, ...]]) -> List[List[Any]]:
    """Prescription rows (`prescription_optic`'s) as plain data: a plane's radius as ``"inf"``, a catalogue glass
    as ``[name, catalog]``, a model glass as ``{"n_d", "nu_d"}``."""
    return [["inf" if not math.isfinite(r[0]) else float(r[0]), float(r[1]), _medium_json(r[2]), *r[3:]]
            for r in rows]


def _medium(m: Any) -> Any:
    if m is None:
        return None
    if isinstance(m, dict):
        return abbe_glass(m["n_d"], m["nu_d"])
    return (m[0], m[1])


def optic_from_json(lens: Dict[str, Any]) -> Any:
    """The lens of a sweep configuration: ``rows`` (`rows_to_json`), ``epd``, ``field_deg`` (the largest field;
    or ``fields_deg``, every field), ``wavelengths_um``, ``primary_um``, ``stop``, and optionally ``apertures``
    (``{surface: clear diameter}``, which vignette); the image at the rows' last distance."""
    from optiland.physical_apertures import RadialAperture  # noqa: PLC0415
    rows = [(math.inf if r[0] == "inf" else float(r[0]), float(r[1]), _medium(r[2]), *r[3:]) for r in lens["rows"]]
    fields = lens.get("fields_deg", [0.0, lens.get("field_deg", 0.0)])
    optic = prescription_optic(rows, epd=float(lens["epd"]), field_angles_deg=[float(f) for f in fields],
                               wavelengths_um=[float(w) for w in lens["wavelengths_um"]],
                               primary_um=float(lens["primary_um"]), stop=int(lens["stop"]))
    for k, d in lens.get("apertures", {}).items():
        optic.surfaces.surfaces[int(k)].aperture = RadialAperture(r_max=float(d) / 2.0)
    return optic


# --- the sweep ------------------------------------------------------------------------------------------------

def tolerance_job(inputs: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """One chunk of a Monte Carlo (an executor's procedure): ``lens`` (`optic_from_json`), ``tolerances``,
    ``trials`` (this chunk's), ``seed`` (this chunk's), and `build_tolerancing`'s keywords in ``options``. With
    ``measure`` (``"module:function"``, e.g. this module's `mtf_at_best_focus`, its keywords in
    ``measure_options``) the trials are `monte_carlo_measure`'s, ``options`` its keywords (``distribution``,
    ``test_wavelength_um``)."""
    t0 = time.perf_counter()
    optic = optic_from_json(inputs["lens"])
    opts = dict(inputs.get("options", {}))
    if inputs.get("measure"):
        fn = _resolve(inputs["measure"])
        mopts = dict(inputs.get("measure_options", {}))
        r = monte_carlo_measure(optic, inputs["tolerances"], int(inputs["trials"]), int(inputs["seed"]),
                                lambda o: fn(o, **mopts), **opts)
        return {"nominal": r["nominal"], "criteria": r["values"], "compensator": [],
                "seconds": time.perf_counter() - t0}
    if "fields" in opts:
        opts["fields"] = [tuple(f) for f in opts["fields"]]
    out = monte_carlo(optic, inputs["tolerances"], int(inputs["trials"]), int(inputs["seed"]), **opts)
    out["seconds"] = time.perf_counter() - t0
    return out


def _resolve(path: str) -> Any:
    import importlib  # noqa: PLC0415
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def chunk_seed(seed: int, k: int) -> int:
    """The seed of chunk ``k`` of a Monte Carlo seeded ``seed``: each chunk draws its own trials."""
    return int(np.random.SeedSequence([int(seed), int(k)]).generate_state(1)[0])


class ToleranceSweepSpec(SweepSpec):  # type: ignore[misc,valid-type]
    """A `flows.sweep.SweepSpec` of Monte Carlo tolerance analyses, one configuration each.

    A configuration is ``{"name": ..., "lens": {...} (`optic_from_json`), "tolerances": {...}, "trials": N,
    "seed": s, "chunk": n, "options": {...}}``, `build_tolerancing`'s keywords in ``options``; or with ``"measure"``
    and ``"measure_options"`` (`tolerance_job`), a Monte Carlo of that measure. Its jobs are
    ⌈N/n⌉ chunks, chunk k seeded `chunk_seed`(s, k). The merge stores the nominal, the mean and standard
    deviation of the criterion, the shares within 10 % and 20 % of the nominal, the trials and the core-seconds as
    metrics, and every trial's criterion and compensator setting as data; for a measure, the trials and seconds as
    metrics and, as data, the values with their nominal, mean, standard deviation and two-sigma ends (2.275 and
    97.725 percentiles), each per field for a measure per field.
    """

    name = "lens_tolerances"
    #: Core-seconds a trial takes here (a Cooke triplet, five fields, three wavelengths, every tolerance with
    #: surface irregularity, the back focus compensated): an estimate for the sweep's admission.
    trial_s = 8.0

    def chunks(self, config: Dict[str, Any]) -> int:
        return math.ceil(int(config["trials"]) / int(config["chunk"]))

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        return float(config.get("trial_s", self.trial_s)) * int(config["trials"])

    def jobs(self, config: Dict[str, Any], folder: Path, executor_kind: str) -> List[Any]:
        n, size = int(config["trials"]), int(config["chunk"])
        out = []
        for k in range(self.chunks(config)):
            trials = min(size, n - k * size)
            out.append(Job(PROCEDURE, {"lens": config["lens"], "tolerances": config["tolerances"], "trials": trials,
                                       "seed": chunk_seed(int(config["seed"]), k),
                                       "options": config.get("options", {}),
                                       "measure": config.get("measure"),
                                       "measure_options": config.get("measure_options", {})},
                           budget_s=float(config.get("trial_s", self.trial_s)) * trials, label=f"{config.get('name', 'tolerance')} {k}"))
        return out

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        from ray_tracing_shapely.optical_elements.imaging.tolerancing import share_within  # noqa: PLC0415
        values = [v for r in results for v in r["criteria"]]
        if config.get("measure"):
            a = np.asarray(values, dtype=float)
            stats = {"nominal": results[0]["nominal"], "mean": np.mean(a, axis=0).tolist(),
                     "std": np.std(a, axis=0, ddof=1).tolist(),
                     "two_sigma_low": np.percentile(a, 100.0 - 97.725, axis=0).tolist(),
                     "two_sigma_high": np.percentile(a, 97.725, axis=0).tolist()}
            return {"metrics": {"trials": len(values), "seconds": float(sum(r["seconds"] for r in results))},
                    "curves": {}, "data": {"criteria": values, **stats}}
        nominal = float(results[0]["nominal"])
        metrics = {"nominal": nominal, "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
                   "within_10": share_within(values, nominal, 0.10), "within_20": share_within(values, nominal, 0.20),
                   "trials": len(values), "seconds": float(sum(r["seconds"] for r in results))}
        focus = [v for r in results for v in r["compensator"]]
        return {"metrics": metrics, "curves": {}, "data": {"criteria": values, "compensator": focus}}


__all__ = ["BACK_FOCUS_LABEL", "BOOK_FIELDS", "BackFocusTolerancing", "COMPENSATORS", "DISTRIBUTIONS",
           "TOLERANCE_KEYS", "ToleranceSweepSpec", "as_built", "build_tolerancing", "chunk_seed", "compensated_rms",
           "criterion", "from_tolerance_set", "monte_carlo", "monte_carlo_measure", "mtf_at_best_focus",
           "optic_from_json", "rows_to_json", "sensitivity", "tolerance_job", "tolerance_places"]
