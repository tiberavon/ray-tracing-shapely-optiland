"""
Python-specific module: lens_design -- a lens from its specification: a thin construction, thickened, corrected and optimised in Optiland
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
Lens design: Sasián's method, in four steps
===============================================================================
*Introduction to Lens Design*, ch. 8: find a primary-aberration solution
from first-order optics and the structural aberration coefficients, then
optimise it with real rays. For a lens of two achromatic doublets:

1. **Construction** (`solve_two_doublets`). The first order fixes the groups'
   powers and separation (`optical_elements.imaging.two_group`). The four
   shape factors are solved so that the thin system meets the named targets,
   for example no spherical aberration, coma, astigmatism or distortion. When
   a condition depends on the layout rather than on the shapes (a Petzval
   lens's field, flattened by the coma of a doublet away from the stop),
   `separation_for` moves the separation to meet it, the focal length held.
2. **Thickening** (`thicken`). Each element and gap is as thin as its edge
   allows, and the focal length is restored.
3. **Thick-lens correction** (`seidel_resolve`). Optiland's Seidel sums of the
   thick lens are driven to the thin construction's values. The variables are
   the radii and the gap between the groups (within half to twice its value).
   The colour stays corrected and every edge positive. The image goes to
   paraxial focus. This step traces only paraxial rays: seconds.
4. **Optimisation** (`optimise_rms`). Real rays: the RMS spot over three fields
   and the wavelengths, with the focal length (and the total track, if
   specified) held and every edge positive. The image distance is a variable.
   About a minute.

A group whose targets include its "cemented" is thickened cemented: a thin air
space between steep surfaces would turn the marginal rays back by total
internal reflection.

`design_two_doublets` runs the four steps and returns the `Optic` and a
`DesignReport`. The report carries the specification, the construction and
its residuals, every step's first-order data, wave coefficients, RMS spot
and time, the final prescription with its glasses and their catalogue, RMS
spot against field, distortion and relative illumination. The report is
never a prescription alone.

**What is measured.** The RMS spot is polychromatic: every wavelength's rays,
about their common centroid, on the image plane. Relative illumination is
Optiland's, from the exit pupil's projected solid angle. No surface carries a
clear aperture, so it shows no vignetting. A lost ray makes the RMS spot NaN:
a spot of the rays that got through would flatter the lens.
===============================================================================
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging import (
    Structural, TwoGroup, achromat_powers, aplanatic_doublets, equal_groups, thin_doublet, thin_lens_curvatures)
from ray_tracing_shapely_optiland.imaging import (
    C_LINE_UM, D_LINE_UM, F_LINE_UM, glass_numbers, paraxial_summary, thickened_optic, wave_coefficients)

Glass = Tuple[str, str]


#: What a quality target measures (`QualityTarget.kind`), and whether its value must reach the limit or stay below it.
QUALITY_KINDS: Dict[str, str] = {
    "mtf": "at least",            # the MTF at ``frequency`` lp/mm, primary wavelength, diffraction (FFT)
    "strehl": "at least",         # the Strehl ratio, primary wavelength, diffraction (FFT)
    "rms_wavefront": "at most",   # the wavefront's RMS in waves, tilt removed, primary wavelength
    "ee80": "at most",            # the radius holding 80 % of the light, µm, geometric, all wavelengths
}
MTF_DIRECTIONS = ("T", "S", "both")


@dataclass(frozen=True)
class QualityTarget:
    """One image-quality requirement at one field (chapter 9; Table 17.2 for a sensor's).

    ``field`` is the normalised field (0 on axis, 1 at the edge); ``limit`` the value the reading must reach
    (``mtf``, ``strehl``) or stay below (``rms_wavefront``, ``ee80``), as `QUALITY_KINDS` says. ``frequency``
    (lp/mm) and ``direction`` (tangential, sagittal or both) are the MTF's only.
    """

    kind: str
    field: float
    limit: float
    frequency: Optional[float] = None
    direction: str = "both"

    def __post_init__(self) -> None:
        if self.kind not in QUALITY_KINDS:
            raise ValueError(f"a quality target's kind is one of {sorted(QUALITY_KINDS)}, got {self.kind!r}")
        if not 0.0 <= self.field <= 1.0:
            raise ValueError(f"a target's field is normalised, in [0, 1], got {self.field}")
        if self.kind == "mtf":
            if self.frequency is None or not self.frequency > 0.0:
                raise ValueError("an MTF target needs a positive frequency, lp/mm")
            if self.direction not in MTF_DIRECTIONS:
                raise ValueError(f"an MTF target's direction is one of {MTF_DIRECTIONS}, got {self.direction!r}")
        elif self.frequency is not None:
            raise ValueError(f"only an MTF target has a frequency, not a {self.kind} target")
        if self.kind in ("mtf", "strehl") and not 0.0 < self.limit <= 1.0:
            raise ValueError(f"a {self.kind} limit is in (0, 1], got {self.limit}")
        if self.kind in ("rms_wavefront", "ee80") and not self.limit > 0.0:
            raise ValueError(f"a {self.kind} limit is positive, got {self.limit}")

    def words(self) -> str:
        """The target as a phrase: ``MTF (T, S) ≥ 0.5 at 30 lp/mm, field 0.7``."""
        what = {"mtf": f"MTF ({'T, S' if self.direction == 'both' else self.direction})",
                "strehl": "Strehl ratio", "rms_wavefront": "RMS wavefront (waves)", "ee80": "80 % radius (µm)"}
        sign = "≥" if QUALITY_KINDS[self.kind] == "at least" else "≤"
        at = f" at {self.frequency:g} lp/mm" if self.kind == "mtf" else ""
        return f"{what[self.kind]} {sign} {self.limit:g}{at}, field {self.field:g}"


@dataclass(frozen=True)
class Specification:
    """What a lens must do: focal length, F-number, half field, wavelengths, and optionally its length, the
    image quality it must give (`QualityTarget`s) and the light it receives (``gate``: a core
    `analysis.plane_light.Gate`, the light a nonimaging optic hands over at the image plane, the lens held
    backwards; `C-LIGHT-04`)."""

    name: str
    focal_length: float
    f_number: float
    half_field_deg: float
    wavelengths_um: Tuple[float, ...] = (F_LINE_UM, D_LINE_UM, C_LINE_UM)
    primary_um: float = D_LINE_UM
    total_track: Optional[float] = None
    quality: Tuple[QualityTarget, ...] = ()
    gate: Optional[Any] = None

    @property
    def epd(self) -> float:
        return self.focal_length / self.f_number


def specification_from_gate(name: str, gate: Any, beam_half_angle_deg: float, **kwargs: Any) -> Specification:
    """The lens a gate asks for, held backwards (the target at infinity its object, the gate its image): F-number
    1 / (2 n sin θ), half field β, focal length R / tan β (`C-LIGHT-04`); ``kwargs`` the other fields."""
    return Specification(name, gate.focal_length(beam_half_angle_deg), gate.f_number, float(beam_half_angle_deg),
                         gate=gate, **kwargs)


# --- 1. construction ----------------------------------------------------------------------------------------

#: A target of the thin solve: the residual it drives to zero, from (system, group A's, group B's, curvatures).
Target = Callable[[Structural, Structural, Structural, Sequence[float]], float]

TARGETS: Dict[str, Target] = {
    "spherical": lambda s, a, b, c: s.sigma_I,
    "coma": lambda s, a, b, c: s.sigma_II,
    "astigmatism": lambda s, a, b, c: s.sigma_III,
    "distortion": lambda s, a, b, c: s.sigma_V,
    # W222 = −⅘ W220P, the least mean square spot (§4.7): σ_III = −(2/5) σ_IV.
    "flattened field": lambda s, a, b, c: s.sigma_III + 0.4 * s.sigma_IV,
    "A spherical": lambda s, a, b, c: a.sigma_I,
    "B spherical": lambda s, a, b, c: b.sigma_I,
    "A coma": lambda s, a, b, c: a.sigma_II,
    "B coma": lambda s, a, b, c: b.sigma_II,
    # A cemented doublet: the first element's back curvature is the second's front, here relative to 1/f_A.
    "A cemented": lambda s, a, b, c: (c[1] - c[2]) / max(abs(c[0]), abs(c[1]), 1e-12),
    "B cemented": lambda s, a, b, c: (c[5] - c[6]) / max(abs(c[4]), abs(c[5]), 1e-12),
}


@dataclass
class Construction:
    """A thin two-doublet construction: the groups, the glasses, the solved shapes and what they give."""

    groups: TwoGroup
    glasses: Tuple[Glass, Glass, Glass, Glass]
    targets: Tuple[str, ...]
    shapes: Tuple[float, float, float, float]
    structural: Structural
    residuals: Dict[str, float]
    curvatures: Tuple[float, ...]
    numbers: Dict[str, Dict[str, float]]

    def wave_coefficients(self, wavelength_um: float) -> Dict[str, float]:
        """The thin system's wave coefficients, in waves (book sign)."""
        g = self.groups
        sums = self.structural.seidel_sums(y_p=g.epd / 2.0, phi=1.0 / g.f, K=g.K)
        return sums.wave_coefficients(wavelength_um)


TIES = ("copy", "mirror")


def solve_two_doublets(groups: TwoGroup, glasses: Sequence[Glass], targets: Sequence[str],
                       x0: Optional[Sequence[float]] = None, also: Sequence[str] = (),
                       tie: Optional[str] = None) -> Construction:
    """The four shape factors of two thin achromatic doublets that meet ``targets`` (names of `TARGETS`).

    Args:
        groups: the first order (powers, separation, pupil, field, stop).
        glasses: four ``(name, catalog)``: group A's two elements, then group B's, each in order.
        targets: four or fewer residuals to drive to zero, by name; two or fewer with a ``tie``.
        x0: the starting shapes, four (two with a ``tie``: group A's); by default each doublet's aplanatic
            solution of least bending, where it has one. Where the targets have several solutions, the start
            picks one.
        also: more names of `TARGETS`, evaluated at the solution and reported with the residuals, not solved.
        tie: group B's shapes from group A's: "copy", the same doublet (glasses in the same order, X₃ = X₁,
            X₄ = X₂); "mirror", the same doublet turned round (glasses in reverse order, X₃ = −X₂, X₄ = −X₁),
            the second half of a lens symmetric about its stop.

    Raises:
        ValueError: an unknown target or tie, not four glasses, glasses that do not match the tie, or more
            targets than free shapes.
    """
    from scipy.optimize import least_squares  # noqa: PLC0415

    if len(glasses) != 4:
        raise ValueError("four glasses: two per doublet")
    unknown = [t for t in (*targets, *also) if t not in TARGETS]
    if unknown:
        raise ValueError(f"unknown targets {unknown}; known: {sorted(TARGETS)}")
    if tie is not None and tie not in TIES:
        raise ValueError(f"unknown tie {tie!r}; known: {TIES}")
    if tie == "copy" and tuple(glasses[2:]) != tuple(glasses[:2]):
        raise ValueError("a copied doublet has group A's glasses in the same order")
    if tie == "mirror" and tuple(glasses[2:]) != tuple(glasses[1::-1]):
        raise ValueError("a mirrored doublet has group A's glasses in reverse order")
    free = 2 if tie else 4
    if len(targets) > free:
        raise ValueError(f"{len(targets)} targets for {free} free shapes")
    numbers = {name: glass_numbers(name, catalog) for name, catalog in glasses}
    n = [numbers[name]["n_d"] for name, _ in glasses]
    v = [numbers[name]["v_d"] for name, _ in glasses]
    YA, YB = groups.conjugate_factors()
    rhoA, rhoB = achromat_powers(1.0 / groups.fA, v[0], v[1]), achromat_powers(1.0 / groups.fB, v[2], v[3])

    def shapes(x: Sequence[float]) -> Tuple[float, float, float, float]:
        if tie == "copy":
            return x[0], x[1], x[0], x[1]
        if tie == "mirror":
            return x[0], x[1], -x[1], -x[0]
        return x[0], x[1], x[2], x[3]

    def parts(x: Sequence[float]) -> Tuple[Structural, Structural, Structural, Tuple[float, ...]]:
        x = shapes(x)
        sA = thin_doublet(n[0], v[0], x[0], n[1], v[1], x[1], YA)
        sB = thin_doublet(n[2], v[2], x[2], n[3], v[3], x[3], YB)
        curv = (*thin_lens_curvatures(rhoA[0], n[0], x[0]), *thin_lens_curvatures(rhoA[1], n[1], x[1]),
                *thin_lens_curvatures(rhoB[0], n[2], x[2]), *thin_lens_curvatures(rhoB[1], n[3], x[3]))
        return groups.combine(sA, sB), sA, sB, curv

    def residuals(x: Sequence[float]) -> List[float]:
        s, a, b, c = parts(x)
        return [TARGETS[t](s, a, b, c) for t in targets]

    if x0 is None:
        start = []
        for i, Y in ((0, YA), (2, YB)):
            sol = aplanatic_doublets(n[i], v[i], n[i + 1], v[i + 1], Y)
            start += [sol[0].X1, sol[0].X2] if sol else [0.0, 0.0]
        x0 = start[:free]
    if len(x0) != free:
        raise ValueError(f"x0: {free} shapes, got {len(x0)}")
    fit = least_squares(residuals, np.asarray(x0, dtype=float), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    s, a, b, curv = parts(fit.x)
    return Construction(groups=groups, glasses=tuple(glasses), targets=tuple(targets),
                        shapes=tuple(float(x) for x in shapes(fit.x)), structural=s,
                        residuals={t: float(TARGETS[t](s, a, b, curv)) for t in (*targets, *also)}, curvatures=curv,
                        numbers=numbers)


def separation_for(f: float, fA: Optional[float], glasses: Sequence[Glass], targets: Sequence[str], *, epd: float,
                   half_field: float, bracket: Tuple[float, float], stop: int = 0,
                   condition: str = "flattened field", x0: Optional[Sequence[float]] = None,
                   tie: Optional[str] = None, stop_at: Optional[Callable[[TwoGroup], float]] = None) -> TwoGroup:
    """The groups with the separation at which the construction also meets ``condition``, the focal length held.

    Group B's focal length follows the separation: 1/f = 1/f_A + 1/f_B − d/(f_A f_B). With ``fA`` None the two
    groups are equal and both follow it (`equal_groups`). At each separation the shapes are solved for
    ``targets`` (from ``x0``, which picks the root; ``tie`` as in `solve_two_doublets`); the separation is the
    root of the condition (a name of `TARGETS`) in ``bracket``, by Brent's method.

    ``stop_at``, if given, places the stop for each separation: a function of the groups (its stop at group
    ``stop``) giving `TwoGroup.stop_at`; for example the middle of the gap, ``lambda g: g.d / 2``, or the
    telecentric stop, ``lambda g: g.telecentric_stop().stop_at``.
    """
    def groups(d: float) -> TwoGroup:
        a = equal_groups(f, d) if fA is None else fA
        fB = a if fA is None else (1.0 - d / fA) / (1.0 / f - 1.0 / fA)
        g = TwoGroup(a, fB, d, epd=epd, half_field=half_field, stop=stop)
        return g if stop_at is None else replace(g, stop_at=stop_at(g))

    return solve_layout(groups, glasses, targets, bracket=bracket, condition=condition, x0=x0, tie=tie)


def solve_layout(groups_of: Callable[[float], TwoGroup], glasses: Sequence[Glass], targets: Sequence[str], *,
                 bracket: Tuple[float, float], condition: str, x0: Optional[Sequence[float]] = None,
                 tie: Optional[str] = None) -> TwoGroup:
    """The layout of a one-parameter family at which the construction also meets ``condition``.

    ``groups_of(p)`` gives the layout for the parameter p (a separation, a group's focal length, ...); at each p
    the shapes are solved for ``targets`` (``x0``, ``tie`` as in `solve_two_doublets`), and p is the root of the
    condition (a name of `TARGETS`) in ``bracket``, by Brent's method.

    Raises:
        ValueError: the condition does not change sign over ``bracket``.
    """
    from scipy.optimize import brentq  # noqa: PLC0415

    def residual(p: float) -> float:
        return solve_two_doublets(groups_of(p), glasses, targets, x0=x0, also=[condition], tie=tie).residuals[condition]

    lo, hi = residual(bracket[0]), residual(bracket[1])
    if lo * hi > 0:
        raise ValueError(f"{condition} has the same sign at both ends of {bracket}: {lo:.3g}, {hi:.3g}")
    return groups_of(brentq(residual, *bracket, xtol=1e-9))


# --- 2. thickening ------------------------------------------------------------------------------------------

def semi_diameters(groups: TwoGroup, margin: float = 1.05) -> List[float]:
    """Each element's semi-diameter: the marginal plus the chief ray's height at its group, with a margin."""
    heights = [abs(y) + abs(yb) for (y, _), (yb, _) in zip(groups.marginal(), groups.chief())]
    return [margin * h for h in heights for _ in range(2)]


def thicken(c: Construction, spec: Specification, **kwargs: Any) -> Any:
    """The construction as a thick `Optic` (`imaging.thickened_optic`): the groups ``d`` apart at their vertices.

    A group whose targets include its "cemented" is cemented (one surface at its two inner curvatures' mean):
    a thin air space between two steep surfaces would turn the marginal rays back by total internal reflection.
    """
    g = c.groups
    tied = len(c.targets) <= 2 and c.shapes[2:] in ((c.shapes[0], c.shapes[1]), (-c.shapes[1], -c.shapes[0]))
    cemented = ["A cemented" in c.targets, "B cemented" in c.targets or ("A cemented" in c.targets and tied)]
    s = g.stop_position
    stop: Dict[str, Any] = {}
    if s < 0.0:
        stop["stop_before"] = -s                     # a stop surface in front of the lens
    elif 0.0 < s < g.d:
        stop["stop_in_gap"] = (1, s / g.d)           # a stop surface in the gap between the groups
    else:
        stop["stop"] = 1 if s == 0.0 else (4 if cemented[0] else 5)
    return thickened_optic(list(c.curvatures), list(c.glasses), focal_length=spec.focal_length, epd=spec.epd,
                           field_angles_deg=[0.0, 0.7 * spec.half_field_deg, spec.half_field_deg],
                           wavelengths_um=list(spec.wavelengths_um), primary_um=spec.primary_um,
                           semi_diameter=kwargs.pop("semi_diameter", semi_diameters(g)),
                           air_gaps=[0.0 if cemented[0] else None, g.d, 0.0 if cemented[1] else None],
                           **stop, **kwargs)


# --- measures -----------------------------------------------------------------------------------------------

def rms_spot(optic: Any, Hy: float, wavelengths_um: Optional[Sequence[float]] = None, rings: int = 8) -> float:
    """The polychromatic RMS spot radius on the image plane, mm: all wavelengths' rays about their centroid.

    NaN when any ray is lost: a spot of the rays that got through would look better than the lens is.
    """
    import optiland.backend as be  # noqa: PLC0415
    waves = [w.value for w in optic.wavelengths] if wavelengths_um is None else list(wavelengths_um)
    xs, ys = [], []
    for w in waves:
        rays = optic.trace(0.0, float(Hy), float(w), rings, "hexapolar")
        xs.append(np.ravel(be.to_numpy(rays.x)))
        ys.append(np.ravel(be.to_numpy(rays.y)))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not (np.isfinite(x) & np.isfinite(y)).all():
        return math.nan   # a lost ray (a surface missed, or crossing its neighbour): no spot to measure
    return float(np.sqrt(np.mean((x - x.mean()) ** 2 + (y - y.mean()) ** 2)))


def distortion_percent(optic: Any, half_field_deg: float) -> float:
    """The chief ray's height at the full field against f·tan θ, at the primary wavelength, %; 0 for a lens with
    no field (on axis only), which has no distortion."""
    import optiland.backend as be  # noqa: PLC0415
    if half_field_deg == 0.0:
        return 0.0
    rays = optic.trace(0.0, 1.0, float(optic.primary_wavelength), 1, "hexapolar")
    y = float(np.ravel(be.to_numpy(rays.y))[0])
    ideal = paraxial_summary(optic)["efl"] * math.tan(math.radians(half_field_deg))
    return 100.0 * (y / ideal - 1.0)


def relative_illumination(optic: Any, num_fields: int = 5) -> List[Tuple[float, float]]:
    """(normalised field, relative illumination) at the primary wavelength, by Optiland's analysis."""
    from optiland.analysis import RelativeIllumination  # noqa: PLC0415
    import optiland.backend as be  # noqa: PLC0415
    ri = RelativeIllumination(optic, wavelengths="primary", num_fields=num_fields, num_pupil=24)
    H = np.ravel(be.to_numpy(ri.data["Hy"]))
    values = np.ravel(be.to_numpy(ri.data["relative_illumination"][0]))
    return [(float(h), float(r)) for h, r in zip(H, values)]


def surface_listing(optic: Any) -> List[Dict[str, Any]]:
    """The lens's listing, surface by surface as a report prints it: radius, thickness after, the medium after (by
    name), stop. The lens's record is `lens_prescription.prescription_of`."""
    import optiland.backend as be  # noqa: PLC0415
    radii = np.ravel(be.to_numpy(optic.surfaces.radii))
    z = np.ravel(be.to_numpy(optic.surfaces.positions))
    stop = optic.surfaces.stop_index
    rows = []
    for k in range(1, optic.surfaces.num_surfaces - 1):
        m = optic.surfaces[k].material_post
        name = "air" if _is_air(m) else getattr(m, "name", None) or type(m).__name__
        catalog = None if _is_air(m) else getattr(m, "_catalog", None)
        rows.append({"surface": k, "radius": float(radii[k]), "thickness": float(z[k + 1] - z[k]),
                     "medium": f"{name} ({catalog})" if catalog else str(name), "stop": k == stop})
    return rows


# --- 3. thick-lens correction -------------------------------------------------------------------------------

_SEIDEL_WAVE_FACTOR = {1: 1 / 8, 2: 1 / 2, 3: 1 / 2, 4: 1 / 4, 5: 1 / 2}


def _is_air(material: Any) -> bool:
    # Air by its index at 0.55 µm; a material with no data there (an infrared one held at its band) is not air.
    import optiland.backend as be  # noqa: PLC0415
    try:
        return abs(float(np.ravel(be.to_numpy(material.n(0.55)))[0]) - 1.0) < 1e-3
    except ValueError:
        return False


def _lens_surfaces(optic: Any) -> List[int]:
    # The surfaces with glass on either side: a stop surface of its own (air on both sides) has no radius to free.
    return [k for k in range(1, optic.surfaces.num_surfaces - 1)
            if not (_is_air(optic.surfaces[k - 1].material_post) and _is_air(optic.surfaces[k].material_post))]


def _gap_surfaces(optic: Any, min_gap: float = 1.0) -> List[int]:
    # The gaps between groups: an air space of at least ``min_gap`` between two glasses (a doublet's own gap,
    # thinner, stays as thickened).
    import optiland.backend as be  # noqa: PLC0415
    z = np.ravel(be.to_numpy(optic.surfaces.positions))
    out = []
    for k in range(2, optic.surfaces.num_surfaces - 2):
        if _is_air(optic.surfaces[k].material_post) and not _is_air(optic.surfaces[k - 1].material_post) \
                and z[k + 1] - z[k] >= min_gap:
            out.append(k)
    return out


def _glass_surfaces(optic: Any) -> List[int]:
    # The surfaces followed by glass: their thickness is an element's centre thickness.
    return [k for k in range(1, optic.surfaces.num_surfaces - 2) if not _is_air(optic.surfaces[k].material_post)]


def _add_gap(problem: Any, optic: Any, k: int) -> None:
    # A gap between groups varies within half to twice its first-order value: the layout was chosen before the
    # shapes, and the solver is not to undo it (unbounded, a gap once ran to 35 times its value). The bounds
    # hold because the solves use 'trf': Optiland's default, 'lm', ignores them.
    import optiland.backend as be  # noqa: PLC0415
    z = np.ravel(be.to_numpy(optic.surfaces.positions))
    t = float(z[k + 1] - z[k])
    problem.add_variable(optic, "thickness", surface_number=k, min_val=0.5 * t, max_val=2.0 * t)


#: The least edge kept, in glass and in air (mm), at the real rays' height.
MIN_EDGE_GLASS, MIN_EDGE_AIR = 1.0, 0.1
#: How the edges are kept: ``hard``, at the real rays' height, as constraints the solve cannot cross (Optiland's
#: ``dls``); ``soft``, at Optiland's own height (the paraxial |y| + |ȳ|), as weighted operands any least-squares
#: method takes, which the solve can trade away.
EDGES = ("hard", "soft")
#: How many times a hard solve is run again from where it ended, the heights measured anew.
EDGE_ROUNDS = 3


def real_semi_diameters(optic: Any, margin: float = 1.02) -> List[float]:
    """Each surface's highest real ray times ``margin`` (the 2D section's rays: 21 field heights, the pupil's
    edges and centre, the lens's vignetting, at the primary wavelength). Optiland sizes a surface from the
    paraxial |y| + |ȳ| instead; a real ray far from the stop stands higher, and a vignetted one lower."""
    from .lens_section import _heights, _primary  # noqa: PLC0415
    return [float(t) * margin for t in _heights(optic, _primary(optic))]


def set_real_semi_diameters(optic: Any, margin: float = 1.02) -> List[float]:
    """Give every surface its real rays' height as its semi-aperture, where an edge is measured.

    Optiland's semi-aperture sizes the surface and does not clip a ray, and it is not computed again during a
    solve, so the edges are held at these heights until they are set again."""
    semis = real_semi_diameters(optic, margin)
    for k in range(1, optic.surfaces.num_surfaces - 1):
        if semis[k] > 0.0:
            optic.surfaces[k].set_semi_aperture(r_max=semis[k])
    return semis


#: A gap's edge is measured no higher than this share of its faces' smaller radius: a sphere has no sag beyond it.
REACH = 0.999


def cap_to_reach(optic: Any) -> List[int]:
    """Lower the semi-apertures where an edge would be measured beyond a face's reach; the surfaces lowered.

    Optiland measures a gap's edge at the larger of its two surfaces' semi-apertures, on both faces. A face of
    radius R has no sag above |R|: where the rays stand higher than a face of the gap can reach, the edge there is
    not a number, and the solve cannot start. Such a lens cannot be made as it is traced; the surfaces are
    named, and the edge held at `REACH` times the smaller |R|."""
    capped = set()
    s = optic.surfaces
    for k in range(1, s.num_surfaces - 2):
        radii = [abs(float(np.ravel(np.asarray(s[j].geometry.radius, dtype=float))[0])) for j in (k, k + 1)]
        reach = REACH * min(radii)
        for j in (k, k + 1):
            if math.isfinite(reach) and float(np.ravel(np.asarray(s[j].semi_aperture, dtype=float))[0]) > reach:
                s[j].set_semi_aperture(r_max=reach)
                capped.add(j)
    return sorted(capped)


def least_edges(optic: Any) -> Dict[str, float]:
    """The thinnest edge in glass and in air (mm), at the surfaces' semi-apertures as set."""
    from optiland.optimization.operand.lens import LensOperand  # noqa: PLC0415
    out = {"glass": math.inf, "air": math.inf}
    for k in range(1, optic.surfaces.num_surfaces - 2):
        e = float(np.ravel(np.asarray(LensOperand.edge_thickness(optic, k), dtype=float))[0])
        key = "air" if _is_air(optic.surfaces[k].material_post) else "glass"
        out[key] = min(out[key], e)
    return out


def _edges_hold(optic: Any, tol: float = 1e-6) -> bool:
    least = least_edges(optic)
    return least["glass"] >= MIN_EDGE_GLASS - tol and least["air"] >= MIN_EDGE_AIR - tol


def _hold_edges(problem: Any, optic: Any, edges: str, *, weight: float = 10.0) -> None:
    # Every element and every air space keeps an edge at its real rays' height: freed radii otherwise close a
    # doublet's thin air space before its edge, or thin an element past nothing, and the marginal rays are lost.
    if edges not in EDGES:
        raise ValueError(f"edges is one of {', '.join(EDGES)}, got {edges!r}")
    if edges == "hard":
        set_real_semi_diameters(optic)
        cap_to_reach(optic)
        problem.add_physical_constraints(optic, min_edge_glass=MIN_EDGE_GLASS, min_edge_air=MIN_EDGE_AIR,
                                         mode="constraint")
        return
    # Soft keeps the heights Optiland gave: measured at the real rays' height, a soft limit made the reverse
    # telephoto's spot two to three times worse, and still could not hold an edge.
    for k in range(1, optic.surfaces.num_surfaces - 2):
        least = MIN_EDGE_AIR if _is_air(optic.surfaces[k].material_post) else MIN_EDGE_GLASS
        problem.add_operand("edge_thickness", min_val=least, weight=weight,
                            input_data={"optic": optic, "surface_number": k})


def _solve(build: Callable[[], Any], optic: Any, edges: str, *, method: str, maxiter: int,
           tol: float) -> Dict[str, float]:
    """Build the problem and solve it; with hard edges by ``dls``, again from where it ended while the edges,
    measured at the rays' new heights, do not hold (at most `EDGE_ROUNDS`). The time, the evaluations, the
    cost, the rounds, the least edges at the end (at the heights they were held at), and the surfaces whose
    rays stand beyond a face's reach (`cap_to_reach`)."""
    from optiland.optimization import LeastSquares  # noqa: PLC0415
    t0, evaluations, rounds, capped = time.perf_counter(), 0.0, 0, []
    result = None
    for rounds in range(1, (EDGE_ROUNDS if edges == "hard" else 1) + 1):
        problem = build()
        _hold_edges(problem, optic, edges)
        if edges == "hard":
            # dls counts every residual evaluation, the Jacobian's columns too
            budget = maxiter * (len(problem.variables) + 1)
            result = LeastSquares(problem).optimize(maxiter=budget, tol=tol, method_choice="dls")
        else:
            result = LeastSquares(problem).optimize(maxiter=maxiter, tol=tol, method_choice=method)
        evaluations += float(getattr(result, "nfev", math.nan))
        if edges != "hard":
            break
        set_real_semi_diameters(optic)
        capped = cap_to_reach(optic)
        if not capped and _edges_hold(optic):
            break
    least = least_edges(optic)
    return {"seconds": time.perf_counter() - t0, "evaluations": evaluations,
            "cost": float(getattr(result, "cost", math.nan)), "rounds": float(rounds),
            "least_edge_glass": least["glass"], "least_edge_air": least["air"],
            "beyond_reach": ", ".join(str(k) for k in capped) or "none"}


def seidel_resolve(optic: Any, spec: Specification, targets_waves: Dict[str, float], *,
                   maxiter: int = 600, edges: str = "soft") -> Dict[str, float]:
    """Drive the thick lens's Seidel sums to ``targets_waves`` (W040, W131, W222, W220P, W311, book sign).

    The variables are every radius and the gaps between groups; the focal length is held, and the axial and
    lateral colour stay at zero. Every edge is kept (`MIN_EDGE_GLASS` in glass, `MIN_EDGE_AIR` in air, at the real
    rays' height), ``edges`` deciding how (`EDGES`). The image then goes to paraxial focus. Returns the time, the
    evaluations, the cost, the rounds and the least edges.
    """
    from optiland.optimization import OptimizationProblem  # noqa: PLC0415
    lam = spec.primary_um * 1e-3

    def build() -> Any:
        problem = OptimizationProblem()
        for k in _lens_surfaces(optic):
            problem.add_variable(optic, "radius", surface_number=k)
        for k in _gap_surfaces(optic):
            _add_gap(problem, optic, k)
        problem.add_operand("f2", target=spec.focal_length, weight=10.0, input_data={"optic": optic})
        terms = {"W040": 1, "W131": 2, "W222": 3, "W220P": 4, "W311": 5}
        for key, number in terms.items():
            # Optiland's S is the book's negated: target −W·λ/factor.
            target = -targets_waves.get(key, 0.0) * lam / _SEIDEL_WAVE_FACTOR[number]
            problem.add_operand("seidel", target=target, weight=_SEIDEL_WAVE_FACTOR[number] / lam,
                                input_data={"optic": optic, "seidel_number": number})
        # The colour the thin construction corrected stays corrected: with every radius free it would not.
        for name in ("LchC_sum", "TchC_sum"):
            problem.add_operand(name, target=0.0, weight=1.0 / lam, input_data={"optic": optic})
        return problem

    out = _solve(build, optic, edges, method="trf", maxiter=maxiter, tol=1e-10)
    optic.updater.image_solve()
    return out


# --- 4. optimisation ----------------------------------------------------------------------------------------

def _rms_problem(optic: Any, spec: Specification, *, fields: Sequence[float], rings: int, distortion_weight: float,
                 field_weights: Optional[Sequence[float]], wavelength_weights: Optional[Sequence[float]],
                 thicknesses: bool = False) -> Callable[[], Any]:
    from optiland.optimization import OptimizationProblem  # noqa: PLC0415
    n = optic.surfaces.num_surfaces
    weights = [1.0] * len(fields) if field_weights is None else [float(x) for x in field_weights]
    if len(weights) != len(fields):
        raise ValueError("one weight per field")
    colours = [1.0] * len(spec.wavelengths_um) if wavelength_weights is None else [float(x) for x in wavelength_weights]
    if len(colours) != len(spec.wavelengths_um):
        raise ValueError(f"one weight per wavelength ({len(spec.wavelengths_um)}), got {len(colours)}")

    def build() -> Any:
        problem = OptimizationProblem()
        for k in _lens_surfaces(optic):
            problem.add_variable(optic, "radius", surface_number=k)
        for k in _gap_surfaces(optic):
            _add_gap(problem, optic, k)
        if thicknesses:
            for k in _glass_surfaces(optic):
                _add_gap(problem, optic, k)
        problem.add_variable(optic, "thickness", surface_number=n - 2, min_val=1.0, max_val=10 * spec.focal_length)
        problem.add_operand("f2", target=spec.focal_length, weight=10.0, input_data={"optic": optic})
        if spec.total_track is not None:
            problem.add_operand("total_track", target=spec.total_track, weight=10.0, input_data={"optic": optic})
        if distortion_weight > 0:
            problem.add_operand("seidel", target=0.0, weight=distortion_weight / (spec.primary_um * 1e-3),
                                input_data={"optic": optic, "seidel_number": 5})
        for Hy, fw in zip(fields, weights):
            for w, ww in zip(spec.wavelengths_um, colours):
                if fw * ww == 0.0:
                    continue
                problem.add_operand("rms_spot_size", target=0.0, weight=fw * ww,
                                    input_data={"optic": optic, "surface_number": -1, "Hx": 0.0, "Hy": float(Hy),
                                                "num_rays": rings, "wavelength": float(w),
                                                "distribution": "hexapolar"})
        return problem

    return build


def optimise_rms(optic: Any, spec: Specification, *, fields: Sequence[float] = (0.0, 0.7, 1.0), rings: int = 3,
                 maxiter: int = 400, distortion_weight: float = 0.0, method: str = "lm",
                 field_weights: Optional[Sequence[float]] = None, edges: str = "soft",
                 wavelength_weights: Optional[Sequence[float]] = None, thicknesses: bool = False) -> Dict[str, float]:
    """Minimise the RMS spot over ``fields`` (normalised) and every wavelength, with real rays.

    The variables are every radius, the gaps between groups and the image distance. The focal length is held,
    and the total track when the specification gives one; every edge is kept, ``edges`` deciding how (`EDGES`:
    hard solves by Optiland's ``dls`` whatever ``method`` says). ``distortion_weight`` > 0 also holds S_V near
    zero. ``field_weights``: one per field (default all 1), for a lens that puts its centre first.
    ``wavelength_weights``: one per wavelength of the specification (default all 1), for example the eye's
    (`ray_tracing_shapely.optical_elements.imaging.spectral_weights`); a spot's weight is its field's times its
    wavelength's. ``thicknesses``: the glass thicknesses vary too, within half to twice their value (the edges
    keep them buildable), as Sasián's §11.5 adjusts them when a lens is re-aimed. ``method``: Optiland's
    least-squares method for soft edges. The default, 'lm', ignores bounds
    (the focal length and track operands hold the layout here); 'trf' keeps them, but on these lenses stopped
    within a second, at four times the telephoto's spot. `merit_by_categories` reads the same merit function
    by the categories of Sasián's eq. 11.2.
    """
    build = _rms_problem(optic, spec, fields=fields, rings=rings, distortion_weight=distortion_weight,
                         field_weights=field_weights, wavelength_weights=wavelength_weights, thicknesses=thicknesses)
    return _solve(build, optic, edges, method=method, maxiter=maxiter, tol=1e-7)


#: Which category of Sasián's eq. 11.2 each of `optimise_rms`'s operands belongs to.
OPERAND_CATEGORIES = {"rms_spot_size": "image quality", "edge_thickness": "packaging", "seidel": "distortion",
                      "f2": "first order", "total_track": "first order"}


def merit_by_categories(optic: Any, spec: Specification, *, fields: Sequence[float] = (0.0, 0.7, 1.0),
                        rings: int = 3, distortion_weight: float = 0.0,
                        field_weights: Optional[Sequence[float]] = None,
                        wavelength_weights: Optional[Sequence[float]] = None,
                        category_weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """`optimise_rms`'s merit function (soft edges) on the lens as it is, by the categories of Sasián's eq. 11.2:
    image quality (the spots), packaging (the edges), distortion (S_V, when held) and first order (the focal
    length, the track). Each operand is a term: its weight and its miss (Optiland's residual over its weight).

    Returns:
        `ray_tracing_shapely.optical_elements.imaging.merit_by_category`'s answer, with ``"terms"``: each
        operand's category, kind, weight and miss.
    """
    from ray_tracing_shapely.optical_elements.imaging.sampling import MeritTerm, merit_by_category  # noqa: PLC0415
    build = _rms_problem(optic, spec, fields=fields, rings=rings, distortion_weight=distortion_weight,
                         field_weights=field_weights, wavelength_weights=wavelength_weights)
    problem = build()
    _hold_edges(problem, optic, "soft")
    terms = []
    for op in problem.operands:
        miss = float(np.ravel(np.asarray(op.delta(), dtype=float))[0])
        terms.append(MeritTerm(OPERAND_CATEGORIES.get(op.operand_type, op.operand_type), 0.0, miss,
                               float(op.weight), op.operand_type))
    out = merit_by_category(terms, category_weights)
    out["terms"] = [{"category": t.category, "kind": t.name, "weight": t.weight, "miss": t.value} for t in terms]
    return out


# --- the report ---------------------------------------------------------------------------------------------

@dataclass
class DesignReport:
    """Everything a design was made from and what it does: never a prescription alone."""

    spec: Specification
    construction: Dict[str, Any]
    steps: List[Dict[str, Any]] = field(default_factory=list)
    listing: List[Dict[str, Any]] = field(default_factory=list)
    rms_vs_field: List[Tuple[float, float]] = field(default_factory=list)
    distortion_percent: float = math.nan
    relative_illumination: List[Tuple[float, float]] = field(default_factory=list)
    glasses: List[str] = field(default_factory=list)
    quality: List[Dict[str, Any]] = field(default_factory=list)
    as_built: Dict[str, Any] = field(default_factory=dict)
    numbers: Dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        s = self.spec
        out = [f"## {s.name}", "",
               f"**Specification.** f′ = {s.focal_length:g} mm, F/{s.f_number:g}, ±{s.half_field_deg:g}°"
               + (f", total track {s.total_track:g} mm" if s.total_track else "")
               + f"; λ = {', '.join(f'{w * 1000:.1f}' for w in s.wavelengths_um)} nm.", "",
               "**Construction (thin).** " + ", ".join(f"{k} {v}" for k, v in self.construction.items()), "",
               "| Step | EFL | F/# | Track | W040 | W131 | W222 | W220 | W311 | RMS spot 0 / 0.7 / 1 (µm) | Time (s) |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for st in self.steps:
            W, p = st["waves"], st["paraxial"]
            out.append(f"| {st['step']} | {p['efl']:.3f} | {p['fno']:.3f} | {p['total_track']:.2f} | "
                       + " | ".join(f"{W[k]:.2f}" for k in ("W040", "W131", "W222", "W220", "W311"))
                       + f" | {' / '.join(f'{r * 1000:.1f}' for r in st['rms'])} | {st.get('seconds', 0.0):.1f} |")
        out += ["", "**Prescription** (mm).", "", "| Surface | Radius | Thickness | Medium after |", "|---|---|---|---|"]
        for r in self.listing:
            out.append(f"| {r['surface']}{' (stop)' if r['stop'] else ''} | {r['radius']:.4f} | {r['thickness']:.4f} "
                       f"| {r['medium']} |")
        out += ["", "**RMS spot against field** (polychromatic, about the centroid): "
                + ", ".join(f"{a:.2f}°: {r * 1000:.1f} µm" for a, r in self.rms_vs_field) + ".",
                f"**Distortion** at the full field: {self.distortion_percent:.2f} %.",
                "**Relative illumination** (Optiland's; no clear apertures: vignetting only by the factors vy): "
                + ", ".join(f"{h:.2f}: {r:.3f}" for h, r in self.relative_illumination) + ".",
                "**Glasses:** " + ", ".join(self.glasses) + "."]
        if self.quality:
            out += ["", "**Image quality** against the specification's targets (`lens_evaluation`).", "",
                    "| Target | Value | |", "|---|---|---|"]
            out += [f"| {q['target']} | {q['value']:.3g} | {'met' if q['ok'] else '**not met**'} |" for q in self.quality]
        if self.as_built:
            a = self.as_built
            out += ["", f"**As built** (Monte Carlo of {a['trials']} lenses, seed {a['seed']}, {a['distribution']} "
                    f"draws, {a['compensator']} compensating; `lens_tolerance`): "
                    + ", ".join(f"{k} ±{v:g}" for k, v in a["tolerances"].items()) + ".",
                    f"The criterion (mean RMS wavefront, waves): nominal {a['nominal']:.4f}, mean {a['mean']:.4f} "
                    f"± {a['mean_noise']:.4f}, σ {a['std']:.4f} ± {a['std_noise']:.4f}; "
                    f"{100 * a['yield']:.1f} % within {100 * a['loss']:g} % of the nominal."]
        return "\n".join(out)


def _snapshot(optic: Any, spec: Specification, step: str, **extra: float) -> Dict[str, Any]:
    return {"step": step, "paraxial": paraxial_summary(optic), "waves": wave_coefficients(optic),
            "rms": [rms_spot(optic, h) for h in (0.0, 0.7, 1.0)], **extra}


def _edge_words(edges: str) -> str:
    if edges == "hard":
        return (f"at least {MIN_EDGE_GLASS:g} mm in glass and {MIN_EDGE_AIR:g} mm in air at the real rays' height, "
                "hard (constraints, dls)")
    return (f"at least {MIN_EDGE_GLASS:g} mm in glass and {MIN_EDGE_AIR:g} mm in air at the paraxial height, "
            "soft (weighted operands)")


def _stop_words(g: TwoGroup) -> str:
    s = g.stop_position
    if s == 0.0:
        return "A"
    if s == g.d:
        return "B"
    return f"{-s:.2f} mm in front of A" if s < 0.0 else f"{s:.2f} mm behind A, between the groups"


def construct_two_doublets(spec: Specification, groups: TwoGroup, glasses: Sequence[Glass], targets: Sequence[str], *,
                           x0: Optional[Sequence[float]] = None, vignetting: Optional[Sequence[float]] = None,
                           tie: Optional[str] = None, edges: str = "soft") -> Tuple[Any, DesignReport]:
    """The first three steps for a lens of two achromatic doublets: the thin construction, thickened, its Seidel
    sums re-solved to the thin ones. The thick `Optic` and the report so far (`design_two_doublets` goes on).

    Arguments as for `design_two_doublets`.
    """
    c = solve_two_doublets(groups, glasses, targets, x0, tie=tie)
    thin_W = c.wave_coefficients(spec.primary_um)
    report = DesignReport(spec=spec, construction={
        "f_A": f"{groups.fA:.2f} mm", "f_B": f"{groups.fB:.2f} mm", "d": f"{groups.d:.2f} mm",
        "stop at": _stop_words(groups), "targets": "; ".join(c.targets) + (f" (B: {tie} of A)" if tie else ""),
        "shapes X": ", ".join(f"{x:.4f}" for x in c.shapes),
        "residuals": ", ".join(f"{k} {v:.1e}" for k, v in c.residuals.items()),
        "thin W (waves)": ", ".join(f"{k} {thin_W[k]:.2f}" for k in ("W040", "W131", "W222", "W220P", "W311"))})
    report.numbers = {"f_A": float(groups.fA), "f_B": float(groups.fB), "d": float(groups.d),
                      "shapes": [float(x) for x in c.shapes], "curvatures": [float(x) for x in c.curvatures],
                      "residuals": {k: float(v) for k, v in c.residuals.items()},
                      "thin_waves": {k: float(v) for k, v in thin_W.items()}}
    optic = thicken(c, spec)
    if vignetting is not None:
        if len(vignetting) != len(optic.fields.fields):
            raise ValueError(f"one vignetting factor per design field ({len(optic.fields.fields)})")
        for fld, vy in zip(optic.fields.fields, vignetting):
            fld.vy = float(vy)
        report.construction["vignetting vy"] = ", ".join(f"{v:g}" for v in vignetting)
    report.steps.append(_snapshot(optic, spec, "thickened"))
    timing = seidel_resolve(optic, spec, thin_W, edges=edges)
    report.steps.append(_snapshot(optic, spec, "Seidel re-solved", **timing))
    report.glasses = sorted({f"{name} ({catalog})" for name, catalog in glasses})
    report.construction["edges"] = _edge_words(edges)
    return optic, report


def finish_report(optic: Any, report: DesignReport) -> DesignReport:
    """The report's last part, from the lens as it is now: its prescription, the spot against field, distortion
    and relative illumination; the image-quality targets read, when the specification has any."""
    spec = report.spec
    report.listing = surface_listing(optic)
    angles = np.linspace(0.0, spec.half_field_deg, 5)
    report.rms_vs_field = [(float(a), rms_spot(optic, a / spec.half_field_deg if spec.half_field_deg else 0.0))
                           for a in angles]
    report.distortion_percent = distortion_percent(optic, spec.half_field_deg)
    report.relative_illumination = relative_illumination(optic)
    if spec.quality:
        from ray_tracing_shapely_optiland.lens_evaluation import evaluate  # noqa: PLC0415
        report.quality = evaluate(optic, spec)
    return report


def design_two_doublets(spec: Specification, groups: TwoGroup, glasses: Sequence[Glass], targets: Sequence[str], *,
                        maxiter: int = 400, distortion_weight: float = 0.0, method: str = "lm",
                        x0: Optional[Sequence[float]] = None,
                        vignetting: Optional[Sequence[float]] = None,
                        field_weights: Optional[Sequence[float]] = None,
                        tie: Optional[str] = None, edges: str = "soft") -> Tuple[Any, DesignReport]:
    """The four steps for a lens of two achromatic doublets; the optimised `Optic` and its report.

    ``tie`` as in `solve_two_doublets`: group B's shapes from group A's (the construction only; the later steps
    free every radius).

    ``edges``: how the re-solve and the optimiser keep every edge (`EDGES`): ``hard`` as constraints at the real
    rays' height (Optiland's ``dls``), ``soft`` as weighted operands at Optiland's paraxial height.

    ``vignetting``: Optiland's factor vy at the three design fields (0, 0.7 and 1 of the half field), which
    narrows the pupil there (to 1 − vy). ``field_weights``: the RMS spot's weight at those fields. A lens whose second group cannot pass the full field's beam (a Petzval
    lens) vignettes; without it, the rays that miss make the spot NaN.
    """
    optic, report = construct_two_doublets(spec, groups, glasses, targets, x0=x0, vignetting=vignetting, tie=tie,
                                           edges=edges)
    timing = optimise_rms(optic, spec, maxiter=maxiter, distortion_weight=distortion_weight, method=method,
                          field_weights=field_weights, edges=edges)
    if field_weights is not None:
        report.construction["field weights"] = ", ".join(f"{v:g}" for v in field_weights)
    report.steps.append(_snapshot(optic, spec, "optimised (RMS spot)", **timing))
    return optic, finish_report(optic, report)


__all__ = ["Construction", "DesignReport", "EDGES", "MIN_EDGE_AIR", "MIN_EDGE_GLASS", "MTF_DIRECTIONS",
           "QUALITY_KINDS", "QualityTarget", "REACH", "Specification",
           "TARGETS", "TIES", "cap_to_reach", "construct_two_doublets", "design_two_doublets",
           "OPERAND_CATEGORIES", "distortion_percent", "finish_report", "least_edges", "merit_by_categories",
           "optimise_rms", "surface_listing",
           "real_semi_diameters", "relative_illumination", "rms_spot", "seidel_resolve", "semi_diameters",
           "separation_for", "set_real_semi_diameters", "solve_layout", "solve_two_doublets", "specification_from_gate",
           "thicken"]
