"""
Python-specific module: nonimaging on light -- a 2D nonimaging design, revolved, traced in 3D and shaped on the light it delivers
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
PYTHON-SPECIFIC MODULE: a nonimaging optic designed on its light (`C-LIGHT-09`)
===============================================================================
A nonimaging design (a TIR cup, an RR lens, an RXI) is built in 2D from edge
rays. How much of an LED's light it then puts where it is wanted is known only
after the design is revolved and traced in 3D with the LED's package in place.
This module makes that one call, and shapes the design's numbers on it:

- `DomedChip`: the source as a Lambertian square chip under a solid
  half-ball dome, the two moved together along the axis (a bare chip with no
  dome). The axis is +y; the chip sits at the origin.
- `revolved(element, n)`: a library element revolved about the y axis, as the
  bridge's `components_3d` takes it.
- `trace_design(element, n, source, rays)`: the source and the element traced
  in 3D (Fresnel reflections included); `revolved_light` gives the light that
  leaves upwards as a core `PlaneLight` on the chip's plane, so a distance in
  a spot merit is measured from the chip, as `delivered_3d` measures it.
- `NonimagingOnLight(factory, variables, merit, source, ...)`: ``factory(scene,
  **values)`` builds any 2D element; the design is scaled to ``diameter_mm``
  if given (a library element scales exactly: every length, no angle), traced
  with ``rays`` (the design sample; the same rays for every trial, so trials
  differ by the design and not by the draw), and scored by a core `LightMerit`
  on the light that left, as a share of a stated reference light (the light
  leaving the package upwards, by default). `solve()` runs the core's
  `optimise_on_light` (never worse than the start) and reports the result
  with ``report_rays``, with a standard error for every share.

**Refused trials** (a hard limit, as `lenses_on_light`'s air): a design that
cannot be built (the factory, the export or the 3D solid raises) scores below
every one that can; a design whose outline comes nearer the package than
``clearance_mm`` beyond its dome (the cavity holds no dome) scores below every
design that clears it, the shortfall telling the search which way to go; so
does a design taller than ``max_height_mm``, or than the room a merit with
lenses after the design leaves it (`light_lenses.LensesAfter.room_mm`). The
result is checked again, and a design that breaks any is never returned.

**Lenses after the design.** The merit may be a `LensesAfter`: lenses kept
fixed above the chip, the light traced through them to its spots, so the
design is shaped on the light that comes through. `lens_parts` gives the same
lenses as revolved solids, and ``trace_design(..., after=)`` traces the whole
chain in 3D, reflections included, where the merit's sequential trace has
none.

**The field along the chain.** `field_job` traces the parts a configuration
describes (`chain_parts`: the package, the design, the lenses) with one seed's
rays and sums every piece of every ray on ring cells about the axis (the core's
`measured_field_3d`); `FieldSweepSpec` runs such groups as a sweep, one seed a
configuration, so a field gains rays by adding seeds.
===============================================================================
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

#: Air between the dome and the design, mm, beyond the dome's radius: the outside proposal's search kept 1.9 mm
#: from the centre of a 1.53 mm dome.
CLEARANCE = 0.37
#: The score of a design that breaks a limit: below every design that keeps it (a merit is a share, 0 to 1).
_BROKEN = -1.0e3


class NonimagingDesignError(ValueError):
    """A request that cannot describe a design on the light."""


def _scaled(element: Any, diameter_mm: Optional[float]) -> Any:
    """``element`` scaled about the origin to ``diameter_mm`` wide (its outline's), or as built (None)."""
    if diameter_mm is None:
        return element
    from ray_tracing_shapely.analysis.glass_overlap import glass_outline  # noqa: PLC0415

    outline = glass_outline(element)
    if outline is None or outline.is_empty:
        raise NonimagingDesignError("the design has no outline to scale")
    x0, _, x1, _ = outline.bounds
    element.scale(diameter_mm / (x1 - x0), {"x": 0.0, "y": 0.0})
    return element


@dataclass(frozen=True)
class DomedChip:
    """A Lambertian square chip at the origin, emitting along +y, under a solid half-ball dome.

    Attributes:
        side_mm: The chip's side.
        dome_radius_mm: The dome's radius; None for a bare chip.
        dome_n: The dome's index.
        shift_mm: Chip and dome moved together along the axis (minus: away from an optic above).
    """

    side_mm: float = 1.0
    dome_radius_mm: Optional[float] = 1.53
    dome_n: float = 1.41
    shift_mm: float = 0.0

    def __post_init__(self) -> None:
        if not self.side_mm > 0.0:
            raise NonimagingDesignError(f"side_mm must be positive, got {self.side_mm!r}")
        if self.dome_radius_mm is not None and not self.dome_radius_mm > self.side_mm / math.sqrt(2.0):
            raise NonimagingDesignError("the dome must cover the chip: dome_radius_mm > side_mm / √2")

    @property
    def radius_mm(self) -> float:
        """How far the package reaches from the axis's origin: the dome's radius, or the chip's half diagonal."""
        return self.dome_radius_mm if self.dome_radius_mm is not None else self.side_mm / math.sqrt(2.0)

    def components(self) -> List[Dict[str, Any]]:
        """The dome as a revolved solid (its flat face 0.02 mm behind the chip, so the rays start inside it)."""
        if self.dome_radius_mm is None:
            return []
        from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415
        from ray_tracing_shapely.optical_elements.lenses import SingletLens  # noqa: PLC0415

        r = self.dome_radius_mm
        dome = SingletLens(Scene(), radius_front=None, radius_back=-r, thickness=r + 0.02,
                           semi_diameter=r * (1.0 - 2e-4), n=self.dome_n, position=(0.0, -0.02 + self.shift_mm),
                           rotation=90.0)
        return [revolved(dome, self.dome_n, "dome")]

    def rays(self, count: int, seed: int = 1) -> Any:
        """``count`` rays of the chip, total power 1, as the bridge's `RaySet`."""
        from ray_tracing_shapely.analysis.common_setups import RaySet  # noqa: PLC0415

        g = np.random.default_rng(seed)
        s, f = np.sqrt(g.random(count)), 2.0 * np.pi * g.random(count)
        p = np.c_[(g.random(count) - 0.5) * self.side_mm, np.full(count, 1e-3 + self.shift_mm),
                  (g.random(count) - 0.5) * self.side_mm]
        d = np.c_[s * np.cos(f), np.sqrt(1.0 - s * s), s * np.sin(f)]
        return RaySet(p, d, np.full(count, 1.0 / count), 3, "chip", 1.0)


def revolved(element: Any, n: float, name: Optional[str] = None, reflectance: Optional[float] = None
             ) -> Dict[str, Any]:
    """``element`` (a 2D library element, axis +y) revolved about the y axis: `components_3d`'s entry."""
    from ray_tracing_shapely.optical_elements import generators as gn  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile  # noqa: PLC0415

    element.name = name or getattr(element, "name", None) or "design"
    gn.declare(element, gn.Revolve((0.0, 0.0), (0.0, 1.0)))
    out = {"name": element.name, "n": float(n),
           "profile": export_profile(element, physical_params={"n": float(n)}, numerical_params={})}
    if reflectance is not None:
        out["reflectance"] = float(reflectance)
    return out


def solids(element: Any, n: float, source: DomedChip, reflectance: Optional[float] = None,
           after: Sequence[Dict[str, Any]] = ()) -> List[Any]:
    """The source's package, ``element`` and the parts ``after`` it (`lens_parts`) as 3D components
    (`components_3d`): what a trace takes. Raises what the export or the solid raises for a profile that does not
    make a solid."""
    from .compare_jobs import components_3d  # noqa: PLC0415

    return components_3d(source.components() + [revolved(element, n, reflectance=reflectance)] + list(after))


def lens_parts(singlets: Sequence[Any], gaps: Sequence[float], plane_mm: float = 0.0) -> List[Dict[str, Any]]:
    """`light_lenses.ConicSinglet` lenses as revolved `SingletLens` solids on the axis +y: the first face
    ``gaps[0]`` above the plane at ``plane_mm`` (the chip's, 0), each next lens ``gaps[i]`` after the one before
    (the gaps of one position of `lenses_on_light` or `LensesAfter`)."""
    from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.lenses import SingletLens  # noqa: PLC0415

    if len(gaps) != len(singlets):
        raise NonimagingDesignError("one gap before each lens")
    out, y = [], float(plane_mm)
    for i, (s, g) in enumerate(zip(singlets, gaps)):
        y += float(g)
        r1, r2 = s.radii
        lens = SingletLens(Scene(), radius_front=r1, radius_back=r2, thickness=s.thickness, semi_diameter=s.radius,
                           n=s.n, conic_front=s.k1, conic_back=s.k2, position=(0.0, y), rotation=90.0)
        out.append(revolved(lens, s.n, name=f"lens {i + 1}"))
        y += s.thickness
    return out


def trace_design(element: Any, n: float, source: DomedChip, rays: int, *, seed: int = 1,
                 reflectance: Optional[float] = None, after: Sequence[Dict[str, Any]] = ()) -> Any:
    """The source's package, ``element`` and the parts ``after`` it traced in 3D (`trace_setup_3d`), ``rays``
    rays of the chip."""
    from .setup_trace import trace_setup_3d  # noqa: PLC0415

    return trace_setup_3d(solids(element, n, source, reflectance, after), source.rays(rays, seed))


def light_of(trace: Any) -> Any:
    """The light that left a 3D trace upwards, carried to the plane y = 0 (the chip's), as a `PlaneLight`."""
    from ray_tracing_shapely.analysis.plane_light import PlaneLight  # noqa: PLC0415

    from .setup_trace import exit_rays_3d  # noqa: PLC0415

    p, d, w = exit_rays_3d(trace)
    return PlaneLight.from_rays(p, d, w, axis=(0.0, 1.0, 0.0), at=0.0)


def revolved_light(element: Any, n: float, source: DomedChip, rays: int = 20_000, *, seed: int = 1,
                   reflectance: Optional[float] = None) -> Any:
    """The light ``element`` sends upwards from ``source``, on the chip's plane (`trace_design`, `light_of`)."""
    return light_of(trace_design(element, n, source, rays, seed=seed, reflectance=reflectance))


def package_light(source: DomedChip, rays: int, seed: int = 1) -> float:
    """The share of the chip's light that leaves its package upwards (1 for a bare chip)."""
    if source.dome_radius_mm is None:
        return 1.0
    from .compare_jobs import components_3d  # noqa: PLC0415
    from .setup_trace import exit_rays_3d, trace_setup_3d  # noqa: PLC0415

    _, d, w = exit_rays_3d(trace_setup_3d(components_3d(source.components()), source.rays(rays, seed)))
    return float(w[d[:, 1] > 0.0].sum())


@dataclass(frozen=True)
class LightTrial:
    """One design traced and scored.

    Attributes:
        values: The design's numbers.
        value: The merit (a share less the unevenness's weight), or below `_BROKEN` when refused.
        share: The share of the reference light inside the target, averaged over its distances (or beam).
        shares: The share at each distance (one for a beam).
        unevenness: The merit's unevenness.
        standard_error: Of ``share``, from the rays' spread.
        leaves: The share of the reference light that left the design upwards.
        refused: Why the trial was refused, or None.
        rays: The rays traced.
    """

    values: Dict[str, float]
    value: float
    share: float = math.nan
    shares: Tuple[float, ...] = ()
    unevenness: float = math.nan
    standard_error: float = math.nan
    leaves: float = math.nan
    refused: Optional[str] = None
    rays: int = 0


@dataclass(frozen=True)
class NonimagingDesign:
    """`NonimagingOnLight.solve`'s answer: the design found, its report with the report's rays, the start's report,
    whether the start was kept (`optimise_on_light`: never worse), every trial of the search, and its cost."""

    values: Dict[str, float]
    element: Any
    report: LightTrial
    start: LightTrial
    kept_start: bool
    trials: Tuple[LightTrial, ...]
    evaluations: int
    seconds: float
    method: str


@dataclass
class NonimagingOnLight:
    """A 2D nonimaging design shaped on the light it delivers, traced in 3D (the module docstring).

    Args:
        factory: ``factory(scene, **values)`` builds the 2D element (axis +y, the chip at the origin).
        variables: Name → (low, high), the numbers searched, in ``factory``'s units.
        merit: A core `LightMerit` (a spot: its distances from the chip; or a beam), or a
            `light_lenses.LensesAfter` (lenses above the chip, their spots' distances from the chip).
        source: The LED (`DomedChip`).
        start: Name → value, inside the bounds.
        n: The design's index.
        diameter_mm: Scale every design to this width (its outline's), or None to use it as built.
        rays, report_rays: The design sample and the report's rays.
        clearance_mm: Air kept between the package and the design beyond the package's radius.
        reference: "package" (shares of the light leaving the package upwards) or "chip".
        reflectance: For a design with mirror faces (an RXI's).
        seed: The rays' draw, the same for every trial.
        max_height_mm: The highest the design may reach above the chip, or None; a merit with lenses after the
            design adds its own (`height_limit`).
    """

    factory: Callable[..., Any]
    variables: Mapping[str, Tuple[float, float]]
    merit: Any
    source: DomedChip
    start: Mapping[str, float]
    n: float = 1.49
    diameter_mm: Optional[float] = None
    rays: int = 3000
    report_rays: int = 20_000
    clearance_mm: float = CLEARANCE
    reference: str = "package"
    reflectance: Optional[float] = None
    seed: int = 1
    max_height_mm: Optional[float] = None
    trials: List[LightTrial] = field(default_factory=list, repr=False)
    _references: Dict[int, float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        names = list(self.variables)
        if not names:
            raise NonimagingDesignError("no variables to search")
        if set(self.start) != set(names):
            raise NonimagingDesignError(f"start must give every variable: {sorted(names)}, got {sorted(self.start)}")
        for k, (lo, hi) in self.variables.items():
            if not lo < hi or not lo <= self.start[k] <= hi:
                raise NonimagingDesignError(f"{k}: start {self.start[k]!r} must lie in ({lo!r}, {hi!r}), low < high")
        if self.reference not in ("package", "chip"):
            raise NonimagingDesignError(f"reference must be 'package' or 'chip', got {self.reference!r}")
        if self.rays < 100 or self.report_rays < self.rays:
            raise NonimagingDesignError("rays must be at least 100, and report_rays at least rays")
        if self.diameter_mm is not None and not self.diameter_mm > 0.0:
            raise NonimagingDesignError(f"diameter_mm must be positive, got {self.diameter_mm!r}")

    # --- one design ------------------------------------------------------------------------------------------

    def build(self, values: Mapping[str, float]) -> Any:
        """The element for ``values``, scaled to ``diameter_mm`` (raises what the factory raises)."""
        from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415

        return _scaled(self.factory(Scene(), **{k: float(v) for k, v in values.items()}), self.diameter_mm)

    def clearance(self, element: Any) -> float:
        """The air between the design's outline and the package's reach, mm (negative: it cuts into it)."""
        from shapely.geometry import Point  # noqa: PLC0415

        from ray_tracing_shapely.analysis.glass_overlap import glass_outline  # noqa: PLC0415

        outline = glass_outline(element)
        reach = self.source.radius_mm
        centre = Point(0.0, self.source.shift_mm)
        if outline.contains(centre):
            return -reach
        return float(outline.distance(centre)) - reach

    @property
    def height_limit(self) -> Optional[float]:
        """The highest the design may reach above the chip: ``max_height_mm``, or the merit's ``room_mm`` (lenses
        after it), the lower of the two; None for no limit."""
        limits = [v for v in (self.max_height_mm, getattr(self.merit, "room_mm", None)) if v is not None]
        return min(limits) if limits else None

    def reference_light(self, rays: int) -> float:
        """The light shares are counted against, for ``rays`` rays (computed once per count)."""
        if self.reference == "chip":
            return 1.0
        if rays not in self._references:
            self._references[rays] = package_light(self.source, rays, self.seed)
        return self._references[rays]

    def _prepared(self, values: Dict[str, float]) -> Tuple[Optional[List[Any]], float, Optional[str]]:
        """The design's 3D components, or None with the refused score and the reason."""
        try:
            element = self.build(values)
            room = self.clearance(element)
        except Exception as exc:  # noqa: BLE001 -- a design that cannot be built is a refused trial
            return None, 2.0 * _BROKEN, f"not built: {type(exc).__name__}: {exc}"[:200]
        short = self.clearance_mm - room
        if short > 0.0:
            return None, _BROKEN - min(short, -_BROKEN / 2.0), (f"{room:.3f} mm from the package, under "
                                                                 f"{self.clearance_mm} mm")
        limit = self.height_limit
        if limit is not None:
            from ray_tracing_shapely.analysis.glass_overlap import glass_outline  # noqa: PLC0415

            over = float(glass_outline(element).bounds[3]) - limit
            if over > 0.0:
                return None, _BROKEN - min(over, -_BROKEN / 2.0), f"{over:.3f} mm taller than {limit:.3f} mm"

        try:
            return solids(element, self.n, self.source, self.reflectance), 0.0, None
        except Exception as exc:  # noqa: BLE001 -- a profile that makes no solid is refused too
            return None, 2.0 * _BROKEN, f"not made solid: {type(exc).__name__}: {exc}"[:200]

    def check(self, values: Mapping[str, float]) -> Optional[str]:
        """Why ``values`` would be refused (built, clear of the package, made solid), or None: no ray traced."""
        return self._prepared({k: float(values[k]) for k in self.variables})[2]

    def trial(self, values: Mapping[str, float], rays: Optional[int] = None) -> LightTrial:
        """``values`` built, checked, traced with ``rays`` (default: the design sample) and scored."""
        from .setup_trace import trace_setup_3d  # noqa: PLC0415

        values = {k: float(values[k]) for k in self.variables}
        rays = self.rays if rays is None else rays
        parts, value, refused = self._prepared(values)
        if parts is None:
            return LightTrial(values, value, refused=refused, rays=rays)
        try:
            light = light_of(trace_setup_3d(parts, self.source.rays(rays, self.seed)))
        except Exception as exc:  # noqa: BLE001 -- a trace that fails is a refused trial
            return LightTrial(values, 2.0 * _BROKEN, refused=f"not traced: {type(exc).__name__}: {exc}"[:200],
                              rays=rays)
        return self._score(values, light, rays)

    def _score(self, values: Dict[str, float], light: Any, rays: int) -> LightTrial:
        ref = self.reference_light(rays)
        m = self.merit
        v = m(light.points, light.directions, light.power)
        inside = m.inside(light.points, light.directions)
        shares = tuple(float(row @ light.power / ref) for row in inside)
        c = light.power * inside.mean(axis=0)            # each ray's part of the share; the rays lost add 0
        se = math.sqrt(max(float((c * c).sum()) - float(c.sum()) ** 2 / rays, 0.0)) / ref
        share = v.share * light.total_power / ref        # the merit's shares are of the light it is given
        return LightTrial(values, share - m.evenness_weight * v.unevenness, share, shares, v.unevenness, se,
                          float(light.total_power / ref), None, rays)

    # --- the search ------------------------------------------------------------------------------------------

    def solve(self, method: str = "local", *, maxfev: int = 400, maxiter: int = 20, popsize: int = 8,
              seed: int = 1) -> NonimagingDesign:
        """Shape the design on the merit (`optimise_on_light`: "local", Powell from the start; "global",
        differential evolution over the bounds, the start in its first population); every trial is kept.

        Raises:
            NonimagingDesignError: the start is refused (`check`): a search from it could not tell its designs
                apart until it met a valid one, and a differential evolution whose population is all refused
                stops at once.
            RuntimeError: the design found is refused (a check: it cannot be, from a valid start).
        """
        from ray_tracing_shapely.analysis.light_merit import optimise_on_light  # noqa: PLC0415

        names = list(self.variables)
        t0 = time.time()
        refused = self.check(self.start)
        if refused is not None:
            raise NonimagingDesignError(f"the start is refused: {refused}")

        def score(x: np.ndarray) -> float:
            t = self.trial(dict(zip(names, x)))
            self.trials.append(t)
            return t.value

        x0 = np.array([self.start[k] for k in names], float)
        r = optimise_on_light(score, x0, [self.variables[k] for k in names], method=method, maxfev=maxfev,
                              maxiter=maxiter, popsize=popsize, seed=seed)
        best = dict(zip(names, (float(v) for v in r.x)))
        report = self.trial(best, self.report_rays)
        if report.refused is not None:
            raise RuntimeError(f"no design can be built that clears the package: the best found ({best}) is "
                               f"refused, {report.refused}")
        start = self.trial(dict(self.start), self.report_rays)
        return NonimagingDesign(best, self.build(best), report, start, bool(r.kept_start), tuple(self.trials),
                                int(r.evaluations), time.time() - t0, method)


# --- a search as a job, and a sweep of searches ----------------------------------------------------------------

#: The job's procedure, for an executor.
PROCEDURE = "ray_tracing_shapely_optiland.nonimaging_on_light:search_job"
#: Seconds a trial takes on one core: a fixed part (building the solids, a 3D trace's bounces) and a part per ray,
#: measured on a TIR cup with a dome (2.6 s at 200 rays, about 4 s at 3,000, 17 s at 20,000).
TRIAL_S = (2.2, 0.0007)


def trial_s(rays: int) -> float:
    """The seconds one trial of ``rays`` rays takes (`TRIAL_S`)."""
    return TRIAL_S[0] + TRIAL_S[1] * rays


def source_from(config: Mapping[str, Any]) -> Any:
    """The LED a search's ``source`` names: `DomedChip`'s fields, or ``{"rayfile": path, "place": ..., "sha256": ...}``
    for a maker's rayfile (`rayfile_led.RayfileLed`, placed as ``place`` says, by default by its apparent height).

    Raises:
        NonimagingDesignError: A rayfile whose SHA-256 is not the one given, or a key the rayfile takes not.
    """
    config = dict(config)
    if "rayfile" not in config:
        return DomedChip(**config)
    from ray_tracing_shapely.optical_elements.sources.source_spec import file_sha256  # noqa: PLC0415

    from .rayfile_led import RayfileLed  # noqa: PLC0415

    unknown = set(config) - {"rayfile", "place", "sha256"}
    if unknown:
        raise NonimagingDesignError(f"a rayfile source takes rayfile, place and sha256, not {sorted(unknown)}")
    path = config["rayfile"]
    digest = config.get("sha256")
    if digest is not None and file_sha256(path) != digest:
        raise NonimagingDesignError(f"{path}: not the rayfile the search names (its SHA-256 differs)")
    return RayfileLed.of(path, place=config.get("place", "apparent_height"))


def problem_from(config: Mapping[str, Any]) -> NonimagingOnLight:
    """A `NonimagingOnLight` from a search's JSON configuration (`search_job`)."""
    from ray_tracing_shapely.analysis.light_merit import LightMerit  # noqa: PLC0415
    from ray_tracing_shapely.flows.executors import resolve_procedure  # noqa: PLC0415

    from .light_lenses import LensesAfter  # noqa: PLC0415

    build = resolve_procedure(config["factory"])
    fixed = dict(config.get("fixed", {}))
    m = dict(config["merit"])
    if "lenses" in m:
        merit = LensesAfter.from_dict(m["lenses"])
    else:
        m["distances_mm"] = tuple(m.get("distances_mm", ()))
        merit = LightMerit(**m)
    return NonimagingOnLight(lambda scene, **v: build(scene, **fixed, **v),
                             {k: (float(lo), float(hi)) for k, (lo, hi) in config["variables"].items()},
                             merit, source_from(config.get("source", {})), dict(config["start"]),
                             n=float(config.get("n", 1.49)), diameter_mm=config.get("diameter_mm"),
                             rays=int(config.get("rays", 3000)), report_rays=int(config.get("report_rays", 20_000)),
                             clearance_mm=float(config.get("clearance_mm", CLEARANCE)),
                             reference=config.get("reference", "package"), reflectance=config.get("reflectance"),
                             seed=int(config.get("ray_seed", 1)), max_height_mm=config.get("max_height_mm"))


def search_evaluations(config: Mapping[str, Any]) -> int:
    """The trials a search's configuration asks for (its budget, for the estimate)."""
    k = len(config["variables"])
    if config.get("method", "local") == "global":
        return int(config.get("popsize", 8)) * k * (int(config.get("maxiter", 20)) + 1)
    return int(config.get("maxfev", 400))


def search_job(inputs: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """One search (an executor's procedure). ``inputs``: ``factory`` (``"pkg.module:callable"``, called as
    ``factory(scene, **fixed, **values)``), ``fixed``, ``variables`` (name → [low, high]), ``start``, ``merit``
    (`LightMerit`'s fields, or ``{"lenses": LensesAfter.as_dict()}``), ``source`` (`source_from`: `DomedChip`'s
    fields, or a rayfile), ``n``, ``diameter_mm``, ``rays``, ``report_rays``,
    ``clearance_mm``, ``reference``, ``reflectance``, ``ray_seed``, ``max_height_mm``; ``method``, ``maxfev``, ``maxiter``,
    ``popsize``, ``seed`` (`NonimagingOnLight.solve`). Returns the design, its report and its start's, and every
    trial (values, value, share, standard error, refused)."""
    from dataclasses import asdict  # noqa: PLC0415

    p = problem_from(inputs)
    total = search_evaluations(inputs)
    if ctx is not None:
        build = p.factory

        def counted(scene: Any, **v: float) -> Any:
            ctx.progress(len(p.trials), total, "trials")
            return build(scene, **v)
        p.factory = counted
    r = p.solve(inputs.get("method", "local"), maxfev=int(inputs.get("maxfev", 400)),
                maxiter=int(inputs.get("maxiter", 20)), popsize=int(inputs.get("popsize", 8)),
                seed=int(inputs.get("seed", 1)))
    return {"values": r.values, "report": asdict(r.report), "start": asdict(r.start), "kept_start": r.kept_start,
            "trials": [[t.values, t.value, t.share, t.standard_error, t.refused] for t in r.trials],
            "evaluations": r.evaluations, "seconds": r.seconds, "method": r.method}


try:  # the sweep spec needs the flows; the rest of this module does not
    from ray_tracing_shapely.flows.executors import Job
    from ray_tracing_shapely.flows.sweep import SweepSpec
except ImportError:  # pragma: no cover - the flows are part of the core package
    Job, SweepSpec = None, object  # type: ignore[assignment,misc]


class NonimagingSweepSpec(SweepSpec):  # type: ignore[misc,valid-type]
    """A `flows.sweep` spec of searches, one job each: a configuration is `search_job`'s inputs. The metrics are
    the report's value, share, standard error and the light leaving the design, the start's value, the trials
    and the seconds; the data is the job's whole answer."""

    name = "nonimaging_on_light"

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        return (search_evaluations(config) * trial_s(int(config.get("rays", 3000)))
                + 2 * trial_s(int(config.get("report_rays", 20_000))))

    def jobs(self, config: Dict[str, Any], folder: Any, executor_kind: str) -> List[Any]:
        return [Job(PROCEDURE, dict(config), budget_s=self.work_s(config, executor_kind),
                    label=f"{config.get('method', 'local')} search, seed {config.get('seed', 1)}")]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        r = results[0]
        rep = r["report"]
        return {"metrics": {"value": rep["value"], "share": rep["share"], "standard_error": rep["standard_error"],
                            "leaves": rep["leaves"], "start_value": r["start"]["value"],
                            "kept_start": float(r["kept_start"]), "evaluations": r["evaluations"],
                            "seconds": r["seconds"]},
                "curves": {"trials": [[i, t[1]] for i, t in enumerate(r["trials"]) if t[4] is None]}, "data": r}


#: The executor's procedure of one group of a measured field (`field_job`).
FIELD_PROCEDURE = "ray_tracing_shapely_optiland.nonimaging_on_light:field_job"
#: Seconds per ray and grid to cut a group's pieces at the cells, on one core (a cup and two lenses: about 3.7 s
#: for 20,000 rays on a grid of 2,000 cells).
FIELD_S_PER_RAY = 0.0002


def chain_parts(config: Mapping[str, Any]) -> List[Any]:
    """The 3D parts a field's configuration describes (`field_job`): the source's package, the design if
    ``factory`` is given (``start`` its values, scaled to ``diameter_mm``), and the ``lenses`` after it."""
    from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415
    from ray_tracing_shapely.flows.executors import resolve_procedure  # noqa: PLC0415

    from .compare_jobs import components_3d  # noqa: PLC0415
    from .light_lenses import ConicSinglet  # noqa: PLC0415

    source = DomedChip(**config.get("source", {}))
    lenses = config.get("lenses")
    after = (lens_parts([ConicSinglet(**x) for x in lenses["singlets"]], lenses["gaps"]) if lenses else [])
    if "factory" not in config:
        return components_3d(source.components() + after)
    build = resolve_procedure(config["factory"])
    values = {k: float(v) for k, v in config["start"].items()}
    element = _scaled(build(Scene(), **dict(config.get("fixed", {})), **values), config.get("diameter_mm"))
    return solids(element, float(config.get("n", 1.49)), source, config.get("reflectance"), after)


def field_job(inputs: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """One independent group of rays of a measured field (an executor's procedure): the parts of `chain_parts`
    traced in 3D with ``rays`` rays of the source drawn with ``seed``, every piece of every ray (`segments_3d`,
    carried on to ``until_mm``) summed on each of ``grids`` (``{"rho_edges", "z_edges"}``, the axis the scene's
    b: `measured_field_3d.track_sums_rz`). ``spots`` (``[[distance_mm, radius_mm], ...]``) are read from the same
    rays (`delivered_3d`, a disc on the axis). Returns the sums (one (3, nz, nr) list per grid), the power in each
    spot, the rays, their power, how they ended and the seconds of the trace and of the sums."""
    from ray_tracing_shapely.analysis.measured_field_3d import RZGrid, track_sums_rz  # noqa: PLC0415

    from .setup_trace import delivered_3d, segments_3d, trace_setup_3d  # noqa: PLC0415

    source = DomedChip(**inputs.get("source", {}))
    rays = int(inputs["rays"])
    t0 = time.perf_counter()
    trace = trace_setup_3d(chain_parts(inputs), source.rays(rays, int(inputs.get("seed", 1))))
    t1 = time.perf_counter()
    if ctx is not None:
        ctx.progress(1, 2, "traced")
    p0, p1, w = segments_3d(trace, float(inputs["until_mm"]))
    sums = [track_sums_rz(p0, p1, w, RZGrid(tuple(g["rho_edges"]), tuple(g["z_edges"]))).tolist()
            for g in inputs["grids"]]
    spots = [delivered_3d(trace, (0.0, float(d)), 90.0, 2.0 * float(r)).power_w for d, r in inputs.get("spots", [])]
    return {"sums": sums, "spots": spots, "rays": rays, "power_w": float(trace.rays.power_w), "ends": trace.ends(),
            "pieces": int(len(w)), "trace_s": t1 - t0, "field_s": time.perf_counter() - t1}


class FieldSweepSpec(SweepSpec):  # type: ignore[misc,valid-type]
    """A `flows.sweep` spec of measured fields, one job a group: a configuration is `field_job`'s inputs, one
    seed each, so a field gains rays by adding configurations (the stored ones are not traced again). The metrics
    are the seconds and the pieces; the data is the job's whole answer."""

    name = "field_on_light"

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        rays = int(config["rays"])
        return trial_s(rays) + FIELD_S_PER_RAY * rays * len(config["grids"])

    def jobs(self, config: Dict[str, Any], folder: Any, executor_kind: str) -> List[Any]:
        return [Job(FIELD_PROCEDURE, dict(config), budget_s=self.work_s(config, executor_kind),
                    label=f"{config.get('label', 'field')}, seed {config.get('seed', 1)}")]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        r = results[0]
        return {"metrics": {"trace_s": r["trace_s"], "field_s": r["field_s"], "pieces": r["pieces"],
                            "rays": r["rays"]}, "curves": {}, "data": r}


__all__ = ["CLEARANCE", "DomedChip", "FIELD_PROCEDURE", "FIELD_S_PER_RAY", "FieldSweepSpec", "LightTrial",
           "NonimagingDesign", "NonimagingDesignError", "NonimagingOnLight", "NonimagingSweepSpec", "PROCEDURE",
           "TRIAL_S", "chain_parts", "field_job", "lens_parts", "light_of", "package_light", "problem_from",
           "revolved", "revolved_light", "search_evaluations", "search_job", "solids", "source_from", "trace_design", "trial_s"]
