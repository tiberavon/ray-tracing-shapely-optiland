"""
Python-specific module: light lenses -- real conic lenses shaped on the light a nonimaging optic hands over, traced by Optiland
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
PYTHON-SPECIFIC MODULE: lenses designed on the light (`C-LIGHT-07`)
===============================================================================
The core's `analysis.light_merit` scores light and lays out thin lenses on it
(`light_zoom_layout`). Thin lenses hide aberrations, and the beams behind a
nonimaging optic are strongly bent; this module makes the lenses real:

- `ConicSinglet`: one lens of two conic faces (curvature, conic constant),
  its centre thickness set so its edge keeps ``edge`` at ``radius`` and its
  centre at least ``centre``; a face that ends before the rim cannot be made.
- `lens_train(singlets, gaps)`: the lenses as an Optiland ``Optic`` (an ideal
  material of the given index; the gaps after each lens).
- `trace_light(optic, light, gap_before)`: the rays of a core `PlaneLight`
  started ``gap_before`` before the first face and traced by Optiland's real
  ray trace; a ray that fails, or crosses a face outside its lens's radius,
  does not get through. Surface reflections are not included (a sequential
  trace): four uncoated faces lose some 15 % more.
- `rim_clearance(singlets, gaps)`: the least air across each gap at every
  height out to the smaller of its two faces' rims, not only on the axis: two
  lenses whose centres stand apart can still touch at their rims. The first
  gap is from the plane the light is handed over at, where the optic before
  ends, to the first face.
- `lenses_on_light(light, layout, ...)`: from a thin `ZoomLayout`, two (or
  more) conic singlets and the gaps of every beam, shaped together on the
  merit of `light_merit` averaged over the beams (Powell's method, from five
  bendings of the thin lenses; the best kept, never worse than its start).
  Three bendings (−1, 0, 1) left a − then + zoom in a local optimum that lost
  a sixth of the light at its widest beam; the two between find it.
  Every gap keeps ``min_air`` at every height, in every beam: a hard limit.
  Each start's gaps are widened until it holds, a design that breaks it scores
  below every design that keeps it, and the result is checked again. A
  position's target may be a spot (the layout's ``targets``): its distances
  from the plane, read past the lenses (`at_length`).
- `LensesAfter`: lenses kept fixed after a design, as a merit of the light at
  the design's own plane: each position's rays traced through its lenses and
  read on its target, so the optic before them can be shaped on the light
  that comes through. ``room_mm`` is how high the optic before may reach.

The plane's axis is Optiland's z; the light's (x, y) are its (x, y).
===============================================================================
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.analysis.light_merit import (EVENNESS_WEIGHT, LightMerit, MeritValue, at_length,
                                                     optimise_on_light)

__all__ = ["MIN_AIR", "ConicSinglet", "LensesAfter", "LensesOnLight", "N_PMMA", "lens_train", "lenses_on_light",
           "rim_clearance", "trace_light"]

#: PMMA's index near 550 nm.
N_PMMA = 1.4917
#: The least air kept across every gap, at every height out to the smaller rim (mm).
MIN_AIR = 0.5
#: The score of a design that breaks the air limit, less by how much: below any design that keeps it.
_BROKEN = -1.0e3


def _np(x: Any) -> np.ndarray:
    import optiland.backend as be  # noqa: PLC0415
    return np.asarray(be.to_numpy(x), dtype=float)


def _sag(c: float, k: float, r: float) -> float:
    q = 1.0 - (1.0 + k) * c * c * r * r
    return c * r * r / (1.0 + math.sqrt(q)) if q > 1e-3 else math.nan


def _sags(c: float, k: float, r: np.ndarray) -> np.ndarray:
    q = 1.0 - (1.0 + k) * c * c * r * r
    with np.errstate(invalid="ignore"):
        return np.where(q > 1e-3, c * r * r / (1.0 + np.sqrt(np.maximum(q, 0.0))), np.nan)


@dataclass(frozen=True)
class ConicSinglet:
    """A lens of two conic faces: curvatures ``c1``, ``c2`` (1/mm), conic constants ``k1``, ``k2``."""

    c1: float
    k1: float
    c2: float
    k2: float
    radius: float
    n: float = N_PMMA
    edge: float = 1.5
    centre: float = 2.0

    @property
    def thickness(self) -> float:
        """At least ``centre`` at the axis and ``edge`` at the rim; nan if a face ends before the rim."""
        a, b = _sag(self.c1, self.k1, self.radius), _sag(self.c2, self.k2, self.radius)
        return max(self.centre, self.edge + a - b) if math.isfinite(a) and math.isfinite(b) else math.nan

    @property
    def buildable(self) -> bool:
        return math.isfinite(self.thickness)

    @property
    def radii(self) -> Tuple[float, float]:
        return (1.0 / self.c1 if self.c1 else math.inf, 1.0 / self.c2 if self.c2 else math.inf)


def rim_clearance(singlets: Sequence[ConicSinglet], gaps: Sequence[float], samples: int = 49) -> Tuple[float, ...]:
    """The least air across each gap of ``gaps`` (the one before each lens, as `lenses_on_light` keeps them),
    over ``samples`` heights from the axis to the smaller rim of the gap's two faces (mm).

    The first is from the plane the light is handed over at to the first face, out to its rim; each next one from
    a lens's back face to the next lens's front face. A gap of g is g + sag(front) − sag(back) at each height; nan
    where a face cannot reach."""
    if len(gaps) != len(singlets):
        raise ValueError("one gap before each lens")
    out = []
    for j, (s, g) in enumerate(zip(singlets, gaps)):
        if j == 0:
            r = np.linspace(0.0, s.radius, samples)
            air = float(g) + _sags(s.c1, s.k1, r)
        else:
            b = singlets[j - 1]
            r = np.linspace(0.0, min(b.radius, s.radius), samples)
            air = float(g) + _sags(s.c1, s.k1, r) - _sags(b.c2, b.k2, r)
        out.append(float(np.min(air)) if np.all(np.isfinite(air)) else math.nan)
    return tuple(out)


def _short(singlets: Sequence[ConicSinglet], gaps: Sequence[float], min_air: float) -> Tuple[float, ...]:
    """How much each gap must widen to keep ``min_air`` everywhere (inf where a face cannot reach)."""
    return tuple(math.inf if not math.isfinite(c) else max(0.0, min_air - c) for c in rim_clearance(singlets, gaps))


def lens_train(singlets: Sequence[ConicSinglet], gaps_after: Sequence[float], wavelength_um: float = 0.55):
    """The singlets as an Optiland ``Optic``, each followed by its gap (the last gap to the image plane)."""
    from optiland.materials import IdealMaterial  # noqa: PLC0415
    from optiland.optic import Optic  # noqa: PLC0415

    if len(gaps_after) != len(singlets):
        raise ValueError("one gap after each lens")
    op = Optic()
    op.surfaces.add(index=0, thickness=np.inf)
    i = 1
    for s, gap in zip(singlets, gaps_after):
        if not s.buildable:
            raise ValueError(f"a face ends before the rim: {s}")
        r1, r2 = s.radii
        op.surfaces.add(index=i, thickness=s.thickness, radius=r1, conic=s.k1, is_stop=(i == 1),
                       material=IdealMaterial(n=s.n))
        op.surfaces.add(index=i + 1, thickness=float(gap), radius=r2, conic=s.k2)
        i += 2
    op.surfaces.add(index=i)
    op.set_aperture(aperture_type="EPD", value=2.0 * singlets[0].radius)
    op.wavelengths.add(value=wavelength_um, is_primary=True)
    op.fields.add(y=0.0)
    return op


def trace_light(optic: Any, light: Any, gap_before: float, radii: Optional[Sequence[float]] = None,
                wavelength_um: float = 0.55) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``light``'s rays started ``gap_before`` before the first face, traced through ``optic``.

    Returns the places at the last surface (k, 2), the unit directions after it (k, 3), and the rays that got
    through (finite, and within ``radii`` at each face: one per lens, both its faces; default none cut)."""
    from optiland.rays import RealRays  # noqa: PLC0415

    p, d = light.points, light.directions
    k = len(p)
    rays = RealRays(p[:, 0].copy(), p[:, 1].copy(), np.full(k, -float(gap_before)), d[:, 0].copy(),
                    d[:, 1].copy(), d[:, 2].copy(), np.ones(k), np.full(k, wavelength_um))
    out = optic.surfaces.trace(rays, skip=1)
    x, y = _np(out.x), _np(out.y)
    dirs = np.c_[_np(out.L), _np(out.M), _np(out.N)]
    ok = np.all(np.isfinite(dirs), axis=1) & np.isfinite(x) & np.isfinite(y)
    if radii is not None:
        sx = _np(optic.surfaces.x).reshape(optic.surfaces.num_surfaces - 1, -1)
        sy = _np(optic.surfaces.y).reshape(optic.surfaces.num_surfaces - 1, -1)
        faces = [r for r in radii for _ in (0, 1)]
        for j, r in enumerate(faces):
            with np.errstate(invalid="ignore"):
                ok &= np.hypot(sx[j], sy[j]) <= r * (1 + 1e-9)
    return np.c_[x, y], dirs, ok


@dataclass(frozen=True)
class LensesOnLight:
    """Real lenses shaped on the light (`lenses_on_light`)."""

    singlets: Tuple[ConicSinglet, ...]
    gaps: Tuple[Tuple[float, ...], ...]
    beams_deg: Tuple[float, ...]
    shares: Tuple[float, ...]
    through: Tuple[float, ...]
    unevenness: Tuple[float, ...]
    lengths: Tuple[float, ...]
    clearances: Tuple[Tuple[float, ...], ...]
    value: float
    start_value: float
    kept_start: bool
    targets: Tuple[LightMerit, ...] = ()


#: The image plane `lens_train` puts after the last lens (mm): where `trace_light` leaves the rays.
_AFTER = 1.0


def _through(light: Any, singlets: Sequence[ConicSinglet], g: Sequence[float], m: LightMerit):
    """One position: the rays through its lenses, its target read past them, its length (plane to last face)."""
    optic = lens_train(singlets, list(g[1:]) + [_AFTER])
    p, d, ok = trace_light(optic, light, g[0], [s.radius for s in singlets])
    length = float(sum(g) + sum(s.thickness for s in singlets))
    return p, d, ok, at_length(m, length + _AFTER), length


def _evaluate(light: Any, singlets: Sequence[ConicSinglet], gaps: Sequence[Sequence[float]],
              merits: Sequence[LightMerit]):
    rows = []
    for m, g in zip(merits, gaps):
        p, d, ok, read, length = _through(light, singlets, g, m)
        v = read(p if read.kind == "spot" else None, d, light.power, ok)
        rows.append((v, float(light.power[ok].sum() / light.power.sum()), length))
    return rows


@dataclass(frozen=True)
class LensesAfter:
    """Lenses kept fixed after an optic, as a merit of the light on the optic's plane (a `LightMerit`'s calls).

    Attributes:
        singlets: The lenses, first met first.
        gaps: Per position, the gap before each lens; the first from the light's plane to the first face.
        targets: Per position, its `LightMerit` (a spot's distances from the light's plane).
        min_air: The air the optic before keeps below the first lens (`room_mm`).
    """

    singlets: Tuple[ConicSinglet, ...]
    gaps: Tuple[Tuple[float, ...], ...]
    targets: Tuple[LightMerit, ...]
    min_air: float = MIN_AIR

    def __post_init__(self) -> None:
        if not self.targets or len(self.gaps) != len(self.targets):
            raise ValueError("one set of gaps per target, and one target or more")
        if any(len(g) != len(self.singlets) for g in self.gaps):
            raise ValueError("one gap before each lens, in every position")
        if any(not s.buildable for s in self.singlets):
            raise ValueError("a lens whose face ends before its rim")

    @classmethod
    def from_design(cls, design: LensesOnLight, plane_mm: float = 0.0, min_air: float = MIN_AIR) -> "LensesAfter":
        """`lenses_on_light`'s lenses, its light's plane ``plane_mm`` beyond the plane the new light is given on
        (a cup's top above the chip's plane): the first gaps and the spots' distances lengthened by it."""
        if not design.targets:
            raise ValueError("the design has no targets: it was laid out on beams (give targets)")
        gaps = tuple((g[0] + plane_mm,) + tuple(g[1:]) for g in design.gaps)
        return cls(design.singlets, gaps, tuple(at_length(m, -plane_mm) for m in design.targets), min_air)

    def as_dict(self) -> Dict[str, Any]:
        """Plain numbers (JSON): `from_dict`'s argument."""
        return {"singlets": [asdict(x) for x in self.singlets], "gaps": [list(g) for g in self.gaps],
                "targets": [{**asdict(m), "distances_mm": list(m.distances_mm)} for m in self.targets],
                "min_air": self.min_air}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LensesAfter":
        return cls(tuple(ConicSinglet(**x) for x in d["singlets"]), tuple(tuple(float(v) for v in g) for g in d["gaps"]),
                   tuple(LightMerit(**{**m, "distances_mm": tuple(m.get("distances_mm", ()))}) for m in d["targets"]),
                   float(d.get("min_air", MIN_AIR)))

    @property
    def evenness_weight(self) -> float:
        return float(np.mean([m.evenness_weight for m in self.targets]))

    @property
    def kind(self) -> str:
        return "lenses"

    @property
    def room_mm(self) -> float:
        """How high the optic before may reach from the light's plane: the nearest the first lens's front face
        comes, over every position and out to its rim, less ``min_air``."""
        s = self.singlets[0]
        r = np.linspace(0.0, s.radius, 49)
        bow = float(np.nanmin(_sags(s.c1, s.k1, r)))
        return min(g[0] for g in self.gaps) + min(bow, 0.0) - self.min_air

    def inside(self, points: Any, directions: Any) -> np.ndarray:
        """Each ray's weight inside each position's target after its lenses (0 if it does not get through): one
        row per position. ``points`` (k, 2) on the light's plane, ``directions`` (k, 3)."""
        from ray_tracing_shapely.analysis.plane_light import PlaneLight  # noqa: PLC0415

        light = PlaneLight(np.asarray(points, float), np.asarray(directions, float), np.ones(len(points)))
        rows = []
        for m, g in zip(self.targets, self.gaps):
            p, d, ok, read, _ = _through(light, self.singlets, g, m)
            rows.append(np.where(ok, read.inside(p, np.where(ok[:, None], d, 0.0)).mean(axis=0), 0.0))
        return np.array(rows)

    def __call__(self, points: Any, directions: Any, power: Any, ok: Any = None) -> MeritValue:
        """The light on the plane, through the lenses, on each position's target: shares of the power given,
        averaged over the positions."""
        from ray_tracing_shapely.analysis.plane_light import PlaneLight  # noqa: PLC0415

        w = np.asarray(power, float)
        light = PlaneLight(np.asarray(points, float), np.asarray(directions, float), w)
        keep = np.ones(len(w), bool) if ok is None else np.asarray(ok, bool)
        values = []
        for m, g in zip(self.targets, self.gaps):
            p, d, through, read, _ = _through(light, self.singlets, g, m)
            values.append(read(p if read.kind == "spot" else None, d, w, through & keep))
        share = float(np.mean([v.share for v in values]))
        uneven = float(np.mean([v.unevenness for v in values]))
        return MeritValue(share, uneven, share - self.evenness_weight * uneven)


def lenses_on_light(light: Any, layout: Any, *, radii: Sequence[float], n: float = N_PMMA,
                    max_length: float = 80.0, rays: int = 4000, evenness_weight: float = EVENNESS_WEIGHT,
                    maxfev: int = 4000, bendings: Sequence[float] = (-1.0, -0.5, 0.0, 0.5, 1.0),
                    min_air: float = MIN_AIR) -> LensesOnLight:
    """Conic singlets of index ``n`` and radii ``radii`` (one per lens of ``layout``), and every beam's gaps,
    shaped on ``light`` (a `PlaneLight`; its first ``rays`` used) from the thin ``layout`` (`ZoomLayout`).

    Each start bends the thin lenses' power 1 / (f (n − 1)) by ``bending`` (−1: all on the back face, +1 all on
    the front), conics −0.5; the variables are 100 × each curvature, each conic, and every gap / 10. Conics beyond
    ±8 and a length beyond ``max_length`` are penalised; a lens that cannot be made scores nothing.

    Every gap of every beam keeps ``min_air`` at every height out to its smaller rim (`rim_clearance`), a hard
    limit: each start's gaps are widened until it holds, and a design that breaks it scores below every design
    that keeps it. The best start's result is kept.

    The positions' targets are the layout's own (``layout.targets``: a spot's distances from the plane, read past
    the lenses, `at_length`), or beams of ``layout.beams_deg`` weighted by ``evenness_weight``.

    Raises:
        ValueError: ``radii`` not one per lens.
        RuntimeError: the result breaks the air limit (it cannot, if a start was made: a check)."""
    from ray_tracing_shapely.analysis.plane_light import PlaneLight  # noqa: PLC0415

    few = PlaneLight(light.points[:rays], light.directions[:rays], light.power[:rays], n=light.n)
    k = len(layout.focal_lengths)
    if len(radii) != k:
        raise ValueError(f"one radius per lens ({k}), got {len(radii)}")
    merits = list(getattr(layout, "targets", ())) or [LightMerit(half_angle_deg=b, evenness_weight=evenness_weight)
                                                       for b in layout.beams_deg]

    def unpack(p: np.ndarray):
        singlets = tuple(ConicSinglet(*(float(v) for v in (p[4 * i] / 100, p[4 * i + 1], p[4 * i + 2] / 100,
                                                       p[4 * i + 3])), float(radii[i]), n)
                         for i in range(k))
        gaps = [10.0 * p[4 * k + j * k: 4 * k + (j + 1) * k] for j in range(len(merits))]
        return singlets, gaps

    def score(p: np.ndarray) -> float:
        singlets, gaps = unpack(p)
        if not all(s.buildable for s in singlets):
            return 2.0 * _BROKEN
        short = sum(sum(_short(singlets, g, min_air)) for g in gaps)
        if short > 0.0:
            return _BROKEN - min(short, -_BROKEN / 2.0)
        total = 0.0
        penalty = sum(max(0.0, abs(s.k1) - 8) + max(0.0, abs(s.k2) - 8) for s in singlets)
        for v, _, length in _evaluate(few, singlets, gaps, merits):
            total += v.value
            penalty += 0.2 * max(0.0, length - max_length)
        return total / len(merits) - 0.05 * penalty

    best = None
    for bend in bendings:
        p = []
        for f in layout.focal_lengths:
            power = 1.0 / f / (n - 1.0)                 # c1 - c2 of a thin lens
            c1 = power * (1.0 + bend) / 2.0
            p += [100 * c1, -0.5, 100 * (c1 - power), -0.5]
        p = np.r_[p, np.concatenate([np.asarray(g) / 10.0 for g in layout.gaps])]
        singlets, gaps = unpack(p)
        if all(s.buildable for s in singlets):              # widen each gap until its rims keep min_air
            p[4 * k:] = np.concatenate([(g + np.nan_to_num(_short(singlets, g, min_air), posinf=0.0)) / 10.0
                                        for g in gaps])
        r = optimise_on_light(score, p, method="local", maxfev=maxfev)
        if best is None or r.value > best.value:
            best = r
    singlets, gaps = unpack(best.x)
    gaps = [tuple(float(v) for v in g) for g in gaps]
    clear = tuple(rim_clearance(singlets, g) for g in gaps)
    if not all(s.buildable for s in singlets) or any(sum(_short(singlets, g, min_air)) > 1e-9 for g in gaps):
        raise RuntimeError(f"no design keeps {min_air} mm of air at every height: the least air of each gap, per "
                           f"beam, is {clear}")
    rows = _evaluate(light, singlets, gaps, merits)            # every ray, not only those used to design
    return LensesOnLight(singlets, tuple(gaps), tuple(layout.beams_deg), tuple(r[0].share for r in rows),
                         tuple(r[1] for r in rows), tuple(r[0].unevenness for r in rows),
                         tuple(r[2] for r in rows), clear, best.value, best.start_value, best.kept_start,
                         tuple(getattr(layout, "targets", ())))
