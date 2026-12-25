"""
Python-specific module: starting_points -- generated starting points (protolens, through optiland.design), set beside a construction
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
Generated starting points, beside the constructions of `lens_design`
===============================================================================
Optiland 0.7 adds `optiland.design.starting_points`: a learned generator
(`protolens`) that proposes ranked lenses for a first-order specification.
It is an outside source, so it is compared with the constructions of
`lens_design` on the same specifications, each optimised the same way
(`lens_design.optimise_rms`).

- `generate(spec, ...)`: its candidates, each with its metrics and its own
  flags, and our notes on where the request leaves its training domain. A
  request it cannot represent (a finite object, an aspheric surface) is not
  sent; the set says why. Nothing out of domain passes silently.
- `rows_of(optic)` / `start_optic(start, spec)`: a candidate as prescription
  rows (JSON), and back as an `Optic` with the specification's pupil,
  fields and wavelengths, as the construction's lens has them.
- `DesignSweepSpec`: a `flows.sweep` spec of three kinds of configuration:
  ``generate`` (the call), ``book`` (a construction by
  `design_two_doublets`, from a recipe) and ``generated`` (a candidate,
  optimised by `optimise_rms`). Each stores its spot, distortion, the
  optimiser's evaluations and time, and the lens's rows.

`protolens` needs torch and downloads its weights on first use (cached); a
call takes tens of seconds to minutes, so it runs through an executor. It is
the bridge's ``design`` extra.
===============================================================================
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely_optiland.imaging import paraxial_summary, prescription_optic
from ray_tracing_shapely_optiland.lens_design import Specification

try:  # the sweep spec needs the flows; the rest of this module does not
    from ray_tracing_shapely.flows.executors import Job
    from ray_tracing_shapely.flows.sweep import SweepSpec
except ImportError:  # pragma: no cover
    Job, SweepSpec = None, object  # type: ignore[assignment,misc]

#: The generator's training domain, as it states it.
DOMAIN = {"f_number": (0.95, 16.0), "half_field_deg": (2.0, 80.0), "elements": (1, 18)}

Row = Tuple[float, float, Optional[Tuple[str, str]]]
PROCEDURE = "ray_tracing_shapely_optiland.starting_points:design_job"
INSTALL = 'pip install "ray-tracing-shapely-optiland[design]"'


# --- the specification, as JSON -----------------------------------------------------------------------------

def spec_to_dict(spec: Specification) -> Dict[str, Any]:
    d = asdict(spec)
    d["wavelengths_um"] = list(d["wavelengths_um"])
    d["quality"] = list(d["quality"])
    if not d["quality"]:
        del d["quality"]          # a specification without targets keeps the JSON it had
    return d


def spec_from_dict(d: Dict[str, Any]) -> Specification:
    from ray_tracing_shapely_optiland.lens_design import QualityTarget  # noqa: PLC0415
    return Specification(**{**d, "wavelengths_um": tuple(d["wavelengths_um"]),
                            "quality": tuple(QualityTarget(**q) for q in d.get("quality", ()))})


# --- a candidate ----------------------------------------------------------------------------------------------

def _num(x: float) -> Any:
    return "inf" if math.isinf(x) else float(x)


def _unnum(x: Any) -> float:
    return math.inf if x == "inf" else float(x)


@dataclass
class GeneratedStart:
    """One candidate: its rank, element count, glasses, prescription rows and stop, metrics and flags."""

    rank: int
    n_elements: int
    glasses: List[Tuple[str, str]]
    rows: List[Row]
    stop: int
    metrics: Dict[str, float]
    flags: Dict[str, bool]

    def to_dict(self) -> Dict[str, Any]:
        return {"rank": self.rank, "n_elements": self.n_elements, "glasses": [list(g) for g in self.glasses],
                "rows": [[_num(r), _num(t), list(m) if m else None] for r, t, m in self.rows], "stop": self.stop,
                "metrics": dict(self.metrics), "flags": dict(self.flags)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GeneratedStart":
        return cls(rank=int(d["rank"]), n_elements=int(d["n_elements"]), glasses=[tuple(g) for g in d["glasses"]],
                   rows=[(_unnum(r), _unnum(t), tuple(m) if m else None) for r, t, m in d["rows"]],
                   stop=int(d["stop"]), metrics=dict(d["metrics"]), flags=dict(d["flags"]))


@dataclass
class GeneratedSet:
    """A call's result: the request, the candidates (best first), the generator's warnings, our domain notes,
    the time, and the error if no candidate came back (or the reason it was not asked)."""

    spec: Dict[str, Any]
    request: Dict[str, Any]
    starts: List[GeneratedStart] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    out_of_domain: List[str] = field(default_factory=list)
    seconds: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {**{k: getattr(self, k) for k in ("spec", "request", "warnings", "out_of_domain", "seconds", "error")},
                "starts": [s.to_dict() for s in self.starts]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GeneratedSet":
        return cls(spec=d["spec"], request=d["request"], starts=[GeneratedStart.from_dict(s) for s in d["starts"]],
                   warnings=list(d["warnings"]), out_of_domain=list(d["out_of_domain"]),
                   seconds=float(d["seconds"]), error=d["error"])


def domain_notes(spec: Specification, *, n_elements: Any = None, object_distance: float = math.inf,
                 aspheric: bool = False) -> Tuple[List[str], bool]:
    """Where a request leaves the generator's domain: ``(notes, fatal)``. Fatal: it cannot express the request
    at all (a finite object, an aspheric surface); the rest it may still answer, flagged."""
    notes, fatal = [], False
    if not math.isinf(object_distance):
        notes.append(f"a finite object ({object_distance:g} mm): the generator designs for an object at infinity")
        fatal = True
    if aspheric:
        notes.append("an aspheric surface: the generator designs spherical surfaces only")
        fatal = True
    lo, hi = DOMAIN["f_number"]
    if not lo <= spec.f_number <= hi:
        notes.append(f"F/{spec.f_number:g} is outside F/{lo:g}–{hi:g}")
    lo, hi = DOMAIN["half_field_deg"]
    if not lo <= spec.half_field_deg <= hi:
        notes.append(f"a half field of {spec.half_field_deg:g}° is outside {lo:g}–{hi:g}°")
    counts = [n_elements] if isinstance(n_elements, int) else list(n_elements or [])
    lo, hi = DOMAIN["elements"]
    if any(not lo <= int(c) <= hi for c in counts):
        notes.append(f"{n_elements} elements: outside {lo}–{hi}")
    return notes, fatal


def _is_air(material: Any) -> bool:
    # Air by its index at 0.55 µm; a material with no data there (an infrared one held at its band) is not air.
    import optiland.backend as be  # noqa: PLC0415
    try:
        return abs(float(np.ravel(be.to_numpy(material.n(0.55)))[0]) - 1.0) < 1e-3
    except ValueError:
        return False


def rows_of(optic: Any) -> Tuple[List[Row], int]:
    """An `Optic`'s surfaces between object and image as prescription rows (radius, thickness after, glass as
    ``(name, catalog)`` or None for air), and its stop's row number (from 1).

    Raises:
        ValueError: a surface that is not a sphere or a plane, or a glass not named with its catalogue.
    """
    import optiland.backend as be  # noqa: PLC0415
    z = np.ravel(be.to_numpy(optic.surfaces.positions))
    rows: List[Row] = []
    for k in range(1, optic.surfaces.num_surfaces - 1):
        s = optic.surfaces[k]
        kind = type(s.geometry).__name__
        if kind not in ("StandardGeometry", "Plane") or float(getattr(s.geometry, "k", 0.0) or 0.0) != 0.0:
            raise ValueError(f"surface {k} is a {kind} with conic {getattr(s.geometry, 'k', None)}: rows hold spheres")
        radius = float(np.ravel(be.to_numpy(s.geometry.radius))[0]) if kind == "StandardGeometry" else math.inf
        m = s.material_post
        if _is_air(m):
            medium = None
        else:
            name, catalog = getattr(m, "name", None), getattr(m, "_catalog", None)
            if not name or not catalog:
                raise ValueError(f"surface {k}: a glass without a name and catalogue ({type(m).__name__})")
            medium = (str(name), str(catalog))
        rows.append((radius, float(z[k + 1] - z[k]), medium))
    return rows, int(optic.surfaces.stop_index)


def start_optic(start: GeneratedStart, spec: Specification) -> Any:
    """The candidate as an `Optic` with the specification's pupil, fields (0, 0.7 and 1 of the half field) and
    wavelengths: the same as `lens_design.thicken` gives the construction."""
    h = spec.half_field_deg
    return prescription_optic(list(start.rows), epd=spec.epd, field_angles_deg=[0.0, 0.7 * h, h],
                              wavelengths_um=list(spec.wavelengths_um), primary_um=spec.primary_um, stop=start.stop)


def generate(spec: Specification, *, n_elements: Any, n: int = 8, max_ttl: Optional[float] = None,
             min_bfd: Optional[float] = None, effort: str = "fast", seed: int = 0, threads: int = 1,
             catalogs: Sequence[str] = ("schott",), object_distance: float = math.inf,
             aspheric: bool = False) -> GeneratedSet:
    """The generator's candidates for ``spec`` (its focal length, F-number and half field).

    ``seed`` and ``threads`` (torch's CPU threads) make a call repeatable, with the same versions. A request it
    cannot express (``object_distance`` finite, ``aspheric``) is not sent: the set is empty and its
    ``out_of_domain`` and ``error`` say why. No valid design is not an exception either: ``error`` holds the
    generator's message (it names the constraint most designs failed).

    Raises:
        ImportError: `optiland.design` or `protolens` is missing (the bridge's ``design`` extra).
    """
    request = {"n_elements": n_elements, "n": n, "max_ttl": max_ttl, "min_bfd": min_bfd, "effort": effort,
               "seed": seed, "threads": threads, "catalogs": list(catalogs)}
    notes, fatal = domain_notes(spec, n_elements=n_elements, object_distance=object_distance, aspheric=aspheric)
    out = GeneratedSet(spec=spec_to_dict(spec), request=request, out_of_domain=notes)
    if fatal:
        out.error = "not sent: " + "; ".join(notes)
        return out
    try:
        import torch  # noqa: PLC0415
        from optiland.design import StartingPointError, starting_points  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(f"generated starting points need optiland.design and protolens: {INSTALL}") from exc
    torch.set_num_threads(int(threads))
    counts = tuple(n_elements) if isinstance(n_elements, (list, tuple)) else n_elements
    t0 = time.perf_counter()
    try:
        found = starting_points(spec.f_number, spec.half_field_deg, spec.focal_length, n=n, n_elements=counts,
                                max_ttl=max_ttl, min_bfd=min_bfd, catalogs=list(catalogs), effort=effort, seed=seed,
                                device="cpu")
    except StartingPointError as exc:
        out.seconds, out.error = time.perf_counter() - t0, str(exc)
        return out
    out.seconds = time.perf_counter() - t0
    out.warnings = list(found.warnings)
    for p in found:
        rows, stop = rows_of(p.optic)
        flags = {k: bool(v) for k, v in p.flags.items()}
        if notes:
            flags["out_of_domain"] = True
        out.starts.append(GeneratedStart(rank=int(p.rank), n_elements=int(p.n_elements),
                                         glasses=[m for _, _, m in rows if m], rows=rows, stop=stop,
                                         metrics={k: float(v) for k, v in p.metrics.items()}, flags=flags))
    return out


# --- the comparison, as a sweep -------------------------------------------------------------------------------

def _measure(optic: Any, spec: Specification) -> Dict[str, Any]:
    from ray_tracing_shapely_optiland.lens_design import distortion_percent, rms_spot  # noqa: PLC0415
    p = paraxial_summary(optic)
    rms = [rms_spot(optic, h) for h in (0.0, 0.7, 1.0)]
    rows, stop = rows_of(optic)
    return {"metrics": {"rms_0_um": rms[0] * 1e3, "rms_07_um": rms[1] * 1e3, "rms_1_um": rms[2] * 1e3,
                        "efl": p["efl"], "track": p["total_track"],
                        "distortion_pct": distortion_percent(optic, spec.half_field_deg)},
            "rows": [[_num(r), _num(t), list(m) if m else None] for r, t, m in rows], "stop": stop}


def design_job(inputs: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
    """One configuration of `DesignSweepSpec` (an executor's procedure): ``kind`` is "generate", "book" or
    "generated"; see the class."""
    kind = inputs["kind"]
    spec = spec_from_dict(inputs["spec"])
    if kind == "generate":
        o = inputs.get("options", {})
        return generate(spec, **{**o, "object_distance": _unnum(o.get("object_distance", "inf"))}).to_dict()
    from ray_tracing_shapely.optical_elements.imaging import TwoGroup  # noqa: PLC0415
    from ray_tracing_shapely_optiland.lens_design import (  # noqa: PLC0415
        design_two_doublets, optimise_rms, rms_spot)
    t0 = time.perf_counter()
    if kind == "book":
        r = inputs["recipe"]
        groups = TwoGroup(**r["groups"])
        optic, report = design_two_doublets(spec, groups, [tuple(g) for g in r["glasses"]], r["targets"],
                                            x0=r.get("x0"), tie=r.get("tie"), vignetting=r.get("vignetting"),
                                            field_weights=r.get("field_weights"), edges=r.get("edges", "soft"),
                                            maxiter=int(r.get("maxiter", 400)))
        last = report.steps[-1]
        before = report.steps[0]["rms"]
        work = {"evaluations": float(last.get("evaluations", math.nan)), "optimise_s": float(last.get("seconds", math.nan))}
    elif kind == "generated":
        start = GeneratedStart.from_dict(inputs["start"])
        optic = start_optic(start, spec)
        vy = inputs.get("vignetting")
        if vy is not None:
            for fld, v in zip(optic.fields.fields, vy):
                fld.vy = float(v)
        before = [rms_spot(optic, h) for h in (0.0, 0.7, 1.0)]
        timing = optimise_rms(optic, spec, field_weights=inputs.get("field_weights"))
        work = {"evaluations": float(timing.get("evaluations", math.nan)), "optimise_s": float(timing["seconds"])}
    else:
        raise ValueError(f"unknown kind {kind!r}: generate, book or generated")
    out = _measure(optic, spec)
    out["metrics"].update({**work, "seconds": time.perf_counter() - t0,
                           "rms_1_before_um": before[2] * 1e3, "rms_0_before_um": before[0] * 1e3})
    return out


class DesignSweepSpec(SweepSpec):  # type: ignore[misc,valid-type]
    """A `flows.sweep.SweepSpec` of lens designs, one job each.

    A configuration is ``{"kind": ..., "lens": name, "spec": spec_to_dict(spec), ...}``:
    - ``"generate"``, with ``"options"`` (`generate`'s keywords): the metrics are the candidates' count, the
      call's time and the best candidate's spot as generated; the data is the `GeneratedSet`;
    - ``"book"``, with ``"recipe"`` (``groups``: `TwoGroup`'s fields; ``glasses``, ``targets``, optional ``x0``,
      ``tie``, ``vignetting``, ``field_weights``, ``edges``, ``maxiter``): `design_two_doublets`;
    - ``"generated"``, with ``"start"`` (a `GeneratedStart` as a dict) and optional ``vignetting`` and
      ``field_weights``: the candidate under the specification, optimised by `optimise_rms`.
    The last two store the RMS spot at 0, 0.7 and 1 of the field before and after, the distortion, the
    optimiser's evaluations and time, and the optimised lens's rows (the data).
    """

    name = "lens_designs"
    seconds = {"generate": 90.0, "book": 150.0, "generated": 90.0}
    #: A book design with hard edges: the constrained solves take longer (900 s for the telephoto, here).
    hard_seconds = 1200.0

    def work_s(self, config: Dict[str, Any], executor_kind: str) -> float:
        if config["kind"] == "book" and config.get("recipe", {}).get("edges") == "hard":
            return self.hard_seconds
        return self.seconds[config["kind"]]

    def jobs(self, config: Dict[str, Any], folder: Path, executor_kind: str) -> List[Any]:
        return [Job(PROCEDURE, dict(config), budget_s=self.work_s(config, executor_kind),
                    label=f"{config['kind']} {config.get('lens', '')}")]

    def merge(self, config: Dict[str, Any], results: List[Dict[str, Any]]) -> Dict[str, Any]:
        r = results[0]
        if config["kind"] == "generate":
            starts = r["starts"]
            best = min((s["metrics"].get("rms_spot_um", math.inf) for s in starts), default=math.nan)
            return {"metrics": {"candidates": len(starts), "seconds": r["seconds"], "best_rms_um": best,
                                "failed": int(r["error"] is not None)}, "curves": {}, "data": r}
        return {"metrics": r["metrics"], "curves": {}, "data": {"rows": r["rows"], "stop": r["stop"]}}


__all__ = ["DOMAIN", "DesignSweepSpec", "GeneratedSet", "GeneratedStart", "design_job", "domain_notes", "generate",
           "rows_of", "spec_from_dict", "spec_to_dict", "start_optic"]
