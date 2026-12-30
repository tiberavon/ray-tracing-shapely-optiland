"""
Python-specific module: lens_blocks -- an imaging lens designed as blocks: specification, construction, optimised lens, views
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
A lens from its specification, as a graph
===============================================================================
    lens_specification --+--> two_doublet_lens --> optimise_lens --+--> lens_metrics
                         |                                         +--> lens_view (2D, 3D)
                         +--> generated_lens -----------------------+--> lens_section --> trace --> scene_view
                                                                    +--> edit_lens (scale, reverse, split, bend, reaim,
                                                                    |    decentre, remove, move_stop, conic)
                                                                    +--> lens_merit
    merit_function --> optimise_lens (merit)
    spectral_weights --> optimise_lens (wavelength_weights)
    lens --> prescription_of_lens --> (lens_prescription) --> lens_from_prescription (+ lens_specification) --> lens

Three value types travel on the wires:

- ``lens_specification``: what the lens must do (`lens_design.Specification`):
  focal length, F-number, half field, wavelengths, and its length if held.
- ``lens``: a lens (`Lens`): its specification, its Optiland ``Optic``, and the
  steps that made it, each with its first-order data, wave coefficients and
  spot. Its JSON form carries its record (``prescription``), from which the
  same ``Optic`` is made again; the earlier form's prescription rows, stop and
  vignetting are kept beside it for a lens of spheres.
- ``lens_prescription``: a lens's record (the core's `LensPrescription`,
  ``P-LENS-PRESCRIPTION``), every surface and the system data, with no
  specification and no steps.

A block never changes the lens it is given: `optimise_lens` and `edit_lens`
work on a copy. `edit_lens` does one operation (`EDITS`), each taking only its
own inputs: the operations of Sasián's §11.5–11.6 (`lens_operations`), a glass
moved off the axis, and three edits of the record (`steps`). `scale_lens`,
`reverse_lens`, `split_lens_element`, `bend_lens_element`, `reaim_lens` and
`lens_offsets` are the same operations as blocks of their own. `optimise_lens`
runs a staged merit function (the ``merit`` type) when given one.
`lens_merit` reads `optimise_lens`'s merit function by the categories of
eq. 11.2; `spectral_weights` weighs the wavelengths by the eye (Table 11.1).

`two_doublet_lens` is the book's construction (`lens_design.construct_two_doublets`:
thin, thickened, Seidel re-solved); `optimise_lens` the real-ray step
(`lens_design.optimise_rms`). Wired in turn, they give the same lens as
`design_two_doublets`. `generated_lens` is the other start
(`starting_points.generate`, the ``design`` extra). `lens_section` puts the
lens in the 2D scene (`lens_section`), lit at its fields, for the core's
``trace`` and ``scene_view``, and says how its 2D trace agrees with Optiland's.

This module imports Optiland only when a block runs.
===============================================================================
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ray_tracing_shapely.blocks.registry import block
from ray_tracing_shapely.blocks.types import (AXIS, BOOL, INTEGER, JSON, LENS_PRESCRIPTION, NUMBER, PICTURE, SCENE, TEXT,
                                              BlockTypeError, Choice, ListOf,
                                              Optional_, Picture, Quantity, ValueType, register_type)

from .imaging import C_LINE_UM, D_LINE_UM, F_LINE_UM

#: The wavelengths a specification may name: the F, d and C lines (µm), or d alone.
COLOURS = {"F, d, C": (F_LINE_UM, D_LINE_UM, C_LINE_UM), "d": (D_LINE_UM,)}
#: Where the stop of a two-doublet lens stands, given by name.
STOPS = ("A", "B", "telecentric")


# --- the values ----------------------------------------------------------------------------------------------

def _num(x: float) -> Any:
    return "inf" if math.isinf(x) else float(x)


def _unnum(x: Any) -> float:
    return math.inf if x == "inf" else float(x)


@dataclass(eq=False)
class Lens:
    """A lens on a wire (the block type ``lens``).

    Attributes:
        spec: What it must do (`lens_design.Specification`).
        optic: Its Optiland ``Optic``.
        steps: What made it, in order: each step's name, first-order data (``paraxial``), wave coefficients
            (``waves``) and RMS spot at 0, 0.7 and 1 of the field (``rms``, mm).
        construction: The construction's numbers, as `lens_design.DesignReport` keeps them; empty for a lens
            not constructed here.
    """

    spec: Any
    optic: Any
    steps: List[Dict[str, Any]] = field(default_factory=list)
    construction: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> "Lens":
        return Lens(self.spec, copy.deepcopy(self.optic), copy.deepcopy(self.steps), dict(self.construction))

    def report(self) -> Any:
        """Its `lens_design.DesignReport`: the specification, the construction, each step, and the lens as it is
        now (prescription, spot against field, distortion, relative illumination), as `design_two_doublets`
        gives it."""
        from .lens_design import DesignReport, finish_report  # noqa: PLC0415
        from .starting_points import rows_of  # noqa: PLC0415
        glasses = sorted({f"{m[0]} ({m[1]})" for _, _, m in rows_of(self.optic)[0] if m})
        report = DesignReport(spec=self.spec, construction=dict(self.construction), steps=copy.deepcopy(self.steps),
                              glasses=glasses)
        return finish_report(self.optic, report)

    @property
    def prescription(self) -> Any:
        """Its record (`P-LENS-PRESCRIPTION`), read from the optic as it is now (`lens_prescription.prescription_of`),
        with the citation its construction keeps (a lens from the collection). Once a step after the first has
        changed it, the citation names the design as its origin, and the steps since."""
        from .lens_prescription import prescription_of  # noqa: PLC0415
        record = prescription_of(self.optic, name=self.spec.name)
        citation = self.construction.get("citation")
        if not citation:
            return record
        since = [str(s.get("step")) for s in self.steps[1:]]
        if since:
            citation = f"Derived from a published design, changed since by: {', '.join(since)}. The design: {citation}"
        return dataclasses.replace(record, citation=citation)

    def to_dict(self) -> Dict[str, Any]:
        """Its JSON form: the specification, the record (``prescription``), the steps and the construction; and,
        for readers of the earlier form, the rows, stop, vignetting and group offsets."""
        from .lens_section import group_offsets  # noqa: PLC0415
        from .starting_points import rows_of, spec_to_dict  # noqa: PLC0415
        out = {"spec": spec_to_dict(self.spec), "prescription": self.prescription.to_dict(),
               "steps": self.steps, "construction": self.construction}
        try:
            rows, stop = rows_of(self.optic)
            offsets = group_offsets(self.optic)
        except ValueError:          # a surface the earlier form cannot hold (a conic, an asphere): the record only
            return out
        out.update({"rows": [[_num(r), float(t), list(m) if m else None] for r, t, m in rows], "stop": stop,
                    "vignetting": [float(f.vy) for f in self.optic.fields.fields]})
        if any(o != (0.0, 0.0) for o in offsets):
            out["offsets"] = [[float(d), float(t)] for d, t in offsets]
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Lens":
        from .imaging import prescription_optic  # noqa: PLC0415
        from .starting_points import spec_from_dict  # noqa: PLC0415
        spec = spec_from_dict(d["spec"])
        if d.get("prescription"):
            from ray_tracing_shapely.optical_elements.imaging.prescription import LensPrescription  # noqa: PLC0415

            from .lens_prescription import optic_of  # noqa: PLC0415
            optic = optic_of(LensPrescription.from_dict(d["prescription"]))
            return cls(spec, optic, list(d.get("steps") or []), dict(d.get("construction") or {}))
        h = spec.half_field_deg
        rows = [(_unnum(r), float(t), tuple(m) if m else None) for r, t, m in d["rows"]]
        optic = prescription_optic(rows, epd=spec.epd, field_angles_deg=[0.0, 0.7 * h, h],
                                   wavelengths_um=list(spec.wavelengths_um), primary_um=spec.primary_um, stop=int(d["stop"]))
        for f, vy in zip(optic.fields.fields, d.get("vignetting") or []):
            f.vy = float(vy)
        if d.get("offsets"):
            from .lens_section import moved_optic  # noqa: PLC0415
            optic = moved_optic(optic, [(float(a), float(b)) for a, b in d["offsets"]])
        return cls(spec, optic, list(d.get("steps") or []), dict(d.get("construction") or {}))

    def __repr__(self) -> str:
        return f"Lens({self.spec.name!r}, {self.optic.surfaces.num_surfaces - 2} surfaces, steps={[s['step'] for s in self.steps]})"


class _SpecType(ValueType):
    """A `lens_design.Specification`; its JSON form is `starting_points.spec_to_dict`'s."""

    name = "lens_specification"

    def parse(self, value, where="value"):
        from .lens_design import Specification  # noqa: PLC0415
        from .starting_points import spec_from_dict  # noqa: PLC0415
        if isinstance(value, Specification):
            return value
        if not isinstance(value, dict) or "focal_length" not in value:
            raise BlockTypeError(f"{where}: expected a lens specification, from lens_specification")
        return spec_from_dict(value)

    def format(self, live):
        from .starting_points import spec_to_dict  # noqa: PLC0415
        return spec_to_dict(live)


class _LensType(ValueType):
    """A `Lens`; its JSON form is `Lens.to_dict`'s."""

    name = "lens"

    def parse(self, value, where="value"):
        if isinstance(value, Lens):
            return value
        if not isinstance(value, dict) or not ("rows" in value or "prescription" in value) or "spec" not in value:
            raise BlockTypeError(f"{where}: expected a lens, from two_doublet_lens, optimise_lens or generated_lens")
        return Lens.from_dict(value)

    def format(self, live):
        return live.to_dict()


#: The merit function's JSON form.
MERIT_FORMAT = "lens_merit_function/1"
#: A stage's settings and their defaults, as `optimise_lens` takes them.
STAGE_DEFAULTS: Dict[str, Any] = {"maxiter": 400, "distortion_weight": 0.0, "field_weights": None,
                                  "wavelength_weights": None, "method": "lm", "edges": "soft"}


class _MeritType(ValueType):
    """The optimiser's merit function as stages (``merit``): each stage `optimise_lens`'s settings, run in turn."""

    name = "merit"

    def parse(self, value, where="value"):
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, dict) or value.get("format") != MERIT_FORMAT:
            raise BlockTypeError(f"{where}: expected a merit function ({MERIT_FORMAT}), from merit_function")
        stages = value.get("stages")
        if not isinstance(stages, list) or not stages:
            raise BlockTypeError(f"{where}: a merit function has at least one stage")
        for k, st in enumerate(stages):
            unknown = sorted(set(st) - set(STAGE_DEFAULTS) - {"label"})
            if unknown:
                raise BlockTypeError(f"{where}: stage {k + 1}: no setting {', '.join(unknown)}")
        return {"format": MERIT_FORMAT, "stages": [{**STAGE_DEFAULTS, **st} for st in stages]}

    def format(self, live):
        return live


LENS_SPEC, LENS, MERIT = _SpecType(), _LensType(), _MeritType()
for _t in (LENS_SPEC, LENS, MERIT):
    register_type(_t)


def _snapshot(lens_optic: Any, spec: Any, step: str, **extra: float) -> Dict[str, Any]:
    from .lens_design import _snapshot as snap  # noqa: PLC0415
    return snap(lens_optic, spec, step, **extra)


def _glasses(names: Sequence[str], catalog: str) -> List[tuple]:
    from .catalogue import CatalogueError, catalogue_glass  # noqa: PLC0415
    if len(names) != 4:
        raise BlockTypeError(f"two_doublet_lens: four glasses, front doublet first, got {len(names)}")
    for name in names:
        try:
            catalogue_glass(name, catalog)
        except CatalogueError as exc:
            raise BlockTypeError(f"two_doublet_lens: {exc}") from None
    return [(str(n), str(catalog)) for n in names]


# --- the blocks ----------------------------------------------------------------------------------------------

@block(inputs={"name": (TEXT, "what the lens is called, for its report"),
               "focal_length": (Quantity("mm"), "the effective focal length"),
               "f_number": (NUMBER, "the F-number: the focal length over the entrance pupil's diameter"),
               "half_field": (Quantity("deg"), "the half field angle, the object at infinity"),
               "total_track": (Optional_(Quantity("mm")), "the length from the first surface to the image, held by "
                                                          "the optimisation; none: free"),
               "colour": (Choice(tuple(COLOURS)), "the wavelengths: the F, d and C lines (d primary), or d alone")},
       outputs={"specification": LENS_SPEC})
def lens_specification(name: str, focal_length: float, f_number: float, half_field: float,
                       total_track: Optional[float] = None, colour: str = "F, d, C") -> Any:
    """What a lens must do: its focal length, F-number, field and colour, and its length if held.

    Raises:
        BlockTypeError: A focal length, F-number or track that is not positive, a half field not in (0°, 90°).
    """
    from .lens_design import Specification  # noqa: PLC0415
    if not focal_length > 0.0:
        raise BlockTypeError(f"lens_specification: the focal length must be positive, got {focal_length:g} mm")
    if not f_number > 0.0:
        raise BlockTypeError(f"lens_specification: the F-number must be positive, got {f_number:g}")
    if not 0.0 < half_field < 90.0:
        raise BlockTypeError(f"lens_specification: the half field is between 0 and 90 degrees, got {half_field:g}")
    if total_track is not None and not total_track > 0.0:
        raise BlockTypeError(f"lens_specification: the total track must be positive, got {total_track:g} mm")
    waves = COLOURS[colour]
    return Specification(name, float(focal_length), float(f_number), float(half_field), waves, waves[len(waves) // 2],
                         None if total_track is None else float(total_track))


@block(inputs={"specification": (LENS_SPEC, "what the lens must do, from lens_specification"),
               "glasses": (ListOf(TEXT), "the four elements' glasses, front doublet first, each by its catalogue name"),
               "targets": (ListOf(TEXT), "four conditions the shapes are solved for (two with a tie): spherical, coma, "
                                         "astigmatism, distortion, flattened field, A spherical, B spherical, A coma, "
                                         "B coma, A cemented, B cemented"),
               "f_A": (Optional_(Quantity("mm")), "the front group's focal length; none: the layout's"),
               "d": (Optional_(Quantity("mm")), "the two groups' separation; none: the layout's"),
               "layout": (Optional_(JSON), "a first_order_layout's layout, in place of f_A, d and f_B: its groups' "
                                           "focal lengths and separation"),
               "f_B": (Optional_(Quantity("mm")), "the rear group's focal length; none: the one that gives the "
                                                  "specification's focal length"),
               "catalog": (TEXT, "the glasses' catalogue: schott, ohara, hoya, ..."),
               "stop": (Choice(STOPS), "where the stop is: at group A, at group B, or where the exit pupil is at "
                                       "infinity (telecentric, in front of A)"),
               "stop_at": (Optional_(Quantity("mm")), "the stop's distance from group A instead: negative in front of "
                                                      "it, from 0 to d between the groups"),
               "tie": (Optional_(Choice(("copy", "mirror"))), "group B's shapes from group A's: copy (the same "
                                                              "doublet), mirror (the same doublet turned round)"),
               "x0": (Optional_(JSON), "a start for the four shapes, [X1, X2, X3, X4], to pick one of several "
                                       "solutions"),
               "vignetting": (Optional_(JSON), "Optiland's vignetting factor vy at the three design fields, [0, 0, "
                                               "0.3]: the pupil narrowed there to 1 - vy"),
               "edges": (Choice(("soft", "hard")), "how every edge is kept (1 mm in glass, 0.1 mm in air): soft, as "
                                                    "weighted terms at the paraxial height, which the solve can trade "
                                                    "away; hard, as constraints at the real rays' height, which it "
                                                    "cannot cross (Optiland's dls; slower, buildable)")},
       outputs={"lens": LENS, "construction": (JSON, "the construction: the groups, the stop, the targets, the "
                                                     "shapes, their residuals, the thin wave coefficients, in "
                                                     "words; and under numbers, the same as numbers (f_A, f_B, d, "
                                                     "shapes, curvatures, residuals, thin_waves), for value_at")})
def two_doublet_lens(specification: Any, glasses: List[str], targets: List[str], f_A: Optional[float] = None,
                     d: Optional[float] = None, layout: Any = None, f_B: Optional[float] = None,
                     catalog: str = "schott", stop: str = "A", stop_at: Optional[float] = None,
                     tie: Optional[str] = None, x0: Any = None, vignetting: Any = None,
                     edges: str = "soft") -> Dict[str, Any]:
    """A lens of two achromatic doublets by the book's construction (Sasián, ch. 8).

    The thin solution for four primary-aberration conditions, thickened, its Seidel sums re-solved to the thin
    ones.

    Raises:
        BlockTypeError: A glass not in the catalogue, a layout that has no rear group, a target not known, f_A and d
            both given and missing, a layout given with them, or a solve that does not converge, with the reason.
    """
    from ray_tracing_shapely.optical_elements.imaging import TwoGroup  # noqa: PLC0415
    from .lens_design import TARGETS, construct_two_doublets  # noqa: PLC0415
    spec = specification
    if layout is not None:
        if f_A is not None or d is not None or f_B is not None:
            raise BlockTypeError("two_doublet_lens: a layout gives f_A, f_B and d; give the layout or them, not both")
        try:
            f_A, f_B, d = (float(layout[k]) for k in ("front_focal_length", "rear_focal_length", "separation"))
        except (KeyError, TypeError, ValueError):
            raise BlockTypeError("two_doublet_lens: a layout is first_order_layout's, with front_focal_length, "
                                 "rear_focal_length and separation") from None
    elif f_A is None or d is None:
        raise BlockTypeError("two_doublet_lens: give f_A and d, or a layout")
    pairs = _glasses(glasses, catalog)
    unknown = [t for t in targets if t not in TARGETS]
    if unknown:
        raise BlockTypeError(f"two_doublet_lens: no target {', '.join(map(repr, unknown))}; targets: "
                             f"{', '.join(TARGETS)}")
    f = spec.focal_length
    if f_B is None:
        if math.isclose(f_A, f):
            raise BlockTypeError("two_doublet_lens: with f_A equal to f, no rear group gives that focal length")
        f_B = f * (f_A - d) / (f_A - f)
    try:
        groups = TwoGroup(float(f_A), float(f_B), float(d), epd=spec.epd, half_field=spec.half_field_deg,
                          stop=1 if stop == "B" else 0, stop_at=stop_at)
        if stop == "telecentric" and stop_at is None:
            groups = groups.telecentric_stop()
        optic, report = construct_two_doublets(spec, groups, pairs, list(targets), x0=x0, vignetting=vignetting, tie=tie,
                                               edges=edges)
    except (ValueError, RuntimeError) as exc:
        raise BlockTypeError(f"two_doublet_lens: {exc}") from None
    return {"lens": Lens(spec, optic, list(report.steps), dict(report.construction)),
            "construction": {**report.construction, "numbers": dict(report.numbers)}}


@block(inputs={"lens": (LENS, "the lens to optimise; it is not changed: a copy is"),
               "maxiter": (INTEGER, "the most iterations of the least-squares solver"),
               "distortion_weight": (NUMBER, "above 0, Seidel distortion is also held near zero, with this weight"),
               "field_weights": (Optional_(JSON), "the spot's weight at the three design fields, [1, 0.5, 0.2]; "
                                                  "none: all 1"),
               "wavelength_weights": (Optional_(JSON), "the spot's weight at each wavelength of the specification, "
                                                       "for example the eye's from spectral_weights; none: all 1"),
               "method": (Choice(("lm", "trf")), "Optiland's least-squares method with soft edges: lm "
                                                 "(Levenberg-Marquardt) or trf"),
               "edges": (Choice(("soft", "hard")), "how every edge is kept (1 mm in glass, 0.1 mm in air): soft, as "
                                                    "weighted terms at the paraxial height, which the solve can trade "
                                                    "away; hard, as constraints at the real rays' height, which it "
                                                    "cannot cross (Optiland's dls; slower, buildable)"),
               "merit": (Optional_(MERIT), "a staged merit function, from merit_function: its stages run in turn, "
                                           "and the other settings stay at their defaults; none: one stage, these "
                                           "settings")},
       outputs={"lens": LENS})
def optimise_lens(lens: Lens, maxiter: int = 400, distortion_weight: float = 0.0, field_weights: Any = None,
                  method: str = "lm", edges: str = "soft", wavelength_weights: Any = None, merit: Any = None) -> Lens:
    """The lens optimised with real rays (`lens_design.optimise_rms`).

    The RMS spot at three fields and every wavelength is minimised, the focal length held (and the track, if
    specified), every edge kept (``edges``: soft or hard). With ``merit``, each of its stages in turn, each a step.

    Raises:
        BlockTypeError: Fewer than one iteration, not one weight per field, or a merit function given with other
            settings changed.
    """
    from .lens_design import _edge_words, optimise_rms  # noqa: PLC0415
    own = {"maxiter": maxiter, "distortion_weight": distortion_weight, "field_weights": field_weights,
           "wavelength_weights": wavelength_weights, "method": method, "edges": edges}
    if merit is not None:
        changed = sorted(k for k, v in own.items() if v != STAGE_DEFAULTS[k])
        if changed:
            raise BlockTypeError(f"optimise_lens: a merit function holds its stages' settings; not also "
                                 f"{', '.join(changed)}")
        stages = merit["stages"]
    else:
        stages = [dict(own, label="")]
    out = lens.copy()
    for st in stages:
        if st["maxiter"] < 1:
            raise BlockTypeError(f"optimise_lens: maxiter is at least 1, got {st['maxiter']}")
        try:
            timing = optimise_rms(out.optic, out.spec, maxiter=int(st["maxiter"]),
                                  distortion_weight=float(st["distortion_weight"]), method=st["method"],
                                  field_weights=st["field_weights"], edges=st["edges"],
                                  wavelength_weights=st["wavelength_weights"])
        except ValueError as exc:
            raise BlockTypeError(f"optimise_lens: {exc}") from None
        out.construction["edges"] = _edge_words(st["edges"])
        if st["field_weights"] is not None:
            out.construction["field weights"] = ", ".join(f"{v:g}" for v in st["field_weights"])
        if st["wavelength_weights"] is not None:
            out.construction["wavelength weights"] = ", ".join(f"{v:.4g}" for v in st["wavelength_weights"])
        name = "optimised (RMS spot)" + (f": {st['label']}" if st.get("label") else "")
        out.steps.append(_snapshot(out.optic, out.spec, name, **timing))
    return out


@block(inputs={"specification": (LENS_SPEC, "what the lens must do, from lens_specification"),
               "n_elements": (INTEGER, "how many elements"),
               "max_ttl": (Optional_(Quantity("mm")), "the longest the lens may be, first surface to image"),
               "seed": (INTEGER, "the start of the generator's random numbers: the same seed, the same candidates"),
               "pick": (INTEGER, "which valid candidate, from 0, in the generator's order"),
               "candidates": (INTEGER, "how many candidates are asked for")},
       outputs={"lens": LENS, "generated": (JSON, "every candidate: its flags, the generator's notes and ours")})
def generated_lens(specification: Any, n_elements: int, max_ttl: Optional[float] = None, seed: int = 0, pick: int = 0,
                   candidates: int = 8) -> Dict[str, Any]:
    """A start from a learned generator, instead of the book's construction (about a minute a call).

    ``protolens``, through Optiland's ``optiland.design``; it needs the bridge's ``design`` extra.

    Raises:
        BlockTypeError: The extra not installed, the request not sent or refused, or no valid candidate to pick.
    """
    from .starting_points import generate, start_optic  # noqa: PLC0415
    spec = specification
    try:
        got = generate(spec, n_elements=int(n_elements), n=int(candidates), max_ttl=max_ttl, seed=int(seed))
    except ImportError as exc:
        raise BlockTypeError(f"generated_lens: {exc}") from None
    if got.error:
        raise BlockTypeError(f"generated_lens: {got.error}")
    valid = [s for s in got.starts if s.flags.get("valid", True)]
    if not 0 <= pick < len(valid):
        raise BlockTypeError(f"generated_lens: {len(valid)} valid candidate(s); pick {pick} is not one of them")
    optic = start_optic(valid[pick], spec)
    lens = Lens(spec, optic, [_snapshot(optic, spec, f"generated (seed {seed}, candidate {pick})")])
    return {"lens": lens, "generated": got.to_dict()}


@block(inputs={"lens": (LENS, "the lens")},
       outputs={"metrics": (JSON, "its first-order data, wave coefficients (waves at the primary wavelength), "
                                  "RMS spot at 0, 0.7 and 1 of the field (µm), distortion (%), and each step's"),
                "listing": (JSON, "surface by surface, as a report prints it: radius, thickness after, the medium "
                                  "after, the stop"),
                "prescription": (LENS_PRESCRIPTION, "its record (P-LENS-PRESCRIPTION), every surface and the system")})
def lens_metrics(lens: Lens) -> Dict[str, Any]:
    """What a lens does, and what made it: its numbers now, and each step's."""
    from .imaging import paraxial_summary, wave_coefficients  # noqa: PLC0415
    from .lens_design import distortion_percent, rms_spot, surface_listing  # noqa: PLC0415
    o, s = lens.optic, lens.spec
    rms = {f"{h:g}": 1000.0 * rms_spot(o, h) for h in (0.0, 0.7, 1.0)}
    steps = [{"step": st["step"], "rms_um": [1000.0 * r for r in st["rms"]],
              **{k: st[k] for k in ("seconds", "evaluations") if k in st}} for st in lens.steps]
    return {"metrics": {"name": s.name, "paraxial": paraxial_summary(o), "waves": wave_coefficients(o), "rms_um": rms,
                        "distortion_pct": distortion_percent(o, s.half_field_deg), "steps": steps},
            "listing": surface_listing(o), "prescription": lens.prescription}


@block(inputs={"lens": (LENS, "the lens")},
       outputs={"prescription": (LENS_PRESCRIPTION, "its record: every surface (radius, conic, aspheric terms, "
                                                    "thickness, medium, semi-diameter) and the system (stop, aperture, "
                                                    "fields, wavelengths, object)")})
def prescription_of_lens(lens: Lens) -> Any:
    """A lens's record (`P-LENS-PRESCRIPTION`), to save, compare or hand to another tool."""
    return lens.prescription


@block(inputs={"prescription": (LENS_PRESCRIPTION, "the lens's record"),
               "specification": (LENS_SPEC, "what the lens must do, from lens_specification")},
       outputs={"lens": (LENS, "the lens, with one step: the record as given")})
def lens_from_prescription(prescription: Any, specification: Any) -> Lens:
    """A lens from its record and a specification: the record's optic exactly, its first step a snapshot of it."""
    from .lens_prescription import optic_of  # noqa: PLC0415
    optic = optic_of(prescription)
    return Lens(specification, optic, [_snapshot(optic, specification, "from a prescription")])


@block(inputs={"lens": (LENS, "the lens to draw"),
               "view": (Choice(("2D", "3D")), "2D: its section, with meridional rays (Optiland's draw); 3D: rendered "
                                              "off-screen (needs VTK)"),
               "rays": (INTEGER, "rays drawn per field")},
       outputs={"picture": PICTURE})
def lens_view(lens: Lens, view: str = "2D", rays: int = 5) -> Picture:
    """A picture of the lens, with its rays coloured by field (2D) or by wavelength (3D)."""
    from .blocks import _as_picture  # noqa: PLC0415
    if view == "2D":
        fig, _ = lens.optic.draw(num_rays=int(rays), figsize=(9, 3.5), title=lens.spec.name, show=False)
        return _as_picture(fig)
    import base64  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    try:
        from optiland.visualization.system.optic_viewer_3d import OpticViewer3D  # noqa: PLC0415
    except ImportError as exc:
        raise BlockTypeError(f"lens_view: the 3D view needs VTK ({exc})") from None
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(OpticViewer3D(lens.optic).save_image(Path(tmp) / "lens_3d.png", camera="iso", figsize=(900, 420),
                                                         num_rays=int(rays)))
        data = png.read_bytes()
    width, height = (int.from_bytes(data[k:k + 4], "big") for k in (16, 20))
    return Picture(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                   f'viewBox="0 0 {width} {height}" width="{width}" height="{height}"><image width="{width}" '
                   f'height="{height}" xlink:href="data:image/png;base64,{base64.b64encode(data).decode("ascii")}"/></svg>')


@block(inputs={"lens": (LENS, "the lens"),
               "ray_density": (NUMBER, "the scene's ray density: rays per mm of each field's beam, about"),
               "wavelength": (Optional_(Quantity("nm")), "the wavelength of the glasses' indices; none: the primary"),
               "axis": (Optional_(AXIS), "the axis to lay the lens along, its first vertex at the axis's point; none: "
                                         "its own, 'axis', along +x from the origin"),
               "fields": (Optional_(ListOf(NUMBER)), "the fields lit, as shares of the half field (1 its edge); none: "
                                                     "0, 0.7 and 1"),
               "traced": (BOOL, "also run the 2D simulator on the section, in a barrel, into an agent context named "
                                "after the lens ('<name> (2D)'), its faces mapped to the lens's surfaces: for ghost "
                                "paths, the rim that stops a ray, total internal reflection"),
               "overfill": (NUMBER, "traced: each beam's width over the lens's own pupil (1.3: 30 % wider), so the "
                                    "rims and the stop have light to stop")},
       outputs={"scene": SCENE, "check": (JSON, "the 2D trace against Optiland's: the same meridional rays' heights on "
                                                "the image plane, the worst difference and whether it is within the "
                                                "stated tolerance"),
                "traced": (JSON, "traced: the agent context the run went into, its segments, the rays that reached "
                                 "the image and the three surface tables' row counts; empty otherwise")})
def lens_section(lens: Lens, ray_density: float = 0.5, wavelength: Optional[float] = None, axis: Any = None,
                 fields: Optional[List[float]] = None, traced: bool = False, overfill: float = 1.0) -> Dict[str, Any]:
    """The lens in the 2D scene, along an axis, lit at its fields, and its 2D trace checked against Optiland's.

    Each glass a SingletLens bound to the axis, a cemented face shared by two, the stop two blockers, a parallel
    beam at each field that is the lens's own (its real chief ray's angle, between its real marginal rays:
    `lens_section.lit_section`), and a detector ``image`` on the image plane. A group moved in the lens
    (`lens_offsets`) is moved alike. Solid (`to_3d`, revolve), the lens turns about the axis, each glass moved off
    it about its own line, and the stop is a ring.

    Traced (``traced``), the section is also run by the 2D simulator in a barrel (`lens_section.traced_section`)
    into an agent context named after the lens, whose database maps each face to the lens's surface: the
    questions the sequential trace cannot see (ghost paths, the rim that stops a ray, total internal reflection)
    are asked there with the core's 2D tools, after ``set_active_context``.

    Raises:
        BlockTypeError: A lens with an asphere or a mirror, or a density or overfill that is not positive.
    """
    from .lens_section import compare_section, lit_section, traced_section  # noqa: PLC0415
    if not ray_density > 0.0:
        raise BlockTypeError(f"lens_section: the ray density must be positive, got {ray_density:g}")
    w = None if wavelength is None else float(wavelength) / 1000.0
    shares = [0.0, 0.7, 1.0] if fields is None else [float(f) for f in fields]
    try:
        check = compare_section(lens.optic, wavelength_um=w)
        scene = lit_section(lens.optic, shares, ray_density=ray_density, axis=axis, wavelength_um=w)
    except ValueError as exc:
        raise BlockTypeError(f"lens_section: {exc}") from None
    check.pop("table")
    run: Dict[str, Any] = {}
    if traced:
        try:
            run = traced_section(lens.optic, shares, ray_density=ray_density, overfill=float(overfill),
                                 wavelength_um=w, axis=axis, context_name=f"{lens.spec.name} (2D)")
        except ValueError as exc:
            raise BlockTypeError(f"lens_section: {exc}") from None
        run.pop("faces")
    return {"scene": scene, "check": check, "traced": run}


# --- editing a lens: one block, its operations (Sasián, §11.5-11.6) ------------------------------------------

#: The operations of `edit_lens`, each with the inputs it takes and their defaults (None: it needs the input).
EDITS: Dict[str, Dict[str, Any]] = {
    "scale": {"focal_length": None},
    "reverse": {},
    "split": {"element": 1, "share": 0.5, "gap": 0.5},
    "bend": {"element": 1, "shape": 0.0},
    "reaim": {"half_field_deg": None, "f_number": None, "maxiter": 400, "thicknesses": False},
    "decentre": {"element": 1, "decenter": 0.0, "tilt": 0.0},
    "remove": {"element": None},
    "move_stop": {"surface": None},
    "conic": {"surface": None, "conic": 0.0},
}


def _operated(lens: Lens, optic: Any, step: str, spec: Any = None, **extra: float) -> Lens:
    out = Lens(lens.spec if spec is None else spec, optic, copy.deepcopy(lens.steps), dict(lens.construction))
    out.steps.append(_snapshot(out.optic, out.spec, step, **extra))
    return out


def _on_record(lens: Lens, edit: Any, step: str) -> Lens:
    from .lens_general import index_of  # noqa: PLC0415
    from .lens_prescription import optic_of  # noqa: PLC0415
    record = lens.prescription
    return _operated(lens, optic_of(edit(record, index_of(record.primary_um))), step)


def _edit(lens: Lens, op: str, where: str, **given: Any) -> Lens:
    """The lens with one operation done (`EDITS`): what `edit_lens` and the five blocks it generalises run.

    Raises:
        BlockTypeError: an input the operation does not take or lacks, or an operation the lens refuses.
    """
    from ray_tracing_shapely.optical_elements.imaging import steps  # noqa: PLC0415

    from . import lens_operations as ops  # noqa: PLC0415
    takes = EDITS[op]
    extra = sorted(k for k, v in given.items() if v is not None and k not in takes)
    if extra:
        raise BlockTypeError(f"{where}: {op} takes {', '.join(takes) or 'no input'}; not {', '.join(extra)}")
    a = {k: (given[k] if given.get(k) is not None else d) for k, d in takes.items()}
    missing = sorted(k for k, v in a.items() if v is None)
    if missing:
        raise BlockTypeError(f"{where}: {op} needs {', '.join(missing)}")
    try:
        if op == "scale":
            f = float(a["focal_length"])
            if not f > 0.0:
                raise BlockTypeError(f"{where}: the focal length must be positive, got {f:g} mm")
            out = lens.copy()
            k = f / out.spec.focal_length
            out.optic.updater.scale_system(k)
            track = out.spec.total_track
            out.spec = dataclasses.replace(out.spec, focal_length=f, total_track=None if track is None else track * k)
            out.steps.append(_snapshot(out.optic, out.spec, f"scaled by {k:.6g}"))
            return out
        if op == "reverse":
            return _operated(lens, ops.reversed_lens(lens.optic), "reversed")
        if op == "split":
            e, share = int(a["element"]), float(a["share"])
            return _operated(lens, ops.split_element(lens.optic, e, share=share, gap=float(a["gap"])),
                             f"element {e} split ({share:g} of its power first)")
        if op == "bend":
            e, shape = int(a["element"]), float(a["shape"])
            return _operated(lens, ops.bent_element(lens.optic, e, shape), f"element {e} bent to shape {shape:g}")
        if op == "reaim":
            h, fn, maxiter = float(a["half_field_deg"]), float(a["f_number"]), int(a["maxiter"])
            if maxiter < 0:
                raise BlockTypeError(f"{where}: maxiter is at least 0, got {maxiter}")
            optic, spec, timing = ops.reaimed(lens.optic, lens.spec, half_field_deg=h, f_number=fn,
                                              optimise=maxiter > 0, maxiter=max(maxiter, 1),
                                              thicknesses=bool(a["thicknesses"]))
            return _operated(lens, optic, f"re-aimed to {h:g} deg at F/{fn:g}", spec=spec, **timing)
        if op == "decentre":
            from .lens_section import glass_groups, group_offsets, moved_optic  # noqa: PLC0415
            groups = glass_groups(lens.optic)
            e, g = int(a["element"]), 0
            count = sum(len(x) - 1 for x in groups)
            if not 1 <= e <= count:
                raise BlockTypeError(f"{where}: no element 'E{e}'; the lens has E1..E{count}")
            while e > len(groups[g]) - 1:
                e -= len(groups[g]) - 1
                g += 1
            offsets = group_offsets(lens.optic)
            offsets[g] = (float(a["decenter"]), float(a["tilt"]))
            return _operated(lens, moved_optic(lens.optic, offsets),
                             f"E{int(a['element'])} moved: decenter {float(a['decenter']):g} mm, "
                             f"tilt {float(a['tilt']):g} deg")
        if op == "remove":
            e = int(a["element"])
            return _on_record(lens, lambda r, n_of: steps.remove_element(r, e, n_of), f"element {e} removed")
        if op == "move_stop":
            k = int(a["surface"])
            return _on_record(lens, lambda r, n_of: steps.move_stop(r, k), f"stop moved to surface {k}")
        k, conic = int(a["surface"]), float(a["conic"])
        return _on_record(lens, lambda r, n_of: steps.set_conic(r, k, conic),
                          f"surface {k} conic {conic:g}" if conic else f"surface {k} a sphere")
    except BlockTypeError:
        raise
    except ValueError as exc:             # StepError, a lens operation's refusal, a moved group's
        raise BlockTypeError(f"{where}: {exc}") from None


@block(inputs={"lens": (LENS, "the lens; it is not changed"),
               "op": (Choice(tuple(EDITS)), "the operation: scale (to a focal length), reverse, split or bend an "
                                            "element, reaim (field and F-number), decentre (an element moved off "
                                            "the axis), remove an element, move_stop, conic (a surface's conic, 0 "
                                            "a sphere)"),
               "element": (Optional_(INTEGER), "split, bend, decentre, remove: which element, from 1"),
               "focal_length": (Optional_(Quantity("mm")), "scale: the focal length it is scaled to"),
               "share": (Optional_(NUMBER), "split: the first new element's share of the power, in (0, 1); none: 0.5"),
               "gap": (Optional_(Quantity("mm")), "split: the air between the two new elements; none: 0.5 mm"),
               "shape": (Optional_(NUMBER), "bend: the shape factor (c1 + c2)/(c1 - c2); none: 0"),
               "half_field_deg": (Optional_(Quantity("deg")), "reaim: the new half field"),
               "f_number": (Optional_(NUMBER), "reaim: the new F-number"),
               "maxiter": (Optional_(INTEGER), "reaim: the re-optimisation's most iterations, 0 none; none: 400"),
               "thicknesses": (Optional_(BOOL), "reaim: whether glass thicknesses vary too; none: no"),
               "decenter": (Optional_(Quantity("mm")), "decentre: how far across the axis; none: 0"),
               "tilt": (Optional_(Quantity("deg")), "decentre: how far it turns about its group's centre; none: 0"),
               "surface": (Optional_(INTEGER), "move_stop, conic: which surface, from 1"),
               "conic": (Optional_(NUMBER), "conic: the conic constant; none: 0, a sphere")},
       outputs={"lens": (LENS, "the lens edited, the operation its last step")})
def edit_lens(lens: Lens, op: str, element: Optional[int] = None, focal_length: Optional[float] = None,
              share: Optional[float] = None, gap: Optional[float] = None, shape: Optional[float] = None,
              half_field_deg: Optional[float] = None, f_number: Optional[float] = None, maxiter: Optional[int] = None,
              thicknesses: Optional[bool] = None, decenter: Optional[float] = None, tilt: Optional[float] = None,
              surface: Optional[int] = None, conic: Optional[float] = None) -> Lens:
    """The lens with one operation done: scale, reverse, split, bend, reaim, decentre, remove, move_stop or conic.

    Every operation shares the lens as its input, and each takes only its own settings (an input another
    operation takes is refused, so nothing is silently ignored).

    Scale, reverse, split, bend and reaim are the book's (Sasián §11.5-11.6, `lens_operations`); decentre moves a
    glass and those cemented to it off the axis; remove, move_stop and conic edit the record (`steps`), the image
    refocused where the focus moves. ``scale_lens``, ``reverse_lens``, ``split_lens_element``, ``bend_lens_element``,
    ``reaim_lens`` and ``lens_offsets`` are the same operations as blocks of their own.

    Raises:
        BlockTypeError: an input the operation does not take or lacks, or an operation the lens refuses.
    """
    return _edit(lens, op, "edit_lens", element=element, focal_length=focal_length, share=share, gap=gap,
                 shape=shape, half_field_deg=half_field_deg, f_number=f_number, maxiter=maxiter,
                 thicknesses=thicknesses, decenter=decenter, tilt=tilt, surface=surface, conic=conic)


@block(inputs={"lens": (LENS, "the lens to scale; it is not changed: a copy is"),
               "focal_length": (Quantity("mm"), "the focal length it is scaled to")},
       outputs={"lens": LENS})
def scale_lens(lens: Lens, focal_length: float) -> Lens:
    """The lens scaled to another focal length, every length by the same factor (the F-number and field kept).

    ``edit_lens`` with op scale.

    A small lens is designed large and scaled, so that its glasses have room for their thickness.
    """
    return _edit(lens, "scale", "scale_lens", focal_length=focal_length)


@block(inputs={"lens": (LENS, "the lens"),
               "element": (TEXT, "the glass, as the section names it (E1, E2, ...): it moves with the glasses cemented "
                                 "to it"),
               "decenter": (Quantity("mm"), "how far it moves across the axis, positive on the right of the light "
                                            "(down, the light going right)"),
               "tilt": (Quantity("deg"), "how far it turns, counter-clockwise, about its group's centre on the axis")},
       outputs={"lens": LENS, "offsets": (JSON, "each group of glasses' decenter (mm) and tilt (deg), as set")})
def lens_offsets(lens: Lens, element: str, decenter: float = 0.0, tilt: float = 0.0) -> Dict[str, Any]:
    """The lens with one glass, and those cemented to it, moved off the axis: ``edit_lens`` with op decentre.

    Its surfaces are decentred and tilted in Optiland's lens as one piece, so the sequential trace, the optimiser,
    the 2D section and the 3D trace all see the same lens. The other groups keep their offsets; zero puts the group back.

    Raises:
        BlockTypeError: No such element, or a tilt not within ±90°.
    """
    import re  # noqa: PLC0415
    from .lens_section import group_offsets  # noqa: PLC0415
    m = re.fullmatch(r"E([1-9][0-9]*)", str(element).strip())
    if m is None:
        raise BlockTypeError(f"lens_offsets: no element {element!r}; elements are named E1, E2, ...")
    out = _edit(lens, "decentre", "lens_offsets", element=int(m.group(1)), decenter=decenter, tilt=tilt)
    return {"lens": out, "offsets": [[d, t] for d, t in group_offsets(out.optic)]}


@block(inputs={"lens": (LENS, "the lens to turn round; it is not changed")},
       outputs={"lens": LENS})
def reverse_lens(lens: Lens) -> Lens:
    """The lens turned round, to start a new search from (Sasián §11.6, item 9): ``edit_lens`` with op reverse.

    The surfaces in the other order, each radius's sign changed; the same pupil and field angles, the image at
    the turned lens's paraxial focus. Re-optimise it after (optimise_lens): the book reverses a lens to start a
    new search, not to keep its quality.

    Raises:
        BlockTypeError: a lens with aspheres or mirrors.
    """
    return _edit(lens, "reverse", "reverse_lens")


@block(inputs={"lens": (LENS, "the lens; it is not changed"),
               "element": (INTEGER, "which element, from 1 (a singlet)"),
               "share": (NUMBER, "the first new element's share of the power, between 0 and 1"),
               "gap": (Quantity("mm"), "the air between the two new elements")},
       outputs={"lens": LENS})
def split_lens_element(lens: Lens, element: int = 1, share: float = 0.5, gap: float = 0.5) -> Lens:
    """One singlet's power split between two weaker ones (Sasián §11.6, item 4): ``edit_lens`` with op split.

    The two have its glass, shape and thickness, and together its thick focal length; the image is refocused.
    Re-optimise it after (optimise_lens).

    Raises:
        BlockTypeError: no such element, a cemented group, or a share outside (0, 1).
    """
    return _edit(lens, "split", "split_lens_element", element=element, share=share, gap=gap)


@block(inputs={"lens": (LENS, "the lens; it is not changed"),
               "element": (INTEGER, "which element, from 1 (a singlet)"),
               "shape": (NUMBER, "the shape factor (c1 + c2)/(c1 - c2): 0 equi-convex, +1 plano-convex with its "
                                 "curve in front, -1 behind")},
       outputs={"lens": LENS})
def bend_lens_element(lens: Lens, element: int = 1, shape: float = 0.0) -> Lens:
    """One singlet bent to another shape, its power kept (Sasián §11.6, item 5): ``edit_lens`` with op bend.

    Its thickness and thick focal length are kept and the image refocused. Bending moves its spherical
    aberration and coma, not its power or its Petzval sum.

    Raises:
        BlockTypeError: no such element, or a cemented group.
    """
    return _edit(lens, "bend", "bend_lens_element", element=element, shape=shape)


@block(inputs={"lens": (LENS, "the lens; it is not changed"),
               "half_field": (Quantity("deg"), "the new half field"),
               "f_number": (NUMBER, "the new F-number"),
               "maxiter": (INTEGER, "the most iterations of the re-optimisation; 0: set, not re-optimised"),
               "thicknesses": (BOOL, "whether the glass thicknesses vary too, as the book adjusts them when a "
                                     "lens is re-aimed (more variables: slower, and not always better)")},
       outputs={"lens": LENS})
def reaim_lens(lens: Lens, half_field: float, f_number: float, maxiter: int = 400, thicknesses: bool = False) -> Lens:
    """The lens set to another field and F-number, and re-optimised for its RMS spot (Sasián §11.5).

    ``edit_lens`` with op reaim.

    A wider field is traded for a slower lens, or a faster lens for a narrower field, "while maintaining the
    same image quality".

    Raises:
        BlockTypeError: a field outside (0, 90) degrees, an F-number not positive, or a negative maxiter.
    """
    return _edit(lens, "reaim", "reaim_lens", half_field_deg=half_field, f_number=f_number, maxiter=maxiter,
                 thicknesses=thicknesses)


@block(inputs={"lens": (LENS, "the lens"),
               "distortion_weight": (NUMBER, "the weight of Seidel distortion, as optimise_lens takes it"),
               "wavelength_weights": (Optional_(JSON), "one weight per wavelength; none: all 1"),
               "category_weights": (Optional_(JSON), "one weight per category present ({\"image quality\": 1, "
                                                     "...}); none: each category weighs its terms' weights")},
       outputs={"merit": (JSON, "the merit function (eq. 11.1) and each category's own (eq. 11.2): image quality, "
                                "packaging, distortion, first order; their weights and shares, and every term")})
def lens_merit(lens: Lens, distortion_weight: float = 0.0, wavelength_weights: Any = None,
               category_weights: Any = None) -> Dict[str, Any]:
    """The optimiser's merit function on the lens as it is, by categories (Sasián, eq. 11.2).

    Image quality, packaging, distortion and first order: what each category brings to the whole, so that one
    can be weighed against another.

    Raises:
        BlockTypeError: a weight per wavelength missing, or a category without a weight.
    """
    from .lens_design import merit_by_categories  # noqa: PLC0415
    try:
        got = merit_by_categories(lens.optic, lens.spec, distortion_weight=float(distortion_weight),
                                  wavelength_weights=wavelength_weights, category_weights=category_weights)
    except ValueError as exc:
        raise BlockTypeError(f"lens_merit: {exc}") from None
    return got


@block(inputs={"wavelengths": (ListOf(Quantity("nm")), "the design wavelengths, 400 to 690 nm"),
               "curve": (Choice(("photopic", "scotopic")), "the eye in daylight (CIE 1924) or in the dark (CIE 1951)")},
       outputs={"weights": (JSON, "one weight per wavelength, adding up to 1")})
def spectral_weights(wavelengths: Sequence[float], curve: str = "photopic") -> List[float]:
    """The weights of design wavelengths from the eye's sensitivity (Sasián, Table 11.1).

    For optimise_lens's and lens_merit's wavelength_weights.

    Raises:
        BlockTypeError: a wavelength outside 400-690 nm.
    """
    from ray_tracing_shapely.optical_elements.imaging.sampling import spectral_weights as weights  # noqa: PLC0415
    try:
        return weights(list(wavelengths), curve)
    except ValueError as exc:
        raise BlockTypeError(f"spectral_weights: {exc}") from None


# --- the template --------------------------------------------------------------------------------------------

def _lens_template() -> Dict[str, Any]:
    def w(end: str) -> Dict[str, str]:
        return {"from": end}
    return {
        "notes": ("A lens by the book's method: 1. Say what it must do (spec). 2. The construction: the groups' "
                  "powers and separation, the four glasses, the four conditions. 3. Run: the construction is "
                  "optimised with real rays, measured, drawn, and put in the 2D scene."),
        "nodes": [
            {"id": "spec", "block": "lens_specification",
             "inputs": {"name": "Telephoto, N-BK7 and SF5", "focal_length": "100 mm", "f_number": 4.0,
                        "half_field": "6.2 deg", "total_track": "80 mm"}},
            {"id": "construction", "block": "two_doublet_lens",
             "inputs": {"specification": w("spec.specification"), "f_A": "72.3607 mm", "f_B": "-72.3607 mm",
                        "d": "52.3607 mm", "glasses": ["N-BK7", "SF5", "N-BK7", "SF5"],
                        "targets": ["spherical", "coma", "astigmatism", "distortion"]}},
            {"id": "optimised", "block": "optimise_lens", "inputs": {"lens": w("construction.lens"), "maxiter": 400}},
            {"id": "metrics", "block": "lens_metrics", "inputs": {"lens": w("optimised.lens")}},
            {"id": "view", "block": "lens_view", "inputs": {"lens": w("optimised.lens")}},
            {"id": "section", "block": "lens_section", "inputs": {"lens": w("optimised.lens")}},
            {"id": "traced", "block": "trace", "inputs": {"scene": w("section.scene")}},
            {"id": "section_view", "block": "scene_view", "inputs": {"scene": w("section.scene"),
                                                                     "trace": w("traced.trace")}},
        ]}


def _lens_3d_template() -> Dict[str, Any]:
    def w(end: str) -> Dict[str, str]:
        return {"from": end}
    return {
        "notes": ("A lens in 3D: the construction (not optimised, to be quick), one glass moved off the axis, the lens "
                  "laid along an axis in the 2D scene, lit on axis, made solid by turning it about the axis (the "
                  "moved glass about its own), traced by Optiland non-sequentially: the light delivered, the image's "
                  "spot, a view. Set the decenter to 0 for the lens on its axis."),
        "nodes": [
            {"id": "spec", "block": "lens_specification",
             "inputs": {"name": "Telephoto, N-BK7 and SF5", "focal_length": "100 mm", "f_number": 4.0,
                        "half_field": "6.2 deg", "total_track": "80 mm"}},
            {"id": "construction", "block": "two_doublet_lens",
             "inputs": {"specification": w("spec.specification"), "f_A": "72.3607 mm", "f_B": "-72.3607 mm",
                        "d": "52.3607 mm", "glasses": ["N-BK7", "SF5", "N-BK7", "SF5"],
                        "targets": ["spherical", "coma", "astigmatism", "distortion"]}},
            {"id": "moved", "block": "lens_offsets",
             "inputs": {"lens": w("construction.lens"), "element": "E3", "decenter": "0.1 mm", "tilt": "0 deg"}},
            {"id": "tube", "block": "axis", "inputs": {"point": [0.0, 0.0], "direction": [1.0, 0.0], "name": "axis"}},
            {"id": "section", "block": "lens_section",
             "inputs": {"lens": w("moved.lens"), "axis": w("tube.axis"), "fields": [0.0]}},
            {"id": "solid", "block": "to_3d", "inputs": {"scene": w("section.scene"), "solid": "revolve"}},
            {"id": "traced_3d", "block": "trace_3d", "inputs": {"scene_3d": w("solid.scene_3d"), "rays": 4000}},
            {"id": "delivered", "block": "reading_3d", "inputs": {"trace_3d": w("traced_3d.trace_3d"),
                                                                  "detector": "image"}},
            {"id": "spot", "block": "spot_3d", "inputs": {"trace_3d": w("traced_3d.trace_3d"), "detector": "image"}},
            {"id": "view", "block": "view_3d", "inputs": {"trace_3d": w("traced_3d.trace_3d"), "detector": "image"}},
        ]}


def _lens_adjust_template() -> Dict[str, Any]:
    def w(end: str) -> Dict[str, str]:
        return {"from": end}
    return {
        "notes": ("A lens adjusted (Sasián, chapter 11): the construction optimised with the eye's weights on its "
                  "three wavelengths (photopic), its merit function read by categories, then re-aimed: a narrower "
                  "field at a faster F-number, re-optimised for its spot, and measured."),
        "nodes": [
            {"id": "spec", "block": "lens_specification",
             "inputs": {"name": "Telephoto, N-BK7 and SF5", "focal_length": "100 mm", "f_number": 4.0,
                        "half_field": "6.2 deg", "total_track": "80 mm"}},
            {"id": "construction", "block": "two_doublet_lens",
             "inputs": {"specification": w("spec.specification"), "f_A": "72.3607 mm", "f_B": "-72.3607 mm",
                        "d": "52.3607 mm", "glasses": ["N-BK7", "SF5", "N-BK7", "SF5"],
                        "targets": ["spherical", "coma", "astigmatism", "distortion"]}},
            {"id": "eye", "block": "spectral_weights",
             "inputs": {"wavelengths": ["486.13 nm", "587.56 nm", "656.27 nm"], "curve": "photopic"}},
            {"id": "optimised", "block": "optimise_lens",
             "inputs": {"lens": w("construction.lens"), "maxiter": 400, "wavelength_weights": w("eye.weights")}},
            {"id": "merit", "block": "lens_merit",
             "inputs": {"lens": w("optimised.lens"), "wavelength_weights": w("eye.weights")}},
            {"id": "reaimed", "block": "reaim_lens",
             "inputs": {"lens": w("optimised.lens"), "half_field": "4 deg", "f_number": 3.2, "maxiter": 400}},
            {"id": "metrics", "block": "lens_metrics", "inputs": {"lens": w("reaimed.lens")}},
            {"id": "view", "block": "lens_view", "inputs": {"lens": w("reaimed.lens")}},
        ]}


def _register() -> None:
    from ray_tracing_shapely.graph.templates import TEMPLATES  # noqa: PLC0415
    TEMPLATES["lens_design"] = ("An imaging lens by the book's method", _lens_template)
    TEMPLATES["lens_3d"] = ("An imaging lens in 3D, one glass moved off its axis", _lens_3d_template)
    TEMPLATES["lens_adjust"] = ("An imaging lens weighted for the eye, its merit read, re-aimed",
                                _lens_adjust_template)


_register()

__all__ = ["COLOURS", "EDITS", "LENS", "LENS_SPEC", "Lens", "MERIT", "MERIT_FORMAT", "STAGE_DEFAULTS", "STOPS",
           "bend_lens_element", "edit_lens", "generated_lens", "lens_merit",
           "lens_from_prescription", "lens_metrics", "lens_offsets", "lens_section", "lens_specification", "lens_view",
           "optimise_lens", "prescription_of_lens",
           "reaim_lens", "reverse_lens", "scale_lens", "spectral_weights", "split_lens_element", "two_doublet_lens"]
