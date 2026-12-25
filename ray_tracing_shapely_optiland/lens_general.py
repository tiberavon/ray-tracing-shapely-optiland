"""
Python-specific module: lens_general -- the general lens blocks: a record read, a layout, a thin solve, a join, glass, thickness, tables, tolerances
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
A design's steps, each a general block
===============================================================================
    lens_from_listing ------------------------------------------+
    first_order_layout --> (thin groups) -----------------------+
    thin_solve --> choose_glass --> join_lens --> thicken_lens --+--> optimise_lens (merit) --> lens_tables
    brick (core) --------------------------------^               |                         --> lens_tolerance
    merit_function --> merit_function --> optimise_lens          +--> edit_lens

Each block is one step of a design, on any lens rather than one book's
construction:

- `lens_from_listing`: a lens from its record (``lens_prescription/1``), a
  book's rows, or a file (.json record, .zmx).
- `first_order_layout`: thin groups placed by the first-order rules
  (telephoto, retrofocus, the Petzval rule), as paraxial surfaces.
- `thin_solve`: a thin achromat or Cooke triplet solved with catalogue glasses
  (their n_d and V_d), the solve's checks given, then the catalogue's media.
- `join_lens`: parts (bricks, records) joined with spaces and a stop
  (`steps.join`).
- `choose_glass`: each model glass replaced by the nearest catalogue glass in
  (n_d, V_d), the image refocused.
- `thicken_lens`: each glass given its thickness, the focal length held
  (`steps.thicken`).
- `lens_tables`: the lens database (`lens_db.LensDatabase`), its schema and a
  query.
- `lens_tolerance`: each tolerance alone at its limits, the compensator re-run
  (`lens_tolerance.sensitivity`); a Monte Carlo goes through a flow
  (`lens_tolerance.tolerance_job`).
- `merit_function`: a stage of the optimiser's merit function (the ``merit``
  type), chained after another stage; `optimise_lens` runs the stages in order.

A catalogue glass's index is read from Optiland's catalogue (`index_of`).
This module imports Optiland only when a block runs.
===============================================================================
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ray_tracing_shapely.blocks.registry import block
from ray_tracing_shapely.blocks.types import (BOOL, INTEGER, JSON, LENS_PART, LENS_PRESCRIPTION, NUMBER, TEXT, BlockTypeError,
                                              Choice, ListOf, Optional_, Quantity)
from ray_tracing_shapely.optical_elements.imaging.prescription import LensPrescription, Medium, PrescriptionError

from .lens_blocks import LENS, LENS_SPEC, MERIT, MERIT_FORMAT, STAGE_DEFAULTS, Lens, _snapshot

#: The forms a first-order layout takes.
LAYOUTS = ("telephoto", "retrofocus", "petzval")
#: The thin solves.
SOLVES = ("achromat", "cooke_triplet")


# --- indices and specifications ------------------------------------------------------------------------------

def index_of(wavelength_um: float) -> Callable[[Medium], float]:
    """A medium's index at a wavelength (``n_of`` for `steps`): Optiland's material for the record's medium."""
    from .imaging import _n_at  # noqa: PLC0415
    from .lens_prescription import material_of  # noqa: PLC0415

    def n_of(m: Medium) -> float:
        if m.kind == "index":
            return float(m.n)
        return _n_at(material_of(m), wavelength_um)
    return n_of


def specification_of(record: LensPrescription, name: str = "") -> Any:
    """A specification read from a record: its focal length at the primary wavelength, its F-number (the record's
    entrance pupil or image F-number), its largest field angle and its wavelengths.

    Raises:
        BlockTypeError: an aperture other than an entrance pupil or an F-number, or no field angles.
    """
    from ray_tracing_shapely.optical_elements.imaging.steps import numbers  # noqa: PLC0415

    from .lens_design import Specification  # noqa: PLC0415
    kind, value = record.aperture
    if not record.field_angles_deg:
        raise BlockTypeError("a specification needs the record's field angles: give a specification")
    f = numbers(record, index_of(record.primary_um))["focal_length"]
    if kind == "epd":
        f_number = abs(f) / value
    elif kind == "image_f_number":
        f_number = value
    else:
        raise BlockTypeError(f"a record with a {kind} aperture: give a specification")
    return Specification(name or record.name or "lens", float(f), float(f_number),
                         float(max(abs(a) for a in record.field_angles_deg)), tuple(record.wavelengths_um),
                         float(record.primary_um))


def _lens(record: LensPrescription, spec: Any, step: str) -> Lens:
    from .lens_prescription import optic_of  # noqa: PLC0415
    try:
        optic = optic_of(record)
    except (ValueError, PrescriptionError) as exc:
        raise BlockTypeError(str(exc)) from None
    return Lens(spec, optic, [_snapshot(optic, spec, step)])


def _system(spec: Any) -> Dict[str, Any]:
    h = spec.half_field_deg
    return {"epd": spec.epd, "field_angles_deg": (0.0, 0.7 * h, h), "wavelengths_um": tuple(spec.wavelengths_um),
            "primary_um": spec.primary_um}


# --- the blocks ----------------------------------------------------------------------------------------------

def _read_listing(listing: Any, name: str) -> LensPrescription:
    if isinstance(listing, str):
        path = Path(listing)
        if path.suffix.lower() == ".zmx":
            from optiland.fileio import load_zemax_file  # noqa: PLC0415

            from .lens_prescription import prescription_of  # noqa: PLC0415
            return prescription_of(load_zemax_file(str(path)), name=name or path.stem)
        if path.suffix.lower() != ".json":
            raise BlockTypeError(f"lens_from_listing: a file is .json (a record) or .zmx, got {path.name!r}")
        with open(path, encoding="utf-8") as fh:
            listing = json.load(fh)
    if not isinstance(listing, dict):
        raise BlockTypeError("lens_from_listing: a record, {rows, ...} or a file's path")
    if str(listing.get("format", "")).startswith("lens_prescription"):
        record = LensPrescription.from_dict(listing)
    elif "rows" in listing:
        d = dict(listing)
        rows = [tuple([math.inf if r[0] == "inf" else r[0], r[1],
                       tuple(r[2]) if isinstance(r[2], list) else r[2]] + list(r[3:])) for r in d.pop("rows")]
        epd = d.pop("epd", None)
        aperture = ("epd", float(epd)) if epd is not None else tuple(d.pop("aperture"))
        record = LensPrescription.from_rows(rows, aperture=aperture, **d)
    else:
        raise BlockTypeError("lens_from_listing: a record (format lens_prescription/1) or {rows, epd, ...}")
    return replace(record, name=name) if name else record


@block(inputs={"listing": (JSON, "the lens: its record (lens_prescription/1); a book's rows, {rows: [[radius, "
                                 "thickness, medium], ...], epd, field_angles_deg, wavelengths_um, stop}; or a file's "
                                 "path (.json record, .zmx)"),
               "name": (TEXT, "what the lens is called; empty: the record's own name"),
               "specification": (Optional_(LENS_SPEC), "what it must do; none: read from the record (focal length, "
                                                       "F-number, largest field angle, wavelengths)")},
       outputs={"lens": LENS, "prescription": LENS_PRESCRIPTION})
def lens_from_listing(listing: Any, name: str = "", specification: Any = None) -> Dict[str, Any]:
    """A lens from what describes it: a record, a book's rows, or a file.

    Raises:
        BlockTypeError: a form not one of these, a record that cannot be made, or a specification that cannot be
            read from the record.
    """
    try:
        record = _read_listing(listing, name)
    except (PrescriptionError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        raise BlockTypeError(f"lens_from_listing: {exc}") from None
    spec = specification or specification_of(record, name)
    return {"lens": _lens(record, spec, "from a listing"), "prescription": record}


@block(inputs={"specification": (LENS_SPEC, "what the lens must do: its focal length, F-number and field"),
               "form": (Choice(LAYOUTS), "telephoto (shorter than its focal length), retrofocus (a long back focal "
                                         "distance) or petzval (the Petzval rule of thumb)"),
               "track": (Optional_(Quantity("mm")), "a telephoto's length, front group to image; none: the "
                                                    "specification's total track"),
               "back_focal_distance": (Optional_(Quantity("mm")), "a retrofocus's back focal distance"),
               "long_front": (Optional_(NUMBER), "a telephoto: 1 for the longer of the two solutions' front focal "
                                                 "lengths, 0 the shorter; none: 1")},
       outputs={"lens": (LENS, "the layout as a lens of two paraxial groups (thin, ideal)"),
                "layout": (JSON, "the groups' focal lengths and separation, the system's focal length, back focal "
                                 "distance and Petzval sum, and the checks the layout was made to")})
def first_order_layout(specification: Any, form: str, track: Optional[float] = None,
                       back_focal_distance: Optional[float] = None, long_front: Optional[float] = None
                       ) -> Dict[str, Any]:
    """Two thin groups placed by a first-order rule: the start of a telephoto, a retrofocus or a Petzval lens.

    Raises:
        BlockTypeError: an input the form does not take or lacks, or a layout the rule cannot make.
    """
    from ray_tracing_shapely.optical_elements.imaging.bricks import BrickError, brick  # noqa: PLC0415
    s = specification
    args: Dict[str, Any] = {"focal_length": s.focal_length, "f_number": s.f_number,
                            "field_angle_deg": s.half_field_deg}
    given = {"track": track, "back_focal_distance": back_focal_distance, "long_front": long_front}
    takes = {"telephoto": ("track", "long_front"), "retrofocus": ("back_focal_distance",), "petzval": ()}[form]
    extra = sorted(k for k, v in given.items() if v is not None and k not in takes)
    if extra:
        raise BlockTypeError(f"first_order_layout: {form} does not take {', '.join(extra)}")
    if form == "telephoto":
        ttl = track if track is not None else s.total_track
        if ttl is None:
            raise BlockTypeError("first_order_layout: a telephoto needs a track (or the specification's total track)")
        args.update(track=float(ttl), long_front=bool(1 if long_front is None else long_front))
    elif form == "retrofocus":
        if back_focal_distance is None:
            raise BlockTypeError("first_order_layout: a retrofocus needs a back_focal_distance")
        args["back_focal_distance"] = float(back_focal_distance)
    try:
        b = brick({"petzval": "petzval_group"}.get(form, form), **args)
    except BrickError as exc:
        raise BlockTypeError(f"first_order_layout: {exc}") from None
    record = replace(b.lens, wavelengths_um=tuple(s.wavelengths_um), primary_um=s.primary_um, name=s.name)
    layout = {"form": form, **dict(b.notes),
              "checks": [{"quantity": c.quantity, "value": c.value, "target": c.target, "holds": c.holds}
                         for c in b.checks]}
    return {"lens": _lens(record, s, f"{form} layout"), "layout": layout}


def _model(name: str, catalogue: str) -> Dict[str, float]:
    from .catalogue import CatalogueError, catalogue_glass  # noqa: PLC0415
    try:
        g = catalogue_glass(name, catalogue)
    except CatalogueError as exc:
        raise BlockTypeError(f"thin_solve: {exc}") from None
    return {"n": float(g["n_d"]), "v": float(g["nu_d"])}


@block(inputs={"specification": (LENS_SPEC, "what the lens must do: its focal length, F-number and field"),
               "form": (Choice(SOLVES), "achromat (a cemented doublet, C_L = S_II = 0) or cooke_triplet (Petzval "
                                        "as asked, C_L = C_T = S_II = S_III = S_V = 0)"),
               "glasses": (ListOf(TEXT), "the catalogue glasses, front to back: two for an achromat (crown, flint), "
                                         "three for a triplet"),
               "catalogue": (TEXT, "the catalogue they are in"),
               "petzval": (Optional_(NUMBER), "a triplet's Petzval sum times its focal length, as the cooke_triplet brick "
                                                 "takes it; none: -0.3"),
               "ratio": (Optional_(NUMBER), "a triplet's ratio of its two air spaces; none: 1"),
               "focal_length": (Optional_(Quantity("mm")), "the focal length solved for, negative for a negative "
                                                           "group (a layout's); none: the specification's"),
               "layout": (Optional_(JSON), "a first_order_layout's layout: the focal length is its group's"),
               "group": (Optional_(INTEGER), "with a layout, which group: 1 the front, 2 the rear")},
       outputs={"lens": (LENS, "the thin solution with the catalogue's glasses, image at the paraxial focus"),
                "prescription": LENS_PRESCRIPTION,
                "solve": (JSON, "the solve's checks (each sum and its target), solved at the glasses' n_d and V_d")})
def thin_solve(specification: Any, form: str, glasses: Sequence[str], catalogue: str = "schott",
               petzval: Optional[float] = None, ratio: Optional[float] = None,
               focal_length: Optional[float] = None, layout: Any = None, group: Optional[int] = None) -> Dict[str, Any]:
    """A thin lens solved for its conditions with catalogue glasses.

    It is solved at each glass's n_d and V_d, then given the catalogue's glass itself.

    Raises:
        BlockTypeError: the wrong number of glasses, a glass not in the catalogue, an input the form does not take,
            or a solve with no solution.
    """
    from ray_tracing_shapely.optical_elements.imaging.bricks import BrickError, brick  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.imaging.steps import StepError, join, refocus  # noqa: PLC0415
    s = specification
    count = {"achromat": 2, "cooke_triplet": 3}[form]
    if len(glasses) != count:
        raise BlockTypeError(f"thin_solve: an {form} takes {count} glasses, got {len(glasses)}")
    if form == "achromat" and (petzval is not None or ratio is not None):
        raise BlockTypeError("thin_solve: an achromat takes no petzval or ratio")
    models = [_model(g, catalogue) for g in glasses]
    f = s.focal_length if focal_length is None else float(focal_length)
    if layout is not None or group is not None:
        f = _layout_group(layout, group, focal_length, "thin_solve")
    try:
        if form == "achromat":
            b = brick("achromat", focal_length=f, crown=models[0], flint=models[1])
        else:
            b = brick("cooke_triplet", focal_length=f, glasses=models,
                      petzval=-0.3 if petzval is None else float(petzval), ratio=1.0 if ratio is None else float(ratio),
                      f_number=s.f_number, field_angle_deg=s.half_field_deg)
        record = join([b], [], name=s.name, **_system(s))
    except (BrickError, StepError) as exc:
        raise BlockTypeError(f"thin_solve: {exc}") from None
    swap = {(m["n"], m["v"]): Medium(glass=str(g), catalogue=str(catalogue)) for g, m in zip(glasses, models)}
    surfaces = tuple(replace(x, medium=swap.get((x.medium.n, x.medium.v), x.medium)) if x.medium is not None else x
                     for x in record.surfaces)
    record = refocus(replace(record, surfaces=surfaces), index_of(s.primary_um))
    solve = {"form": form, "glasses": list(glasses), "catalogue": catalogue, "models": models,
             "checks": [{"quantity": c.quantity, "value": c.value, "target": c.target, "holds": c.holds}
                        for c in b.checks]}
    return {"lens": _lens(record, s, f"thin {form} ({', '.join(glasses)})"), "prescription": record, "solve": solve}


def _layout_group(layout: Any, group: Optional[int], focal_length: Optional[float], who: str) -> float:
    """A layout's group's focal length (1 the front group, 2 the rear)."""
    if focal_length is not None:
        raise BlockTypeError(f"{who}: a focal length or a layout's group, not both")
    if not isinstance(layout, dict) or "front_focal_length" not in layout or group not in (1, 2):
        raise BlockTypeError(f"{who}: a layout (first_order_layout's) and its group, 1 or 2")
    return float(layout["front_focal_length" if group == 1 else "rear_focal_length"])


@block(inputs={"parts": (ListOf(LENS_PART), "the parts in order, front first: bricks or lens records"),
               "spaces": (ListOf(Quantity("mm")), "the air after each part but the last; empty with a layout: its "
                                                  "separation"),
               "layout": (Optional_(JSON), "a first_order_layout's layout, for its separation"),
               "stop": (Optional_(INTEGER), "the stop's surface (from 1) in the joined lens; none: the first part's "
                                            "own stop, else surface 1"),
               "specification": (LENS_SPEC, "what the lens must do: its pupil, fields and wavelengths are the "
                                            "joined lens's")},
       outputs={"lens": (LENS, "the parts joined, the image at the paraxial focus"),
                "prescription": LENS_PRESCRIPTION})
def join_lens(parts: Sequence[Any], spaces: Sequence[float], specification: Any,
              stop: Optional[int] = None, layout: Any = None) -> Dict[str, Any]:
    """Parts joined into one lens (`steps.join`).

    Each part's surfaces are kept exactly, the spaces between them set, the stop placed, the image at the
    paraxial focus.

    Raises:
        BlockTypeError: not one space per gap, a stop outside the lens, or a joined lens with no focus.
    """
    from ray_tracing_shapely.optical_elements.imaging.steps import StepError, join  # noqa: PLC0415
    s = specification
    if layout is not None:
        if list(spaces) or not isinstance(layout, dict) or "separation" not in layout:
            raise BlockTypeError("join_lens: a layout (first_order_layout's) gives the space: give no spaces")
        spaces = [float(layout["separation"])]
    try:
        record = join(list(parts), [float(x) for x in spaces], stop=stop, name=s.name,
                      n_of=index_of(s.primary_um), **_system(s))
    except (StepError, PrescriptionError) as exc:
        raise BlockTypeError(f"join_lens: {exc}") from None
    return {"lens": _lens(record, s, f"joined ({len(parts)} parts)"), "prescription": record}


_CANDIDATES: Dict[str, List[tuple]] = {}


def catalogue_candidates(catalogue: str) -> List[tuple]:
    """The catalogue's glasses with their n_d and V_d, ``(name, n_d, V_d)``, those with both (cached)."""
    if catalogue not in _CANDIDATES:
        from optiland.materials import glasses_selection  # noqa: PLC0415

        from .catalogue import CatalogueError, catalogue_glass  # noqa: PLC0415
        out = []
        for g in glasses_selection(0.4, 0.7, catalogs=[catalogue]):
            try:
                d = catalogue_glass(g, catalogue)
            except (CatalogueError, ValueError, KeyError, IndexError, TypeError):   # a glass whose data will not read
                continue
            if d.get("n_d") and d.get("nu_d"):
                out.append((str(g), float(d["n_d"]), float(d["nu_d"])))
        _CANDIDATES[catalogue] = out
    return _CANDIDATES[catalogue]


def nearest_glass(n: float, v: float, catalogue: str, index_step: float = 0.01, abbe_step: float = 1.0,
                  among: Optional[Sequence[str]] = None) -> tuple:
    """The catalogue glass nearest a model glass: least ((Δn/index_step)² + (ΔV/abbe_step)²); ``(name, n_d, V_d,
    distance)``."""
    pool = [c for c in catalogue_candidates(catalogue) if among is None or c[0] in among]
    if not pool:
        raise BlockTypeError(f"choose_glass: no glass to choose from in {catalogue!r}")
    best = min(pool, key=lambda c: ((c[1] - n) / index_step) ** 2 + ((c[2] - v) / abbe_step) ** 2)
    return best + (math.hypot((best[1] - n) / index_step, (best[2] - v) / abbe_step),)


@block(inputs={"lens": (LENS, "the lens; it is not changed"),
               "catalogue": (TEXT, "the catalogue to choose from"),
               "index_step": (NUMBER, "the index difference that counts as one step"),
               "abbe_step": (NUMBER, "the Abbe number difference that counts as one step"),
               "among": (Optional_(ListOf(TEXT)), "only these glasses; none: the whole catalogue"),
               "hold_focal_length": (BOOL, "scale the lens so its focal length is what it was (the F-number and "
                                           "field kept); no: the focal length moves by what the index change makes")},
       outputs={"lens": (LENS, "the lens with catalogue glasses, image refocused"),
                "chosen": (JSON, "each model glass, the glass chosen, its n_d and V_d, the distance; the focal "
                                 "length before, with the glasses swapped, and after (held: scaled back)")})
def choose_glass(lens: Lens, catalogue: str = "schott", index_step: float = 0.01, abbe_step: float = 1.0,
                 among: Optional[Sequence[str]] = None, hold_focal_length: bool = True) -> Dict[str, Any]:
    """Each model glass (n, V) replaced by the nearest catalogue glass, the image refocused.

    The swap moves the focal length by what the index change makes; held, the lens is then scaled back to it.

    Raises:
        BlockTypeError: a step not positive, or no glass to choose from.
    """
    from ray_tracing_shapely.optical_elements.imaging.steps import numbers, refocus  # noqa: PLC0415
    if not (index_step > 0.0 and abbe_step > 0.0):
        raise BlockTypeError("choose_glass: index_step and abbe_step are positive")
    record = lens.prescription
    n_of = index_of(record.primary_um)
    f0 = numbers(record, n_of)["focal_length"]
    chosen, surfaces = [], []
    for k, x in enumerate(record.surfaces):
        m = x.medium
        if m is not None and m.kind in ("model", "index") and m.n != 1.0:
            v = m.v if m.v is not None else 60.0
            name, nd, vd, dist = nearest_glass(m.n, v, catalogue, index_step, abbe_step, among)
            chosen.append({"surface": k + 1, "model": {"n": m.n, "v": m.v}, "glass": name, "n_d": nd, "v_d": vd,
                           "distance": dist})
            x = replace(x, medium=Medium(glass=name, catalogue=catalogue))
        surfaces.append(x)
    out = refocus(replace(record, surfaces=tuple(surfaces)), n_of)
    f1 = numbers(out, n_of)["focal_length"]
    new = _lens(out, lens.spec, f"glass chosen from {catalogue}")
    if hold_focal_length:
        new.optic.updater.scale_system(f0 / f1)
        new.steps[-1] = _snapshot(new.optic, new.spec, f"glass chosen from {catalogue}, scaled by {f0 / f1:.6g}")
    new.steps = list(lens.steps) + new.steps
    return {"lens": new, "chosen": {"glasses": chosen, "focal_length_before": f0, "focal_length_swapped": f1,
                                    "focal_length_after": float(new.optic.paraxial.f2())}}


@block(inputs={"lens": (LENS, "the thin lens; it is not changed"),
               "min_center": (Quantity("mm"), "the least centre thickness of a glass"),
               "min_edge": (Quantity("mm"), "the least edge thickness of a glass, at the smaller face's "
                                            "semi-diameter"),
               "min_air": (Quantity("mm"), "the least air between two faces, at the centre and at the rim")},
       outputs={"lens": (LENS, "the lens thickened, its focal length the thin lens's, image refocused")})
def thicken_lens(lens: Lens, min_center: float = 1.5, min_edge: float = 1.0, min_air: float = 0.1) -> Lens:
    """A thin lens given real thicknesses, its focal length held by the last refracting surface (`steps.thicken`).

    Raises:
        BlockTypeError: a mirror or a paraxial surface, a surface too steep for its semi-diameter, or a focal length
            not restored.
    """
    from ray_tracing_shapely.optical_elements.imaging.steps import StepError, thicken  # noqa: PLC0415
    record = lens.prescription
    try:
        out = thicken(record, min_center=float(min_center), min_edge=float(min_edge), min_air=float(min_air),
                      n_of=index_of(record.primary_um))
    except (StepError, ValueError) as exc:
        raise BlockTypeError(f"thicken_lens: {exc}") from None
    new = _lens(out, lens.spec, "thickened")
    new.steps = list(lens.steps) + new.steps
    new.construction = dict(lens.construction)
    return new


@block(inputs={"lens": (LENS, "the lens"),
               "query": (TEXT, "a read-only SQL query on the lens's tables; empty: the schema only"),
               "max_rows": (INTEGER, "the most rows returned"),
               "chief": (Choice(("paraxial", "aimed")), "the Seidel tables' chief ray: through the paraxial stop's "
                                                        "centre, or aimed at the real stop's centre as a design "
                                                        "program that aims it prints its table")},
       outputs={"schema": (JSON, "each table, its columns, and whether it is filled"),
                "rows": (JSON, "the query's columns and rows; empty for no query")})
def lens_tables(lens: Lens, query: str = "", max_rows: int = 200, chief: str = "paraxial") -> Dict[str, Any]:
    """The lens's database (`lens_db.LensDatabase`): its tables, each filled by the first query naming it.

    Raises:
        BlockTypeError: a query that is not a read-only SELECT, or fewer than one row asked for.
    """
    from .lens_db import LensDatabase  # noqa: PLC0415
    if max_rows < 1:
        raise BlockTypeError(f"lens_tables: max_rows is at least 1, got {max_rows}")
    db = LensDatabase(lens.prescription, lens.spec, name=lens.spec.name, chief=chief)
    rows: Dict[str, Any] = {}
    if query.strip():
        try:
            rows = db.query(query, max_rows=int(max_rows))
        except (ValueError, sqlite3.Error) as exc:
            raise BlockTypeError(f"lens_tables: {exc}") from None
        if rows.get("error"):
            raise BlockTypeError(f"lens_tables: {rows['error']}")
    return {"schema": db.describe(), "rows": rows}


@block(inputs={"lens": (LENS, "the lens"),
               "tolerances": (JSON, "each tolerance and its ± limit, as lens_tolerance's keys name them "
                                    "({\"thickness\": 0.05, \"fringes\": 2, ...}); a {place: limit} dict for some "
                                    "places"),
               "compensator": (Choice(("back_focus", "quick_focus", "none")), "what is re-set after each change: the "
                                                                              "back focus (the book's), the best "
                                                                              "focus on axis, or nothing")},
       outputs={"tolerances": (JSON, "the criterion (RMS wavefront, waves) nominal; each tolerance's change at its "
                                     "minus and plus limits; their root sum of squares")})
def lens_tolerance(lens: Lens, tolerances: Dict[str, Any], compensator: str = "back_focus") -> Dict[str, Any]:
    """Each tolerance alone at its limits, the compensator re-run (`lens_tolerance.sensitivity`).

    How much the lens's wavefront changes for each. A Monte Carlo is a long run: it goes through a flow.

    Raises:
        BlockTypeError: an unknown tolerance or place, or a negative limit.
    """
    from .lens_tolerance import sensitivity  # noqa: PLC0415
    if not isinstance(tolerances, dict) or not tolerances:
        raise BlockTypeError("lens_tolerance: at least one tolerance, {name: limit}")
    try:
        return sensitivity(lens.optic, dict(tolerances), compensator=compensator)
    except ValueError as exc:
        raise BlockTypeError(f"lens_tolerance: {exc}") from None


@block(inputs={"maxiter": (INTEGER, "the most iterations of this stage"),
               "distortion_weight": (NUMBER, "above 0, Seidel distortion held near zero with this weight"),
               "field_weights": (Optional_(JSON), "the spot's weight at the three design fields; none: all 1"),
               "wavelength_weights": (Optional_(JSON), "the spot's weight at each wavelength; none: all 1"),
               "method": (Choice(("lm", "trf")), "the least-squares method with soft edges"),
               "edges": (Choice(("soft", "hard")), "edges kept as weighted terms (soft) or constraints (hard)"),
               "label": (TEXT, "what the stage is for, in the lens's steps"),
               "before": (Optional_(MERIT), "the stages run before this one; none: this is the first")},
       outputs={"merit": (MERIT, "the stages so far, this one last")})
def merit_function(maxiter: int = 400, distortion_weight: float = 0.0, field_weights: Any = None,
                   wavelength_weights: Any = None, method: str = "lm", edges: str = "soft", label: str = "",
                   before: Any = None) -> Dict[str, Any]:
    """A stage of the merit function, after the stages before it.

    optimise_lens runs them in turn: a staged merit (soft edges first, then hard; the eye's weights after the spot).

    Raises:
        BlockTypeError: fewer than one iteration.
    """
    if maxiter < 1:
        raise BlockTypeError(f"merit_function: maxiter is at least 1, got {maxiter}")
    stage = {"maxiter": int(maxiter), "distortion_weight": float(distortion_weight), "field_weights": field_weights,
             "wavelength_weights": wavelength_weights, "method": method, "edges": edges,
             "label": label or f"stage {1 + (len(before['stages']) if before else 0)}"}
    return {"format": MERIT_FORMAT, "stages": (list(before["stages"]) if before else []) + [stage]}


# --- the template --------------------------------------------------------------------------------------------

def _steps_template() -> Dict[str, Any]:
    def w(end: str) -> Dict[str, str]:
        return {"from": end}
    return {
        "notes": ("A lens by general steps: a thin Cooke triplet solved with catalogue glasses, thickened with its "
                  "focal length held, optimised by a staged merit (a short soft-edged stage, then a longer one with "
                  "distortion held), its surfaces asked from its tables, and its focal length claimed against the "
                  "specification."),
        "nodes": [
            {"id": "spec", "block": "lens_specification",
             "inputs": {"name": "Triplet by steps", "focal_length": "50 mm", "f_number": 5.0, "half_field": "15 deg"}},
            {"id": "thin", "block": "thin_solve",
             "inputs": {"specification": w("spec.specification"), "form": "cooke_triplet",
                        "glasses": ["N-SK16", "F2", "N-SK16"], "catalogue": "schott"}},
            {"id": "thick", "block": "thicken_lens", "inputs": {"lens": w("thin.lens"), "min_center": "2 mm"}},
            {"id": "stage1", "block": "merit_function", "inputs": {"maxiter": 20, "label": "coarse"}},
            {"id": "stage2", "block": "merit_function",
             "inputs": {"maxiter": 60, "distortion_weight": 0.1, "label": "distortion held",
                        "before": w("stage1.merit")}},
            {"id": "optimised", "block": "optimise_lens", "inputs": {"lens": w("thick.lens"),
                                                                     "merit": w("stage2.merit")}},
            {"id": "tables", "block": "lens_tables",
             "inputs": {"lens": w("optimised.lens"), "query": "SELECT surface, radius, thickness FROM surfaces"}},
            {"id": "metrics", "block": "lens_metrics", "inputs": {"lens": w("optimised.lens")}},
        ]}


def _recipe_template() -> Dict[str, Any]:
    def w(end: str) -> Dict[str, str]:
        return {"from": end}
    return {
        "notes": ("The common recipe of the lens design books, as blocks (the lens_recipe flow asks and records the "
                  "same steps): a telephoto specified, laid out to first order, each group a thin achromat solved "
                  "for its layout focal length with catalogue glasses, joined at the layout's separation, thickened "
                  "with its focal length held, optimised by a staged merit, its third-order sums asked from its "
                  "tables, its tolerances, and its focal length claimed against the specification."),
        "nodes": [
            {"id": "spec", "block": "lens_specification",
             "inputs": {"name": "Telephoto by the recipe", "focal_length": "100 mm", "f_number": 4.0,
                        "half_field": "6.2 deg", "total_track": "80 mm"}},
            {"id": "layout", "block": "first_order_layout",
             "inputs": {"specification": w("spec.specification"), "form": "telephoto"}},
            {"id": "front", "block": "thin_solve",
             "inputs": {"specification": w("spec.specification"), "form": "achromat", "glasses": ["N-BK7", "SF5"],
                        "layout": w("layout.layout"), "group": 1}},
            {"id": "rear", "block": "thin_solve",
             "inputs": {"specification": w("spec.specification"), "form": "achromat", "glasses": ["N-BK7", "SF5"],
                        "layout": w("layout.layout"), "group": 2}},
            {"id": "joined", "block": "join_lens",
             "inputs": {"parts": [w("front.prescription"), w("rear.prescription")], "spaces": [],
                        "layout": w("layout.layout"), "specification": w("spec.specification")}},
            {"id": "thick", "block": "thicken_lens", "inputs": {"lens": w("joined.lens")}},
            {"id": "stage1", "block": "merit_function", "inputs": {"maxiter": 100, "label": "soft edges"}},
            {"id": "optimised", "block": "optimise_lens", "inputs": {"lens": w("thick.lens"),
                                                                     "merit": w("stage1.merit")}},
            {"id": "tables", "block": "lens_tables",
             "inputs": {"lens": w("optimised.lens"), "query": "SELECT * FROM aberrations"}},
            {"id": "tolerances", "block": "lens_tolerance",
             "inputs": {"lens": w("optimised.lens"), "tolerances": {"thickness": 0.05}}},
            {"id": "metrics", "block": "lens_metrics", "inputs": {"lens": w("optimised.lens")}},
        ]}


def _register() -> None:
    from ray_tracing_shapely.graph.templates import TEMPLATES  # noqa: PLC0415
    TEMPLATES["lens_steps"] = ("An imaging lens by general steps: solve, thicken, staged merit, tables", _steps_template)
    TEMPLATES["lens_recipe"] = ("An imaging lens by the books' recipe: layout, groups, join, thickness, merit, tables, "
                                "tolerances", _recipe_template)


_register()

__all__ = ["LAYOUTS", "MERIT", "MERIT_FORMAT", "SOLVES", "STAGE_DEFAULTS", "catalogue_candidates", "choose_glass",
           "first_order_layout", "index_of", "join_lens", "lens_from_listing", "lens_tables", "lens_tolerance",
           "merit_function", "nearest_glass", "specification_of", "thicken_lens", "thin_solve"]
