"""
Python-specific module: lens_recipe -- a lens designed by the common recipe, as a flow whose record says why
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
THE LENS RECIPE -- specification to tolerances, one box per step
===============================================================================
The steps the lens design books share, as a flow (`P-FLOW-RUN`): each box asks
one decision, makes it with a general block, and records what it decided and
the lens it made:

    start -> awaiting_specification -> awaiting_layout -> laying_out
          -> awaiting_petzval -> budgeting -> awaiting_groups -> solving
          -> awaiting_glass -> choosing_glass -> awaiting_thickness -> thickening
          -> awaiting_merit -> optimising -> finding_limits
          -> awaiting_tolerances -> tolerancing -> awaiting_reference -> comparing -> done

- **specification** (`lens_specification`): ``{name, focal_length, f_number,
  half_field_deg, colour, total_track}``.
- **layout** (`first_order_layout`): ``{form}``, the form ``one_group`` (the
  whole lens one group of the focal length), ``telephoto`` (``track``,
  ``long_front``), ``retrofocus`` (``back_focal_distance``) or ``petzval``.
  The box records each group's focal length and the spaces.
- **petzval**: ``{petzval, index}``, the Petzval sum times the focal length
  aimed at (the bricks' sign, ``-sum(phi/n) f``), and the index the layout's
  ideal groups are read at. The box records the layout's own sum and the field
  radius it gives, and hands the target to a triplet's solve.
- **groups**: one entry per group, each a thin solve with catalogue glasses
  ``{"solve": "achromat" | "cooke_triplet", "glasses", "catalogue"}``
  (`thin_solve`), a brick with model glass ``{"brick": kind, ...}``
  (`bricks.brick`; its focal length, F-number, field and Petzval target filled
  from the layout and the budget when it takes them and they are not given),
  or a chain of surface rules ``{"chain": [{rule, medium, thickness}, ...],
  "stop_space"}`` (`steps.chain`); or the two groups solved together
  ``{"solve": "two_doublets", "glasses", "targets"}`` (`two_doublet_lens`,
  the book's construction). The groups are joined with the layout's spaces
  (`join_lens`); ``{"groups": [...], "stop": surface or "midway"}`` puts the
  stop elsewhere, ``midway`` a plane in the middle of the space between two
  groups.
- **glass** (`choose_glass`): ``{catalogue, among, hold_focal_length}``; a lens
  with no model glass is kept, and the box says so.
- **thickness** (`thicken_lens`): ``{min_center, min_edge, min_air}``.
- **merit** (`merit_function`, `optimise_lens`): ``{"stages": [...],
  "executor"}``, each stage as `merit_function` takes it. The optimisation is a
  job (`flows.executors`): ``in_process`` (here, while the answer is made) or
  ``local_process`` (a worker, followed with `wait`).
- **limits** (`lens_db.limit`): what limits the lens, third order, fifth order
  or colour, on axis and at the full field.
- **tolerances** (`lens_tolerance`): ``{"tolerances": {...}, "compensator"}``;
  none: the box says it was not asked.
- **reference** (`lens_from_listing`): ``{"listing": ..., "name"}``, a lens to
  set beside the result (a record, a book's rows or a file); none: nothing to
  compare.

Each working box writes the lens it made to ``steps/<nn>_<box>.json`` in the
run's folder; the result holds every step (its decision, its answer, its
numbers and its file), the final record, the limits, the tolerances and the
comparison. `run_recipe(answers)` answers every box in turn.

The flow's lens is the lens the same blocks give run in the same order on the
same answers (`C-IMG-57`).
===============================================================================
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ray_tracing_shapely.blocks.types import BlockTypeError
from ray_tracing_shapely.flows import persistence
from ray_tracing_shapely.flows.executors import InProcessExecutor, Job, LocalProcessExecutor
from ray_tracing_shapely.flows.fields import FlowField, explain_field
from ray_tracing_shapely.flows.flow_base import ObservableFlow
from ray_tracing_shapely.optical_elements.imaging.prescription import (LensPrescription, PrescriptionError,
                                                                      PrescriptionSurface)

#: The layouts the recipe starts from.
LAYOUT_FORMS = ("one_group", "telephoto", "retrofocus", "petzval")
#: Where the optimisation runs.
EXECUTORS = ("in_process", "local_process")
#: Seconds per iteration of a merit stage, soft and hard edges, as measured on lenses of four to eight surfaces.
SECONDS_PER_ITERATION = {"soft": 0.2, "hard": 1.0}

_JOB = "ray_tracing_shapely_optiland.lens_recipe:optimise_job"

RECIPE_FIELDS: Dict[str, FlowField] = {
    "awaiting_specification": FlowField(
        "specification", "json",
        "What must the lens do? {\"name\", \"focal_length\" (mm), \"f_number\", \"half_field_deg\", \"colour\" "
        "(\"F, d, C\" or \"d\"), \"total_track\" (mm, optional: held by the optimisation)}.",
        "every later step reads it: the layout's focal length, the solve's pupil and field, the merit's fields",
        'e.g. {"name": "Telephoto", "focal_length": 100, "f_number": 4, "half_field_deg": 6.2, "total_track": 80}'),
    "awaiting_layout": FlowField(
        "layout", "json",
        "Which first-order layout? {\"form\": \"one_group\" (the whole lens one group), \"telephoto\" (with "
        "\"track\", optionally \"long_front\"), \"retrofocus\" (with \"back_focal_distance\") or \"petzval\" "
        "(Kidger's rule of thumb)}.",
        "the groups' powers and spaces, from the first-order rules, before any shape is chosen",
        'e.g. {"form": "telephoto"} or {"form": "one_group"}', default={"form": "one_group"}),
    "awaiting_petzval": FlowField(
        "petzval", "json",
        "The Petzval budget? {\"petzval\": the Petzval sum times the focal length aimed at (-sum(phi/n) f; a "
        "Cooke triplet's solve takes it), \"index\": the glass index the layout's ideal groups are read at (1.6)}. "
        "{} records the layout's own sum and aims at nothing.",
        "the field's curvature is fixed by the powers and indices before any shape: it is budgeted first",
        'e.g. {"petzval": -0.2857} or {}', default={}),
    "awaiting_groups": FlowField(
        "groups", "json",
        "What makes each group? A list, one per group: {\"solve\": \"achromat\" or \"cooke_triplet\", \"glasses\": "
        "[catalogue names], \"catalogue\"} (a thin solve), {\"brick\": a brick's kind, its arguments with model "
        "glass {n, v}}, or {\"chain\": [{\"rule\": C, A, M, flat or a radius, \"medium\", \"thickness\"}, ...], "
        "\"stop_space\"}; or [{\"solve\": \"two_doublets\", \"glasses\": four names, \"targets\": four "
        "conditions}] for two groups solved together. Wrap as {\"groups\": [...], \"stop\": a surface or "
        "\"midway\"} to place the stop.",
        "each group's shapes are solved by thin-lens algebra or set by a brick's rule, then the groups are joined",
        'e.g. [{"solve": "achromat", "glasses": ["N-BK7", "SF5"]}, {"solve": "achromat", "glasses": ["N-BK7", '
        '"SF5"]}]'),
    "awaiting_glass": FlowField(
        "glass", "json",
        "Real glass for the model glasses? {\"catalogue\": \"schott\", \"among\": [names] or null, "
        "\"hold_focal_length\": true}. A lens with catalogue glasses only is kept.",
        "a model glass (n, V) is replaced by the nearest catalogue glass in (n, V)",
        'e.g. {"catalogue": "schott"}', default={"catalogue": "schott"}),
    "awaiting_thickness": FlowField(
        "thickness", "json",
        "The least thicknesses? {\"min_center\": 1.5, \"min_edge\": 1.0, \"min_air\": 0.1} (mm).",
        "the thin lens becomes glass: each element as thin as its edge allows, the focal length held",
        'e.g. {"min_center": 2.0}', default={}),
    "awaiting_merit": FlowField(
        "merit", "json",
        "The merit, in stages? {\"stages\": [{\"maxiter\", \"edges\": \"soft\" or \"hard\", \"distortion_weight\", "
        "\"field_weights\", \"wavelength_weights\", \"method\", \"label\"}, ...], \"executor\": \"in_process\" or "
        "\"local_process\"}.",
        "the optimiser polishes with real rays; a merit grown in stages, each a step of the lens",
        'e.g. {"stages": [{"maxiter": 200, "edges": "soft"}]}', default={"stages": [{"maxiter": 200}]}),
    "awaiting_tolerances": FlowField(
        "tolerances", "json",
        "Which tolerances? {\"tolerances\": {name: limit, ...} as lens_tolerance takes them, \"compensator\": "
        "\"back_focus\"}; {} for none.",
        "each tolerance alone at its limits shows what the lens is sensitive to",
        'e.g. {"tolerances": {"thickness": 0.05, "fringes": 2}}', default={}),
    "awaiting_reference": FlowField(
        "reference", "json",
        "A lens to set the result beside? {\"listing\": a record, {rows, epd, ...} or a file, \"name\"}; {} for "
        "none.",
        "a book's lens of the same specification shows what the recipe reached",
        'e.g. {"listing": {"rows": [[30.2, 5, null]], "epd": 14.3, "field_angles_deg": [0, 23.5]}}', default={}),
}

RECIPE_STATES = ["start", "awaiting_specification", "awaiting_layout", "laying_out", "awaiting_petzval", "budgeting",
                 "awaiting_groups", "solving", "awaiting_glass", "choosing_glass", "awaiting_thickness", "thickening",
                 "awaiting_merit", "optimising", "finding_limits", "awaiting_tolerances", "tolerancing",
                 "awaiting_reference", "comparing", "done"]


def _step_transitions(asking: str, working: str, after: str, field: str) -> List[Dict[str, Any]]:
    """A question box, its working box, and the next box; back to the question if the work fails."""
    return [{"trigger": f"provide_{field}", "source": asking, "dest": working, "before": f"_provide_{field}"},
            {"trigger": "_advance", "source": working, "dest": after, "conditions": "_no_problem"},
            {"trigger": "_advance", "source": working, "dest": asking}]


RECIPE_TRANSITIONS = (
    [{"trigger": "begin", "source": "start", "dest": "awaiting_specification"},
     {"trigger": "provide_specification", "source": "awaiting_specification", "dest": "awaiting_layout",
      "before": "_provide_specification"}]
    + _step_transitions("awaiting_layout", "laying_out", "awaiting_petzval", "layout")
    + _step_transitions("awaiting_petzval", "budgeting", "awaiting_groups", "petzval")
    + _step_transitions("awaiting_groups", "solving", "awaiting_glass", "groups")
    + _step_transitions("awaiting_glass", "choosing_glass", "awaiting_thickness", "glass")
    + _step_transitions("awaiting_thickness", "thickening", "awaiting_merit", "thickness")
    + [{"trigger": "provide_merit", "source": "awaiting_merit", "dest": "optimising", "before": "_provide_merit"},
       {"trigger": "optimised", "source": "optimising", "dest": "finding_limits", "before": "_keep_optimised"},
       {"trigger": "_advance", "source": "finding_limits", "dest": "awaiting_tolerances"}]
    + _step_transitions("awaiting_tolerances", "tolerancing", "awaiting_reference", "tolerances")
    + _step_transitions("awaiting_reference", "comparing", "done", "reference")
    + [{"trigger": "reset", "source": "*", "dest": "start", "before": "_on_reset"}])


# --- the optimisation, as a job ------------------------------------------------------------------------------

def optimise_job(inputs: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
    """The job of the optimising box: ``{"lens": Lens.to_dict(), "merit": the merit}`` -> ``{"lens": ...}``."""
    from .lens_blocks import Lens, optimise_lens  # noqa: PLC0415
    lens = Lens.from_dict(inputs["lens"])
    if ctx is not None:
        ctx.progress(0, len(inputs["merit"]["stages"]), "optimising")
    out = optimise_lens(lens, merit=inputs["merit"])
    return {"lens": out.to_dict()}


# --- helpers ---------------------------------------------------------------------------------------------------

def _object(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} takes an object, got {value!r}")
    return value


def _unknown(value: Dict[str, Any], known: Sequence[str], name: str) -> None:
    extra = sorted(set(value) - set(known))
    if extra:
        raise ValueError(f"{name}: unknown {extra}; known {sorted(known)}")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def numbers_of(lens: Any) -> Dict[str, Any]:
    """A lens's numbers for the record: focal length, F-number, total track, Petzval sum times f, RMS spot (µm) at
    0, 0.7 and 1 of the field and their mean, and its elements."""
    from ray_tracing_shapely.optical_elements.imaging.steps import glasses, numbers  # noqa: PLC0415

    from .lens_general import index_of  # noqa: PLC0415
    snap = lens.steps[-1] if lens.steps else {}
    p = snap.get("paraxial", {})
    record = lens.prescription
    first = numbers(record, index_of(record.primary_um))
    rms = [1000.0 * float(r) for r in snap.get("rms", [])]
    return {"focal_length": p.get("efl"), "f_number": p.get("fno"), "total_track": p.get("total_track"),
            "petzval_times_f": float(first["petzval"] * first["focal_length"]),
            "rms_um": rms, "mean_rms_um": float(sum(rms) / len(rms)) if rms else None,
            "rays_lost": any(math.isnan(r) for r in rms), "elements": len(glasses(record))}


class LensRecipeFlow(ObservableFlow):
    """A lens by the common recipe, specification to tolerances: each box one decision, recorded with its lens.

    Construct it (``begin()`` is called), then answer each question (``answer(value)``, ``answer_default()``;
    ``pending_field()`` is the question, ``question_state()["context"]`` what it is answered from). With a
    ``local_process`` optimisation, follow it with ``wait``. At ``done``, ``self.result`` holds the record and
    ``self.lens`` the lens (``lens_blocks.Lens``).

    Args:
        base_dir: Where the run's folder is written; jobs go to ``<base_dir>/jobs``.
        run_id: An explicit run id, or None for a generated one.
        render_svg: Re-render ``state.svg`` on every move (needs Graphviz's ``dot``).
    """

    FIELDS = RECIPE_FIELDS
    PURPOSE = ("Design an imaging lens by the common recipe of the lens design books: specification, first-order "
               "layout, Petzval budget, groups by thin solves or bricks, real glass, thicknesses, a staged merit, "
               "its limits, tolerances, and a book's lens beside it; each decision recorded with the lens it made.")

    def __init__(self, base_dir: Path, run_id: Optional[str] = None, render_svg: bool = True) -> None:
        self._clear()
        super().__init__(name="lens_recipe", states=RECIPE_STATES, transitions_list=RECIPE_TRANSITIONS,
                         initial="start", base_dir=base_dir, run_id=run_id, render_svg=render_svg)
        self.begin()

    def _clear(self) -> None:
        self.spec: Any = None
        self.layout: Dict[str, Any] = {}
        self.budget: Dict[str, Any] = {}
        self.lens: Any = None
        self.answers: Dict[str, Any] = {}
        self.steps: List[Dict[str, Any]] = []
        self.limits: Optional[Dict[str, Any]] = None
        self.tolerances: Optional[Dict[str, Any]] = None
        self.beside: Optional[Dict[str, Any]] = None
        self.executor_kind = "in_process"
        self.problem: Optional[str] = None
        self.result: Optional[Dict[str, Any]] = None

    def _on_reset(self, *args: Any, **kwargs: Any) -> None:
        super()._on_reset(*args, **kwargs)
        self._clear()

    def send_back_reason(self) -> Optional[str]:
        return self.problem

    def _no_problem(self, *_a: Any, **_k: Any) -> bool:
        return self.problem is None

    def _ask(self) -> None:
        field = self.FIELDS[self.state]
        explanation = field.explanation()
        if self.problem:
            explanation.message = f"{self.problem} -- {explanation.message}"
        self.set_explanation(explanation)
        self.emit_event(field=field.name, message=explanation.message)
        self.update_detail(waiting_on=field.name)

    def question_context(self) -> Optional[Dict[str, Any]]:
        out: Dict[str, Any] = {}
        if self.spec is not None:
            s = self.spec
            out["specification"] = {"name": s.name, "focal_length": s.focal_length, "f_number": s.f_number,
                                    "half_field_deg": s.half_field_deg, "total_track": s.total_track}
        if self.layout:
            out["layout"] = self.layout
        if self.lens is not None:
            out["lens"] = numbers_of(self.lens)
        return out or None

    # -- the record -----------------------------------------------------------------------------------------------

    def _record(self, box: str, step: str, decision: str, lens: Any = None, **extra: Any) -> None:
        """One step on record: what was decided, from which answer, and the lens it made (written beside)."""
        entry: Dict[str, Any] = {"box": box, "step": step, "decision": decision,
                                 "answer": self.answers.get(box)}
        if lens is not None:
            self.lens = lens
            entry["numbers"] = numbers_of(lens)
            warnings = []
            if entry["numbers"]["rays_lost"]:
                warnings.append("rays are lost at some field: the spot there is not defined")
            f = entry["numbers"]["focal_length"]
            if f is not None and self.spec is not None and abs(f - self.spec.focal_length) > 0.01 * self.spec.focal_length:
                warnings.append(f"the focal length {f:.4f} mm is more than 1 % from the {self.spec.focal_length:g} mm asked")
            if warnings:
                entry["warnings"] = warnings
                decision = f"{decision}; WARNING: {'; '.join(warnings)}"
                entry["decision"] = decision
            folder = persistence.run_dir(Path(self.base_dir), self.run_id) / "steps"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{len(self.steps) + 1:02d}_{box}.json"
            (folder / name).write_text(json.dumps(lens.prescription.to_dict(), indent=1), encoding="utf-8")
            entry["lens_file"] = f"steps/{name}"
        entry.update(extra)
        self.steps.append(entry)
        self.emit_event(message=f"{step}: {decision}", step=step)

    def _work(self, box: str, fn: Any) -> None:
        """Run a working box's step; a refusal from a block sends the flow back to its question."""
        self.problem = None
        try:
            fn()
        except (BlockTypeError, PrescriptionError, ValueError, KeyError, TypeError) as exc:
            self.problem = f"{box}: {exc}"
            self.emit_event(message=f"{box}: {exc}; asked again", refused=True)
        self._advance()

    # -- specification ----------------------------------------------------------------------------------------

    def on_enter_awaiting_specification(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_specification(self, value: Any) -> None:
        from .lens_blocks import lens_specification  # noqa: PLC0415
        v = _object(value, "specification")
        _unknown(v, ("name", "focal_length", "f_number", "half_field_deg", "colour", "total_track"), "specification")
        missing = sorted({"focal_length", "f_number", "half_field_deg"} - set(v))
        if missing:
            raise ValueError(f"specification: missing {missing}")
        track = v.get("total_track")
        self.spec = lens_specification(str(v.get("name", "lens")), _number(v["focal_length"], "focal_length"),
                                       _number(v["f_number"], "f_number"), _number(v["half_field_deg"],
                                                                                    "half_field_deg"),
                                       None if track is None else _number(track, "total_track"),
                                       str(v.get("colour", "F, d, C")))
        self.answers["specification"] = v
        s = self.spec
        self.steps.append({"box": "specification", "step": "specify", "answer": v,
                           "decision": f"f {s.focal_length:g} mm, F/{s.f_number:g}, ±{s.half_field_deg:g}°, "
                                       f"{len(s.wavelengths_um)} wavelength(s)"
                                       + (f", track {s.total_track:g} mm" if s.total_track else "")})
        self.emit_event(message="specified", step="specify")

    # -- layout -----------------------------------------------------------------------------------------------

    def on_enter_awaiting_layout(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_layout(self, value: Any) -> None:
        v = _object(value, "layout") or {"form": "one_group"}
        _unknown(v, ("form", "track", "back_focal_distance", "long_front"), "layout")
        if v.get("form", "one_group") not in LAYOUT_FORMS:
            raise ValueError(f"layout: form is one of {', '.join(LAYOUT_FORMS)}, got {v.get('form')!r}")
        self.answers["layout"] = v

    def on_enter_laying_out(self, *_a: Any, **_k: Any) -> None:
        self._work("layout", self._lay_out)

    def _lay_out(self) -> None:
        from .lens_general import first_order_layout  # noqa: PLC0415
        v = self.answers["layout"]
        form = v.get("form", "one_group")
        f = self.spec.focal_length
        if form == "one_group":
            self.layout = {"form": form, "groups": [f], "spaces": [], "petzval_ideal": -1.0}
            self.steps.append({"box": "layout", "step": "lay out", "answer": v,
                               "decision": f"one group of f {f:g} mm: no layout"})
            self.emit_event(message="one group", step="lay out")
            return
        out = first_order_layout(self.spec, form, track=v.get("track"), back_focal_distance=v.get(
            "back_focal_distance"), long_front=v.get("long_front"))
        lay = out["layout"]
        fa, fb, d = lay["front_focal_length"], lay["rear_focal_length"], lay["separation"]
        pz = -(1.0 / fa + 1.0 / fb) * f                     # the ideal groups' Petzval sum times f, at n = 1
        self.layout = {"form": form, "groups": [fa, fb], "spaces": [d], "petzval_ideal": pz,
                       "checks": lay.get("checks", [])}
        self._record("layout", "lay out", f"{form}: groups of f {fa:.4f} and {fb:.4f} mm, {d:.4f} mm apart",
                     out["lens"])

    # -- Petzval budget ---------------------------------------------------------------------------------------

    def on_enter_awaiting_petzval(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_petzval(self, value: Any) -> None:
        v = _object(value, "petzval")
        _unknown(v, ("petzval", "index"), "petzval")
        for k in v:
            if v[k] is not None:
                _number(v[k], f"petzval.{k}")
        if v.get("index") is not None and not v["index"] > 1.0:
            raise ValueError(f"petzval.index is above 1, got {v['index']!r}")
        self.answers["petzval"] = v

    def on_enter_budgeting(self, *_a: Any, **_k: Any) -> None:
        self._work("petzval", self._budget)

    def _budget(self) -> None:
        v = self.answers["petzval"]
        n = float(v.get("index") or 1.6)
        layout_sum = self.layout["petzval_ideal"] / n
        target = v.get("petzval")
        radius = self.spec.focal_length / layout_sum if layout_sum else math.inf     # -1/P, P = sum(phi/n)
        self.budget = {"target": target, "index": n, "layout": layout_sum, "field_radius": radius}
        words = (f"the layout's Petzval sum times f is {layout_sum:+.4f} at n = {n:g} (a field radius of "
                 f"{radius:.1f} mm)")
        if target is not None:
            words += f"; aimed at {float(target):+.4f}"
            if len(self.layout["groups"]) > 1:
                words += (", met " if abs(layout_sum - float(target)) <= 0.02 else ", not met ") + "by the layout"
            else:
                words += ", for the group's solve"
        self.steps.append({"box": "petzval", "step": "budget the Petzval sum", "answer": v, "decision": words,
                           "budget": dict(self.budget)})
        self.emit_event(message=words, step="budget the Petzval sum")

    # -- groups -----------------------------------------------------------------------------------------------

    def on_enter_awaiting_groups(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_groups(self, value: Any) -> None:
        if isinstance(value, dict):
            _unknown(value, ("groups", "stop"), "groups")
            groups, stop = value.get("groups"), value.get("stop")
        else:
            groups, stop = value, None
        if not isinstance(groups, list) or not groups or not all(isinstance(g, dict) for g in groups):
            raise ValueError(f"groups: a list of objects, one per group, got {groups!r}")
        n = len(self.layout["groups"])
        if groups[0].get("solve") == "two_doublets":
            if len(groups) != 1 or n != 2:
                raise ValueError("groups: two_doublets solves a two-group layout's groups together, as the only entry")
        elif len(groups) != n:
            raise ValueError(f"groups: the layout has {n} group(s), got {len(groups)} entries")
        if stop is not None and stop != "midway" and (isinstance(stop, bool) or not isinstance(stop, int)):
            raise ValueError(f"groups.stop is a surface (from 1) or \"midway\", got {stop!r}")
        if stop == "midway" and n != 2:
            raise ValueError("groups.stop midway needs two groups")
        self.answers["groups"] = {"groups": groups, "stop": stop}

    def on_enter_solving(self, *_a: Any, **_k: Any) -> None:
        self._work("groups", self._solve)

    def _group(self, k: int, g: Dict[str, Any], f: float) -> Any:
        """A group's part (a record or a brick) and what was decided."""
        from ray_tracing_shapely.optical_elements.imaging.bricks import BRICKS, BrickError, brick  # noqa: PLC0415
        from ray_tracing_shapely.optical_elements.imaging.steps import StepError, chain  # noqa: PLC0415

        from .lens_general import thin_solve  # noqa: PLC0415
        s = self.spec
        if "solve" in g:
            _unknown(g, ("solve", "glasses", "catalogue", "petzval", "ratio"), f"groups[{k}]")
            petzval = g.get("petzval", self.budget.get("target") if g["solve"] == "cooke_triplet" else None)
            out = thin_solve(s, g["solve"], list(g.get("glasses") or ()), str(g.get("catalogue", "schott")),
                             petzval=petzval, ratio=g.get("ratio"), focal_length=f)
            holds = all(c["holds"] for c in out["solve"]["checks"])
            return (out["lens"].prescription,
                    f"thin {g['solve']} of f {f:.4f} mm in {', '.join(g['glasses'])}: "
                    f"{len(out['solve']['checks'])} checks {'hold' if holds else 'FAIL'}")
        if "brick" in g:
            kind = g["brick"]
            if kind not in BRICKS:
                raise ValueError(f"groups[{k}]: no brick {kind!r}; the bricks: {', '.join(BRICKS)}")
            takes = {a for a, _ in BRICKS[kind].arguments}
            args = {a: v for a, v in g.items() if a != "brick"}
            fill = {"focal_length": f, "f_number": s.f_number, "field_angle_deg": s.half_field_deg,
                    "petzval": self.budget.get("target")}
            for a, v in fill.items():
                if a in takes and a not in args and v is not None:
                    args[a] = v
            try:
                b = brick(kind, **args)
            except BrickError as exc:
                raise ValueError(f"groups[{k}]: {exc}") from None
            if not b.holds:
                raise ValueError(f"groups[{k}]: the {kind} brick's checks do not hold")
            return b, f"{kind} brick of f {f:.4f} mm: {len(b.checks)} checks hold ({b.guarantees.split(':')[0]})"
        if "chain" in g:
            _unknown(g, ("chain", "stop_space"), f"groups[{k}]")
            try:
                record, scale = chain(g["chain"], epd=s.epd, field_angle_deg=s.half_field_deg,
                                      stop_space=_number(g.get("stop_space", 0.0), "stop_space"), focal_length=f,
                                      wavelengths_um=s.wavelengths_um, primary_um=s.primary_um, name=s.name)
            except StepError as exc:
                raise ValueError(f"groups[{k}]: {exc}") from None
            rules = "".join(str(r["rule"]) if isinstance(r["rule"], str) else "R" for r in g["chain"])
            return record, f"a chain of surface rules {rules} scaled by {scale:.4f} to f {f:.4f} mm"
        raise ValueError(f"groups[{k}]: a group is {{solve: ...}}, {{brick: ...}} or {{chain: ...}}, got {g!r}")

    def _solve(self) -> None:
        from .lens_general import _lens, join_lens  # noqa: PLC0415
        a = self.answers["groups"]
        groups, stop = a["groups"], a["stop"]
        if groups[0].get("solve") == "two_doublets":
            self._two_doublets(groups[0])
            return
        parts, words = [], []
        for k, (g, f) in enumerate(zip(groups, self.layout["groups"])):
            part, said = self._group(k, g, f)
            parts.append(part)
            words.append(said)
        spaces = list(self.layout["spaces"])
        if stop == "midway":
            half = spaces[0] / 2.0
            plane = LensPrescription(surfaces=(PrescriptionSurface(),), stop=1, aperture=("epd", self.spec.epd),
                                     wavelengths_um=tuple(self.spec.wavelengths_um), primary_um=self.spec.primary_um,
                                     field_angles_deg=(self.spec.half_field_deg,), name="stop")
            parts, spaces, stop = [parts[0], plane, parts[1]], [half, half], len(parts[0].surfaces) + 1
            words.append(f"the stop a plane midway, {half:.4f} mm from each group")
        if len(parts) == 1 and stop is None and not hasattr(parts[0], "kind"):
            lens = _lens(parts[0], self.spec, f"group ({words[0]})")
        else:
            lens = join_lens(parts, spaces, self.spec, stop=stop)["lens"]
        self._record("groups", "bricks and thin solve", "; ".join(words), lens)

    def _two_doublets(self, g: Dict[str, Any]) -> None:
        from .lens_blocks import two_doublet_lens  # noqa: PLC0415
        _unknown(g, ("solve", "glasses", "targets", "catalogue"), "groups[0]")
        fa, fb = self.layout["groups"]
        d = self.layout["spaces"][0]
        out = two_doublet_lens(self.spec, f_A=fa, f_B=fb, d=d, glasses=list(g.get("glasses") or ()),
                               targets=list(g.get("targets") or ()), catalog=str(g.get("catalogue", "schott")))
        c = out["construction"]
        self._record("groups", "bricks and thin solve",
                     f"two doublets solved together in {', '.join(g['glasses'])} for {', '.join(g['targets'])} "
                     f"(residuals {c.get('residuals', '')}), thickened and re-solved", out["lens"], construction=c)

    # -- glass ------------------------------------------------------------------------------------------------

    def on_enter_awaiting_glass(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_glass(self, value: Any) -> None:
        v = _object(value, "glass")
        _unknown(v, ("catalogue", "among", "hold_focal_length", "index_step", "abbe_step"), "glass")
        self.answers["glass"] = v

    def on_enter_choosing_glass(self, *_a: Any, **_k: Any) -> None:
        self._work("glass", self._choose_glass)

    def _choose_glass(self) -> None:
        from .lens_general import choose_glass  # noqa: PLC0415
        v = self.answers["glass"]
        models = [x for x in self.lens.prescription.surfaces if x.medium is not None and x.medium.kind == "model"]
        if not models:
            self.steps.append({"box": "glass", "step": "real glass", "answer": v,
                               "decision": "no model glass: the lens is kept"})
            self.emit_event(message="no model glass: kept", step="real glass")
            return
        out = choose_glass(self.lens, catalogue=str(v.get("catalogue", "schott")),
                           index_step=float(v.get("index_step", 0.01)), abbe_step=float(v.get("abbe_step", 1.0)),
                           among=v.get("among"), hold_focal_length=bool(v.get("hold_focal_length", True)))
        c = out["chosen"]
        names = ", ".join(f"{g['glass']} for ({g['model']['n']:.4f}, {g['model']['v']:.2f}) at {g['distance']:.2f}"
                          for g in c["glasses"])
        self._record("glass", "real glass", f"{names}; f {c['focal_length_swapped']:.4f} mm swapped, "
                                            f"{c['focal_length_after']:.4f} mm after", out["lens"], chosen=c)

    # -- thickness --------------------------------------------------------------------------------------------

    def on_enter_awaiting_thickness(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_thickness(self, value: Any) -> None:
        v = _object(value, "thickness")
        _unknown(v, ("min_center", "min_edge", "min_air"), "thickness")
        for k in v:
            if not _number(v[k], f"thickness.{k}") > 0.0:
                raise ValueError(f"thickness.{k} is positive, got {v[k]!r}")
        self.answers["thickness"] = v

    def on_enter_thickening(self, *_a: Any, **_k: Any) -> None:
        self._work("thickness", self._thicken)

    def _thicken(self) -> None:
        from .lens_general import thicken_lens  # noqa: PLC0415
        v = {"min_center": 1.5, "min_edge": 1.0, "min_air": 0.1, **self.answers["thickness"]}
        out = thicken_lens(self.lens, **v)
        self._record("thickness", "thicken", f"centre ≥ {v['min_center']:g} mm, edge ≥ {v['min_edge']:g} mm, air ≥ "
                                             f"{v['min_air']:g} mm; f held at {numbers_of(out)['focal_length']:.4f} mm",
                     out)

    # -- merit ------------------------------------------------------------------------------------------------

    def on_enter_awaiting_merit(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_merit(self, value: Any) -> None:
        from .lens_general import merit_function  # noqa: PLC0415
        v = _object(value, "merit")
        _unknown(v, ("stages", "executor"), "merit")
        stages = v.get("stages")
        if not isinstance(stages, list) or not stages:
            raise ValueError(f"merit.stages: a list of at least one stage, got {stages!r}")
        merit = None
        for k, st in enumerate(stages):
            st = _object(st, f"merit.stages[{k}]")
            _unknown(st, ("maxiter", "distortion_weight", "field_weights", "wavelength_weights", "method", "edges",
                          "label"), f"merit.stages[{k}]")
            try:
                merit = merit_function(before=merit, **st)
            except BlockTypeError as exc:
                raise ValueError(str(exc)) from None
        executor = v.get("executor", "in_process")
        if executor not in EXECUTORS:
            raise ValueError(f"merit.executor is one of {', '.join(EXECUTORS)}, got {executor!r}")
        self.executor_kind = executor
        self.answers["merit"] = v
        self._merit = merit

    def on_enter_optimising(self, *_a: Any, **_k: Any) -> None:
        stages = self._merit["stages"]
        budget = sum(SECONDS_PER_ITERATION.get(st.get("edges", "soft"), 1.0) * st["maxiter"] for st in stages)
        self.set_explanation(explain_field("optimising", f"Optimising in {len(stages)} stage(s).",
                                           "real rays, the merit's stages in turn", ""))
        job = Job(_JOB, {"lens": self.lens.to_dict(), "merit": self._merit}, budget_s=budget,
                  label=f"optimise ({len(stages)} stage(s))")
        executor = (InProcessExecutor() if self.executor_kind == "in_process"
                    else LocalProcessExecutor(Path(self.base_dir) / "jobs"))
        self.submit_step(executor, job, on_done="optimised", ask_over_s=None)

    def _keep_optimised(self, result: Dict[str, Any], *_a: Any, **_k: Any) -> None:
        from .lens_blocks import Lens  # noqa: PLC0415
        lens = Lens.from_dict(result["lens"])
        before = numbers_of(self.lens)
        labels = ", ".join(st["label"] for st in self._merit["stages"])
        after = numbers_of(lens)
        self._record("merit", "optimise", f"{labels}: mean RMS spot {before['mean_rms_um']:.1f} -> "
                                          f"{after['mean_rms_um']:.1f} µm, f {after['focal_length']:.4f} mm", lens,
                     stages=[{"step": s["step"], "rms_um": [1000.0 * r for r in s["rms"]]}
                             for s in lens.steps[-len(self._merit["stages"]):]])

    # -- limits -----------------------------------------------------------------------------------------------

    def on_enter_finding_limits(self, *_a: Any, **_k: Any) -> None:
        from .lens_db import LensDatabase, limit  # noqa: PLC0415
        try:
            self.limits = limit(LensDatabase(self.lens.prescription, self.spec, name=self.spec.name))
            words = "; ".join(f"{r['place']}: {r['limit']}" for r in self.limits.get("fields", []))
        except Exception as exc:  # noqa: BLE001 -- a lens whose limits cannot be read is recorded as such
            self.limits, words = {"error": f"{type(exc).__name__}: {exc}"}, f"not found ({exc})"
        self.steps.append({"box": "limits", "step": "limits", "decision": f"what limits the lens: {words}",
                           "limits": self.limits})
        self.emit_event(message=f"limits: {words}", step="limits")
        self._advance()

    # -- tolerances -------------------------------------------------------------------------------------------

    def on_enter_awaiting_tolerances(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_tolerances(self, value: Any) -> None:
        v = _object(value, "tolerances")
        _unknown(v, ("tolerances", "compensator"), "tolerances")
        if v.get("tolerances") is not None and not isinstance(v["tolerances"], dict):
            raise ValueError(f"tolerances.tolerances is {{name: limit}}, got {v['tolerances']!r}")
        self.answers["tolerances"] = v

    def on_enter_tolerancing(self, *_a: Any, **_k: Any) -> None:
        self._work("tolerances", self._tolerance)

    def _tolerance(self) -> None:
        from .lens_general import lens_tolerance  # noqa: PLC0415
        v = self.answers["tolerances"]
        if not v.get("tolerances"):
            self.steps.append({"box": "tolerances", "step": "tolerance", "answer": v,
                               "decision": "no tolerances asked"})
            self.emit_event(message="no tolerances asked", step="tolerance")
            return
        self.tolerances = lens_tolerance(self.lens, dict(v["tolerances"]), str(v.get("compensator", "back_focus")))
        t = self.tolerances
        rss = t.get("rss", t.get("root_sum_square"))
        self.steps.append({"box": "tolerances", "step": "tolerance", "answer": v,
                           "decision": f"{len(t.get('rows', []))} tolerance rows; root sum of squares {rss}",
                           "tolerances": t})
        self.emit_event(message="toleranced", step="tolerance")

    # -- reference --------------------------------------------------------------------------------------------

    def on_enter_awaiting_reference(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_reference(self, value: Any) -> None:
        v = _object(value, "reference")
        _unknown(v, ("listing", "name"), "reference")
        self.answers["reference"] = v

    def on_enter_comparing(self, *_a: Any, **_k: Any) -> None:
        self._work("reference", self._compare)

    def _compare(self) -> None:
        from .lens_general import lens_from_listing  # noqa: PLC0415
        v = self.answers["reference"]
        if not v.get("listing"):
            self.beside = None
            self.steps.append({"box": "reference", "step": "beside the book", "answer": None,
                               "decision": "no reference given"})
            self.emit_event(message="no reference", step="beside the book")
            return
        ref = lens_from_listing(v["listing"], name=str(v.get("name", "")), specification=self.spec)["lens"]
        ours, theirs = numbers_of(self.lens), numbers_of(ref)
        self.beside = {"recipe": ours, "reference": theirs, "reference_name": v.get("name") or ref.spec.name,
                       "reference_record": ref.prescription.to_dict()}
        self.steps.append({"box": "reference", "step": "beside the book", "answer": {"name": v.get("name")},
                           "decision": f"mean RMS spot {ours['mean_rms_um']:.1f} µm against the reference's "
                                       f"{theirs['mean_rms_um']:.1f} µm; {ours['elements']} elements against "
                                       f"{theirs['elements']}", "beside": {"recipe": ours, "reference": theirs}})
        self.emit_event(message="compared", step="beside the book")

    # -- done -------------------------------------------------------------------------------------------------

    def on_enter_done(self, *_a: Any, **_k: Any) -> None:
        folder = persistence.run_dir(Path(self.base_dir), self.run_id)
        (folder / "lens.json").write_text(json.dumps(self.lens.to_dict(), indent=1), encoding="utf-8")
        self.result = {"specification": self.answers.get("specification"), "steps": self.steps,
                       "numbers": numbers_of(self.lens), "prescription": self.lens.prescription.to_dict(),
                       "lens_file": "lens.json", "limits": self.limits, "tolerances": self.tolerances,
                       "beside": self.beside}
        self.finish(self.result)
        self.set_explanation(explain_field("done", "The lens is designed.", "result: every step and its decision; "
                                           "lens.json: the lens", ""))
        self.emit_event(message="done")


def run_recipe(answers: Dict[str, Any], base_dir: Path, run_id: Optional[str] = None, render_svg: bool = False,
               timeout_s: float = 3600.0) -> LensRecipeFlow:
    """The recipe run with every box answered from ``answers`` (by field name; a missing one takes its default).

    Raises:
        ValueError: an answer refused, or a step sent back to its question, with the reason.
    """
    flow = LensRecipeFlow(Path(base_dir), run_id=run_id, render_svg=render_svg)
    while not flow.is_finished:
        if flow.job is not None:
            flow.wait(timeout_s)
            continue
        field = flow.pending_field()
        if field is None:
            raise ValueError(f"{flow.state}: nothing asked and no job: {flow.explain_current_state()}")
        out = flow.answer(answers[field.name]) if field.name in answers else flow.answer_default()
        if not out["accepted"] or out.get("sent_back"):
            raise ValueError(f"{field.name}: {out.get('reason') or out.get('sent_back')}")
    if flow.state != "done":
        raise ValueError(f"the recipe ended {flow.state}: {flow.explain_current_state()}")
    return flow


__all__ = ["EXECUTORS", "LAYOUT_FORMS", "LensRecipeFlow", "RECIPE_FIELDS", "RECIPE_STATES", "RECIPE_TRANSITIONS",
           "numbers_of", "optimise_job", "run_recipe"]
