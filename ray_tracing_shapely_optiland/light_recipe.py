"""
Python-specific module: light_recipe -- a nonimaging optic designed on the light, as a flow whose record says why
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
THE LIGHT RECIPE -- source to claims, one box per step, each made by the blocks
===============================================================================
The steps of designing a nonimaging optic on the light that is there, as a flow
(`P-FLOW-RUN`): each box asks one decision, makes it with the light blocks
(`light_blocks`, `C-LIGHT-11`), and records what it decided and the design it
made:

    start -> awaiting_source -> awaiting_task -> awaiting_route -> routing
          -> awaiting_design -> designing -> reading -> awaiting_shaping -> shaping
          -> awaiting_lenses -> lensing -> awaiting_field -> fielding
          -> awaiting_tolerance -> tolerancing -> awaiting_reference -> claiming -> done

1.  **source** (`led_package` or `setup_source`): ``{"package": {...}}`` or
    ``{"setup": {...}}``, the block's inputs as plain numbers (mm).
2.  **task** (`light_task`): ``{spot_radius, distances, half_angle, ...}``, and
    how the light is read: ``rays``, ``seed``, ``receiver``. The étendue limit is
    stated with it (`route` on the source's étendue), before any optic.
3.  **route** (`route`): ``{last_optic, nonimaging_size, fill, shows_opening}``:
    the approaches in order, the reason.
4.  **design**: ``{"block": a block that makes an entry, "inputs": {...},
    "axis": {"place": ...} or {"point", "direction"}}``, e.g. ``tir_cup_free``
    with its proportions and width.
5.  **read in 3D** (`trace_on_light`, `light_reading`): the light in the task at
    each distance, with its error.
6.  **shaping** (`design_on_light`): ``{vary, trials, rays, report_rays, method}``,
    the design's numbers searched on the light, never worse than its start; {}:
    kept.
7.  **lenses** (`plane_light`, `lenses_on_light`, `design_on_light` through them):
    ``{signs, radii, n, max_length, gaps, generations, layout_rays, rays,
    trials, rounds, design: {vary, trials, rays, report_rays}}``; in turn, the
    lenses on the design's light at its top, the chain read in 3D, then the
    design searched through the lenses, until its gain is under two standard
    errors or the rounds run out. {}: no lenses.
8.  **field** (`field_on_light`): its inputs (``grids``, ...); {}: not measured.
9.  **tolerance** (`led_package`'s ``shift``): ``{"led_shift": mm}``, the design
    read with the chip moved that far along the axis, each way; {}: not asked.
10. **reference**: ``{"values": [one per distance], "of": "chip" or "leaving",
    "tolerance", "sense", "name"}``: the claims, against the task and the reference;
    ``sense`` "equal" (within three standard errors and the tolerance) or "at_least"
    (no worse than the reference by more than that: a search may do better).

Each working box writes the design it made (its scene entries) to
``steps/<nn>_<box>.json`` in the run's folder. The long steps (shaping, the
lenses, the field) run on local workers as the blocks run them: stored in
``answers' runs`` (by default ``<base_dir>/light_runs``) and read back the next
time. `run_light_recipe(answers)` answers every box in turn.

The flow's design is the design the same blocks give run in the same order on
the same answers (`C-LIGHT-12`).
===============================================================================
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ray_tracing_shapely.blocks.types import BlockTypeError
from ray_tracing_shapely.flows import persistence
from ray_tracing_shapely.flows.fields import FlowField, explain_field
from ray_tracing_shapely.flows.flow_base import ObservableFlow

#: How a share is held against the reference's: equal to it, or at least it.
REFERENCE_SENSE = ("equal", "at_least")
#: Where the reference's values are counted from: the chip's light, or the light leaving its package.
REFERENCE_OF = ("chip", "leaving")

RECIPE_FIELDS: Dict[str, FlowField] = {
    "awaiting_source": FlowField(
        "source", "json",
        "Which source? {\"package\": led_package's inputs (side, dome_radius, dome_n in mm and numbers; bare)} or "
        "{\"setup\": setup_source's inputs (setup, aperture, offset, lead, tilt)}.",
        "every later step reads the light of this source: its rays, and its étendue for the limit",
        'e.g. {"package": {}} (a 1 mm chip under a 1.53 mm dome)', default={"package": {}}),
    "awaiting_task": FlowField(
        "task", "json",
        "Where is the light wanted, and how is it read? light_task's inputs as numbers (spot_radius, distances in "
        "mm; or half_angle in degrees), and \"rays\" (20,000), \"seed\" (1), \"receiver\" (air).",
        "the étendue limit comes first: how much of this source's light any optic can put there",
        'e.g. {"spot_radius": 87.5, "distances": [2000, 3000, 4000]}'),
    "awaiting_route": FlowField(
        "route", "json",
        "What fixes the route? route's inputs: \"last_optic\" (mm, the last optic's diameter, if fixed), "
        "\"nonimaging_size\" (mm), \"fill\", \"shows_opening\"; {} for none.",
        "the optic alone, or with lenses, from the source's étendue and the task",
        'e.g. {"last_optic": 80}', default={}),
    "awaiting_design": FlowField(
        "design", "json",
        "Which design? {\"block\": a block that makes a scene entry (e.g. tir_cup_free), \"inputs\": its inputs as "
        "numbers, \"axis\": {\"place\": a place of the design (focus)} or {\"point\", \"direction\"}}.",
        "the design from its own process, its numbers worked out from the source and the task",
        'e.g. {"block": "tir_cup_free", "inputs": {"width": 20}, "axis": {"place": "focus"}}'),
    "awaiting_shaping": FlowField(
        "shaping", "json",
        "Shape the design on the light? design_on_light's inputs: {\"vary\": {name: [low, high]}, \"trials\", "
        "\"rays\", \"report_rays\", \"method\", \"most_minutes\"}; {} to keep it.",
        "the design's free numbers searched on the light it delivers, never worse than its start",
        'e.g. {"vary": {"cavity_depth": [0.5, 4]}, "trials": 60}', default={}),
    "awaiting_lenses": FlowField(
        "lenses", "json",
        "Lenses after the design? lenses_on_light's inputs (signs, radii, n, max_length, gaps, generations, "
        "layout_rays, rays, trials), \"rounds\" (3) and \"design\": design_on_light's inputs for the design through "
        "the lenses ({} to keep the design); {} for no lenses.",
        "in turn: the lenses on the design's light, then the design through the lenses, until the design no longer "
        "gains",
        'e.g. {"signs": [-1, 1], "radii": [28, 40], "rounds": 3, "design": {"vary": {...}, "trials": 300}}',
        default={}),
    "awaiting_field": FlowField(
        "field", "json",
        "Measure the field? field_on_light's inputs (grids, rays, groups, most_groups, tolerance, workers, "
        "most_minutes); {} for none.",
        "where the light goes and where it is lost, resolved",
        'e.g. {"grids": [{"radius": 44, "from": -2, "to": 182, "cells": [22, 46]}]}', default={}),
    "awaiting_tolerance": FlowField(
        "tolerance", "json",
        "Which tolerance? {\"led_shift\": mm}: the design read with the chip moved that far along the axis, each "
        "way; {} for none.",
        "a small optic is sensitive to where its LED sits",
        'e.g. {"led_shift": 0.3}', default={}),
    "awaiting_reference": FlowField(
        "reference", "json",
        "Numbers to claim against? {\"values\": one per distance, \"of\": \"chip\" or \"leaving\" (the light leaving "
        "the package), \"tolerance\" (0.01), \"sense\": \"equal\" or \"at_least\" (no worse: a search may do "
        "better), \"name\"}; {} for none.",
        "the claims: the design against the task's limit and against a reference",
        'e.g. {"values": [0.776, 0.765, 0.691], "of": "leaving", "name": "the earlier design"}', default={}),
}

RECIPE_STATES = ["start", "awaiting_source", "awaiting_task", "awaiting_route", "routing", "awaiting_design",
                 "designing", "reading", "awaiting_shaping", "shaping", "awaiting_lenses", "lensing", "awaiting_field",
                 "fielding", "awaiting_tolerance", "tolerancing", "awaiting_reference", "claiming", "done"]


def _step_transitions(asking: str, working: str, after: str, field: str) -> List[Dict[str, Any]]:
    """A question box, its working box, and the next box; back to the question if the work fails."""
    return [{"trigger": f"provide_{field}", "source": asking, "dest": working, "before": f"_provide_{field}"},
            {"trigger": "_advance", "source": working, "dest": after, "conditions": "_no_problem"},
            {"trigger": "_advance", "source": working, "dest": asking}]


RECIPE_TRANSITIONS = (
    [{"trigger": "begin", "source": "start", "dest": "awaiting_source"},
     {"trigger": "provide_source", "source": "awaiting_source", "dest": "awaiting_task", "before": "_provide_source"},
     {"trigger": "provide_task", "source": "awaiting_task", "dest": "awaiting_route", "before": "_provide_task"}]
    + _step_transitions("awaiting_route", "routing", "awaiting_design", "route")
    + [{"trigger": "provide_design", "source": "awaiting_design", "dest": "designing", "before": "_provide_design"},
       {"trigger": "_advance", "source": "designing", "dest": "reading", "conditions": "_no_problem"},
       {"trigger": "_advance", "source": "designing", "dest": "awaiting_design"},
       {"trigger": "_advance", "source": "reading", "dest": "awaiting_shaping"}]
    + _step_transitions("awaiting_shaping", "shaping", "awaiting_lenses", "shaping")
    + _step_transitions("awaiting_lenses", "lensing", "awaiting_field", "lenses")
    + _step_transitions("awaiting_field", "fielding", "awaiting_tolerance", "field")
    + _step_transitions("awaiting_tolerance", "tolerancing", "awaiting_reference", "tolerance")
    + _step_transitions("awaiting_reference", "claiming", "done", "reference")
    + [{"trigger": "reset", "source": "*", "dest": "start", "before": "_on_reset"}])


def _object(value: Any, name: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} takes an object, got {value!r}")
    return value


def _unknown(value: Dict[str, Any], known: Any, name: str) -> None:
    extra = sorted(set(value) - set(known))
    if extra:
        raise ValueError(f"{name}: unknown {extra}; known {sorted(known)}")


def _call(name: str, inputs: Dict[str, Any], wired: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A block, its numbers given as on a wire (a plain number is in the input's own unit)."""
    from ray_tracing_shapely.blocks import call_block  # noqa: PLC0415
    from ray_tracing_shapely.blocks.registry import get_block  # noqa: PLC0415
    names = {p.name for p in get_block(name).inputs}
    unknown = sorted(set(inputs) - names)
    if unknown:
        raise ValueError(f"{name}: no input {', '.join(map(repr, unknown))}; inputs: {', '.join(sorted(names))}")
    texts = {k: v for k, v in inputs.items() if isinstance(v, str)}
    return call_block(name, texts, {**{k: v for k, v in inputs.items() if k not in texts}, **(wired or {})})


class LightRecipeFlow(ObservableFlow):
    """A nonimaging optic designed on the light, source to claims: each box one decision, made by the light blocks
    and recorded with the design it made.

    Construct it (``begin()`` is called), then answer each question (``answer(value)``, ``answer_default()``;
    ``pending_field()`` is the question). The long steps run on local workers, as the blocks run them, stored in
    the runs folder and read back the next time. At ``done``, ``self.result`` holds the record and
    ``self.entries`` the design's scene entries.

    Args:
        base_dir: Where the run's folder is written.
        run_id: An explicit run id, or None for a generated one.
        render_svg: Re-render ``state.svg`` on every move (needs Graphviz's ``dot``).
        runs: The folder the long steps are stored in; by default ``<base_dir>/light_runs``.
    """

    FIELDS = RECIPE_FIELDS
    PURPOSE = ("Design a nonimaging optic on the light that is there: the source, the task and its étendue limit "
               "first, the route, the design from its own process, read in 3D, shaped on the light, lenses in turn "
               "with it, the field, the LED's place, and claims; each decision recorded with the design it made.")

    def __init__(self, base_dir: Path, run_id: Optional[str] = None, render_svg: bool = True,
                 runs: Optional[Path] = None) -> None:
        self._clear()
        self.runs = Path(runs) if runs is not None else Path(base_dir) / "light_runs"
        super().__init__(name="light_recipe", states=RECIPE_STATES, transitions_list=RECIPE_TRANSITIONS,
                         initial="start", base_dir=base_dir, run_id=run_id, render_svg=render_svg)
        self.begin()

    def _clear(self) -> None:
        self.led: Any = None
        self.task: Any = None
        self.reading_inputs: Dict[str, Any] = {}
        self.leaving = 1.0
        self.axis: Any = None
        self.design: Any = None
        self.lenses: Optional[Dict[str, Any]] = None
        self.position_entries: List[List[Dict[str, Any]]] = []
        self.read: Optional[Dict[str, Any]] = None
        self.answers: Dict[str, Any] = {}
        self.steps: List[Dict[str, Any]] = []
        self.rounds: List[Dict[str, Any]] = []
        self.field_report: Optional[Dict[str, Any]] = None
        self.claims: List[Dict[str, Any]] = []
        self.problem: Optional[str] = None
        self.result: Optional[Dict[str, Any]] = None

    @property
    def entries(self) -> List[Dict[str, Any]]:
        """The design's scene entries: the design, and the lenses of the first position if there are lenses."""
        return [self.design] + (self.position_entries[0] if self.position_entries else [])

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
        if self.task is not None:
            out["task"] = self.answers.get("task")
        if self.design is not None:
            out["design"] = {"recipe": self.design.get("recipe"),
                             "numbers": self.design.get("free_proportions") or self.design.get("args")}
        if self.read is not None:
            out["read"] = self._shares(self.read)
        return out or None

    # -- the record -----------------------------------------------------------------------------------------------

    def _record(self, box: str, step: str, decision: str, entries: Optional[List[Dict[str, Any]]] = None,
                **extra: Any) -> None:
        """One step on record: what was decided, from which answer, and the design it made (written beside)."""
        entry: Dict[str, Any] = {"box": box, "step": step, "decision": decision, "answer": self.answers.get(box)}
        if entries is not None:
            folder = persistence.run_dir(Path(self.base_dir), self.run_id) / "steps"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{len(self.steps) + 1:02d}_{box}.json"
            (folder / name).write_text(json.dumps(entries, indent=1), encoding="utf-8")
            entry["design_file"] = f"steps/{name}"
        entry.update(extra)
        self.steps.append(entry)
        self.emit_event(message=f"{step}: {decision}", step=step)

    def _work(self, box: str, fn: Any) -> None:
        """Run a working box's step; a refusal from a block sends the flow back to its question."""
        self.problem = None
        try:
            fn()
        except (BlockTypeError, ValueError, KeyError, TypeError) as exc:
            self.problem = f"{box}: {exc}"
            self.emit_event(message=f"{box}: {exc}; asked again", refused=True)
        self._advance()

    def _shares(self, read: Dict[str, Any]) -> List[Dict[str, Any]]:
        """A reading's shares at each distance: of the chip's light, of the light leaving its package, the error."""
        out = []
        for i, d in enumerate(read["delivered"]):
            sigma = d["sigma"] if "sigma" in d else d["sigma_w"] / d["of_w"]
            at = d.get("distance_mm", self.task.distances_mm[i] if self.task.kind == "spot" else None)
            out.append({"distance_mm": at, "chip": d["fraction"], "leaving": d["fraction"] / self.leaving,
                        "sigma": sigma})
        return out

    def _read(self, entries: List[Dict[str, Any]], led: Any = None, task: Any = None) -> Dict[str, Any]:
        """Entries traced on the source's light and read in the task (`trace_on_light`, `light_reading`)."""
        r = self.reading_inputs
        scene = _call("assemble", {}, {"entries": entries, "axes": [self.axis]})["scene"]
        light = _call("trace_on_light", {"rays": int(r.get("rays", 20_000)), "seed": int(r.get("seed", 1))},
                      {"axis": self.axis, "led": led or self.led, "scene": scene})["light"]
        return _call("light_reading", {"receiver": r.get("receiver", "air")}, {"light": light,
                                                                               "task": task or self.task})

    # -- 1. the source ----------------------------------------------------------------------------------------

    def on_enter_awaiting_source(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_source(self, value: Any) -> None:
        from .nonimaging_on_light import DomedChip, package_light  # noqa: PLC0415
        v = _object(value, "source") or {"package": {}}
        _unknown(v, ("package", "setup"), "source")
        if len(v) != 1:
            raise ValueError("source: one of package or setup")
        (kind, given), = v.items()
        given = _object(given, f"source.{kind}")
        self.led = _call("led_package" if kind == "package" else "setup_source", given)["led"]
        self.answers["source"] = v
        rays = 20_000
        self.leaving = float(package_light(self.led, rays)) if isinstance(self.led, DomedChip) else 1.0
        if isinstance(self.led, DomedChip):
            d = self.led
            said = (f"a {d.side_mm:g} mm chip" + (" bare" if d.dome_radius_mm is None else
                                                  f" under a {d.dome_radius_mm:g} mm dome (n {d.dome_n:g})")
                    + f"; {self.leaving:.4f} of its light leaves the package")
        else:
            said = f"the {given.get('setup')} setup's source"
        self.steps.append({"box": "source", "step": "the source", "answer": v, "decision": said,
                           "leaving": self.leaving})
        self.emit_event(message=said, step="the source")

    # -- 2. the task and its limit ----------------------------------------------------------------------------

    def on_enter_awaiting_task(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_task(self, value: Any) -> None:
        v = _object(value, "task")
        reading = ("rays", "seed", "receiver")
        _unknown(v, ("spot_radius", "distances", "half_angle", "evenness_weight", "rings") + reading, "task")
        self.task = _call("light_task", {k: x for k, x in v.items() if k not in reading})["task"]
        self.reading_inputs = {k: v[k] for k in reading if k in v}
        self.answers["task"] = v
        route = _call("route", {}, {"task": self.task, "led": self.led})
        said = f"{self._task_words()}; {route['limit']}"
        self.steps.append({"box": "task", "step": "the task and its étendue limit", "answer": v, "decision": said,
                           "limit": route["limit"]})
        self.emit_event(message=said, step="the task and its étendue limit")

    def _task_words(self) -> str:
        t = self.task
        if t.kind == "spot":
            return (f"a spot of radius {t.spot_radius_mm:g} mm at "
                    f"{', '.join(f'{d:g}' for d in t.distances_mm)} mm")
        return f"a beam of ±{t.half_angle_deg:g}°"

    # -- 3. the route -----------------------------------------------------------------------------------------

    def on_enter_awaiting_route(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_route(self, value: Any) -> None:
        v = _object(value, "route")
        _unknown(v, ("last_optic", "nonimaging_size", "fill", "shows_opening"), "route")
        self.answers["route"] = v

    def on_enter_routing(self, *_a: Any, **_k: Any) -> None:
        self._work("route", self._route)

    def _route(self) -> None:
        got = _call("route", dict(self.answers["route"]), {"task": self.task, "led": self.led})
        names = got["route"].get("names", [])
        self._record("route", "the route", f"{' then '.join(names) or 'no route'}: {got['route'].get('reason', '')}",
                     route=got["route"])

    # -- 4. the design ----------------------------------------------------------------------------------------

    def on_enter_awaiting_design(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_design(self, value: Any) -> None:
        v = _object(value, "design")
        _unknown(v, ("block", "inputs", "axis"), "design")
        if not isinstance(v.get("block"), str):
            raise ValueError("design: name the block that makes it")
        self.answers["design"] = v

    def on_enter_designing(self, *_a: Any, **_k: Any) -> None:
        self._work("design", self._design)

    def _design(self) -> None:
        v = self.answers["design"]
        entry = _call(v["block"], _object(v.get("inputs"), "design.inputs"))["entry"]
        a = _object(v.get("axis"), "design.axis") or {"place": "focus"}
        if "place" in a:
            axis = _call("axis_at", {"place": a["place"]}, {"entry": entry})["axis"]
        else:
            axis = _call("axis", {"point": list(a["point"]), "direction": list(a["direction"])})["axis"]
        self.design, self.axis, self.position_entries = entry, axis, []
        numbers = entry.get("free_proportions") or entry.get("args")
        self._record("design", "the design", f"{v['block']}: " + ", ".join(
            f"{k} {x:.4g}" for k, x in numbers.items() if isinstance(x, (int, float))), [entry], axis=axis.as_dict())

    # -- 5. read in 3D ----------------------------------------------------------------------------------------

    def on_enter_reading(self, *_a: Any, **_k: Any) -> None:
        self.read = self._read([self.design])
        shares = self._shares(self.read)
        said = "; ".join(f"{s['leaving']:.3f} ± {s['sigma'] / self.leaving:.3f}"
                         + (f" at {s['distance_mm']:g} mm" if s["distance_mm"] is not None else "")
                         for s in shares) + " (of the light leaving the source)"
        self.steps.append({"box": "reading", "step": "read in 3D", "decision": said, "shares": shares})
        self.emit_event(message=said, step="read in 3D")
        self._advance()

    # -- 6. shaped on the light -------------------------------------------------------------------------------

    def on_enter_awaiting_shaping(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_shaping(self, value: Any) -> None:
        v = _object(value, "shaping")
        _unknown(v, ("vary", "trials", "rays", "report_rays", "method", "generations", "most_minutes"), "shaping")
        self.answers["shaping"] = v

    def on_enter_shaping(self, *_a: Any, **_k: Any) -> None:
        self._work("shaping", self._shape)

    def _search(self, given: Dict[str, Any], lenses: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        r = self.reading_inputs
        inputs = {"runs": str(self.runs), "receiver": r.get("receiver", "air"), **given}
        wired = {"design": self.design, "axis": self.axis, "led": self.led, "task": self.task}
        if lenses is not None:
            wired["lenses"] = lenses
        return _call("design_on_light", inputs, wired)

    def _shape(self) -> None:
        v = self.answers["shaping"]
        if not v:
            self._record("shaping", "shaped on the light", "not asked: the design is kept")
            return
        got = self._search(v)
        rep = got["report"]
        self.design = got["entry"]
        self.read = self._read([self.design])
        self._record("shaping", "shaped on the light",
                     f"{', '.join(f'{k} {x:.4g}' for k, x in got['values'].items())}: {rep['start_share']:.4f} -> "
                     f"{rep['share']:.4f} of the chip's light in {rep['evaluations']} trials"
                     + (" (read back)" if rep["read_back"] else ""), [self.design], search=rep,
                     shares=self._shares(self.read))

    # -- 7. lenses, in turn with the design -------------------------------------------------------------------

    def on_enter_awaiting_lenses(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_lenses(self, value: Any) -> None:
        v = _object(value, "lenses")
        _unknown(v, ("signs", "radii", "n", "max_length", "gaps", "generations", "layout_rays", "rays", "trials",
                     "rounds", "design", "most_minutes"), "lenses")
        if v and self.task.kind != "spot":
            raise ValueError("lenses: the lenses are shaped on spots, one position per distance")
        self.answers["lenses"] = v

    def on_enter_lensing(self, *_a: Any, **_k: Any) -> None:
        self._work("lenses", self._lens_rounds)

    def _lens_rounds(self) -> None:
        from .light_jobs import top_along  # noqa: PLC0415
        v = dict(self.answers["lenses"])
        if not v:
            self._record("lenses", "lenses on the light", "no lenses: the design alone")
            return
        rounds, search = int(v.pop("rounds", 3)), _object(v.pop("design", None), "lenses.design")
        for k in range(1, rounds + 1):
            top = top_along(self.design, self.axis)
            scene = _call("assemble", {}, {"entries": [self.design], "axes": [self.axis]})["scene"]
            r = self.reading_inputs
            light = _call("trace_on_light", {"rays": int(r.get("rays", 20_000)), "seed": int(r.get("seed", 1))},
                          {"axis": self.axis, "led": self.led, "scene": scene})["light"]
            plane = _call("plane_light", {}, {"light": light, "at": top})["plane_light"]
            made = _call("lenses_on_light", {"runs": str(self.runs), **v},
                         {"light": plane, "task": self.task, "at": top, "axis": self.axis})
            chain = made["chain"]
            self.lenses = chain
            self.position_entries = [self._placed(chain, i) for i in range(len(chain["gaps"]))]
            delivered = []
            for i, entries in enumerate(self.position_entries):
                one = _call("light_task", {}, {"spot_radius": self.task.spot_radius_mm,
                                               "distances": [self.task.distances_mm[i]]})["task"]
                delivered += self._read([self.design] + entries, task=one)["delivered"]
            self.read = {"delivered": delivered}
            record: Dict[str, Any] = {"round": k, "top_mm": top, "values": dict(
                self.design.get("free_proportions") or self.design.get("args")), "thin_f": chain["thin"]["f"],
                "lenses": chain["singlets"], "gaps": chain["gaps"], "shares": self._shares(self.read),
                "lenses_read_back": made["report"]["read_back"], "search": None, "stopped": k == rounds}
            self.rounds.append(record)
            said = (f"round {k}: lenses of thin f {', '.join(f'{f:.1f}' for f in chain['thin']['f'])} mm on the "
                    f"design's light at {top:.2f} mm; the chain reads " + ", ".join(
                        f"{s['leaving']:.3f}" for s in record["shares"]))
            if k < rounds and search:
                got = self._search(search, lenses=chain)
                rep = got["report"]
                gain, sigma = rep["share"] - rep["start_share"], rep.get("sigma") or 0.0
                record["search"] = {**rep, "values": got["values"], "gain": gain}
                record["stopped"] = gain < 2.0 * sigma
                said += (f"; the design through them {rep['start_share']:.4f} -> {rep['share']:.4f} (gain "
                         f"{gain:+.4f}, {'under' if record['stopped'] else 'over'} two standard errors)")
                if not record["stopped"]:
                    self.design = got["entry"]
            elif not search:
                record["stopped"] = True
            self._record("lenses", "lenses on the light", said, [self.design] + self.position_entries[0],
                         round=record)
            if record["stopped"]:
                break

    def _placed(self, chain: Dict[str, Any], position: int) -> List[Dict[str, Any]]:
        """One position's lenses as `SingletLens` entries on the axis, past the light's plane by their gaps."""
        y, out = float(chain["at_mm"]), []
        for i, (s, g) in enumerate(zip(chain["singlets"], chain["gaps"][position])):
            y += float(g)
            c1, c2 = s["c1"], s["c2"]
            out.append(_call("SingletLens", {
                "radius_front": None if c1 == 0 else 1.0 / c1, "radius_back": None if c2 == 0 else 1.0 / c2,
                "thickness": s["thickness"], "semi_diameter": s["radius"], "n": s["n"],
                "conic_front": 0.0 if c1 == 0 else s["k1"], "conic_back": 0.0 if c2 == 0 else s["k2"],
                "along": y, "name": f"lens {i + 1}"}, {"axis": self.axis})["entry"])
            y += float(s["thickness"])
        return out

    # -- 8. the field -----------------------------------------------------------------------------------------

    def on_enter_awaiting_field(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_field(self, value: Any) -> None:
        v = _object(value, "field")
        _unknown(v, ("grids", "rays", "groups", "most_groups", "tolerance", "until", "workers", "most_minutes"),
                 "field")
        self.answers["field"] = v

    def on_enter_fielding(self, *_a: Any, **_k: Any) -> None:
        self._work("field", self._field)

    def _field(self) -> None:
        v = self.answers["field"]
        if not v:
            self._record("field", "the field", "not measured")
            return
        scene = _call("assemble", {}, {"entries": self.entries, "axes": [self.axis]})["scene"]
        light = _call("trace_on_light", {"rays": 2000}, {"axis": self.axis, "led": self.led, "scene": scene})["light"]
        got = _call("field_on_light", {"runs": str(self.runs), **v}, {"light": light, "task": self.task})
        rep = got["report"]
        self.field_report = rep
        res = rep["resolution"][0]
        self._record("field", "the field", f"{rep['groups']} groups of {rep['rays_per_group']:,} rays; the first grid "
                     f"{'resolved' if res['resolved'] else 'NOT resolved'}, its worst cell {res['worst']:.1%}"
                     + (" (read back)" if rep["traced"] == 0 else ""), report=rep)

    # -- 9. tolerance: the LED's place ------------------------------------------------------------------------

    def on_enter_awaiting_tolerance(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_tolerance(self, value: Any) -> None:
        v = _object(value, "tolerance")
        _unknown(v, ("led_shift",), "tolerance")
        if v and not (isinstance(v["led_shift"], (int, float)) and v["led_shift"] > 0):
            raise ValueError(f"tolerance.led_shift is a distance over 0 mm, got {v['led_shift']!r}")
        if v and "package" not in self.answers["source"]:
            raise ValueError("tolerance: the LED's place is a package's (led_package's shift)")
        self.answers["tolerance"] = v

    def on_enter_tolerancing(self, *_a: Any, **_k: Any) -> None:
        self._work("tolerance", self._tolerance)

    def _tolerance(self) -> None:
        v = self.answers["tolerance"]
        if not v:
            self._record("tolerance", "the LED's place", "not asked")
            return
        given = dict(self.answers["source"]["package"])
        base = float(given.get("shift", 0.0))
        rows = []
        for sign in (-1.0, 1.0):
            led = _call("led_package", {**given, "shift": base + sign * float(v["led_shift"])})["led"]
            rows.append({"shift_mm": sign * float(v["led_shift"]), "shares": self._shares(
                self._read_all(led))})
        now = self._shares(self.read)
        worst = min(min(s["leaving"] - n["leaving"] for s, n in zip(r["shares"], now)) for r in rows)
        self._record("tolerance", "the LED's place", f"the chip ±{v['led_shift']:g} mm along the axis: at worst "
                     f"{worst:+.3f} of the light leaving the source", rows=rows)

    def _read_all(self, led: Any) -> Dict[str, Any]:
        """The design (and each position's lenses) read with another source."""
        if not self.position_entries:
            return self._read([self.design], led=led)
        delivered = []
        for i, entries in enumerate(self.position_entries):
            one = _call("light_task", {}, {"spot_radius": self.task.spot_radius_mm,
                                           "distances": [self.task.distances_mm[i]]})["task"]
            delivered += self._read([self.design] + entries, led=led, task=one)["delivered"]
        return {"delivered": delivered}

    # -- 10. claims -------------------------------------------------------------------------------------------

    def on_enter_awaiting_reference(self, *_a: Any, **_k: Any) -> None:
        self._ask()

    def _provide_reference(self, value: Any) -> None:
        v = _object(value, "reference")
        _unknown(v, ("values", "of", "tolerance", "sense", "name"), "reference")
        if v:
            if v.get("of", "leaving") not in REFERENCE_OF:
                raise ValueError(f"reference.of is one of {', '.join(REFERENCE_OF)}, got {v.get('of')!r}")
            if v.get("sense", "equal") not in REFERENCE_SENSE:
                raise ValueError(f"reference.sense is one of {', '.join(REFERENCE_SENSE)}, got {v.get('sense')!r}")
            if not isinstance(v.get("values"), list) or len(v["values"]) != len(self.read["delivered"]):
                raise ValueError(f"reference.values: one per distance ({len(self.read['delivered'])})")
        self.answers["reference"] = v

    def on_enter_claiming(self, *_a: Any, **_k: Any) -> None:
        self._work("reference", self._claim)

    def _claim(self) -> None:
        v = self.answers["reference"]
        shares = self._shares(self.read)
        self.claims = [{"claim": "every step ended no worse than its start", "passed": all(
            (s.get("search") or {}).get("share", 1.0) >= (s.get("search") or {}).get("start_share", 0.0)
            for s in self.steps)}]
        if v:
            of, tol, sense = v.get("of", "leaving"), float(v.get("tolerance", 0.01)), v.get("sense", "equal")
            for s, want in zip(shares, v["values"]):
                err = 3.0 * (s["sigma"] or 0.0) / (self.leaving if of == "leaving" else 1.0)
                held = s[of] >= want - err - tol if sense == "at_least" else abs(s[of] - want) <= err + tol
                self.claims.append({"claim": f"at {s['distance_mm']:g} mm, {'at least ' if sense == 'at_least' else ''}"
                                             f"{v.get('name', 'the reference')}'s {want:g}", "got": s[of],
                                    "passed": held})
        held = sum(c["passed"] for c in self.claims)
        self._record("reference", "claims", f"{held} of {len(self.claims)} claims hold", claims=self.claims)

    # -- done -------------------------------------------------------------------------------------------------

    def on_enter_done(self, *_a: Any, **_k: Any) -> None:
        folder = persistence.run_dir(Path(self.base_dir), self.run_id)
        (folder / "design.json").write_text(json.dumps({"entries": self.entries, "axis": self.axis.as_dict(),
                                                        "positions": self.position_entries}, indent=1),
                                            encoding="utf-8")
        self.result = {"source": self.answers.get("source"), "task": self.answers.get("task"), "steps": self.steps,
                       "shares": self._shares(self.read), "rounds": self.rounds, "lenses": self.lenses,
                       "field": self.field_report, "claims": self.claims, "design_file": "design.json"}
        self.finish(self.result)
        self.set_explanation(explain_field("done", "The design is made.", "result: every step and its decision; "
                                           "design.json: the entries", ""))
        self.emit_event(message="done")


def run_light_recipe(answers: Dict[str, Any], base_dir: Path, run_id: Optional[str] = None,
                     render_svg: bool = False, runs: Optional[Path] = None) -> LightRecipeFlow:
    """The recipe run with every box answered from ``answers`` (by field name; a missing one takes its default).

    Raises:
        ValueError: an answer refused, or a step sent back to its question, with the reason.
    """
    flow = LightRecipeFlow(Path(base_dir), run_id=run_id, render_svg=render_svg, runs=runs)
    while not flow.is_finished:
        field = flow.pending_field()
        if field is None:
            raise ValueError(f"{flow.state}: nothing asked: {flow.explain_current_state()}")
        out = flow.answer(answers[field.name]) if field.name in answers else flow.answer_default()
        if not out["accepted"] or out.get("sent_back"):
            raise ValueError(f"{field.name}: {out.get('reason') or out.get('sent_back')}")
    if flow.state != "done":
        raise ValueError(f"the recipe ended {flow.state}: {flow.explain_current_state()}")
    return flow


__all__ = ["LightRecipeFlow", "RECIPE_FIELDS", "RECIPE_STATES", "RECIPE_TRANSITIONS", "REFERENCE_OF", "REFERENCE_SENSE",
           "run_light_recipe"]

