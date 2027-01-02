"""
Python-specific module: blocks -- a 2D scene made solid and traced in 3D, as blocks, and their template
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
From the 2D scene to a 3D trace
===============================================================================
    assemble --> to_3d --> trace_3d --+--> reading_3d
                                      +--> view_3d
                                      +--> far_field --> beam_metrics (the core's)
                                      +--> light_by_face_3d ---------+--> irradiance_per_watt
                                      +--> eye_exposure (irradiance) +

The core finds this module by its entry point (`blocks.registry.ENTRY_POINTS`),
so its blocks are in the catalogue wherever this distribution is installed. The
template `trace_3d` is the four, wired: added to a graph, it takes its scene.

**How a section becomes solid** (`to_3d`'s ``solid``, which must be said: the
section does not decide it, `generators`).

| | revolve | extrude, by ``length`` |
|---|---|---|
| an element | turned about the scene's axis it is symmetric about; a designed glass moved off it (decentred, tilted), about its own line | swept out of the plane; a glass's ends are polished faces, a mirror's are open |
| one flat mirror, across the axis (`fold`) | a plate as deep as it is long | swept |
| a blocker | the black surface its line sweeps (across the axis, a ring: a stop's two blockers, mirror images, are one) | a black plate as deep as the scene |
| a beam | a disc of its width; with a ``depth_3d``, an ellipse of its width by its depth | a rectangle, its width by ``length`` |
| a detector | a disc of its width | a rectangle, its width by ``length`` |
| a point, an angle source, a ray | a point that shines all round, a cone, a ray | the same |

An element that declares its own generator keeps it. What has no solid (a beam
splitter, a graded glass, a loose primitive glass) is refused by name.

**Light.** The scene's lights share the ``power``, in watts, by their brightness, a lamp's times its size. Lamps
that have a power of their own (`FlatLamp`, `RoundLamp`) share by it, and their sum is the ``power``.
A point source's rays are sent only towards the scene's parts, each carrying the
power of its share of the sphere: the rest would meet nothing. Mirrors reflect
all, as in 2D, and a glass surface reflects what Fresnel says.

**Reading.** A detector is transparent, as in 2D, unless it absorbs: then each ray is
cut where it first meets it. Each ray's crossings are read
from its path, with the sign the 2D detector would give, in watts.

This module imports Optiland only when a block runs.
===============================================================================
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.blocks.registry import block
from ray_tracing_shapely.blocks.types import (DELIVERED, DIRECTION, FAR_FIELD_TALLY, INTEGER, IRRADIANCE, JSON, PICTURE,
                                              POSITION, RADIANCE, SCENE, TEXT,
                                              BlockTypeError, BlockWarning, Choice, ListOf, Optional_, Picture, Quantity, ValueType,
                                              register_type)

SOLIDS = ("revolve", "extrude")
#: The lights that have a 3D form.
LIGHTS = ("Beam", "FlatLamp", "RoundLamp", "PointSource", "AngleSource", "SingleRay")
#: A reading of fewer rays than this is too rough to trust: it is warned about.
FEW_RAYS = 100
#: The most rays one block traces in the kernel.
MOST_RAYS = 200_000
#: How far, in mm, an element may stray from its mirror image and still be revolved.
_SYMMETRY_TOL = 1e-6
#: Points along a curved edge of a glass: an extruded one is a spline through them.
EDGE_POINTS = 65


# --- the values ----------------------------------------------------------------------------------------------

@dataclass(eq=False)
class Scene3D:
    """A 2D scene made solid (the block type ``scene_3d``).

    Attributes:
        scene: The 2D scene, a copy.
        solid: ``"revolve"`` or ``"extrude"``.
        length_mm: The extrusion's length; None for a revolve.
        power_w: The power its lights give together.
        parts: Each element's entry for `compare_jobs.components_3d`.
        detectors: Its named detectors, by name.
        lights: Its lights.
        flat_lights: How a revolved flat light (a lamp, a beam) is solid: ``"disc"`` or ``"square"``.
    """

    scene: Any
    solid: str
    length_mm: Optional[float]
    power_w: float
    parts: List[Dict[str, Any]]
    detectors: Dict[str, Any]
    lights: List[Any]
    flat_lights: str = "disc"

    def __repr__(self) -> str:
        return f"Scene3D({self.solid}, parts={[p['name'] for p in self.parts]}, detectors={sorted(self.detectors)})"


@dataclass(eq=False)
class Trace3D:
    """A 3D trace (the block type ``trace_3d``): the solid scene, and every ray's path (`setup_trace.SetupTrace3D`).

    Attributes:
        scene_3d: The solid scene; lit by an LED, its parts begin with the LED's dome, if it has one.
        trace: Every ray's record.
        led: The LED that lit it, in place of the scene's lights (`light_blocks.led_package`); None: its lights.
        point, direction: Where the LED was and the way it shone (scene (a, b)); None without one.
        max_bounces: The most surfaces a ray was let meet.
    """

    scene_3d: Scene3D
    trace: Any
    led: Any = None
    point: Optional[Sequence[float]] = None
    direction: Optional[Sequence[float]] = None
    max_bounces: int = 40

    def __repr__(self) -> str:
        return f"Trace3D({len(self.trace.records)} rays, {self.trace.seconds:.1f} s)"


class _Scene3DType(ValueType):
    """A `Scene3D`. Its JSON form is what it is made again from."""

    name = "scene_3d"

    def parse(self, value, where="value"):
        if isinstance(value, Scene3D):
            return value
        if not isinstance(value, dict) or "scene" not in value or "solid" not in value:
            raise BlockTypeError(f"{where}: expected a 3D scene, from to_3d")
        return _solid(SCENE.parse(value["scene"], f"{where}.scene"), value["solid"], value.get("length_mm"),
                      float(value.get("power_w", 1.0)), value.get("flat_lights", "disc"))

    def format(self, live):
        return {"scene": SCENE.format(live.scene), "solid": live.solid, "length_mm": live.length_mm,
                "power_w": live.power_w, "flat_lights": live.flat_lights}


class _Trace3DType(ValueType):
    name = "trace_3d"

    def parse(self, value, where="value"):
        if isinstance(value, Trace3D):
            return value
        raise BlockTypeError(f"{where}: expected a 3D trace, wired from trace_3d")

    def format(self, live):
        raise BlockTypeError("a 3D trace has no JSON form: it stays in the kernel")


SCENE_3D, TRACE_3D = _Scene3DType(), _Trace3DType()
for _t in (SCENE_3D, TRACE_3D):
    register_type(_t)


# --- a scene made solid --------------------------------------------------------------------------------------

def _kind(obj: Any) -> str:
    return getattr(obj, "type", None) or type(obj).__name__


def _ends(obj: Any) -> Tuple[np.ndarray, np.ndarray]:
    return np.array([obj.p1["x"], obj.p1["y"]], float), np.array([obj.p2["x"], obj.p2["y"]], float)


def _revolved(axis: Any) -> Dict[str, Any]:
    return {"kind": "revolve", "axis": {"point": list(axis.point), "direction": list(axis.direction)}}


def _own_line(obj: Any) -> Any:
    """The element's own line (its declared symmetry's), placed where it is, or None."""
    from ray_tracing_shapely.optical_elements.symmetry import SymmetryError, own_line  # noqa: PLC0415
    try:
        return own_line(obj)
    except SymmetryError:
        return None


def _same_line(a: Any, b: Any) -> bool:
    (px, py), (ux, uy) = a.point, a.direction
    (qx, qy), (vx, vy) = b.point, b.direction
    return abs(ux * vy - uy * vx) <= 1e-12 and abs(vx * (py - qy) - vy * (px - qx)) <= _SYMMETRY_TOL


def _extruded(length: float) -> Dict[str, Any]:
    from ray_tracing_shapely.optical_elements.generators import Extrude  # noqa: PLC0415
    return Extrude(length).to_profile()


def _crosses(mirror: Any, axes: Sequence[Any]) -> bool:
    """Whether an axis passes through a flat mirror."""
    a, b = _ends(mirror)
    for ax in axes:
        (px, py), (ux, uy) = ax.point, ax.direction
        da, db = (ux * (q[1] - py) - uy * (q[0] - px) for q in (a, b))
        if da * db < 0.0:
            return True
    return False


def _splined(profile: Dict[str, Any]) -> Dict[str, Any]:
    """The profile with every curved edge a spline through its points, along its own normals: an extruded face is
    built from lines and splines only."""
    for span in profile["spans"]:
        if span["curve"]["type"] in ("line", "spline"):
            continue
        points = np.array(profile["points"][span["index_start"]:span["index_end"]], float)
        normals = np.array(profile["normals"][span["index_start"]:span["index_end"]], float)
        tangents = np.c_[-normals[:, 1], normals[:, 0]]       # the outline runs round the glass on its left
        span["curve"] = {"type": "spline", "points": points.tolist(), "tangents": tangents.tolist()}
    return profile


def _profile(obj: Any, symmetry: Dict[str, Any]) -> Dict[str, Any]:
    """An element's profile with a symmetry.

    Raises:
        ValueError, NotImplementedError: The exporter's reason it has none.
    """
    from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.prisms.profile_export import (_revolvable, export_profile,  # noqa: PLC0415
                                                                            export_sheet_profile)
    common = {"symmetry": symmetry, "physical_params": {}, "numerical_params": {}, "symmetry_tol": _SYMMETRY_TOL}
    if isinstance(obj, BasePrism):
        profile = export_profile(obj, **common, curve_samples=EDGE_POINTS)
        return _splined(profile) if symmetry["kind"] == "extrude" else profile
    mirrors = list(getattr(obj, "mirrors", None) or [obj])
    if symmetry["kind"] == "revolve":
        mirrors = _revolvable(mirrors, tuple(symmetry["axis"]["direction"]))
    return export_sheet_profile(mirrors, **common)


def _plain_glass(obj: Any, name: str, solid: str, length_mm: Optional[float], axes: Sequence[Any]) -> Dict[str, Any]:
    """A plain `Glass` with straight edges only (a slab, a sample from `layer_on`) as a prism of its outline, every
    face of it bare glass: the 2D trace refracts and reflects at each of them."""
    from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism  # noqa: PLC0415
    from .stray_3d import bare_glass  # noqa: PLC0415
    corners = [(float(p["x"]), float(p["y"])) for p in obj.path]
    twice_area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(corners, corners[1:] + corners[:1]))
    prism = BasePrism.from_vertices(Scene(), corners if twice_area > 0.0 else corners[::-1], n=float(obj.refIndex))
    prism.name = name
    entry = _part(prism, name, solid, length_mm, axes)
    entry["profile"] = bare_glass(entry["profile"])
    return entry


def _black_plate(obj: Any, name: str, solid: str, length_mm: Optional[float], axes: Sequence[Any],
                 twin: Any = None) -> Dict[str, Any]:
    """A `Blocker` made solid, absorbing what meets it: extruded, a plate standing on its line, as deep as the scene;
    revolved with its mirror image across the axis (``twin``, a stop's other blocker), the surface the two sweep (a
    stop: a ring)."""
    import types  # noqa: PLC0415
    from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415
    from ray_tracing_shapely.core.scene_objs.mirror.mirror import Mirror  # noqa: PLC0415
    carriers = []
    for k, o in enumerate([obj] if twin is None else [obj, twin]):
        carrier = Mirror(Scene(), {"p1": dict(o.p1), "p2": dict(o.p2)})  # the exporter's flat sheet, on its line
        carrier.name = name if k == 0 else (getattr(o, "name", None) or f"{name}_twin")
        carriers.append(carrier)
    held = carriers[0] if twin is None else types.SimpleNamespace(name=name, mirrors=carriers)
    return {**_part(held, name, solid, length_mm, axes), "reflectance": 0.0}


def _mirror_twin(obj: Any, others: Sequence[Any], axes: Sequence[Any]) -> Any:
    """The `Blocker` of ``others`` that is `obj`'s mirror image across an axis, or None: revolved, the two are one
    ring."""
    def pts(o: Any) -> List[np.ndarray]:
        return [np.array([float(o.p1["x"]), float(o.p1["y"])]), np.array([float(o.p2["x"]), float(o.p2["y"])])]

    def image(q: np.ndarray, a: Any) -> np.ndarray:
        p, u = np.asarray(a.point, float), np.asarray(a.direction, float)
        foot = p + float(np.dot(q - p, u)) * u
        return 2.0 * foot - q
    mine = pts(obj)
    for a in axes:
        seen = [image(q, a) for q in mine]
        for o in others:
            theirs = pts(o)
            if any(all(np.linalg.norm(s - t) <= _SYMMETRY_TOL for s, t in zip(seen, order))
                   for order in (theirs, theirs[::-1])):
                return o
    return None


class _HoledMirror:
    """A conic mirror's two halves about its axis (a mirror with a hole, as a lens section draws it), revolved as one
    sheet: the sheet export takes them together, and keeps the half left of the axis."""

    def __init__(self, upper: Any, lower: Any, name: str) -> None:
        self.mirrors, self.name = [upper, lower], name


def _halves(optics: Sequence[Any]) -> Dict[int, Any]:
    """Each `ConicMirror` whose mirror image across its own axis is another of ``optics`` (the same vertex, axis,
    radius and conic, the extent turned over): the pair as one `_HoledMirror` under the first's id, None under the
    second's."""
    from ray_tracing_shapely.optical_elements.mirrors.conic import ConicMirror  # noqa: PLC0415
    cm = [o for o in optics if isinstance(o, ConicMirror)]
    out: Dict[int, Any] = {}
    for i, a in enumerate(cm):
        if id(a) in out:
            continue
        for b in cm[i + 1:]:
            if id(b) in out:
                continue
            same = (np.allclose(a.vertex, b.vertex, atol=_SYMMETRY_TOL) and np.allclose(a.axis, b.axis, atol=1e-12)
                    and a.radius == b.radius and a.conic == b.conic
                    and abs(a.extent[0] + b.extent[1]) <= _SYMMETRY_TOL
                    and abs(a.extent[1] + b.extent[0]) <= _SYMMETRY_TOL and a.extent[0] * a.extent[1] >= 0.0)
            if same:
                na, nb = getattr(a, "name", None) or "", getattr(b, "name", None) or ""
                stem = na.rsplit("_", 1)[0] if na.rsplit("_", 1)[0] == nb.rsplit("_", 1)[0] and "_" in na else None
                out[id(a)], out[id(b)] = _HoledMirror(a, b, stem or f"{na}+{nb}"), None
                break
    return out


def _part(obj: Any, name: str, solid: str, length_mm: Optional[float], axes: Sequence[Any]) -> Dict[str, Any]:
    """One element's entry for `components_3d`."""
    from ray_tracing_shapely.optical_elements.generators import Extrude, Revolve, generator_of  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.mirrors.conic import ConicMirror  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.mirrors.spline import SplineMirror  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.prisms.base_prism import BasePrism  # noqa: PLC0415
    if _kind(obj) == "Glass" and not isinstance(obj, BasePrism) and not any(p.get("arc") for p in obj.path):
        return _plain_glass(obj, name, solid, length_mm, axes)
    if _kind(obj) == "Blocker":
        return _black_plate(obj, name, solid, length_mm, axes)
    flat = _kind(obj) == "Mirror"
    glass = isinstance(obj, BasePrism)
    if not (glass or flat or getattr(obj, "mirrors", None) or isinstance(obj, (ConicMirror, SplineMirror))):
        raise BlockTypeError(f"to_3d: {name!r}, a {_kind(obj)}, has no 3D form here: a designed lens, prism or "
                             "concentrator has one, a Mirror, a Blocker, a Glass of straight edges")
    declared = generator_of(obj)
    if isinstance(declared, (Revolve, Extrude)):
        tries = [declared.to_profile()]
    elif solid == "extrude":
        tries = [_extruded(length_mm)]
    else:
        tries = [_revolved(a) for a in axes]
        own = _own_line(obj)
        if glass and own is not None and not any(_same_line(own, a) for a in axes):
            tries.append(_revolved(own))                  # round about its own line, off the scene's axis
        if flat and _crosses(obj, axes):                  # a fold: not a figure of revolution, but a plate
            a, b = _ends(obj)
            tries.append(_extruded(float(np.linalg.norm(b - a))))
    why = ""
    for symmetry in tries:
        try:
            profile = _profile(obj, symmetry)
        except (ValueError, NotImplementedError, TypeError) as exc:
            why = why or str(exc)
            continue
        entry: Dict[str, Any] = {"name": name, "profile": profile}
        if not glass:
            return {**entry, "reflectance": 1.0}
        entry["n"] = float(obj.refIndex)
        if any(sp.get("mechanism") == "reflect" for sp in profile["spans"]):
            entry["reflectance"] = 1.0
        if profile["symmetry"]["kind"] == "extrude":
            entry["end_caps"] = "refract"
        return entry
    if solid == "revolve" and declared is None:
        named = ", ".join(a.name for a in axes)
        raise BlockTypeError(f"to_3d: {name!r} cannot be revolved about {named}: {why.rstrip('.')}. Give it that axis "
                             "as its input, or make the scene solid by extrude")
    raise BlockTypeError(f"to_3d: {name!r}: {why}")


def _solid(scene: Any, solid: str, length_mm: Optional[float], power_w: Optional[float],
           flat_lights: str = "disc") -> Scene3D:
    from ray_tracing_shapely.analysis import scene_file as sf  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.generators import _is_light  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.sources import lamps_power  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.symmetry import scene_axes  # noqa: PLC0415
    if solid == "extrude":
        if length_mm is None:
            raise BlockTypeError("to_3d: extrude needs a length, how deep the solid is out of the plane")
        if not length_mm > 0.0:
            raise BlockTypeError(f"to_3d: the length must be positive, got {length_mm:g} mm")
    elif length_mm is not None:
        raise BlockTypeError("to_3d: a length is for extrude; a revolved solid has none")
    if flat_lights != "disc" and solid != "revolve":
        raise BlockTypeError("to_3d: flat_lights is for revolve; extruded, a flat light is a rectangle, its width by "
                             "the length")
    total_mw = lamps_power(scene)
    if power_w is None:
        power_w = 1.0 if total_mw is None else total_mw / 1000.0
    elif total_mw is not None:
        raise BlockTypeError("to_3d: the scene's lamps have their own power: give it there or here, not both")
    if not power_w > 0.0:
        raise BlockTypeError(f"to_3d: the power must be positive, got {power_w:g} W")
    scene = sf.scene_from_dict(sf.scene_to_dict(scene))      # its own: what is later done to the 2D one is not seen
    if getattr(scene, "simulate_colors", False):
        raise BlockTypeError("to_3d: the 3D trace has one colour; turn simulate_colors off in assemble's settings")
    axes = list(scene_axes(scene).values())
    if solid == "revolve" and not axes:
        raise BlockTypeError("to_3d: revolve about what? The scene has no axis: wire one into assemble's axes, or "
                             "make it solid by extrude")
    lights = [o for o in scene.objs if _is_light(o) and not hasattr(o, "get_hit_records")]
    for light in lights:
        if _kind(light) not in LIGHTS:
            raise BlockTypeError(f"to_3d: {getattr(light, 'name', None) or _kind(light)!r}, a {_kind(light)}, has no "
                                 f"3D form here; lights that have one: {', '.join(LIGHTS)}")
        if _kind(light) == "RoundLamp" and solid == "revolve":
            x, y = light.center["x"], light.center["y"]
            if min(abs(a.direction[0] * (y - a.point[1]) - a.direction[1] * (x - a.point[0])) for a in axes) > _SYMMETRY_TOL:
                raise BlockTypeError(f"to_3d: {getattr(light, 'name', None) or 'a RoundLamp'!r} is off the axis: revolved, it "
                                     "would be a ring. Put it on the axis, or make the scene solid by extrude")
    detectors = {o.name: o for o in scene.objs if getattr(o, "name", None) and hasattr(o, "get_hit_records")}
    for name, o in detectors.items():
        if _kind(o) == "RoundDetector":
            raise BlockTypeError(f"to_3d: {name!r}, a RoundDetector, has no 3D form here; a straight detector has one")
    for o in scene.objs:
        if getattr(o, "absorbs", False) and not getattr(o, "name", None):
            raise BlockTypeError(f"to_3d: a {_kind(o)} that absorbs has no name: give it one")
    parts = _parts_of(scene, solid, length_mm, axes)
    return Scene3D(scene, solid, length_mm, float(power_w), parts, detectors, lights, flat_lights)


def _parts_of(scene: Any, solid: str, length_mm: Optional[float], axes: Sequence[Any]) -> List[Dict[str, Any]]:
    """Every optic of a 2D scene (no light, no detector) as an entry for `components_3d`, revolved about ``axes`` or
    extruded by ``length_mm``: a stop's two blockers one ring, a holed mirror's two halves one sheet."""
    from ray_tracing_shapely.optical_elements.generators import _optics  # noqa: PLC0415
    optics = [o for o in _optics(scene) if not hasattr(o, "get_hit_records")]
    twins: Dict[int, Any] = {}                            # a stop's two blockers, revolved: one ring, made once
    if solid == "revolve":
        blockers = [o for o in optics if _kind(o) == "Blocker"]
        for i, obj in enumerate(blockers):
            if id(obj) not in twins:
                twin = _mirror_twin(obj, [o for o in blockers[i + 1:] if id(o) not in twins], axes)
                if twin is not None:
                    twins[id(obj)], twins[id(twin)] = twin, None
    halves = _halves(optics) if solid == "revolve" else {}  # a holed mirror's two halves, revolved: one sheet
    parts, names = [], set()
    for k, obj in enumerate(optics):
        if (id(obj) in twins and twins[id(obj)] is None) or (id(obj) in halves and halves[id(obj)] is None):
            continue
        if id(obj) in halves:
            obj = halves[id(obj)]
        name = getattr(obj, "name", None) or f"{_kind(obj)}_{k + 1}"
        while name in names:
            name += "_"
        names.add(name)
        if not getattr(obj, "name", None):
            obj.name = name                               # a sheet's spans are named after their mirrors
        if id(obj) in twins:
            parts.append(_black_plate(obj, name, solid, length_mm, axes, twins[id(obj)]))
            continue
        parts.append(_part(obj, name, solid, length_mm, axes))
    return parts


# --- its light -----------------------------------------------------------------------------------------------

_OUT = np.array([0.0, 0.0, 1.0])


def _lift(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], q[1], 0.0])


def _cloud(s3: Scene3D) -> np.ndarray:
    """Points of the scene's solid parts and detectors, for their size: (k, 3), scene frame."""
    out: List[np.ndarray] = []

    def sweep(points: np.ndarray, symmetry: Dict[str, Any]) -> None:
        flat = np.c_[points, np.zeros(len(points))]
        if symmetry["kind"] == "revolve":
            p, d = _lift(symmetry["axis"]["point"]), _lift(symmetry["axis"]["direction"])
            foot = p + ((flat - p) @ d)[:, None] * d
            r = flat - foot
            for phi in np.linspace(0.0, 2 * math.pi, 12, endpoint=False):
                out.append(foot + math.cos(phi) * r + math.sin(phi) * np.cross(d, r))
        else:
            half = 0.5 * float(symmetry["length"])
            out.extend([flat + half * _OUT, flat - half * _OUT])
    for p in s3.parts:
        sweep(np.array(p["profile"]["points"], float), p["profile"]["symmetry"])
    for det in s3.detectors.values():
        a, b = _ends(det)
        half = 0.5 * (s3.length_mm if s3.solid == "extrude" else float(np.linalg.norm(b - a)))
        sweep(np.array([a, b]), {"kind": "extrude", "length": 2.0 * half})
    return np.vstack(out) if out else np.zeros((0, 3))


def _cone(rng: np.random.Generator, n: int, axis: np.ndarray, half: float) -> np.ndarray:
    """(n, 3) directions uniform in solid angle within ``half`` radians of ``axis``."""
    axis = axis / np.linalg.norm(axis)
    side = np.cross(axis, _OUT if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0]))
    side /= np.linalg.norm(side)
    up = np.cross(axis, side)
    cos_t = 1.0 - rng.random(n) * (1.0 - math.cos(min(half, math.pi)))
    sin_t = np.sqrt(np.clip(1.0 - cos_t * cos_t, 0.0, None))
    phi = 2.0 * math.pi * rng.random(n)
    return cos_t[:, None] * axis + (sin_t * np.cos(phi))[:, None] * side + (sin_t * np.sin(phi))[:, None] * up


def _rays_of(light: Any, n: int, power: float, s3: Scene3D, rng: np.random.Generator
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A 2D light's rays in 3D: starts, directions, watts."""
    kind = _kind(light)
    if kind in ("Beam", "FlatLamp"):
        a, b = _ends(light)
        along, width = (b - a) / np.linalg.norm(b - a), float(np.linalg.norm(b - a))
        depth = _depth(light, width)
        if s3.solid == "extrude":
            u, c = (rng.random(n) - 0.5) * width, (rng.random(n) - 0.5) * s3.length_mm
        elif s3.flat_lights == "square":                     # a rectangle, its width by its depth, square to the plane
            u, c = (rng.random(n) - 0.5) * width, (rng.random(n) - 0.5) * depth
        else:                                                # an ellipse, uniform over its area
            r, phi = np.sqrt(rng.random(n)), 2.0 * math.pi * rng.random(n)
            u, c = 0.5 * width * r * np.cos(phi), 0.5 * depth * r * np.sin(phi)
        starts = _lift(0.5 * (a + b)) + u[:, None] * _lift(along) + c[:, None] * _OUT
        way = np.array([along[1], -along[0], 0.0])          # a beam shines to the right of p1 -> p2
        dirs = _cone(rng, n, way, math.radians(0.5 * float(light.emisAngle)))
        weight = dirs @ way if getattr(light, "lambert", False) else np.ones(n)
        weight = np.clip(weight, 0.0, None)
        return starts, dirs, power * weight / weight.sum()
    if kind == "RoundLamp":
        z, phi = 2.0 * rng.random(n) - 1.0, 2.0 * math.pi * rng.random(n)
        if s3.solid == "extrude":                            # a tube: round the circle, along its length
            out, c = np.c_[np.cos(phi), np.sin(phi), np.zeros(n)], 0.5 * s3.length_mm * z
            side = np.tile(_OUT, (n, 1))
        else:                                                # a ball
            r = np.sqrt(1.0 - z * z)
            out, c = np.c_[r * np.cos(phi), r * np.sin(phi), z], np.zeros(n)
            side = np.c_[-np.sin(phi), np.cos(phi), np.zeros(n)]
        up = np.cross(out, side)
        local = _cone(rng, n, np.array([1.0, 0.0, 0.0]), math.radians(0.5 * float(light.emisAngle)))
        dirs = local[:, :1] * out + local[:, 1:2] * side + local[:, 2:] * up
        weight = np.clip(local[:, 0], 0.0, None)
        starts = _ends(light)[0] @ np.eye(2, 3) + float(light.radius) * out + c[:, None] * _OUT
        return starts, dirs, power * weight / weight.sum()
    if kind == "SingleRay":
        a, b = _ends(light)
        way = _lift((b - a) / np.linalg.norm(b - a))
        return np.tile(_lift(a), (n, 1)), np.tile(way, (n, 1)), np.full(n, power / n)
    if kind == "AngleSource":
        a, b = _ends(light)
        spread = float(light.emisAngle)
        turn = math.atan2(b[1] - a[1], b[0] - a[0])
        if not getattr(light, "symmetric", True):
            turn += math.radians(0.5 * spread)               # it spreads to one side of the way to p2
        way = np.array([math.cos(turn), math.sin(turn), 0.0])
        return np.tile(_lift(a), (n, 1)), _cone(rng, n, way, math.radians(0.5 * spread)), np.full(n, power / n)
    start, cloud = np.array([light.x, light.y, 0.0]), _cloud(s3)
    half, way = math.pi, np.array([1.0, 0.0, 0.0])
    if len(cloud):                                           # the cone round the sphere round the parts
        middle = 0.5 * (cloud.min(axis=0) + cloud.max(axis=0))
        radius, far = float(np.linalg.norm(cloud - middle, axis=1).max()), float(np.linalg.norm(middle - start))
        if far > radius * (1.0 + 1e-9):
            half, way = math.asin(radius / far), middle - start
    share = 0.5 * (1.0 - math.cos(half))
    return np.tile(start, (n, 1)), _cone(rng, n, way, half), np.full(n, power * share / n)


def _depth(light: Any, width: float) -> float:
    """A flat light's width out of the scene's plane: its ``depth_3d`` (`scene_file.FLAT_LIGHTS`), else its width."""
    depth = getattr(light, "depth_3d", None)
    return width if depth is None else float(depth)


def _share_of(light: Any) -> float:
    """What a light counts for, of the scene's power: its brightness, and a lamp's, which is per length, times its size."""
    return float(getattr(light, "brightness", 1.0)) * (light.size if _kind(light) in ("FlatLamp", "RoundLamp") else 1.0)


def _light(s3: Scene3D, rays: int, seed: int) -> Any:
    """The scene's lights' rays, as one `RaySet`."""
    from ray_tracing_shapely.analysis.common_setups import RaySet  # noqa: PLC0415
    rng = np.random.default_rng(seed)
    bright = np.array([_share_of(o) for o in s3.lights])
    powers = [getattr(o, "power", None) for o in s3.lights]
    if None not in powers:
        bright = np.array(powers, dtype=float)
    if not bright.sum() > 0.0:
        raise BlockTypeError("trace_3d: the scene's lights have no brightness")
    share = bright / bright.sum()
    count = np.maximum(1, np.floor(rays * share).astype(int))
    sets = [_rays_of(o, int(n), s3.power_w * float(w), s3, rng)
            for o, n, w in zip(s3.lights, count, share) if w > 0.0]
    p, d, f = (np.concatenate(x) for x in zip(*sets))
    return RaySet(p, d, f, 3, "the scene's lights", s3.power_w)


# --- what a detector reads -----------------------------------------------------------------------------------

def _segments(trace: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every straight stretch of every ray, scene frame: starts, steps to the end (a ray that left has a unit
    step, and runs on), watts, and which ray's (negative, less one, for one that runs on)."""
    from .events import DETECTOR, ESCAPED  # noqa: PLC0415
    starts, steps, watts, owner = [], [], [], []
    order = [0, 2, 1]                                        # the world's (x, y, z) is the scene's (a, c, b)
    for k, r in enumerate(trace.records):
        p = r.points[:, order]
        left = r.end in (ESCAPED, DETECTOR)
        last = len(p) - 1
        for j in range(1, len(p)):
            runs_on = left and j == last
            starts.append(p[j - 1])
            steps.append(r.directions[-1][order] if runs_on else p[j] - p[j - 1])
            watts.append(float(r.flux[j]))
            owner.append(-k - 1 if runs_on else k)
    if not starts:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    return np.array(starts), np.array(steps), np.array(watts), np.array(owner, int)


def _stray_segments(trace: Any, mirrors: set, facing: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each of `_segments`' stretches, in its order: whether its ray had already gone astray before it, by
    a reflection at a face that is not one of ``mirrors`` (the part names whose reflection is the design; read
    from the light running back along ``facing``) or by meeting such a face a second time; and whether it had
    met one of the mirrors."""
    from .events import DETECTOR, ESCAPED  # noqa: PLC0415
    order, out, met = [0, 2, 1], [], []
    for r in trace.records:
        p = r.points[:, order]
        left = r.end in (ESCAPED, DETECTOR)
        last = len(p) - 1
        stray, seen, prev, reflected = False, set(), None, False
        for j in range(1, len(p)):
            step = r.directions[-1][order] if left and j == last else p[j] - p[j - 1]
            along = float(step @ facing)
            if j >= 2 and j - 2 < len(r.faces) and not stray:
                face = r.faces[j - 2]
                reflected = reflected or bool(face and face.split(".", 1)[0] in mirrors)
                if face and face.split(".", 1)[0] not in mirrors:
                    turned = prev is not None and abs(along) > 1e-12 and abs(prev) > 1e-12 and (along > 0) != (prev > 0)
                    stray = turned or face in seen
                    seen.add(face)
            out.append(stray)
            met.append(reflected)
            if abs(along) > 1e-12:
                prev = along
    return np.array(out, bool), np.array(met, bool)


def _crossings(s3: Scene3D, det: Any, starts: np.ndarray, steps: np.ndarray, owner: np.ndarray
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which of `_segments`' stretches cross a detector, either way: their indices, their signs (+1 as the 2D
    detector's front), and where, scene frame."""
    a, b = _ends(det)
    width = float(np.linalg.norm(b - a))
    along = _lift((b - a) / width)
    facing = np.array([along[1], -along[0], 0.0])             # light crossing p1 -> p2 from its left to its right
    rel = starts - _lift(0.5 * (a + b))
    h0, dh = rel @ facing, steps @ facing
    h0[np.abs(h0) < 1e-9] = 0.0
    h1 = np.where(owner < 0, np.where(dh > 0, np.inf, np.where(dh < 0, -np.inf, h0)), h0 + dh)
    h1[np.abs(h1) < 1e-9] = 0.0
    sign = np.where((h0 < 0) & (h1 >= 0), 1.0, np.where((h0 > 0) & (h1 <= 0), -1.0, 0.0))
    hit = np.flatnonzero(sign)
    at = rel[hit] - (h0[hit] / dh[hit])[:, None] * steps[hit]
    u, c = at @ along, at[:, 2]
    if s3.solid == "extrude":
        inside = (np.abs(u) <= 0.5 * width) & (np.abs(c) <= 0.5 * s3.length_mm)
    else:
        inside = u * u + c * c <= 0.25 * width * width
    hit = hit[inside]
    return hit, sign[hit], at[inside] + _lift(0.5 * (a + b))


def _stopped(s3: Scene3D, trace: Any) -> Any:
    """The trace with each ray cut where it first meets a detector that absorbs."""
    from dataclasses import replace  # noqa: PLC0415
    first: Dict[int, Tuple[int, float, np.ndarray, str]] = {}      # ray -> (stretch, how far along it, where, whose)
    starts, steps, _, owner = _segments(trace)
    for name, det in s3.detectors.items():
        if not getattr(det, "absorbs", False) or not len(starts):
            continue
        for i, _, at in zip(*_crossings(s3, det, starts, steps, owner)):
            ray = int(-owner[i] - 1 if owner[i] < 0 else owner[i])
            new = (int(i), float(np.linalg.norm(at - starts[i])), at, name)
            if ray not in first or new[:2] < first[ray][:2]:
                first[ray] = new
    if not first:
        return trace
    records, begin = [], 0
    for ray, r in enumerate(trace.records):
        if ray in first:
            i, _, at, name = first[ray]
            j = i - begin + 1                                # the event the stretch runs to
            records.append(replace(r, path=r.path[:j - 1] + (name,), faces=r.faces[:j - 1], end=f"absorbed at {name}",
                                   points=np.vstack([r.points[:j], at[[0, 2, 1]]]), directions=r.directions[:j + 1],
                                   flux=r.flux[:j + 1]))
        else:
            records.append(r)
        begin += len(r.points) - 1
    return replace(trace, records=records)


def _read(t3: Trace3D, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """What each ray brings a detector, in watts, signed as the 2D detector signs it; and which rays cross it."""
    s3, det = t3.scene_3d, t3.scene_3d.detectors[name]
    starts, steps, watts, owner = _segments(t3.trace)
    rays = len(t3.trace.records)
    got, met = np.zeros(rays), np.zeros(rays, bool)
    if not len(starts):
        return got, met
    hit, sign, _ = _crossings(s3, det, starts, steps, owner)
    if not getattr(det, "twoSided", True):
        front = sign * getattr(det, "absorbingSide", 1) > 0
        hit, sign = hit[front], sign[front]
    if _kind(det) == "Photodetector":
        sign = np.abs(sign)                                   # it reads what it absorbs, from either side
    ray = np.where(owner[hit] < 0, -owner[hit] - 1, owner[hit])
    np.add.at(got, ray, sign * watts[hit])
    met[ray] = True
    return got, met


def _detector(t3: Trace3D, name: str, block_name: str) -> str:
    if name not in t3.scene_3d.detectors:
        raise BlockTypeError(f"{block_name}: no detector named {name!r}; "
                             f"detectors: {', '.join(sorted(t3.scene_3d.detectors)) or 'none'}")
    return name


def _warn(message: str) -> None:
    import warnings  # noqa: PLC0415
    warnings.warn(message, BlockWarning, stacklevel=3)


# --- the blocks ----------------------------------------------------------------------------------------------

@block(inputs={"scene": (SCENE, "the 2D scene, from assemble; to be revolved it needs its axis, in assemble's axes"),
               "solid": (Choice(SOLIDS), "how the section becomes solid: revolve, turned about the scene's axis (a round "
                                         "lens, a round concentrator); extrude, swept out of the plane (a trough)"),
               "length": (Optional_(Quantity("mm")), "with extrude: how deep the solid is, out of the plane"),
               "power": (Optional_(Quantity("W")), "the power the scene's lights give, all together; without it, the lamps' own "
                                                   "powers, or 1 W where they have none"),
               "flat_lights": (Choice(["disc", "square"]), "with revolve: a flat lamp or a beam becomes a disc as wide "
                                                           "as it (disc), or a square of that side (square: an LED "
                                                           "chip, its sides along the plane and across it)")},
       outputs={"scene_3d": SCENE_3D})
def to_3d(scene: Any, solid: str, length: Optional[float] = None, power: Optional[float] = None,
          flat_lights: str = "disc") -> Scene3D:
    """A 2D scene made solid: its elements revolved or extruded, its lights and detectors with them.

    Raises:
        BlockTypeError: An element or a light with no 3D form, named; one that is not symmetric about an axis it is
            to be revolved about; no axis, no length, or no light.
    """
    return _solid(scene, solid, length, power, flat_lights)


def trace_3d(scene_3d: Scene3D, rays: int = 10000, max_bounces: int = 40, seed: int = 1, led: Any = None,
             axis: Any = None) -> Trace3D:
    """The solid scene traced in 3D by Optiland, non-sequentially: by its own lights, or by an LED's.

    With ``led``, the LED (its dome a part, its chip's rays the light) shines from ``axis``'s point along it, in
    place of the scene's lights; its trace is `light_blocks.trace_on_light`'s, ray for ray, when the scene has no
    detector that absorbs. Its block is registered by `light_blocks`, which holds the LED's type.

    Raises:
        BlockTypeError: A number of rays not from 1 to `MOST_RAYS`, or no bounce allowed; no light in the scene and
            no LED; an LED with no axis, and a scene with none or several.
    """
    from dataclasses import replace  # noqa: PLC0415

    from ray_tracing_shapely.optical_elements.symmetry import scene_axes  # noqa: PLC0415

    from .compare_jobs import components_3d  # noqa: PLC0415
    from .setup_trace import trace_setup_3d  # noqa: PLC0415
    if not 1 <= rays <= MOST_RAYS:
        raise BlockTypeError(f"trace_3d: rays is from 1 to {MOST_RAYS}, got {rays}")
    if max_bounces < 1:
        raise BlockTypeError(f"trace_3d: max_bounces is at least 1, got {max_bounces}")
    point = direction = None
    if led is None:
        if axis is not None:
            raise BlockTypeError("trace_3d: an axis places an LED: give the led too, or leave the axis out")
        if not scene_3d.lights:
            raise BlockTypeError("trace_3d: the scene has no light: put one in it, or give trace_3d an LED "
                                 "(led_package) to light it")
        light = _light(scene_3d, rays, seed)
    else:
        from .light_blocks import package_parts, placed_rays  # noqa: PLC0415
        if axis is None:
            axes = list(scene_axes(scene_3d.scene).values())
            if len(axes) != 1:
                raise BlockTypeError(f"trace_3d: where does the LED shine from? The scene has {len(axes) or 'no'} "
                                     f"ax{'is' if len(axes) == 1 else 'es'}: wire the one it sits on as axis")
            axis = axes[0]
        point, direction = tuple(map(float, axis.point)), tuple(map(float, axis.direction))
        taken = {p["name"] for p in scene_3d.parts}
        dome = next(n for n in ("dome", "LED dome", "LED dome 2") if n not in taken)
        package = package_parts(led, point, direction, dome)
        light = placed_rays(led.rays(rays, seed), point, direction)
        scene_3d = replace(scene_3d, parts=package + scene_3d.parts, power_w=float(light.power_w))
    traced = trace_setup_3d(components_3d(scene_3d.parts), light, max_depth=max_bounces, seed=seed)
    return Trace3D(scene_3d, _stopped(scene_3d, traced), led, point, direction, max_bounces)


@block(inputs={"trace_3d": (TRACE_3D, "the 3D trace, from trace_3d"), "detector": (TEXT, "the detector's name")},
       outputs={"reading": DELIVERED})
def reading_3d(trace_3d: Trace3D, detector: str) -> Dict[str, Any]:
    """The power one detector of the scene meets in 3D, in watts, with its noise.

    Raises:
        BlockTypeError: No detector of that name.
    """
    from ray_tracing_shapely.analysis.common_setups import Delivered  # noqa: PLC0415
    got, met = _read(trace_3d, _detector(trace_3d, detector, "reading_3d"))
    total, n, crossed = float(got.sum()), len(got), int(met.sum())
    sigma = math.sqrt(max(float((got * got).sum()) - total * total / max(n, 1), 0.0))
    if not crossed:
        _warn(f"reading_3d: no light reached {detector!r}")
    elif total < 0.0:
        _warn(f"reading_3d: {detector!r} reads negative: most of its light crosses it from the back. Swap its p1 and p2")
    elif crossed < FEW_RAYS:
        _warn(f"reading_3d: {detector!r} was met by only {crossed} ray{'s' if crossed > 1 else ''}, so its reading is "
              "rough. Raise trace_3d's rays")
    return Delivered(total, sigma, trace_3d.scene_3d.power_w, crossed, n, detector).as_dict()


@block(inputs={"trace_3d": (TRACE_3D, "the 3D trace, from trace_3d"), "detector": (TEXT, "the detector's name")},
       outputs={"spot": JSON})
def spot_3d(trace_3d: Trace3D, detector: str) -> Dict[str, Any]:
    """Where the direct light that crosses one detector meets it: its centroid and RMS radius.

    In mm, weighted by power, of the light crossing from the detector's front; and how much came as ghosts.

    ``centroid_mm`` is ``[along, out]``: along the detector from its middle towards its p2, and out of the scene's
    plane. A ray that met a face twice, or ran back against the detector's facing anywhere on its way (light
    reflected on its way, a ghost), is not in the spot: its power is ``ghost_watts``, and ``rms_all_mm`` is the RMS
    radius with it. In a scene with mirrors a mirror's reflection is the design: the light crossing the detector
    is a ghost only if it went astray before (reflected by a glass face, or met a face twice) or met no mirror at
    all (sky light through a hole). Light that crossed the detector's back first (a detector standing in the
    incoming beam, as a Schmidt camera's) is stopped by it: ``obscured_watts``, in neither the spot nor the
    ghosts. The light of every source together: light one field at a time to read a field's spot.

    Raises:
        BlockTypeError: No detector of that name.
    """
    name = _detector(trace_3d, detector, "spot_3d")
    s3, det = trace_3d.scene_3d, trace_3d.scene_3d.detectors[name]
    starts, steps, watts, owner = _segments(trace_3d.trace)
    none = {"detector": detector, "centroid_mm": None, "rms_mm": None, "rms_all_mm": None, "watts": 0.0,
            "ghost_watts": 0.0, "obscured_watts": 0.0, "rays": 0}
    if not len(starts):
        _warn(f"spot_3d: no light reached {detector!r}")
        return none
    hit, sign, at = _crossings(s3, det, starts, steps, owner)
    a, b = _ends(det)
    along = _lift((b - a) / float(np.linalg.norm(b - a)))
    facing = np.array([along[1], -along[0], 0.0])
    ray_of = np.where(owner < 0, -owner - 1, owner)
    mirrors = {p["name"] for p in s3.parts if "n" not in p and float(p.get("reflectance", 0.0)) >= 1.0}
    first_back: Dict[int, int] = {}
    for h, sg in zip(hit, sign):
        if sg < 0:
            first_back[int(ray_of[h])] = min(first_back.get(int(ray_of[h]), int(h)), int(h))
    front = sign > 0
    hit, at = hit[front], at[front]
    obscured = np.zeros(len(hit), bool)
    if mirrors:                                              # a mirror's reflection is the design, not a ghost
        stray, met = _stray_segments(trace_3d.trace, mirrors, facing)
        ghost = stray[hit] | ~met[hit]                       # astray, or sky light that met no mirror
        # crossed the detector's back on the way in: the detector stands in that light, and stops it
        obscured = np.array([first_back.get(int(ray_of[h]), len(steps)) < h for h in hit], bool)
    else:
        back = np.array([len(set(f for f in r.faces if f)) < len([f for f in r.faces if f])
                         for r in trace_3d.trace.records], bool)  # a face met twice: reflected on the way
        back[ray_of[steps @ facing < -1e-12]] = True             # or ran back
        ghost = back[ray_of[hit]]
    w = watts[hit]
    obscured_w = float(w[obscured].sum())
    hit, at, ghost, w = hit[~obscured], at[~obscured], ghost[~obscured], w[~obscured]
    if not len(hit) or not float(w[~ghost].sum()) > 0.0:
        _warn(f"spot_3d: no direct light reached {detector!r} from its front")
        return {**none, "ghost_watts": float(w[ghost].sum()), "obscured_watts": obscured_w}
    rel = at - _lift(0.5 * (a + b))
    u, c = rel @ along, at[:, 2]                           # the scene's frame: (a, b) its plane, c out of it

    def spread(keep: np.ndarray) -> Tuple[float, float, float]:
        ww = w[keep]
        cu, cc = float((ww * u[keep]).sum() / ww.sum()), float((ww * c[keep]).sum() / ww.sum())
        return cu, cc, math.sqrt(float((ww * ((u[keep] - cu) ** 2 + (c[keep] - cc) ** 2)).sum() / ww.sum()))
    cu, cc, rms = spread(~ghost)
    direct = int((~ghost).sum())
    if direct < FEW_RAYS:
        _warn(f"spot_3d: {detector!r} was met by only {direct} direct rays, so its spot is rough. Raise trace_3d's rays")
    return {"detector": detector, "centroid_mm": [cu, cc], "rms_mm": rms, "rms_all_mm": spread(np.ones(len(w), bool))[2],
            "watts": float(w[~ghost].sum()), "ghost_watts": float(w[ghost].sum()), "obscured_watts": obscured_w,
            "rays": direct}


@block(inputs={"trace_3d": (TRACE_3D, "the 3D trace, from trace_3d"),
               "direction": (Optional_(DIRECTION), "the way the beam goes, [dx, dy] in the scene's plane; null: along "
                                                   "the scene's axis")},
       outputs={"tally": FAR_FIELD_TALLY})
def far_field(trace_3d: Trace3D, direction: Any = None) -> Any:
    """Where the light goes in the end: the power that left the scene, by the angle from the beam's axis.

    Returns:
        A `FarFieldTally`; the light sent back, or lost in the scene, is in its ``losses``.

    Raises:
        BlockTypeError: No direction, and a scene without an axis.
    """
    from ray_tracing_shapely.analysis.far_field import FarFieldTally  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.symmetry import scene_axes  # noqa: PLC0415
    from .events import DETECTOR, ESCAPED  # noqa: PLC0415
    s3, trace = trace_3d.scene_3d, trace_3d.trace
    if direction is None:
        axes = list(scene_axes(s3.scene).values())
        if not axes:
            raise BlockTypeError("far_field: which way does the beam go? The scene has no axis: give a direction")
        direction = axes[0].direction
    tally = FarFieldTally.empty()
    tally.source_w, tally.rays = s3.power_w, len(trace.records)
    gone = [r for r in trace.records if r.end in (ESCAPED, DETECTOR)]
    if gone:
        # the world's (x, y, z) is the scene's (a, c, b)
        tally.add_rays([r.directions[-1][[0, 2, 1]] for r in gone], [r.flux[-1] for r in gone], _lift(direction))
    tally.losses["absorbed"] = max(s3.power_w - sum(float(r.flux[-1]) for r in gone), 0.0)
    return tally


@block(inputs={"trace_3d": (TRACE_3D, "the 3D trace, from trace_3d"),
               "detector": (Optional_(TEXT), "a detector's name: the rays that reach it are orange, the rest grey"),
               "rays": (INTEGER, "how many of the rays are drawn; 0: none"),
               "view": (Choice(("oblique", "side", "top", "end")),
                        "where it is seen from: oblique, from a corner; side, as the 2D scene is; top; end, along x")},
       outputs={"picture": PICTURE})
def view_3d(trace_3d: Trace3D, detector: Optional[str] = None, rays: int = 60, view: str = "oblique") -> Picture:
    """A picture of the solid scene: its parts, its detectors in blue, its flat lights in amber, and some of its rays.

    Raises:
        BlockTypeError: A negative number of rays, or no detector of that name.
    """
    from .setup_trace import render_setup_3d  # noqa: PLC0415
    if rays < 0:
        raise BlockTypeError(f"view_3d: rays is 0 or more, got {rays}")
    arrived = None if detector is None else _read(trace_3d, _detector(trace_3d, detector, "view_3d"))[1]
    s3 = trace_3d.scene_3d
    cloud = np.vstack([_cloud(s3), trace_3d.trace.rays.positions])
    middle = 0.5 * (cloud.min(axis=0) + cloud.max(axis=0))
    radius = max(1.05 * float(np.linalg.norm(cloud - middle, axis=1).max()), 1e-6)
    panels, discs, lamps = [], [], {"discs": [], "panels": []}
    for det in s3.detectors.values():
        a, b = _ends(det)
        if s3.solid == "extrude":
            panels.append((a, b, s3.length_mm))
        else:
            discs.append((0.5 * (a + b), math.degrees(math.atan2(a[0] - b[0], b[1] - a[1])), np.linalg.norm(b - a)))
    for light in s3.lights:                                  # the flat lights, as they shine in 3D
        if _kind(light) not in ("Beam", "FlatLamp"):
            continue
        a, b = _ends(light)
        width = float(np.linalg.norm(b - a))
        if s3.solid == "extrude":
            lamps["panels"].append((a, b, s3.length_mm))
        elif s3.flat_lights == "square":
            lamps["panels"].append((a, b, _depth(light, width)))
        else:
            lamps["discs"].append((0.5 * (a + b), math.degrees(math.atan2(a[0] - b[0], b[1] - a[1])), width,
                                   _depth(light, width)))
    figure = render_setup_3d(trace_3d.trace, arrived=arrived, n_show=rays, end_length=2.0 * radius, cut_mm=radius,
                             cut_centre=(middle[0], middle[1]), discs=discs, panels=panels,
                             light_discs=lamps["discs"], light_panels=lamps["panels"], views=(view,))
    return _as_picture(figure)


_MM = Quantity("mm")


@block(inputs={"trace_3d": (TRACE_3D, "the 3D trace, from trace_3d"),
               "centre": (POSITION, "the point the eye looks at, [x, y] in the scene's plane (mm): the source's exit"),
               "direction": (Optional_(DIRECTION), "the axis the viewing angles are counted from, [dx, dy]; null: "
                                                   "the scene's axis"),
               "distance": (_MM, "from the centre to the eye (IEC 62471: 200 mm)"),
               "pupil": (_MM, "the pupil's diameter (IEC 62471: 7 mm)"),
               "collect": (_MM, "the collecting aperture, wider than the pupil for more rays; the result says how "
                                "much a narrower one changes it"),
               "symmetry": (Choice(["revolve", "none"]), "revolve: a solid of revolution, every ray counted in a "
                                                          "band round the axis; none: a pupil at one place only"),
               "estimate": (Choice(["scanned", "unbiased"]), "the radiance given on: scanned (the brightest spot, "
                                                             "biased up by noise: the safe side) or unbiased (one "
                                                             "half of the rays finds it, the other measures it)"),
               "missed": (Choice(["kept", "absorbed"]), "the light that met no part: kept, it reaches the eye as it "
                                                        "goes; absorbed, as by a housing round the parts, it does not")},
       outputs={"exposure": JSON, "alpha": Quantity("rad"), "irradiance": IRRADIANCE, "angle": Quantity("deg"),
                "radiance_11mrad": RADIANCE, "radiance_100mrad": RADIANCE})
def eye_exposure(trace_3d: Trace3D, centre: Any, direction: Any = None, distance: float = 200.0, pupil: float = 7.0,
                 collect: float = 20.0, symmetry: str = "revolve", estimate: str = "scanned",
                 missed: str = "kept") -> Dict[str, Any]:
    """What an eye collects from a 3D trace, at every viewing angle, and the worst case (`C-EYE-08`).

    A measurement, unweighted, and no verdict: weigh it (`hazard_weighted`, `hazard_weighted_radiance`) and
    classify it (`classify_iec62471`). ``irradiance`` is the highest on the pupil; ``radiance_11mrad`` and
    ``radiance_100mrad`` the highest over each field; ``alpha`` the apparent source's at the angle of the
    highest 11 mrad radiance; ``angle`` the viewing angle of the highest irradiance. Each may come from a
    different angle: together they are the worst case, and ``exposure`` holds every angle. With ``missed``
    absorbed, a ray that met no part of the scene is left out, as a housing round the parts would stop it.
    """
    from ray_tracing_shapely.optical_elements.eye_safety.exposure_from_rays import (  # noqa: PLC0415
        FIELDS_MRAD, eye_exposure as measure,
    )
    from ray_tracing_shapely.optical_elements.symmetry import scene_axes  # noqa: PLC0415
    from .setup_trace import pupil_images_3d  # noqa: PLC0415
    if direction is None:
        axes = list(scene_axes(trace_3d.scene_3d.scene).values())
        if not axes:
            raise BlockTypeError("eye_exposure: which way is the axis? The scene has none: give a direction")
        direction = axes[0].direction
    trace = trace_3d.trace
    if missed == "absorbed":
        from dataclasses import replace  # noqa: PLC0415
        trace = replace(trace, records=[r for r in trace.records if any(r.faces)])
    try:
        images = pupil_images_3d(trace, centre=(float(centre[0]), float(centre[1]), 0.0),
                                 axis=(float(direction[0]), float(direction[1]), 0.0), distance_mm=distance,
                                 pupil_mm=pupil, collect_mm=collect, symmetry=None if symmetry == "none" else symmetry)
    except ValueError as exc:
        raise BlockTypeError(f"eye_exposure: {exc}") from None
    exp = measure(images, fields_mrad=FIELDS_MRAD)
    key = "L" if estimate == "scanned" else "L_unbiased"
    most = int(np.max(images.pupil_rays)) if len(images.pupil_rays) else 0
    if most < FEW_RAYS:
        _warn(f"eye_exposure: the pupil collected at most {most} rays, so the exposure is rough. Raise "
              "trace_3d's rays, or widen collect")
    return {"exposure": exp.to_dict(), "alpha": exp.worst[11.0]["alpha_rad"], "irradiance": exp.worst_E["E"],
            "angle": exp.worst_E["theta_deg"], "radiance_11mrad": exp.worst[11.0][key], "radiance_100mrad": exp.worst[100.0][key]}


def _faces_of(s3: Scene3D) -> List[str]:
    """Every face of the scene's parts, as ``part.LABEL``."""
    return sorted({f"{p['name']}.{sp['short_label']}" for p in s3.parts for sp in p["profile"]["spans"]})


@block(inputs={"trace_3d": (TRACE_3D, "the 3D trace, from trace_3d"),
               "input_face": (Optional_(TEXT), "the face the light goes in by, as part.LABEL (e.g. pipe.IN): a ray "
                                               "that meets only it is reflected there, one that leaves by it after "
                                               "going in is sent back; null: every face is a way out"),
               "end_faces": (Optional_(ListOf(TEXT)), "the faces counted as the end, as part.LABEL (e.g. pipe.TIP, "
                                                      "pipe.TIP_RIM): what leaves by them is end; null: none")},
       outputs={"books": JSON, "end": Quantity("W"), "entered": Quantity("W")})
def light_by_face_3d(trace_3d: Trace3D, input_face: Optional[str] = None,
                     end_faces: Optional[List[str]] = None) -> Dict[str, Any]:
    """Where the light of a 3D trace went, face by face, in watts and as shares of the scene's power.

    What met no part, what the input face reflected or let back out, what left by each face, and what was lost.

    ``books`` holds ``missed`` (met no part), ``reflected`` (met only the input face), ``back`` (left by
    the input face after going in), ``out`` (by face: the face each other ray left by), ``detected`` (by
    absorbing detector) and ``lost`` (absorbed in a part, or still inside at the bounce limit); each in W,
    with ``share``, each over the scene's power. ``entered`` is the power less what was missed and reflected;
    ``end`` what left by the end faces.

    Raises:
        BlockTypeError: A face that no part of the scene has, named with the faces there are.
    """
    from .invariants import guide_end  # noqa: PLC0415
    s3, faces = trace_3d.scene_3d, _faces_of(trace_3d.scene_3d)
    for name in [input_face, *(end_faces or [])]:
        if name is not None and name not in faces:
            raise BlockTypeError(f"light_by_face_3d: no face {name!r}; the scene's faces: {', '.join(faces) or 'none'}")
    books: Dict[str, Any] = {"missed": 0.0, "reflected": 0.0, "back": 0.0, "out": {}, "detected": {}}
    for r in trace_3d.trace.records:
        watts = float(r.flux[-1])
        if r.end.startswith("absorbed at ") and r.end[len("absorbed at "):] in s3.detectors:
            name = r.end[len("absorbed at "):]
            books["detected"][name] = books["detected"].get(name, 0.0) + watts
            continue
        end = guide_end(r, input_face)
        if end == "out" and not any(r.faces):
            books["missed"] += watts
        elif end == "never":
            books["reflected"] += watts
        elif end == "back":
            books["back"] += watts
        elif end == "out":
            face = [f for f in r.faces if f][-1]
            books["out"][face] = books["out"].get(face, 0.0) + watts
    power = s3.power_w
    kept = books["missed"] + books["reflected"] + books["back"] + sum(books["out"].values()) + sum(books["detected"].values())
    books["lost"] = max(power - kept, 0.0)
    books["out"] = dict(sorted(books["out"].items()))
    entered = power - books["missed"] - books["reflected"]
    end = sum(books["out"].get(f, 0.0) for f in (end_faces or []))
    share = {k: (v / power if not isinstance(v, dict) else {f: w / power for f, w in v.items()})
             for k, v in books.items()}
    return {"books": {"power_w": power, **{f"{k}_w": v for k, v in books.items()}, "entered_w": entered, "end_w": end,
                      "share": {**share, "entered": entered / power, "end": end / power}},
            "end": end, "entered": entered}


_PER_W = "mW/(cm^2*W)"


@block(inputs={"irradiance": (IRRADIANCE, "an eye's irradiance, from eye_exposure"),
               "power": (Quantity("W"), "the power it is per: what left the part's end, say (light_by_face_3d's end)"),
               "distance": (_MM, "how far the eye is: for the two references")},
       outputs={"per_watt": Quantity(_PER_W), "lambertian": Quantity(_PER_W), "hemisphere": Quantity(_PER_W)})
def irradiance_per_watt(irradiance: float, power: float, distance: float = 200.0) -> Dict[str, Any]:
    """An irradiance per watt of a power, as the eye's per watt out of a part's end: the lower, the wider.

    The lower the eye's irradiance per watt out of the end, the wider the end spreads its light.

    Beside it, the same per watt for two ends of the same power seen along their axis from ``distance``: a
    Lambertian one, 1/(π d²), and one spreading its light evenly over the hemisphere, 1/(2π d²): from every
    angle the same, the least that an end sending all its light forwards can give at its brightest angle.

    Raises:
        BlockTypeError: No power, or a distance that is not positive.
    """
    if not power > 0.0:
        raise BlockTypeError(f"irradiance_per_watt: the power must be positive, got {power:g} W")
    if not distance > 0.0:
        raise BlockTypeError(f"irradiance_per_watt: the distance must be positive, got {distance:g} mm")
    to_mw_cm2, d_cm = 0.1, 0.1 * distance                    # W/m^2 -> mW/cm^2; mm -> cm
    lambertian = 1e3 / (math.pi * d_cm * d_cm)               # mW/cm^2 per W
    return {"per_watt": to_mw_cm2 * irradiance / power, "lambertian": lambertian, "hemisphere": 0.5 * lambertian}


def _as_picture(figure: Any) -> Picture:
    """A matplotlib figure as a `Picture`: its PNG, in an SVG."""
    import matplotlib.pyplot as plt  # noqa: PLC0415
    data = io.BytesIO()
    figure.savefig(data, format="png", dpi=90)
    plt.close(figure)
    png = data.getvalue()
    width, height = (int.from_bytes(png[k:k + 4], "big") for k in (16, 20))
    return Picture(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                   f'viewBox="0 0 {width} {height}" width="{width}" height="{height}"><image width="{width}" height="{height}" '
                   f'xlink:href="data:image/png;base64,{base64.b64encode(png).decode("ascii")}"/></svg>')


# --- the template --------------------------------------------------------------------------------------------

def _trace_3d_template() -> Dict[str, Any]:
    def w(end: str) -> Dict[str, str]:
        return {"from": end}
    return {
        "layout": "raytrace_3d",
        "takes": ["solid.scene"],
        "notes": ("In 3D:\n1. Say how the section becomes solid (solid: revolve or extrude; with extrude, its length), "
                  "and the light's power.\n2. Run."),
        "nodes": [
            {"id": "solid", "block": "to_3d", "inputs": {"power": "1 W"}},
            {"id": "traced_3d", "block": "trace_3d", "inputs": {"scene_3d": w("solid.scene_3d")}},
            {"id": "reading_3d", "block": "reading_3d", "inputs": {"trace_3d": w("traced_3d.trace_3d"),
                                                                   "detector": "screen"}},
            {"id": "view_3d", "block": "view_3d", "inputs": {"trace_3d": w("traced_3d.trace_3d"),
                                                              "detector": "screen"}},
        ]}


def _register() -> None:
    from ray_tracing_shapely.graph.layout import LAYOUTS, Layout  # noqa: PLC0415
    from ray_tracing_shapely.graph.templates import TEMPLATES  # noqa: PLC0415
    first = LAYOUTS["raytrace_2d"]
    LAYOUTS["raytrace_3d"] = Layout("raytrace_3d", "2D ray tracing, then 3D",
                                    first.columns + ("what uses them, 3D scene", "3D trace", "3D readings, pictures"))
    TEMPLATES["trace_3d"] = ("3D trace of a 2D scene", _trace_3d_template)


_register()

from .catalogue import catalogue_index  # noqa: E402  -- registers the catalogue glass's block with these
from . import lens_blocks  # noqa: E402,F401  -- and the imaging lens's blocks
from . import lens_general  # noqa: E402,F401  -- and the general lens blocks
from . import lens_collection  # noqa: E402,F401  -- and the lens collection's block
from . import light_blocks  # noqa: E402,F401  -- and the blocks of designing on the light

__all__ = ["SCENE_3D", "Scene3D", "TRACE_3D", "Trace3D", "eye_exposure", "far_field", "irradiance_per_watt",
           "catalogue_index", "light_by_face_3d", "reading_3d", "spot_3d", "to_3d", "trace_3d", "view_3d"]
