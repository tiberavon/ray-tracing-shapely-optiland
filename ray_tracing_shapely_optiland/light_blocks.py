"""
Python-specific module: light blocks -- an LED's own light through a scene's parts in 3D, read where it is wanted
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
Designing on the light, as blocks: the LED, the task, the 3D trace, the reading
===============================================================================
    led_package --+
                  +--> trace_on_light --+--> light_reading
    assemble -----+     (axis_at)       +--> view_on_light
    light_task ---------------------------+

A nonimaging optic and its lens are designed on the light that is there
(`KC10`): the LED's own package, every ray traced through the parts in 3D, and
the light read where it is wanted, with its error. These blocks put that on
wires. They take the **setup path** of the bridge (`setup_trace`): the source is
a ray set, not a light of the 2D scene, and a reading is taken from each ray's
crossings, not from a detector placed in the scene.

- ``led_package``: a Lambertian square chip under a solid half-ball dome
  (`nonimaging_on_light.DomedChip`), or bare.
- ``rayfile_led``: a maker's rayfile as the LED (`rayfile_led.RayfileLed`), placed
  by its apparent source: its height at the axis's point, or the source itself.
- ``light_task``: where the light is wanted: a spot of a radius read at one or
  more distances from the chip, or a beam of a half-angle (`LightMerit`).
- ``trace_on_light``: the optics of a 2D scene (from ``assemble``) revolved
  about an axis, the LED set on that axis at its point and shining along it,
  traced by Optiland (`trace_setup_3d`). The scene's own lights and detectors
  are left out: the LED is the light. It is ``to_3d`` then ``trace_3d`` lit
  by the same LED, ray for ray: one 3D path, its short form. ``trace_3d``'s
  block is registered here, with the LED's type, and the light readings read
  its trace too (``light_of``).
- ``light_reading``: the light that left the parts and crosses the spot at each
  distance (`delivered_3d`, with its standard error), the spot's rings and
  unevenness (`spot_profile_3d`), or the share within a beam's half-angle.
- ``view_on_light``: the parts and some of the rays, the spots drawn.
- ``setup_source``: a common setup's source (sunlight over an aperture, the
  finite source, the illuminator) in place of the LED.
- ``light_by_face``, ``plane_light``, ``accepted_light``, ``route``: the light
  booked by face, at a plane, as a lens's gate, and the way to deliver it.
- ``tir_cup_free``: a TIR cup by its free proportions, as a search moves them.
- ``design_on_light``: a design searched on the light by a worker, which runs
  these blocks for each trial (a stored sweep, `light_jobs`).
- ``lenses_on_light``: lenses shaped on the light at a plane by a worker (a
  stored sweep), and placed on the axis as entries.
- ``field_on_light``, ``field_view``: the field measured until resolved, by
  workers (a stored sweep, `light_jobs`), and drawn.

The ray set carries 1 W, so a power read is a share of the chip's light.

This module imports Optiland only when a block runs.
===============================================================================
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ray_tracing_shapely.blocks.registry import block
from ray_tracing_shapely.blocks.types import (AXIS, BOOL, DELIVERED, INTEGER, JSON, NUMBER, PICTURE, RAYFILE, SCENE, SCENE_ENTRY, TEXT,
                                              BlockTypeError, BlockWarning, Choice, ListOf, Optional_, Picture,
                                              Quantity, ValueType, register_type)

from .blocks import FEW_RAYS, MOST_RAYS, _as_picture, _parts_of
from . import blocks as _blocks


def _lens_type() -> ValueType:
    from .lens_blocks import LENS  # noqa: PLC0415
    return LENS

_MM, _DEG = Quantity("mm"), Quantity("deg")
#: A spot "at the axis's point" (a distance of 0) is read this far along, mm: the same plane, as the light merit takes
#: only positive distances.
AT_POINT = 1.0e-9
#: How far a beam's light is read, mm, along the axis: far enough that where a ray leaves does not matter.
_FAR_MM = 1.0e6


# --- the values ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SetupSource:
    """One of the common setups' sources (`analysis.common_setups.COMMON`), made about the origin and shining along
    +b, as `DomedChip`'s rays are: moved onto an axis by `trace_on_light`.

    Attributes:
        setup: ``"concentrator"`` (sunlight over an aperture), ``"finite source"`` (a 250 mm Lambertian source
            seen at ±5° from its receiver) or ``"illuminator"`` (a 3 × 3 mm, 1 W Lambertian emitter).
        aperture_mm: The aperture (sunlight) or the entrance (finite source) the rays cross, its width.
        offset_mm: The entrance's distance from the receiver towards the source (finite source).
        lead_mm: The rays start this far before the aperture or the entrance.
        tilt_deg: The sun turned off the axis, in the plane (concentrator).
    """

    setup: str
    aperture_mm: Optional[float] = None
    offset_mm: float = 0.0
    lead_mm: float = 1.0
    tilt_deg: float = 0.0
    dome_radius_mm: Optional[float] = None

    def rays(self, count: int, seed: int = 1) -> Any:
        from ray_tracing_shapely.analysis.common_setups import COMMON  # noqa: PLC0415
        s = COMMON[self.setup]
        if self.setup == "illuminator":
            return s.rays((0.0, 0.0), 90.0, n_rays=count, seed=seed)
        if self.setup == "concentrator":
            return s.rays(self.aperture_mm, (0.0, 0.0), 90.0, n_rays=count, seed=seed, lead_mm=self.lead_mm,
                          tilt_deg=self.tilt_deg)
        return s.rays(self.aperture_mm, (0.0, 0.0), 90.0, entrance_offset_mm=self.offset_mm, n_rays=count,
                      seed=seed, lead_mm=self.lead_mm)


SETUPS = ("concentrator", "finite source", "illuminator")


class _LedSource(ValueType):
    """A source of rays made about the origin, shining along +b: an LED package (`DomedChip`), a maker's rayfile
    placed by its apparent source (`RayfileLed`) or a common setup's source (`SetupSource`). Its JSON form is its
    fields (a setup's with its ``setup``, a rayfile's with its ``path``)."""

    name = "led_source"

    def parse(self, value, where="value"):
        from .nonimaging_on_light import DomedChip, NonimagingDesignError  # noqa: PLC0415
        from .rayfile_led import RayfileLed, RayfileLedError  # noqa: PLC0415
        if isinstance(value, (DomedChip, SetupSource, RayfileLed)):
            return value
        if not isinstance(value, dict):
            raise BlockTypeError(f"{where}: expected a source, from led_package, rayfile_led or setup_source")
        try:
            if "path" in value:
                return RayfileLed(**value)
            return SetupSource(**value) if "setup" in value else DomedChip(**value)
        except (TypeError, NonimagingDesignError, RayfileLedError) as exc:
            raise BlockTypeError(f"{where}: {exc}") from None

    def format(self, live):
        if hasattr(live, "as_dict"):
            return live.as_dict()
        return dataclasses.asdict(live)


class _LightTask(ValueType):
    """Where the light is wanted (`LightMerit`): a spot or a beam. Its JSON form is its fields."""

    name = "light_task"

    def parse(self, value, where="value"):
        from ray_tracing_shapely.analysis.light_merit import LightDesignError, LightMerit  # noqa: PLC0415
        if isinstance(value, LightMerit):
            return value
        if not isinstance(value, dict):
            raise BlockTypeError(f"{where}: expected a light task, from light_task")
        try:
            return LightMerit(**{**value, "distances_mm": tuple(value.get("distances_mm", ()))})
        except (TypeError, LightDesignError) as exc:
            raise BlockTypeError(f"{where}: {exc}") from None

    def format(self, live):
        out = dataclasses.asdict(live)
        out["distances_mm"] = list(out["distances_mm"])
        return out


@dataclass(eq=False)
class LightTrace:
    """An LED's light traced through a scene's parts in 3D (the block type ``setup_trace``).

    Attributes:
        trace: Every ray's record (`setup_trace.SetupTrace3D`).
        led: The LED (`DomedChip`).
        point, direction: Where the chip is, in the scene (a, b), and the way it shines.
        parts: The parts' names, the dome first if there is one.
        entries: The parts as `components_3d` took them (each its name, profile, index or reflectance).
        max_bounces: The most surfaces a ray was let meet.
    """

    trace: Any
    led: Any
    point: Sequence[float]
    direction: Sequence[float]
    parts: List[str]
    entries: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    max_bounces: int = 40

    @property
    def axis_deg(self) -> float:
        return math.degrees(math.atan2(self.direction[1], self.direction[0]))

    def at(self, distance_mm: float) -> tuple:
        """The scene point ``distance_mm`` from the chip along the axis."""
        return (self.point[0] + distance_mm * self.direction[0], self.point[1] + distance_mm * self.direction[1])

    def __repr__(self) -> str:
        return f"LightTrace({len(self.trace.records)} rays, parts={self.parts}, {self.trace.seconds:.1f} s)"


def light_of(value: Any, where: str = "value") -> LightTrace:
    """The light a reading reads: `trace_on_light`'s, or a scene made solid and traced (`trace_3d`), read along the
    axis its LED shone along, or the scene's one axis when its own lights lit it. The same records either way.

    Raises:
        BlockTypeError: Neither; a trace by the scene's lights whose scene has no axis, or several.
    """
    from .blocks import Trace3D  # noqa: PLC0415
    if isinstance(value, LightTrace):
        return value
    if not isinstance(value, Trace3D):
        raise BlockTypeError(f"{where}: expected light traced in 3D, wired from trace_on_light or trace_3d")
    s3, point, direction = value.scene_3d, value.point, value.direction
    if point is None:
        from ray_tracing_shapely.optical_elements.symmetry import scene_axes  # noqa: PLC0415
        axes = list(scene_axes(s3.scene).values())
        if len(axes) != 1:
            raise BlockTypeError(f"{where}: the light is read along an axis, and the scene made solid has "
                                 f"{len(axes) or 'no'} ax{'is' if len(axes) == 1 else 'es'}: light it with an LED on "
                                 "one (trace_3d's led and axis)")
        point, direction = tuple(map(float, axes[0].point)), tuple(map(float, axes[0].direction))
    return LightTrace(value.trace, value.led, point, direction, [p["name"] for p in s3.parts], list(s3.parts),
                      value.max_bounces)


class _SetupTraceType(ValueType):
    """Light traced in 3D: `trace_on_light`'s, or `trace_3d`'s taken as it (`light_of`)."""

    name = "setup_trace"

    def parse(self, value, where="value"):
        return light_of(value, where)

    def accepts(self, source):
        return source.name in (self.name, "trace_3d")

    def receive(self, live):
        return light_of(live)

    def format(self, live):
        raise BlockTypeError("an LED's light traced in 3D has no JSON form: it stays in the kernel")


LED_SOURCE, LIGHT_TASK, SETUP_TRACE = _LedSource(), _LightTask(), _SetupTraceType()
for _t in (LED_SOURCE, LIGHT_TASK, SETUP_TRACE):
    register_type(_t)


# --- the LED on an axis ----------------------------------------------------------------------------------------

def _turn(point: Sequence[float], direction: Sequence[float]) -> tuple:
    """The rotation that takes +b to ``direction`` ((a, b) columns), and the shift to ``point``."""
    ux, uy = direction
    return np.array([[uy, ux], [-ux, uy]]), np.asarray(point, float)


def placed_rays(rays: Any, point: Sequence[float], direction: Sequence[float]) -> Any:
    """A ray set made about the origin, shining along +b, moved so that it shines from ``point`` along
    ``direction`` (scene (a, b); c, out of the plane, kept)."""
    from ray_tracing_shapely.analysis.common_setups import RaySet  # noqa: PLC0415
    rot, shift = _turn(point, direction)
    p, d = rays.positions.copy(), rays.directions.copy()
    p[:, :2] = p[:, :2] @ rot.T + shift
    d[:, :2] = d[:, :2] @ rot.T
    return RaySet(p, d, rays.flux.copy(), rays.dim, rays.what, rays.power_w)


def package_parts(led: Any, point: Sequence[float], direction: Sequence[float], name: str = "dome"
                  ) -> List[Dict[str, Any]]:
    """The LED's dome as a solid revolved about its axis, for `components_3d`; none for a bare chip. The flat face
    is 0.02 mm behind the chip, so the rays start inside it (as `DomedChip.components`)."""
    if getattr(led, "dome_radius_mm", None) is None:
        return []
    from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements import generators as gn  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.lenses import SingletLens  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.prisms.profile_export import export_profile  # noqa: PLC0415

    r, (ux, uy) = led.dome_radius_mm, direction
    back = led.shift_mm - 0.02
    dome = SingletLens(Scene(), radius_front=None, radius_back=-r, thickness=r + 0.02, semi_diameter=r * (1.0 - 2e-4),
                       n=led.dome_n, position=(point[0] + back * ux, point[1] + back * uy),
                       rotation=math.degrees(math.atan2(uy, ux)))
    dome.name = name
    gn.declare(dome, gn.Revolve(tuple(point), tuple(direction)))
    return [{"name": name, "n": float(led.dome_n),
             "profile": export_profile(dome, physical_params={"n": float(led.dome_n)}, numerical_params={})}]


def _warn(message: str) -> None:
    import warnings  # noqa: PLC0415
    warnings.warn(message, BlockWarning, stacklevel=3)


# --- the blocks ----------------------------------------------------------------------------------------------

@block(inputs={"side": (_MM, "the chip's side: a square, Lambertian"),
               "dome_radius": (_MM, "the radius of the solid half-ball over the chip"),
               "dome_n": (NUMBER, "the dome's refractive index"),
               "shift": (_MM, "the chip and its dome moved together along the axis: minus is away from the optic"),
               "bare": (BOOL, "a bare chip: no dome")},
       outputs={"led": LED_SOURCE})
def led_package(side: float = 1.0, dome_radius: float = 1.53, dome_n: float = 1.41, shift: float = 0.0,
                bare: bool = False) -> Any:
    """An LED: a square Lambertian chip under a solid half-ball dome, or bare; its rays carry 1 W.

    Raises:
        BlockTypeError: A chip of no size, or a dome that does not cover it.
    """
    from .nonimaging_on_light import DomedChip  # noqa: PLC0415
    if not side > 0.0:
        raise BlockTypeError(f"led_package: the chip's side must be above 0, got {side:g} mm")
    if not bare and not dome_radius > side / math.sqrt(2.0):
        raise BlockTypeError(f"led_package: a dome of {dome_radius:g} mm does not cover a chip of {side:g} mm: its radius "
                             f"must be over half the chip's diagonal, {side / math.sqrt(2.0):.3g} mm. Or make it bare")
    return DomedChip(side_mm=side, dome_radius_mm=None if bare else dome_radius, dome_n=dome_n, shift_mm=shift)


@block(inputs={"spot_radius": (Optional_(_MM), "a spot: its radius"),
               "distances": (Optional_(ListOf(_MM)), "a spot: how far from the chip (the axis's point) it is read, one or "
                                                     "more distances; 0: at the axis's point, as a setup's receiver"),
               "half_angle": (Optional_(_DEG), "a beam, in place of a spot: its half-angle"),
               "evenness_weight": (NUMBER, "how much an uneven spot or beam counts against it, in a search"),
               "rings": (INTEGER, "rings of equal area the evenness is read on")},
       outputs={"task": LIGHT_TASK}, either=[["spot_radius", "distances"], ["half_angle"]])
def light_task(spot_radius: Optional[float] = None, distances: Optional[List[float]] = None,
               half_angle: Optional[float] = None, evenness_weight: float = 0.0, rings: int = 10) -> Any:
    """Where the light is wanted: a spot read at one or more distances from the chip, or a beam.

    Raises:
        BlockTypeError: Both a spot and a beam, or neither; a spot with no distance; a radius, a distance or an angle
            out of range.
    """
    from ray_tracing_shapely.analysis.light_merit import LightDesignError, LightMerit  # noqa: PLC0415
    if half_angle is not None and (spot_radius is not None or distances):
        raise BlockTypeError("light_task: a spot (spot_radius and distances) or a beam (half_angle), not both")
    try:
        if any(d < 0.0 for d in distances or ()):
            raise LightDesignError("a spot's distances must not be negative")
        return LightMerit(half_angle_deg=half_angle, spot_radius_mm=spot_radius,
                          distances_mm=tuple(max(float(d), AT_POINT) for d in distances or ()),
                          evenness_weight=evenness_weight, rings=rings)
    except LightDesignError as exc:
        raise BlockTypeError(f"light_task: {exc}") from None


@block(inputs={"axis": (AXIS, "where the chip sits (the axis's point) and the way it shines: the optics are revolved "
                              "about it; axis_at gives one at an element's focus"),
               "led": (LED_SOURCE, "the LED, from led_package, or a common setup's source, from setup_source"),
               "scene": (Optional_(SCENE), "the 2D scene, from assemble: its optics are made solid; its lights and "
                                           "detectors are left out. None: the LED alone"),
               "rays": (INTEGER, f"how many rays the source sends, up to {MOST_RAYS}"),
               "seed": (INTEGER, "the start of the random numbers: the same seed, the same rays"),
               "max_bounces": (INTEGER, "the most surfaces a ray may meet")},
       outputs={"light": SETUP_TRACE})
def trace_on_light(axis: Any, led: Any, scene: Any = None, rays: int = 20_000, seed: int = 1,
                   max_bounces: int = 40) -> LightTrace:
    """An LED's own light traced in 3D through a 2D scene's optics, revolved about its axis.

    Raises:
        BlockTypeError: A number of rays not from 1 to `MOST_RAYS`; an optic that has no solid form, or that is not
            round about the axis.
    """
    from ray_tracing_shapely.analysis import scene_file as sf  # noqa: PLC0415

    from .compare_jobs import components_3d  # noqa: PLC0415
    from .setup_trace import trace_setup_3d  # noqa: PLC0415
    if not 1 <= rays <= MOST_RAYS:
        raise BlockTypeError(f"trace_on_light: rays is from 1 to {MOST_RAYS}, got {rays}")
    if max_bounces < 1:
        raise BlockTypeError(f"trace_on_light: max_bounces is at least 1, got {max_bounces}")
    parts: List[Dict[str, Any]] = []
    if scene is not None:
        scene = sf.scene_from_dict(sf.scene_to_dict(scene))   # its own copy: what is later done to the 2D one is not seen
        try:
            parts = _parts_of(scene, "revolve", None, [axis])
        except BlockTypeError as exc:
            raise BlockTypeError(str(exc).replace("to_3d:", "trace_on_light:", 1).replace(
                "Give it that axis as its input, or make the scene solid by extrude",
                f"The optics are revolved about the axis the LED shines along ({axis.name!r}): wire the axis they are "
                "round about (axis_at, at the focus, not turned)")) from None
    taken = {p["name"] for p in parts}
    dome = next(n for n in ("dome", "LED dome", "LED dome 2") if n not in taken)
    point, direction = tuple(axis.point), tuple(axis.direction)
    package = package_parts(led, point, direction, dome)
    traced = trace_setup_3d(components_3d(package + parts), placed_rays(led.rays(rays, seed), point, direction),
                            max_depth=max_bounces, seed=seed)
    return LightTrace(traced, led, point, direction, [p["name"] for p in package + parts], package + parts,
                      max_bounces)


# The blocks' 3D trace (`blocks.trace_3d`) is registered here, with the LED's type: lit by its scene's lights, or by
# an LED in their place.
block(inputs={"scene_3d": (_blocks.SCENE_3D, "the solid scene, from to_3d"),
              "rays": (INTEGER, f"how many rays the lights send, up to {MOST_RAYS}; more is slower and smoother"),
              "max_bounces": (INTEGER, "the most surfaces a ray may meet"),
              "seed": (INTEGER, "the start of the random numbers: the same seed, the same rays"),
              "led": (Optional_(LED_SOURCE), "an LED to light the scene in place of its own lights, from led_package (or "
                                             "a setup's source, from setup_source); its dome becomes a part. Null: the "
                                             "scene's lights"),
              "axis": (Optional_(AXIS), "with led: where the LED sits and the way it shines (axis_at, at the focus); "
                                        "null: the scene's axis, if it has one")},
      outputs={"trace_3d": _blocks.TRACE_3D})(_blocks.trace_3d)


def net_through(trace: Any, centre: Sequence[float], axis_deg: float, width_mm: float, *,
                where: str = "the receiver") -> Any:
    """The net power through a disc square to ``axis_deg`` at ``centre`` (scene (a, b)): every crossing of every ray,
    along the axis counted, against it taken off, as a transparent detector reads it; the light that left the parts
    carried on without end. Its noise is the rays' spread of their net counts; out of the ray set's power."""
    from ray_tracing_shapely.analysis.common_setups import Delivered  # noqa: PLC0415

    from .events import DETECTOR, ESCAPED  # noqa: PLC0415
    th = math.radians(axis_deg)
    n = np.array([math.cos(th), math.sin(th), 0.0])
    c = np.array([float(centre[0]), float(centre[1]), 0.0])
    half = 0.5 * width_mm
    per = np.zeros(len(trace.records))
    for k, r in enumerate(trace.records):
        pts = np.asarray(r.points, float)[:, [0, 2, 1]]
        if len(pts) < 2:
            continue
        flux = np.asarray(r.flux, float)
        p0, p1, w = pts[:-1], pts[1:], flux[1:]
        if r.end in (ESCAPED, DETECTOR):
            d = np.asarray(r.directions[-1], float)[[0, 2, 1]]
            p0, p1, w = p0[:-1], p1[:-1], w[:-1]
            p0 = np.vstack([p0, pts[-2]])
            p1 = np.vstack([p1, pts[-2] + 1.0e7 * d])
            w = np.append(w, flux[-1])
        s0, s1 = (p0 - c) @ n, (p1 - c) @ n
        cut = s0 * s1 < 0.0
        if not cut.any():
            continue
        t = s0[cut] / (s0[cut] - s1[cut])
        q = p0[cut] + t[:, None] * (p1[cut] - p0[cut]) - c
        off = q - (q @ n)[:, None] * n
        inside = np.linalg.norm(off, axis=1) <= half
        per[k] = float((np.sign(s1[cut] - s0[cut]) * w[cut])[inside].sum())
    total, m = float(per.sum()), len(per)
    sigma = math.sqrt(max(float((per * per).sum()) - total * total / max(m, 1), 0.0))
    return Delivered(total, sigma, float(trace.rays.power_w), int((per != 0.0).sum()), trace.rays.n_rays, where)


def _beam(light: LightTrace, half_angle: float) -> Any:
    from .setup_trace import delivered_3d  # noqa: PLC0415
    width = 2.0 * _FAR_MM * math.tan(math.radians(min(89.9, 2.0 * half_angle + 1.0)))
    return delivered_3d(light.trace, light.at(_FAR_MM), light.axis_deg, width, where=f"a beam of ±{half_angle:g}°",
                        within_deg=half_angle)


@block(inputs={"light": (SETUP_TRACE, "the LED's light traced, from trace_on_light"),
               "task": (LIGHT_TASK, "where the light is wanted, from light_task"),
               "receiver": (Choice(["air", "net", "crossing", "face"]), "how a spot counts a ray: air, the light that left "
                                                                 "the parts and crosses it (a target in the open); net, "
                                                                 "every crossing, along the axis counted and against it "
                                                                 "taken off (a transparent detector, as in 2D); crossing, "
                                                                 "each ray's first crossing (a receiver in a hollow, or "
                                                                 "in the glass, that light goes on past); face, each "
                                                                 "ray's first arrival on a face of the parts there"),
               "against": (BOOL, "count the light travelling against the axis, back towards the source (a receiver "
                                 "that a mirror beyond it lights, as a dish's focus)")},
       outputs={"share": (NUMBER, "the share of the chip's light in the spot, averaged over its distances, or in the beam"),
                "delivered": (ListOf(DELIVERED), "the light in the spot at each distance (or in the beam), with its "
                                                 "standard error"),
                "profile": (JSON, "each distance's rings, unevenness and encircled share; the light that left the "
                                  "parts forwards")})
def light_reading(light: LightTrace, task: Any, receiver: str = "air", against: bool = False) -> Dict[str, Any]:
    """The light that left the parts where it is wanted, with its standard error: in a spot, or in a beam.

    At each of a spot's distances, its rings and unevenness too (for a spot in the open).

    Raises:
        BlockTypeError: (none: a reading of few rays is warned of).
    """
    light = light_of(light, "light_reading")
    from .setup_trace import arrivals_3d, crossings_3d, delivered_3d, exit_rays_3d, spot_profile_3d  # noqa: PLC0415
    tr = light.trace
    count = {"air": delivered_3d, "net": net_through, "crossing": crossings_3d, "face": arrivals_3d}[receiver]
    if task.kind == "beam" and receiver != "air":
        raise BlockTypeError("light_reading: a beam is the light that left the parts (receiver air); a receiver that "
                             "counts crossings or faces is a spot")
    if task.kind == "beam" and against:
        raise BlockTypeError("light_reading: a beam goes along the axis; against is for a spot")
    if task.kind == "beam":
        got = [_beam(light, task.half_angle_deg)]
        profiles: List[Dict[str, Any]] = []
    else:
        r = task.spot_radius_mm
        way = light.axis_deg + (180.0 if against else 0.0)
        got = [count(tr, light.at(d), way, 2.0 * r, where=f"a spot of Ø {2 * r:g} mm at {d:.6g} mm")
               for d in task.distances_mm]
        profiles = ([{"distance_mm": d, **spot_profile_3d(tr, light.at(d), way, r, rings=task.rings).as_dict()}
                     for d in task.distances_mm] if receiver == "air" else [])
    for g in got:
        if g.rays_in < FEW_RAYS:
            _warn(f"light_reading: only {g.rays_in} ray{'s' if g.rays_in != 1 else ''} reached {g.where}, so the "
                  "reading is rough. Raise trace_on_light's rays")
    _, d, w = exit_rays_3d(tr)
    forward = float(w[d[:, :2] @ np.asarray(light.direction, float) > 0.0].sum()) / tr.rays.power_w if len(w) else 0.0
    return {"share": float(np.mean([g.fraction for g in got])), "delivered": [g.as_dict() for g in got],
            "profile": {"spots": profiles, "left_forwards": forward, "ends": tr.ends(), "seconds": tr.seconds,
                        "parts": light.parts}}


@block(inputs={"light": (SETUP_TRACE, "the LED's light traced, from trace_on_light"),
               "task": (Optional_(LIGHT_TASK), "where the light is wanted: its spots are drawn, and the rays that reach "
                                               "the farthest one in colour"),
               "rays": (INTEGER, "how many of the rays to draw"),
               "length": (Optional_(_MM), "how far a ray is drawn after it leaves; by default to the farthest spot, or "
                                          "100 mm"),
               "view": (Choice(["oblique", "side", "top", "end"]), "from where")},
       outputs={"picture": PICTURE})
def view_on_light(light: LightTrace, task: Any = None, rays: int = 80, length: Optional[float] = None,
                  view: str = "side") -> Picture:
    """The parts and some of the LED's rays in 3D; the spots, and the rays that reach the farthest, in colour."""
    light = light_of(light, "view_on_light")
    from .setup_trace import arriving, render_setup_3d  # noqa: PLC0415
    spots = task is not None and task.kind == "spot"
    far = max(task.distances_mm) if spots else None
    discs = [(light.at(d), light.axis_deg, 2.0 * task.spot_radius_mm) for d in task.distances_mm] if spots else []
    arrived = arriving(light.trace, light.at(far), light.axis_deg, 2.0 * task.spot_radius_mm) if spots else None
    figure = render_setup_3d(light.trace, arrived=arrived, n_show=rays, discs=discs, views=(view,),
                             end_length=length if length is not None else (far or 100.0))
    return _as_picture(figure)


@block(inputs={"rayfile": (RAYFILE, "the maker's rayfile, from open_led or a file"),
               "place": (Choice(["apparent_height", "apparent_source", "origin"]),
                         "what sits at the axis's point: the apparent source's height (its offset kept, as the LED is "
                         "mounted), the apparent source itself (moved onto the axis), or the file's origin")},
       outputs={"led": LED_SOURCE, "description": JSON})
def rayfile_led(rayfile: Any, place: str = "apparent_height") -> Dict[str, Any]:
    """An LED from a maker's rayfile, placed by its apparent source: its rays carry 1 W, as led_package's.

    Raises:
        BlockTypeError: A rayfile not read from a file.
    """
    from .rayfile_led import RayfileLed, RayfileLedError  # noqa: PLC0415
    try:
        led = RayfileLed.of(rayfile, place)
        description = led.description.to_dict()
    except (RayfileLedError, ValueError) as exc:
        raise BlockTypeError(f"rayfile_led: {exc}") from None
    return {"led": led, "description": {**description, "placed_by": place, "shift_mm": list(led.shift),
                                        "etendue_mm2_sr": led.etendue_mm2_sr}}


# --- more sources and readings ---------------------------------------------------------------------------------

@block(inputs={"setup": (Choice(list(SETUPS)), "which common setup: concentrator (sunlight over an aperture), finite "
                                               "source (a 250 mm Lambertian source seen at ±5° from its receiver), "
                                               "illuminator (a 3 × 3 mm, 1 W Lambertian emitter)"),
               "aperture": (Optional_(_MM), "concentrator: the aperture's width; finite source: the entrance's"),
               "offset": (_MM, "finite source: the entrance's distance from the receiver, towards the source"),
               "lead": (_MM, "the rays start this far before the aperture or the entrance"),
               "tilt": (_DEG, "concentrator: the sun turned off the axis, in the plane")},
       outputs={"led": LED_SOURCE})
def setup_source(setup: str, aperture: Optional[float] = None, offset: float = 0.0, lead: float = 1.0,
                 tilt: float = 0.0) -> SetupSource:
    """A common setup's source, as the designs of a series are compared on: its rays carry the setup's watts.

    The receiver (or the emitter) is at the axis's point, and the light travels along the axis.

    Raises:
        BlockTypeError: A concentrator or a finite source without its aperture.
    """
    if setup != "illuminator" and not (aperture is not None and aperture > 0.0):
        raise BlockTypeError(f"setup_source: a {setup} needs its aperture, the width its rays cross")
    if tilt and setup != "concentrator":
        raise BlockTypeError(f"setup_source: tilt turns the sun: a {setup} has none")
    return SetupSource(setup, aperture, offset, lead, tilt)


def _as_trace_3d(light: LightTrace) -> Any:
    from .blocks import Scene3D, Trace3D  # noqa: PLC0415
    return Trace3D(Scene3D(None, "revolve", None, float(light.trace.rays.power_w), light.entries, {}, []), light.trace)


@block(inputs={"light": (SETUP_TRACE, "the light traced, from trace_on_light"),
               "input_face": (Optional_(TEXT), "the face the light goes in by, as part.LABEL (e.g. pipe.IN): a ray "
                                               "that meets only it is reflected there, one that leaves by it after "
                                               "going in is sent back; null: every face is a way out"),
               "end_faces": (Optional_(ListOf(TEXT)), "the faces counted as the end, as part.LABEL: what leaves by them "
                                                      "is end; null: none")},
       outputs={"books": JSON, "end": Quantity("W"), "entered": Quantity("W")})
def light_by_face(light: LightTrace, input_face: Optional[str] = None,
                  end_faces: Optional[List[str]] = None) -> Dict[str, Any]:
    """Where the source's light went, face by face: missed, reflected, sent back, out by each face, lost.

    As `light_by_face_3d` reads a scene made solid, in watts and as shares of the source's power.

    Raises:
        BlockTypeError: A face that no part has, named with the faces there are.
    """
    light = light_of(light, "light_by_face")
    from .blocks import light_by_face_3d as by_face  # noqa: PLC0415
    try:
        return by_face(_as_trace_3d(light), input_face, end_faces)
    except BlockTypeError as exc:
        raise BlockTypeError(str(exc).replace("light_by_face_3d:", "light_by_face:", 1)) from None


class _PlaneLightType(ValueType):
    """The light crossing a plane (`analysis.plane_light.PlaneLight`)."""

    name = "plane_light"

    def parse(self, value, where="value"):
        from ray_tracing_shapely.analysis.plane_light import PlaneLight  # noqa: PLC0415
        if isinstance(value, PlaneLight):
            return value
        raise BlockTypeError(f"{where}: expected the light at a plane, wired from plane_light")

    def format(self, live):
        raise BlockTypeError("the light at a plane has no JSON form: it stays in the kernel")


PLANE_LIGHT = _PlaneLightType()
register_type(PLANE_LIGHT)


def _plain(value: Any) -> Any:
    """A dataclass's fields as JSON: arrays and tuples as lists."""
    if dataclasses.is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


@block(inputs={"light": (SETUP_TRACE, "the light traced, from trace_on_light"),
               "at": (_MM, "where the plane is: this far from the source's point along the axis, square to it"),
               "radius": (Optional_(_MM), "only the light crossing within this radius of the axis; null: all of it"),
               "quantile": (NUMBER, "the share of the power the light's size and cone are read by")},
       outputs={"plane_light": PLANE_LIGHT,
                "description": (JSON, "its power, radius, cone, tilt, pupil and étendue (measured and by formula)")})
def plane_light(light: LightTrace, at: float = 0.0, radius: Optional[float] = None, quantile: float = 0.9
                ) -> Dict[str, Any]:
    """The light that left the parts, at a plane square to the axis: as a lens would be given it.

    Each ray that left forwards is carried in a straight line to the plane, before or after where it left.

    Raises:
        BlockTypeError: No light crosses the plane forwards.
    """
    light = light_of(light, "plane_light")
    from ray_tracing_shapely.analysis.plane_light import PlaneLight, PlaneLightError  # noqa: PLC0415

    from .setup_trace import exit_rays_3d  # noqa: PLC0415
    p, d, w = exit_rays_3d(light.trace)
    axis = (light.direction[0], light.direction[1], 0.0)
    try:
        pl = PlaneLight.from_rays(p, d, w, axis=axis, origin=(light.point[0], light.point[1], 0.0), at=at,
                                  radius=radius)
        described = pl.describe(quantile, source_power=float(light.trace.rays.power_w))
    except PlaneLightError as exc:
        raise BlockTypeError(f"plane_light: {exc}") from None
    return {"plane_light": pl, "description": _plain(described)}


@block(inputs={"lens": (_lens_type(), "the lens, object at infinity: its image is the gate"),
               "light": (Optional_(PLANE_LIGHT), "the light it is given, from plane_light: its gate (to_gate)"),
               "radius": (Optional_(_MM), "in place of a light: the gate's radius"),
               "f_number": (Optional_(NUMBER), "in place of a light: the gate's cone, as an F-number"),
               "tilt": (NUMBER, "with radius and f_number: the cones' tilt, radial direction cosine per mm (0: "
                                "telecentric, negative: converging)"),
               "half_field": (Optional_(_DEG), "the field the gate's heights are read at; by default the lens's own"),
               "clear_radii": (Optional_(ListOf(_MM)), "the surfaces' clear radii, one each, to cut the rays; null: none")},
       outputs={"accepted": (NUMBER, "the share of the gate's light the lens takes, the gate as given"),
                "shares": (JSON, "as given, telecentric, with the best field lens (and its tilt), edge over centre, "
                                 "at each height")},
       either=[["light"], ["radius", "f_number"]])
def accepted_light(lens: Any, light: Any = None, radius: Optional[float] = None, f_number: Optional[float] = None,
                   tilt: float = 0.0, half_field: Optional[float] = None,
                   clear_radii: Optional[List[float]] = None) -> Dict[str, Any]:
    """The share of a gate's light a lens accepts: as given, telecentric, and with the best field lens.

    Raises:
        BlockTypeError: Both a light and a gate by numbers, or neither; a lens whose object is not at infinity.
    """
    from ray_tracing_shapely.analysis.plane_light import Gate, PlaneLightError  # noqa: PLC0415

    from .lens_radiometry import accepted_etendue  # noqa: PLC0415
    if light is not None and (radius is not None or f_number is not None):
        raise BlockTypeError("accepted_light: the light (from plane_light) or a gate by numbers (radius, f_number), "
                             "not both")
    try:
        gate = light.to_gate() if light is not None else Gate(radius, 1.0 / (2.0 * f_number), tilt)
        got = accepted_etendue(lens.optic, gate, half_field_deg=half_field, radii=clear_radii)
    except (PlaneLightError, ValueError) as exc:
        raise BlockTypeError(f"accepted_light: {exc}") from None
    return {"accepted": float(got.as_given), "shares": {"gate": _plain(gate), **_plain(got)}}


def source_etendue(led: Any) -> float:
    """A source's étendue in air, mm²·sr: a Lambertian chip's π A, times n² under a dome that covers it (the dome
    lets out the chip's light into a wider cone, as from a chip n times larger); a rayfile's, its own
    (`RayfileLed.etendue_mm2_sr`)."""
    if hasattr(led, "etendue_mm2_sr"):
        return float(led.etendue_mm2_sr)
    if not hasattr(led, "side_mm"):
        raise BlockTypeError("route: a common setup's source has no étendue of its own here; give the light at a "
                             "plane, or the étendue")
    n = led.dome_n if led.dome_radius_mm is not None else 1.0
    return math.pi * n * n * led.side_mm ** 2


@block(inputs={"light": (Optional_(PLANE_LIGHT), "the light to deliver, from plane_light: its étendue measured, its "
                                                 "gate read"),
               "led": (Optional_(LED_SOURCE), "in place of a light: the LED, its étendue π A (n² A under a dome)"),
               "etendue": (Optional_(NUMBER), "in place of a light: the étendue, mm²·sr"),
               "task": (LIGHT_TASK, "where it is wanted, from light_task: a spot, or a beam"),
               "last_optic": (Optional_(_MM), "the last optic's diameter, if it is fixed: the share it can hold is "
                                              "said"),
               "nonimaging_size": (Optional_(_MM), "how large the nonimaging optic itself may be: if it can hold the "
                                                   "light alone, no lens is tried first"),
               "shows_opening": (BOOL, "the target shows the plane's opening (a shape, a sharp edge)"),
               "fill": (BOOL, "a spot must be filled at every distance, not only hold the light (a zoom)")},
       outputs={"route": (JSON, "the approaches in order, their steps, the reason, the étendue limit and the smallest "
                                "last optic"),
                "limit": (TEXT, "the étendue limit, said first")},
       either=[["led"], ["light"], ["etendue"]])
def route(task: Any, light: Any = None, led: Any = None, etendue: Optional[float] = None,
          last_optic: Optional[float] = None, nonimaging_size: Optional[float] = None,
          shows_opening: bool = False, fill: bool = False) -> Dict[str, Any]:
    """How to deliver the light to the task: the étendue limit first, then the route and its reason.

    The étendue is the source's (the LED's, conserved through any optic) or the one measured at a plane, which
    stray light makes larger: cut the plane's light to a radius first.

    Raises:
        BlockTypeError: Not one of a light, an LED and an étendue; a light or a task the route cannot read.
    """
    from ray_tracing_shapely.analysis.route import RouteError, RouteTarget, suggest_route  # noqa: PLC0415
    try:
        target = (RouteTarget(beams_deg=(task.half_angle_deg,), shows_opening=shows_opening, fill=fill)
                  if task.kind == "beam" else
                  RouteTarget(spot_radius_mm=task.spot_radius_mm, distances_mm=task.distances_mm,
                              shows_opening=shows_opening, fill=fill))
        given = [x for x in (light, led, etendue) if x is not None]
        if len(given) != 1:
            raise BlockTypeError("route: give one of the light (from plane_light), the LED or the étendue")
        what = light if light is not None else (source_etendue(led) if led is not None else float(etendue))
        got = suggest_route(what, target, last_optic_mm=last_optic, nonimaging_mm=nonimaging_size)
    except RouteError as exc:
        raise BlockTypeError(f"route: {exc}") from None
    out = {**_plain(got), "names": list(got.names)}
    limit = (f"étendue {got.etendue:.3g} mm²·sr: a last optic of at least {got.smallest_last_optic_mm:.1f} mm for "
             f"±{got.narrowest_deg:.2f}°" + (f"; the one given holds at most {got.ceiling:.0%}" if got.ceiling is not None
                                             else ""))
    return {"route": out, "limit": limit}


@block(inputs={"lens_distance": (_MM, "F to the central lens's flat rear face"),
               "cavity_radius": (_MM, "the hollow's radius at its front"),
               "cavity_depth": (_MM, "how deep the hollow is, from its rear end"),
               "center_thickness": (_MM, "the central lens's thickness on the axis"),
               "exit_tilt": (_DEG, "the ring's exit face, tilted"),
               "cavity_draft": (_DEG, "the hollow's wall, its draft"),
               "n": (NUMBER, "the glass's refractive index"),
               "mount_length": (_MM, "how long the mount is"),
               "width": (Optional_(_MM), "the cup scaled about its focus to this width across, as a search compares "
                                         "cups of one size (every length scaled, the angles kept); null: as built"),
               "name": (Optional_(TEXT), "the element's name in the scene")},
       outputs={"entry": SCENE_ENTRY})
def tir_cup_free(lens_distance: float = 25.9, cavity_radius: float = 18.2, cavity_depth: float = 4.0,
                 center_thickness: float = 15.8, exit_tilt: float = 0.0, cavity_draft: float = 4.2, n: float = 1.49,
                 mount_length: float = 0.3, width: Optional[float] = None, name: Optional[str] = None
                 ) -> Dict[str, Any]:
    """A TIR cup by its six free proportions, as a search moves them: its mount follows its hollow.

    The mount just outside the hollow's rear end, and the TIR face taking all of the hollow wall's light
    (`TIRCollimator.free_proportions`); its focus at the origin, its axis along +x. By default the library's cup
    with a flat exit and a 4 mm hollow: the original's tilted exit sends the ring's light into the central lens
    once the mount follows the hollow.

    Raises:
        BlockTypeError: Proportions the design cannot meet, with the constructor's reason; an index not over 1.
    """
    from ray_tracing_shapely.analysis import scene_file as sf  # noqa: PLC0415
    from ray_tracing_shapely.core.scene import Scene  # noqa: PLC0415
    from ray_tracing_shapely.optical_elements.lenses.tir_collimator import TIRCollimator  # noqa: PLC0415
    if not n > 1.0:
        raise BlockTypeError(f"tir_cup_free: the glass's index must be over 1 (air's), got {n:g}")
    try:
        cup = TIRCollimator.free_proportions(Scene(), lens_distance=lens_distance, cavity_radius=cavity_radius,
                                             cavity_depth=cavity_depth, center_thickness=center_thickness,
                                             exit_tilt_deg=exit_tilt, cavity_draft_deg=cavity_draft, n=n,
                                             mount_length=mount_length, rotation=0.0)
    except ValueError as exc:
        raise BlockTypeError(f"tir_cup_free: {exc}") from None
    k = 1.0
    if width is not None:
        from ray_tracing_shapely.analysis.glass_overlap import glass_outline  # noqa: PLC0415
        if not width > 0.0:
            raise BlockTypeError(f"tir_cup_free: the width must be positive, got {width:g} mm")
        _, y0, _, y1 = glass_outline(cup).bounds
        k = float(width) / (y1 - y0)
    args = {"n": n, "lens_distance": k * lens_distance, "cavity_radius": k * cavity_radius,
            "cavity_draft_deg": cavity_draft, "cavity_depth": k * cavity_depth,
            "center_thickness": k * center_thickness, "mount_radius": k * cup.mount_radius,
            "mount_length": k * mount_length, "exit_tilt_deg": exit_tilt, "outer_radius": None,
            "position": [0.0, 0.0], "rotation": 0.0}
    entry = {"recipe": "TIRCollimator", "args": args, **({"name": name} if name else {}),
             "free_proportions": {"lens_distance": lens_distance, "cavity_radius": cavity_radius,
                                  "cavity_depth": cavity_depth, "center_thickness": center_thickness,
                                  "exit_tilt": exit_tilt, "cavity_draft": cavity_draft, "n": n,
                                  "mount_length": mount_length, "width": width}}
    try:
        sf.assemble([entry])
    except sf.SceneFileError as exc:
        raise BlockTypeError(f"tir_cup_free: {exc}") from None
    return entry


# --- a design searched on the light (a stored sweep of one job) ------------------------------------------------

@block(inputs={"design": (SCENE_ENTRY, "the design to shape, wired from its node: a cup from tir_cup_free is searched by "
                                       "its free proportions, any other by its constructor's arguments"),
               "vary": (JSON, "what is searched, each between two bounds in the input's own unit (mm, deg): "
                              "{\"cavity_depth\": [0.5, 3.0], ...}; the design's own values are the start"),
               "axis": (AXIS, "where the LED sits and the way it shines, as trace_on_light takes it"),
               "led": (LED_SOURCE, "the source, from led_package or setup_source"),
               "task": (LIGHT_TASK, "where the light is wanted: the share in it is what the search makes most of"),
               "receiver": (Choice(["air", "net", "crossing", "face"]), "how a spot counts a ray, as light_reading"),
               "against": (BOOL, "count the light travelling against the axis, as light_reading"),
               "method": (Choice(["local", "global"]), "local: Powell from the design's values; global: differential "
                                                      "evolution over the bounds, the start in its first population"),
               "trials": (INTEGER, "the most trials: global shares them out over its generations, a population "
                                   "of at least two per input"),
               "generations": (INTEGER, "global: the most generations"),
               "rays": (INTEGER, "the rays of one trial: the same rays each time"),
               "report_rays": (INTEGER, "the rays the best and the start are read with"),
               "lenses": (Optional_(JSON), "lenses fixed above the source, from lenses_on_light's chain: each trial's "
                                           "light is carried through each position's lenses to its spot (sequential, "
                                           "as they were shaped), the shares averaged; the design may not reach the "
                                           "first lens"),
               "runs": (TEXT, "the run folder: the search is stored there, and read back the next time"),
               "most_minutes": (NUMBER, "the longest the search may take, by the estimate: past it the block refuses "
                                        "before it starts")},
       outputs={"entry": (SCENE_ENTRY, "the design found, placed as the one given"),
                "values": (JSON, "the values found"),
                "report": (JSON, "the best's reading and the start's, with their errors; every trial (values, share, "
                                 "why refused); the evaluations and the seconds")})
def design_on_light(design: Dict[str, Any], vary: Dict[str, Any], axis: Any, led: Any, task: Any,
                    receiver: str = "air", against: bool = False, method: str = "local", trials: int = 60,
                    generations: int = 10, rays: int = 3000, report_rays: int = 20_000,
                    runs: str = "_design_on_light_runs", most_minutes: float = 30.0,
                    lenses: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A design shaped on the light it delivers, by a worker: a stored sweep of one search, read back next time.

    Each trial is the design rebuilt with its values, traced on the LED's light and read as `trace_on_light` and
    `light_reading` read it (the worker runs those blocks), so the design found reads the same on the canvas.

    Raises:
        BlockTypeError: A value to vary that the design does not have, a bound that is not (low, high) around the
            design's own value; lenses with another number of positions than the task's distances; a search whose
            estimate is past most_minutes; one that ends in a failure.
    """
    from .light_jobs import DesignSweepOnLight, design_entry, stored_sweep, sweep_estimate_s  # noqa: PLC0415
    if not vary:
        raise BlockTypeError("design_on_light: say what to vary, each with its bounds")
    own = design.get("free_proportions") or design.get("args") or {}
    start: Dict[str, float] = {}
    for k, b in vary.items():
        if k not in own or not isinstance(own[k], (int, float)):
            raise BlockTypeError(f"design_on_light: the design has no number {k!r}; it has "
                                 f"{', '.join(sorted(n for n, v in own.items() if isinstance(v, (int, float))))}")
        if not (isinstance(b, (list, tuple)) and len(b) == 2 and float(b[0]) < float(own[k]) < float(b[1])):
            raise BlockTypeError(f"design_on_light: {k}'s bounds must be [low, high] around the design's own value "
                                 f"{own[k]:g}, got {b!r}")
        start[k] = float(own[k])
    if rays < 100 or report_rays < rays or rays > MOST_RAYS or report_rays > MOST_RAYS:
        raise BlockTypeError(f"design_on_light: rays from 100, report_rays at least rays, both at most {MOST_RAYS:,}")
    config = {"entry": design, "vary": {k: [float(b[0]), float(b[1])] for k, b in vary.items()}, "start": start,
              "axis": axis.as_dict(), "led": LED_SOURCE.format(led), "task": LIGHT_TASK.format(task),
              "receiver": receiver, "against": bool(against), "method": method, "maxfev": int(trials),
              "popsize": max(2, int(trials) // (len(vary) * (int(generations) + 1))), "maxiter": int(generations), "rays": int(rays), "report_rays": int(report_rays)}
    if lenses:
        count = len(task.distances_mm) if task.kind == "spot" else 0
        if not isinstance(lenses, dict) or "design" not in lenses or len(lenses["gaps"]) != count:
            raise BlockTypeError(f"design_on_light: lenses are lenses_on_light's chain, one position per distance of "
                                 f"the task ({count})")
        config["lenses"] = lenses
    spec = DesignSweepOnLight()
    todo, wall = sweep_estimate_s(spec, [config], Path(runs), 1)
    if wall > 60.0 * most_minutes:
        raise BlockTypeError(f"design_on_light: the search would take about {wall / 60:.0f} min, past most_minutes "
                             f"({most_minutes:g}): raise it, or give fewer trials or rays")
    try:
        (got,), ran = stored_sweep(spec, [config], Path(runs), workers=1, timeout_s=max(3600.0, 120.0 * most_minutes))
    except RuntimeError as exc:
        raise BlockTypeError(f"design_on_light: {exc}") from None
    entry = design_entry(design, got["values"])
    report = {"share": got["report"]["share"], "sigma": got["report"].get("sigma"),
              "delivered": got["report"]["delivered"], "start_share": got["start"]["share"], "start_delivered": got["start"]["delivered"],
              "kept_start": got["kept_start"], "trials": got["trials"], "evaluations": got["evaluations"],
              "seconds": got["seconds"], "method": got["method"], "searched": todo == 1, "read_back": todo == 0,
              "wall_s": ran["wall_s"]}
    return {"entry": entry, "values": got["values"], "report": report}


# --- lenses shaped on the light (a stored sweep of one job) -----------------------------------------------------

@block("lenses_on_light", inputs={"light": (PLANE_LIGHT, "the light the lenses are given, from plane_light"),
               "task": (LIGHT_TASK, "where it is wanted: a spot's distances from the source (one position of the "
                                    "lenses for each), or a beam"),
               "at": (_MM, "where the light's plane is, from the source along the axis (plane_light's at): a spot's "
                           "distances are read past it, and the lenses placed after it"),
               "signs": (ListOf(INTEGER), "each lens's power, in order: +1 converging, -1 diverging"),
               "radii": (ListOf(_MM), "each lens's rim radius"),
               "n": (NUMBER, "the lenses' index (PMMA by default)"),
               "max_length": (_MM, "the longest the lenses may reach past the plane"),
               "gaps": (JSON, "each gap's bounds in the thin layout, [low, high] in mm"),
               "generations": (INTEGER, "the thin layout's generations (differential evolution)"),
               "layout_rays": (INTEGER, "the plane's rays the thin layout is chosen on"),
               "rays": (INTEGER, "the plane's rays the real lenses are shaped on"),
               "trials": (INTEGER, "the real lenses' most trials, from each of five bendings"),
               "axis": (Optional_(AXIS), "the axis the source shines along, to place the lenses on: wire the one the "
                                         "light was traced on"),
               "position": (INTEGER, "which position's lenses are given as entries, from 1"),
               "runs": (TEXT, "the run folder: the lenses are stored there, and read back the next time"),
               "most_minutes": (NUMBER, "the longest the job may take, by the estimate: past it the block refuses "
                                        "before it starts")},
       outputs={"chain": (JSON, "the lenses (each its curvatures, conics, rim, index, thickness), the gaps of each "
                                "position, the shares, the lengths, the thin layout; design_on_light reads through it"),
                "entries": (ListOf(SCENE_ENTRY), "the position's lenses as scene entries on the axis, for assemble"),
                "report": (JSON, "the merit found and the start's, the seconds, whether shaped now or read back")})
def lenses_on_light_block(light: Any, task: Any, at: float = 0.0, signs: Optional[List[int]] = None,
                          radii: Optional[List[float]] = None, n: float = 1.4917, max_length: float = 150.0,
                          gaps: Any = None, generations: int = 60, layout_rays: int = 4000, rays: int = 3000,
                          trials: int = 1500, axis: Any = None, position: int = 1,
                          runs: str = "_lenses_on_light_runs", most_minutes: float = 15.0) -> Dict[str, Any]:
    """Lenses shaped on the light at a plane, by a worker: a thin layout, then real conic singlets (a stored sweep).

    Raises:
        BlockTypeError: A sign not ±1; not one radius per lens; a position the task does not have; an estimate past
            most_minutes; a layout the light cannot give (one lens behind collimated light, ...).
    """
    from .light_jobs import LensesSweepOnLight, stored_sweep, sweep_estimate_s  # noqa: PLC0415
    from .light_lenses import ConicSinglet  # noqa: PLC0415
    signs = [-1, 1] if signs is None else [int(x) for x in signs]
    radii = [28.0, 40.0] if radii is None else [float(r) for r in radii]
    gaps = [1.0, 120.0] if gaps is None else [float(g) for g in gaps]
    if any(x not in (1, -1) for x in signs) or len(radii) != len(signs):
        raise BlockTypeError("lenses_on_light: signs are +1 or -1, and there is one radius per sign")
    count = len(task.distances_mm) if task.kind == "spot" else 1
    if not 1 <= position <= count:
        raise BlockTypeError(f"lenses_on_light: no position {position}; the task has {count}")
    keep = max(int(layout_rays), int(rays))
    plane = {"points": light.points[:keep].tolist(), "directions": light.directions[:keep].tolist(),
             "power": light.power[:keep].tolist(), "n": float(light.n)}
    config = {"plane": plane, "signs": signs, "radii": radii, "n": float(n), "max_length": float(max_length),
              "gap_range": gaps, "generations": int(generations), "layout_rays": int(layout_rays),
              "rays": int(rays), "trials": int(trials)}
    if task.kind == "spot":
        config["targets"] = [{"spot_radius_mm": task.spot_radius_mm, "distances_mm": [d - float(at)],
                              "evenness_weight": 0.0} for d in task.distances_mm]
    else:
        config["beams_deg"] = [task.half_angle_deg]
    spec = LensesSweepOnLight()
    todo, wall = sweep_estimate_s(spec, [config], Path(runs), 1)
    if wall > 60.0 * most_minutes:
        raise BlockTypeError(f"lenses_on_light: the job would take about {wall / 60:.0f} min, past most_minutes "
                             f"({most_minutes:g}): raise it, or give fewer trials or rays")
    try:
        (got,), ran = stored_sweep(spec, [config], Path(runs), workers=1, timeout_s=max(3600.0, 120.0 * most_minutes))
    except RuntimeError as exc:
        raise BlockTypeError(f"lenses_on_light: {exc}") from None
    real = got["real"]
    singlets = [ConicSinglet(**{k: s[k] for k in ("c1", "k1", "c2", "k2", "radius", "n", "edge", "centre")}) for s in real["singlets"]]
    entries: List[Dict[str, Any]] = []
    if axis is not None:
        from ray_tracing_shapely.blocks import call_block  # noqa: PLC0415
        y = float(at)
        for i, (s, g) in enumerate(zip(singlets, real["gaps"][position - 1])):
            y += float(g)
            r1, r2 = s.radii
            flat = [r is None or not math.isfinite(r) for r in (r1, r2)]
            entries.append(call_block("SingletLens", {"radius_front": None if flat[0] else f"{r1} mm",
                                                      "radius_back": None if flat[1] else f"{r2} mm",
                                                      "thickness": f"{s.thickness} mm",
                                                      "semi_diameter": f"{s.radius} mm", "n": s.n,
                                                      "conic_front": 0.0 if flat[0] else s.k1,
                                                      "conic_back": 0.0 if flat[1] else s.k2, "along": f"{y} mm",
                                                      "name": f"lens {i + 1}"}, {"axis": axis})["entry"])
            y += s.thickness
    chain = {"singlets": [{**dataclasses.asdict(s), "thickness": s.thickness} for s in singlets],
             "gaps": real["gaps"], "shares": real["shares"], "lengths": real["lengths"], "at_mm": float(at),
             "thin": got["thin"], "design": real}
    report = {"value": real["value"], "start_value": real["start_value"], "kept_start": real["kept_start"],
              "seconds": got["seconds"], "shaped": todo == 1, "read_back": todo == 0, "wall_s": ran["wall_s"]}
    return {"chain": chain, "entries": entries, "report": report}


# --- the field, measured until resolved (a stored sweep) -------------------------------------------------------

@dataclass(eq=False)
class LightField:
    """The light's field measured on sections round the LED's axis (the block type ``field_3d``).

    Attributes:
        fields: One `measured_field_3d.FieldRZ` a grid (ρ from the axis, z along it from the chip).
        outlines: The parts' sections in the same frame, each a list of (ρ, z) points.
        report: What was measured and how: the groups, the rays, each grid's resolution, the spots, the times.
    """

    fields: List[Any]
    outlines: List[List[List[float]]]
    report: Dict[str, Any]

    def __repr__(self) -> str:
        return f"LightField({len(self.fields)} grids, {self.report.get('groups')} groups)"


class _Field3DType(ValueType):
    name = "field_3d"

    def parse(self, value, where="value"):
        if isinstance(value, LightField):
            return value
        raise BlockTypeError(f"{where}: expected a measured field, wired from field_on_light")

    def format(self, live):
        raise BlockTypeError("a measured field has no JSON form here: it stays in the kernel (its groups are stored "
                             "in the run folder)")


FIELD_3D = _Field3DType()
register_type(FIELD_3D)


def _grid(g: Any, where: str) -> Any:
    from ray_tracing_shapely.analysis.measured_field_3d import RZGrid  # noqa: PLC0415
    try:
        if isinstance(g, dict) and "rho_edges" in g:
            return RZGrid(tuple(float(x) for x in g["rho_edges"]), tuple(float(x) for x in g["z_edges"]))
        if isinstance(g, dict):
            return RZGrid.uniform(float(g["radius"]), float(g["from"]), float(g["to"]), int(g["cells"][0]),
                                  int(g["cells"][1]))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise BlockTypeError(f"{where}: {exc!s}") from None
    raise BlockTypeError(f"{where}: a grid is {{radius, from, to, cells: [across, along]}} in mm, or its "
                         "{rho_edges, z_edges}")


def _outlines(light: LightTrace) -> List[List[List[float]]]:
    ux, uy = light.direction
    rot = np.array([[uy, ux], [-ux, uy]])
    out = []
    for e in light.entries:
        pts = np.asarray((e.get("profile") or {}).get("points") or [], float)
        if len(pts):
            out.append(((pts - np.asarray(light.point, float)) @ rot).tolist())
    return out


@block(inputs={"light": (SETUP_TRACE, "the LED's light traced, from trace_on_light: its parts, its source and its axis "
                                      "are sent to the workers, which trace their own rays"),
               "grids": (ListOf(JSON), "the sections the field is measured on, round the axis: each {radius, from, "
                                       "to, cells: [across, along]} in mm (from and to along the axis from the chip), "
                                       "or {rho_edges, z_edges}; the first decides when the field is resolved"),
               "rays": (INTEGER, "the rays of one group"),
               "groups": (INTEGER, "the groups to start with: their spread gives each cell's error"),
               "most_groups": (INTEGER, "the most groups: past it the field is given as it is, not resolved"),
               "tolerance": (NUMBER, "the relative error of |J| a cell carrying the light must be under"),
               "until": (Optional_(_MM), "how far along the axis the light that left is followed; by default to the "
                                         "farthest grid's end"),
               "task": (Optional_(LIGHT_TASK), "spots read from the same rays, each group's share with the error of "
                                               "the groups' spread"),
               "runs": (TEXT, "the run folder: the groups are stored there, and read back the next time"),
               "workers": (INTEGER, "how many workers on this machine trace the groups"),
               "most_minutes": (NUMBER, "the longest the groups not stored may take, by the estimate: past it the "
                                        "block refuses before it starts")},
       outputs={"field": (FIELD_3D, "the field on each grid, with the parts' sections"),
                "report": (JSON, "the groups, the rays, each grid's resolution, the spots, what was traced and what "
                                 "read back, the times")})
def field_on_light(light: LightTrace, grids: List[Any], rays: int = 20_000, groups: int = 8, most_groups: int = 48,
                   tolerance: float = 0.02, until: Optional[float] = None, task: Any = None,
                   runs: str = "_field_on_light_runs", workers: int = 4, most_minutes: float = 30.0
                   ) -> Dict[str, Any]:
    """The light's field measured round its axis until resolved, by workers: a stored sweep, read back next time.

    Each group of rays is a job (`light_field_job`), its sums stored in the run folder as it ends; the groups'
    spread gives each cell's error, and groups are added until the first grid is resolved in the cells carrying
    90 % of the light (C-FIELD-15), or `most_groups` is reached.

    Raises:
        BlockTypeError: A grid it cannot read; a beam as the task; no rays or groups; groups not stored that the
            estimate says take longer than most_minutes.
    """
    light = light_of(light, "field_on_light")
    from .light_jobs import LightFieldSweepSpec, field_groups, sweep_estimate_s  # noqa: PLC0415
    if rays < 1 or groups < 1 or most_groups < groups:
        raise BlockTypeError("field_on_light: rays and groups are from 1, and most_groups at least groups")
    if rays > MOST_RAYS:
        raise BlockTypeError(f"field_on_light: a group is at most {MOST_RAYS:,} rays; add groups instead")
    if task is not None and task.kind != "spot":
        raise BlockTypeError("field_on_light: the spots are read from a spot task; a beam is light_reading's")
    if not grids:
        raise BlockTypeError("field_on_light: give at least one grid")
    rz = [_grid(g, f"field_on_light: grid {k + 1}") for k, g in enumerate(grids)]
    far = float(until) if until is not None else max(g.z_edges[-1] for g in rz)
    if light.led is None:
        raise BlockTypeError("field_on_light: the field is measured by tracing the LED's light again, in groups: light "
                             "the scene with an LED (trace_on_light, or trace_3d's led), not its own lights")
    spots = [[d, task.spot_radius_mm] for d in task.distances_mm] if task is not None else []
    base = {"label": "field", "parts": light.entries, "led": LED_SOURCE.format(light.led),
            "point": [float(x) for x in light.point], "direction": [float(x) for x in light.direction],
            "rays": int(rays), "max_bounces": int(light.max_bounces), "until_mm": far,
            "grids": [g.as_dict() for g in rz], "spots": spots}
    todo, wall = sweep_estimate_s(LightFieldSweepSpec(), [dict(base, seed=s) for s in range(1, groups + 1)],
                                  Path(runs), int(workers))
    if wall > 60.0 * most_minutes:
        raise BlockTypeError(f"field_on_light: {todo} groups to trace, about {wall / 60:.0f} min on {workers} workers, "
                             f"past most_minutes ({most_minutes:g}): raise it, give more workers, or fewer rays")
    try:
        fields, data, ran = field_groups(base, rz, Path(runs), start=groups, most=most_groups, tolerance=tolerance,
                                         workers=workers, timeout_s=max(3600.0, 120.0 * most_minutes))
    except RuntimeError as exc:
        raise BlockTypeError(f"field_on_light: {exc}") from None
    report = {"groups": ran["groups"], "rays": ran["rays"], "rays_per_group": int(rays), "until_mm": far,
              "traced": ran["traced"], "read_back": ran["groups"] - ran["traced"], "wall_s": ran["wall_s"],
              "core_s": ran["core_s"], "rounds": [{k: r[k] for k in ("groups", "traced", "wall_s")} for r in ran["rounds"]],
              "resolution": [], "spots": []}
    for f in fields:
        r = f.resolution(ran["tolerance"])
        report["resolution"].append({"resolved": bool(r.resolved), "worst": float(r.worst), "median": float(r.median),
                                     "cells": int(r.cells), "tolerance": ran["tolerance"]})
    for k, (d, radius) in enumerate(spots):
        share = np.array([g["spots"][k] / g["power_w"] for g in data])
        report["spots"].append({"distance_mm": d, "radius_mm": radius, "fraction": float(share.mean()),
                                "sigma": float(share.std(ddof=1) / math.sqrt(len(share))) if len(share) > 1 else None})
    return {"field": LightField(fields, _outlines(light), report), "report": report}


@block(inputs={"field": (FIELD_3D, "the measured field, from field_on_light"),
               "which": (INTEGER, "which grid, from 1"),
               "show": (Choice(["flux", "cone"]), "flux: |J| with its flow lines; cone: |J| / u, 1 where the light is "
                                                  "a parallel beam"),
               "lines": (INTEGER, "how many flow lines, equal flux between neighbours; 0: none"),
               "start_at": (Optional_(_MM), "where along the axis the flow lines start; by default a tenth of the "
                                            "grid up"),
               "parts": (BOOL, "draw the parts' sections")},
       outputs={"picture": PICTURE})
def field_view(field: LightField, which: int = 1, show: str = "flux", lines: int = 12, start_at: Optional[float] = None,
               parts: bool = True) -> Picture:
    """The field on one section, mirrored across the axis: |J| and its flow lines, or the light's cone (|J| / u).

    Raises:
        BlockTypeError: A grid the field does not have.
    """
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.colors import LogNorm  # noqa: PLC0415

    from ray_tracing_shapely.analysis.measured_field_3d import equal_flux_starts, flow_lines_rz  # noqa: PLC0415
    if not 1 <= which <= len(field.fields):
        raise BlockTypeError(f"field_view: no grid {which}; the field has {len(field.fields)}")
    f = field.fields[which - 1]
    re, ze = np.asarray(f.grid.rho_edges), np.asarray(f.grid.z_edges)
    x = np.r_[-re[::-1], re[1:]]
    fig, ax = plt.subplots(figsize=(6.0, 6.0 * min(2.0, max(0.5, (ze[-1] - ze[0]) / (2 * re[-1])))))
    if show == "flux":
        mag = np.where(f.u > 0, f.magnitude * 1e5, np.nan)
        m = np.c_[mag[:, ::-1], mag]
        top = np.nanmax(m) if np.isfinite(m).any() else 1.0
        im = ax.pcolormesh(x, ze, m, norm=LogNorm(vmin=top * 1e-3, vmax=top), cmap="magma", shading="flat")
        label = "|J|, mW/cm² for 1 W from the source"
        if lines > 0:
            z0 = float(start_at) if start_at is not None else ze[0] + 0.1 * (ze[-1] - ze[0])
            for line in flow_lines_rz(f, equal_flux_starts(f, z0, int(lines)), 0.5 * float(np.diff(ze).min())):
                for sign in (1, -1):
                    ax.plot(sign * line[:, 0], line[:, 1], color="w", lw=0.6, alpha=0.8)
    else:
        m = np.c_[f.cone_ratio[:, ::-1], f.cone_ratio]
        im = ax.pcolormesh(x, ze, m, vmin=0.0, vmax=1.0, cmap="viridis", shading="flat")
        label = "|J| / u: 1 is a parallel beam"
    if parts:
        for pts in field.outlines:
            p = np.asarray(pts)
            for sign in (1, -1):
                ax.plot(sign * p[:, 0], p[:, 1], color="c", lw=0.8)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(ze[0], ze[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("across the axis, mm")
    ax.set_ylabel("along the axis from the source, mm")
    fig.colorbar(im, ax=ax, shrink=0.8, label=label)
    return _as_picture(fig)


__all__ = ["FIELD_3D", "LED_SOURCE", "LIGHT_TASK", "LightField", "LightTrace", "PLANE_LIGHT", "SETUPS", "SETUP_TRACE", "SetupSource",
           "accepted_light", "design_on_light", "lenses_on_light_block", "field_on_light", "field_view", "led_package", "light_by_face", "light_reading", "light_task", "net_through",
           "package_parts", "placed_rays", "plane_light", "rayfile_led", "route", "setup_source", "source_etendue", "tir_cup_free",
           "trace_on_light", "view_on_light"]
