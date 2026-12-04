"""
Python-specific module: irradiance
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
IRRADIANCE -- a 3D trace's light on a plane past the optic
===============================================================================
The 3D half of ``ray_tracing_shapely.analysis.irradiance``. The rays of an
event log that left the scene (escaped, or reached a detector) are taken
back into the 2D scene's frame (world (x, y, z) -> scene (a, c, b), the
inverse of ``sources.scene_to_world``) and carried on to the plane, so the
plane is named as a 2D user names it, and its u axis is the 2D trace's line.

Each ray's last free segment starts at its second-to-last event and runs
along its last direction (``events.RayRecord``). Its flux is the flux it
carries at its last event.

A disc receiver (``disc_profile``): the light a detector took from one side,
within a radius of a centre, binned in rings of equal area about the axis and
normalised to its mean over the disc, the radial pattern of a revolved
optic's receiver, and the mean within a smaller radius over that mean (the
hotspot, Chaves §12.3, Fig. 12.23-12.29).
===============================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

from ray_tracing_shapely.analysis.irradiance import ExitPlane, IrradianceMap, irradiance_map

from .events import DETECTOR, ESCAPED, RayRecord, split_rays


def _world_to_scene(v: np.ndarray) -> np.ndarray:
    return v[:, [0, 2, 1]]


def exit_rays_3d(rays: Union[Sequence[RayRecord], np.ndarray], *, ends: Iterable[str] = (ESCAPED, DETECTOR)
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The last free segment of every ray that left, in the scene frame (a, b, c).

    Args:
        rays: ``RayRecord``s, or an event log (``result.ray_paths["events"]``).
        ends: The ends that count as leaving: escaped and detector by default.

    Returns:
        (points, directions, flux): (k, 3), (k, 3), (k,).
    """
    records = split_rays(rays) if isinstance(rays, np.ndarray) else list(rays)
    ends = set(ends)
    out = [r for r in records if r.end in ends and len(r.points) >= 2]
    if not out:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    points = _world_to_scene(np.array([r.points[-2] for r in out]))
    directions = _world_to_scene(np.array([r.directions[-1] for r in out]))
    return points, directions, np.array([float(r.flux[-1]) for r in out])


def irradiance_map_3d(rays: Union[Sequence[RayRecord], np.ndarray], plane: ExitPlane, *, half_size_mm: float,
                      pixels: int = 101, flux_unit: str = "W") -> IrradianceMap:
    """An event log's light on a plane: ``exit_rays_3d`` binned by ``irradiance_map``.

    ``flux_total`` is the flux of every ray that left, not of the source:
    what the scene absorbed is not on any plane.
    """
    points, directions, flux = exit_rays_3d(rays)
    return irradiance_map(points, directions, flux, plane, half_size_mm=half_size_mm, pixels=pixels,
                          flux_unit=flux_unit)


@dataclass(frozen=True)
class DiscProfile:
    """A disc receiver's light (``disc_profile``).

    Attributes:
        edges: The rings' radii, from 0 to the disc's (equal areas).
        profile: Each ring's irradiance over the disc's mean.
        received: The flux on the disc.
        hotspot: The mean irradiance within ``hot_radius`` over the disc's mean (None without one).
        hot_radius: The radius it is taken within.
        count: The rays on the disc.
    """
    edges: Tuple[float, ...]
    profile: Tuple[float, ...]
    received: float
    hotspot: Optional[float]
    hot_radius: Optional[float]
    count: int


def disc_profile(rays: Union[Sequence[RayRecord], np.ndarray], *, radius: float, rings: int = 20,
                 centre: Sequence[float] = (0.0, 0.0, 0.0), axis: Sequence[float] = (0.0, 0.0, 1.0),
                 hot_radius: Optional[float] = None) -> DiscProfile:
    """The light a detector took on a disc of ``radius`` about ``centre`` (world frame), from the side
    ``axis`` points away from (rays arriving along +axis), in ``rings`` rings of equal area.

    Args:
        rays: ``RayRecord``s, or an event log (``result.ray_paths["events"]``).
        radius: The disc's radius.
        rings: The rings.
        centre: The disc's centre.
        axis: Its normal: a ray counts when it arrives travelling along it.
        hot_radius: A radius within the disc: ``hotspot`` is the irradiance there over the mean.

    Raises:
        ValueError: A radius or ring count that is not positive, a hot radius outside the disc, or no
            light on the disc.
    """
    if not radius > 0.0 or rings < 1:
        raise ValueError(f"a positive radius and ring count, got {radius} and {rings}")
    if hot_radius is not None and not 0.0 < hot_radius <= radius:
        raise ValueError(f"hot_radius within (0, {radius}], got {hot_radius}")
    records = split_rays(rays) if isinstance(rays, np.ndarray) else list(rays)
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    c = np.asarray(centre, float)
    hits = [r for r in records if r.end == DETECTOR and float(np.dot(r.directions[-1], a)) > 0.0]
    if hits:
        pts = np.array([r.points[-1] for r in hits]) - c
        flux = np.array([float(r.flux[-1]) for r in hits])
        rad = np.linalg.norm(pts - np.outer(pts @ a, a), axis=1)
        keep = rad <= radius
        rad, flux = rad[keep], flux[keep]
    else:
        rad, flux = np.zeros(0), np.zeros(0)
    total = float(flux.sum())
    if not total > 0.0:
        raise ValueError("no light on the disc")
    mean = total / (math.pi * radius * radius)
    edges = radius * np.sqrt(np.linspace(0.0, 1.0, rings + 1))
    h, _ = np.histogram(rad, bins=edges, weights=flux)
    profile = h / (math.pi * np.diff(edges ** 2)) / mean
    hot = None
    if hot_radius is not None:
        hot = float(flux[rad <= hot_radius].sum()) / (math.pi * hot_radius * hot_radius) / mean
    return DiscProfile(tuple(map(float, edges)), tuple(map(float, profile)), total, hot, hot_radius, int(len(rad)))


__all__ = ["DiscProfile", "disc_profile", "exit_rays_3d", "irradiance_map_3d"]
