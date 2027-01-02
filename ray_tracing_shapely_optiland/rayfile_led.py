"""
Python-specific module: rayfile LED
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
RAYFILE LED -- a measured LED as the source a design on the light is traced with
===============================================================================
The designs on the light (``nonimaging_on_light``, ``light_blocks``) trace an
LED made about the origin, shining along +b: ``DomedChip``, a chip under a
dome made as a solid. ``RayfileLed`` is the same kind of source made from a
maker's rayfile. The rays are the file's, placed by its apparent source
(``source_description.placement_shift``):

- ``"apparent_height"`` (the default): the apparent source's height at the
  origin, on the axis; its offset from the file's axis kept, as the LED is
  mounted (a chip off its package's axis stays off it);
- ``"apparent_source"``: the apparent source's centre at the origin, the
  chip moved onto the axis;
- ``"origin"``: the file's origin at the origin, as the measurement put it.

The file's frame lands as ``rayfile_frame`` places a file along +b at roll 0
(``RaySet.to_rayfile``'s inverse): its z along +b, its x out of the plane
(+c), its y in the plane (along -a). So a spec placed the same way
(``rayfile_source_spec``) and this LED put the same rays in the same place.

The package is in the rays: they start where the measurement put them,
outside the package, so there is no part to add (``components`` is empty,
``dome_radius_mm`` None). ``rays(count, seed)`` draws ``count`` of the file's
rays (without repeats while the file has enough), each keeping its share
of the file's flux, the set carrying 1 W as ``DomedChip``'s. What it stands
for is in ``flux`` and ``flux_unit``.

``etendue_mm2_sr`` is a Lambertian disc's of the apparent diameter,
pi * pi (D/2)^2: the étendue a route is found from (``light_blocks.route``).
``radius_mm`` is how far the rays start from the placed origin: an optic
must keep clear of it.
===============================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ray_tracing_shapely.optical_elements.sources.rayfile import FORMATS, Rayfile, read_rayfile
from ray_tracing_shapely.optical_elements.sources.source_description import (PLACEMENTS, SourceDescription,
                                                                              describe, placement_shift)
from ray_tracing_shapely.optical_elements.sources.source_spec import source_axes


class RayfileLedError(ValueError):
    """A rayfile LED that cannot be made: its file, its placement."""


@dataclass(frozen=True)
class RayfileLed:
    """A maker's rayfile as an LED made about the origin, shining along +b (the module docstring).

    Attributes:
        path: The rayfile.
        format: The reader's format (``rayfile.FORMATS``).
        place: One of ``source_description.PLACEMENTS``: what is put at the origin.
    """

    path: str
    format: str = "tm25"
    place: str = "apparent_height"
    _cache: Dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    dome_radius_mm = None
    dome_n = 1.0
    shift_mm = 0.0

    def __post_init__(self) -> None:
        if self.place not in PLACEMENTS:
            raise RayfileLedError(f"place is one of {PLACEMENTS}, got {self.place!r}")
        if self.format not in FORMATS:
            raise RayfileLedError(f"format is one of {FORMATS}, got {self.format!r}")

    @classmethod
    def of(cls, rayfile: Any, place: str = "apparent_height") -> "RayfileLed":
        """The LED of a rayfile already read (it must have been read from a file: its ``path``), or of a path."""
        if isinstance(rayfile, (str, Path)):
            return cls(str(rayfile), place=place)
        if not getattr(rayfile, "path", None):
            raise RayfileLedError("a rayfile not read from a file: write it first (write_tm25)")
        led = cls(str(rayfile.path), place=place)
        led._cache["rayfile"] = rayfile
        return led

    @property
    def rayfile(self) -> Rayfile:
        """The file's rays, read once."""
        if "rayfile" not in self._cache:
            try:
                self._cache["rayfile"] = read_rayfile(self.path, self.format)
            except (OSError, ValueError) as exc:
                raise RayfileLedError(f"{self.path}: {exc}") from None
        return self._cache["rayfile"]

    @property
    def description(self) -> SourceDescription:
        """The file's apparent source (``describe``), found once."""
        if "description" not in self._cache:
            self._cache["description"] = describe(self.rayfile)
        return self._cache["description"]

    @property
    def shift(self) -> tuple:
        """The point of the file's frame put at the origin, mm."""
        return placement_shift(None if self.place == "origin" else self.description, self.place)

    @property
    def flux(self) -> float:
        """What the file's rays carry, in ``flux_unit``."""
        return float(self.rayfile.total_flux)

    @property
    def flux_unit(self) -> str:
        return str(self.rayfile.flux_unit)

    @property
    def etendue_mm2_sr(self) -> float:
        """A Lambertian disc's étendue at the apparent diameter, mm²·sr."""
        r = 0.5 * float(self.description.apparent_diameter_mm)
        return math.pi * math.pi * r * r

    def _placed(self) -> tuple:
        if "placed" not in self._cache:
            ax = source_axes({"direction_deg": 90.0, "roll_deg": 0.0})
            rot = np.array([ax["e_out"], ax["e_in"], ax["n"]])
            rf = self.rayfile
            p = (rf.positions - np.asarray(self.shift, dtype=float)) @ rot
            self._cache["placed"] = (p, rf.directions @ rot, rf.flux / rf.flux.sum())
        return self._cache["placed"]

    @property
    def radius_mm(self) -> float:
        """How far the rays start from the placed origin."""
        return float(np.sqrt((self._placed()[0] ** 2).sum(axis=1)).max())

    def components(self) -> List[Dict[str, Any]]:
        """No part: the package is in the rays."""
        return []

    def rays(self, count: int, seed: int = 1) -> Any:
        """``count`` of the file's rays, placed, as the bridge's `RaySet`; together 1 W, each its share."""
        from ray_tracing_shapely.analysis.common_setups import RaySet  # noqa: PLC0415

        if count < 1:
            raise RayfileLedError(f"count is at least 1, got {count}")
        p, d, w = self._placed()
        g = np.random.default_rng(seed)
        k = g.choice(len(w), size=count, replace=count > len(w))
        f = w[k] / w[k].sum()
        return RaySet(p[k].copy(), d[k].copy(), f, 3, f"rayfile {self.rayfile.name or self.path}", 1.0)

    def as_dict(self) -> Dict[str, Optional[str]]:
        """Its JSON form: what it is made again from."""
        return {"path": self.path, "format": self.format, "place": self.place}


__all__ = ["RayfileLed", "RayfileLedError"]
