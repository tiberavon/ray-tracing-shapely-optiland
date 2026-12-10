"""
Python-specific module: Köhler pair -- two lenslet plates as solids, the second shifted or turned about the axis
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
KÖHLER PAIR -- two lenslet plates as solids (C-K3D-06)
===============================================================================
The plates of a `ray_tracing_shapely...freeform.SeparableKohlerPair` as `FreeformPlateSolid`s, in the
pair's frame: z = 0 at plate 1's junctions, the light coming down from +z.

Plate 2 carries its lenslets on its lower face. It is built lenslets up and placed (`datum.place`) on
the datum frame of the axis going down, whose local z is -z: the roll about that axis is the turn, the
other way round, and the decenter the shift.
===============================================================================
"""

from __future__ import annotations

from typing import Any, List, Tuple

from optiland.coordinate_system import CoordinateSystem

from .datum import datum_cs, place
from .freeform import FreeformPlateSolid

#: The pair's axis, as the light goes.
AXIS = {"point": (0.0, 0.0), "direction": (0.0, -1.0)}


def pair_components(pair: Any, shift: Tuple[float, float] = (0.0, 0.0), turn_deg: float = 0.0, *,
                    names: Tuple[str, str] = ("plate1", "plate2"), fresnel: bool = True) -> List[Any]:
    """Both plates, plate 2 turned by ``turn_deg`` about the axis (from x towards y), then moved by ``shift``.

    Args:
        pair: The `SeparableKohlerPair`.
        shift, turn_deg: Plate 2's, as `SeparableKohlerPair.trace`'s.
        names: The plates'; their faces are ``<name>.TOP`` and so on.
        fresnel: False: no reflection at any face but a total one (as the pair's own trace).
    """
    from optiland.coatings import SimpleCoating  # noqa: PLC0415
    from optiland.materials.ideal import IdealMaterial  # noqa: PLC0415
    from optiland.nonsequential import NSQMaterial  # noqa: PLC0415
    glass = NSQMaterial(IdealMaterial(n=pair.n))
    z1, z2 = pair.faces
    lower = pair.exit.to_dict()
    lower["heights"] = [[-float(h) for h in row] for row in lower["heights"]]       # lenslets up
    kw = {"edge_samples": 2, "coating": None if fresnel else SimpleCoating(1.0, 0.0)}
    # the datum's local x is the section's left, here +x: a decenter to the section's right goes to -x
    placed = place(datum_cs(AXIS), decenter=(-float(shift[0]), float(shift[1])), roll_deg=-float(turn_deg))
    return [FreeformPlateSolid(names[0], pair.entrance.to_dict(), z1, glass, cs=CoordinateSystem(),
                               name_prefix=f"{names[0]}.", **kw),
            FreeformPlateSolid(names[1], lower, -z2, glass, cs=placed, name_prefix=f"{names[1]}.", **kw)]


__all__ = ["AXIS", "pair_components"]
