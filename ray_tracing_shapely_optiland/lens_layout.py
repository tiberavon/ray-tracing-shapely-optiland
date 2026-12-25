"""
Python-specific module: lens layout -- a first-order layout as an Optiland lens of paraxial surfaces, and the two traces compared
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
A layout in Optiland
===============================================================================
The core's `layout.Layout` is a lens to first order, thin lenses in air (or
surfaces of given power) and the spaces between them. Here it becomes an
Optiland ``Optic``, so the rest of the bridge can read it:

- `layout_optic(layout, marginal, chief)`: each power a ``paraxial`` surface
  of focal length 1/phi in air (a plane where phi is 0), the stop where the
  layout has it, the entrance pupil's diameter from the marginal ray (the
  height it reaches where the chief ray crosses the axis in object space) and
  the field from the chief ray (its angle at infinity, its object height at a
  finite distance). Thin lenses in air only: a layout with glass between
  surfaces is refused.
- `compare_layout(layout, marginal, chief)`: Optiland's paraxial marginal and
  chief rays on the same lens beside the core's, surface by surface, and the
  two focal lengths.
===============================================================================
"""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
from optiland.optic import Optic

from ray_tracing_shapely.optical_elements.imaging.layout import Layout, LayoutRay, layout_power

__all__ = ["compare_layout", "layout_optic"]

#: The primary wavelength of a layout's lens (any: its surfaces have no dispersion).
WAVELENGTH_UM = 0.5876


def _arr(x: Any) -> np.ndarray:
    return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=float).ravel()


def _entrance_pupil_diameter(layout: Layout, marginal: LayoutRay, chief: LayoutRay) -> float:
    if not layout.finite:
        return 2.0 * abs(marginal.heights[1])
    nu_bar = chief.slopes[0]
    if nu_bar == 0.0:
        raise ValueError("the chief ray is parallel to the axis in object space: the entrance pupil is at infinity")
    z = -chief.heights[0] / (nu_bar / layout.object_index)        # from the object plane to the entrance pupil
    return 2.0 * abs(marginal.slopes[0] / layout.object_index * z)


def layout_optic(layout: Layout, marginal: LayoutRay, chief: LayoutRay, *,
                 wavelength_um: float = WAVELENGTH_UM) -> Optic:
    """The layout as an Optiland lens of paraxial surfaces (see the module docstring).

    Raises:
        ValueError: A layout with an index other than 1, or an entrance pupil at infinity.
    """
    if any(n != 1.0 for n in layout.indices) or layout.object_index != 1.0:
        raise ValueError("layout_optic builds thin lenses in air: every index must be 1")
    o = Optic()
    o.surfaces.add(index=0, thickness=layout.object_distance if layout.finite else math.inf)
    for j, (phi, t) in enumerate(zip(layout.powers, layout.spaces), start=1):
        stop = j == layout.stop
        if phi == 0.0:
            o.surfaces.add(index=j, thickness=t, is_stop=stop)
        else:
            o.surfaces.add(index=j, surface_type="paraxial", f=1.0 / phi, thickness=t, is_stop=stop)
    o.surfaces.add(index=len(layout.powers) + 1)
    o.set_aperture("EPD", _entrance_pupil_diameter(layout, marginal, chief))
    if layout.finite:
        o.fields.set_type("object_height")
        o.fields.add(y=0.0)
        o.fields.add(y=abs(chief.heights[0]))
    else:
        o.fields.set_type("angle")
        o.fields.add(y=0.0)
        o.fields.add(y=math.degrees(math.atan(abs(chief.slopes[0]))))
    o.wavelengths.add(value=wavelength_um, is_primary=True)
    return o


def compare_layout(layout: Layout, marginal: LayoutRay, chief: LayoutRay) -> Dict[str, Any]:
    """The core's marginal and chief rays beside Optiland's on `layout_optic`'s lens.

    Returns:
        ``{"optic", "rows", "worst_mm", "focal_length", "optiland_focal_length"}``: one row per surface and the image
        plane (``surface``, ``y``, ``y_optiland``, ``ybar``, ``ybar_optiland``); the chief ray's sign follows the
        core's (Optiland's field is on the other side of the axis when the core's object height is negative).
    """
    o = layout_optic(layout, marginal, chief)
    ym, _ = o.paraxial.marginal_ray()
    yc, _ = o.paraxial.chief_ray()
    ym, yc = _arr(ym), _arr(yc)
    sign_m = 1.0 if marginal.heights[1] * ym[1] >= 0 else -1.0
    ref = next((k for k in range(1, len(yc)) if abs(chief.heights[k]) > 1e-9 and abs(yc[k]) > 1e-9), None)
    sign_c = 1.0 if ref is None or chief.heights[ref] * yc[ref] >= 0 else -1.0
    rows, worst = [], 0.0
    for k in range(1, len(layout.powers) + 2):
        row = {"surface": k if k <= len(layout.powers) else "image", "y": marginal.heights[k],
               "y_optiland": sign_m * float(ym[k]), "ybar": chief.heights[k], "ybar_optiland": sign_c * float(yc[k])}
        worst = max(worst, abs(row["y"] - row["y_optiland"]), abs(row["ybar"] - row["ybar_optiland"]))
        rows.append(row)
    phi = layout_power(layout)
    return {"optic": o, "rows": rows, "worst_mm": worst, "focal_length": (1.0 / phi) if phi else math.inf,
            "optiland_focal_length": float(_arr(o.paraxial.f2())[0])}
