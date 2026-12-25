"""
Python-specific module: lens_tables -- the aimed chief ray's start read from Optiland's real trace, a second route to the core's Seidel tables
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
PYTHON-SPECIFIC MODULE: the aimed chief ray by Optiland (Kidger, *Fundamental Optical Design*, §6.2)
===============================================================================
The core's `optical_elements.imaging.seidel_tables` finds the real chief ray
that crosses the stop's centre with its own meridional trace. This reads the
same ray from Optiland, whose iterative ray aiming puts the chief ray through
the stop's centre:

- `aimed_chief_start(optic, field_deg)`: where that ray's object-space line
  crosses the first surface's vertex plane, and its slope, for an object at
  infinity; the start `seidel_tables.paraxial_surfaces` takes for the chief
  ray.
- `seidel_table_from_optic(...)`: the core's Seidel table with the chief ray
  started there.

Optiland's own ray aiming is restored after the trace.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from ray_tracing_shapely.optical_elements.imaging.seidel_tables import SeidelTable, seidel_table


def _f(x: Any) -> float:
    return float(np.asarray(x).ravel()[0])


def aimed_chief_start(optic: Any, field_deg: float, *, wavelength_um: Optional[float] = None) -> Tuple[float, float]:
    """The real chief ray's crossing of the first vertex plane, and its slope, from Optiland's aimed trace.

    Args:
        optic: an Optiland ``Optic`` with an object at infinity and its fields as angles.
        field_deg: the field angle, degrees, within the optic's largest field.
        wavelength_um: the wavelength; the primary one when omitted.

    Raises:
        ValueError: an object at a finite distance, fields not angles, or a field beyond the largest.
    """
    if math.isfinite(_f(optic.surfaces[0].thickness)):
        raise ValueError("the aimed start is read here for an object at infinity only")
    if "angle" not in type(getattr(optic.fields, "field_definition", None)).__name__.lower():
        raise ValueError("the optic's fields must be angles")
    top = float(optic.fields.max_field)
    if not 0.0 < top or abs(field_deg) > top * (1.0 + 1e-12):
        raise ValueError(f"the field {field_deg:g}° is beyond the optic's largest, {top:g}°")
    w = optic.primary_wavelength if wavelength_um is None else float(wavelength_um)
    tracer = optic.ray_tracer
    saved = dict(tracer.ray_aiming_config)
    try:
        tracer.set_aiming("iterative", max_iter=50, tol=1e-12)
        optic.trace_generic(Hx=0.0, Hy=float(field_deg) / top, Px=0.0, Py=0.0, wavelength=w)
    finally:
        tracer.ray_aiming_config = saved
    sg = optic.surfaces
    y1, z1 = _f(sg.y[1]), _f(sg.z[1])
    m, n = _f(sg.M[0]), _f(sg.N[0])
    z_vertex = _f(optic.surfaces[1].geometry.cs.z)
    slope = m / n
    return y1 - (z1 - z_vertex) * slope, slope


def seidel_table_from_optic(optic: Any, curvatures: Sequence[float], thicknesses: Sequence[float],
                            indices: Sequence[float], stop: int, *, field_deg: float, epd: float,
                            dn: Optional[Sequence[float]] = None, conics: Optional[Sequence[float]] = None,
                            aspherics: Optional[Sequence[Sequence[float]]] = None) -> SeidelTable:
    """The core's Seidel table with the chief ray started where Optiland's aimed chief ray crosses the first vertex
    plane; the listing (curvatures …) is the one ``optic`` was built from.

    Raises:
        ValueError: as `aimed_chief_start` and `seidel_tables.seidel_table`.
    """
    return seidel_table(curvatures, thicknesses, indices, stop, field=field_deg, epd=epd, dn=dn, conics=conics,
                        aspherics=aspherics, chief=aimed_chief_start(optic, field_deg))


__all__ = ["aimed_chief_start", "seidel_table_from_optic"]
